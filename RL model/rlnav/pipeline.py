"""Live pipeline: camera -> motion tracking -> classifier -> hard-coded rule
-> RL navigation controller -> scan map.  Qt-free (the GUI only reads state).

Threads (this machine has 4 logical cores - every thread stays light):
  capture   reads the source, measures per-frame content displacement
            (phase correlation, as the main project does), accumulates the
            position, runs the direction check and hands field jobs to the
            analysis thread whenever the stage has stopped on a new field.
  field     one field at a time: registration against the previous field
            (copied GlobalPoseTracker), classifier, hard-coded rule when
            wanted, navigation decision, scan map, session log.
  preview   ~4 Hz classifier read-out of the live frame while panning.
  loader    loads the Cellpose model in the background (3-90 s cold).

Frames
  content   image-content displacement (what phase correlation measures)
  map       the copied tracker's convention (invert_map_x / invert_map_y of
            the copied configs/live.yaml) - only the tracker uses it
  operator  x = the operator's RIGHT, y = the operator's UP. Fixed by the
            direction check (kx, ky), default = standard optics.
"""
from __future__ import annotations

import csv
import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from .paths import OUTPUTS_DIR, use_project_copy

use_project_copy()

from src.capture.sources import FrameSource, make_source  # noqa: E402
from src.live.controller import STATIONARY, MOVING, LiveFieldController  # noqa: E402
from src.live.registration import REG_FAILED, GlobalPoseTracker  # noqa: E402
from src.video.motion import MotionEstimator  # noqa: E402
from .classifier import DEFAULT_FEATURE_WEIGHTS, SmearClassifier, summarise  # noqa: E402
from .hardcoded import (  # noqa: E402
    hardcoded_field,
    load_live_cfg,
    make_fast_screen,
    make_segmenter,
)
from .navlogic import ACTIONS, FieldEvent, Guidance, Move, Navigator  # noqa: E402
from .policy import QPolicy  # noqa: E402
from .scanmap import ScanMapLite  # noqa: E402

_MOTION_WIDTH = 480


@dataclass
class FieldJob:
    seq: int
    t: float
    frame: np.ndarray
    cum_map: Tuple[float, float]       # tracker convention
    reason: str = ""


class SharedState:
    """Everything the threads share; the GUI reads snapshots."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.quit = threading.Event()
        self.cond = threading.Condition(self.lock)
        # per-frame (capture thread)
        self.frame: Optional[np.ndarray] = None
        self.frame_seq = -1
        self.fps = 0.0
        self.motion_state = MOVING
        self.disp = 0.0
        self.op_dx = 0.0                  # smoothed per-frame operator displacement
        self.op_dy = 0.0
        self.pos = (0.0, 0.0)             # live operator-frame position
        self.brightness = 0.0
        self.contrast = 0.0
        self.source_error = ""
        self.source_label = ""
        # direction check / calibration
        self.kx = -1.0                    # content -> operator RIGHT (standard optics)
        self.ky = 1.0                     # content -> operator UP
        self.check: Optional[Dict] = None
        # models
        self.model_state = "LOADING CLASSIFIER"
        self.rule_state = "LOADING CELLPOSE"
        self.busy = "IDLE"                # IDLE / CLASSIFYING / CONFIRMING
        # results
        self.guidance = Guidance()
        self.result: Optional[Dict] = None
        self.preview: Optional[Dict] = None
        self.motion_feedback: Tuple[str, str] = ("", "")
        self.scan_summary: Dict = {}
        # field hand-off (single slot, latest wins)
        self._job: Optional[FieldJob] = None
        self._job_id = 0
        # requests / toggles (set by the GUI, consumed by the workers)
        self.reset_request = False
        self.demo_perturb = "clean"
        self.live_preview = True
        self.rule_every_field = False
        self.analysis_paused = False
        self.band_axis = "horizontal"
        self.log: Deque[Tuple[float, str]] = deque(maxlen=400)
        self.n_fields = 0

    # ------------------------------------------------------------------
    def log_msg(self, msg: str) -> None:
        with self.lock:
            self.log.append((time.time(), msg))

    def put_job(self, job: FieldJob) -> None:
        with self.cond:
            self._job_id += 1
            self._job = job
            self.cond.notify_all()

    def take_job(self) -> Optional[FieldJob]:
        with self.cond:
            job = self._job
            self._job = None
            return job

    def job_is_latest(self, job: FieldJob) -> bool:
        with self.lock:
            return self._job is None

    def wait_job(self, timeout: float) -> None:
        with self.cond:
            if self._job is None and not self.quit.is_set():
                self.cond.wait(timeout)

    def flipped(self) -> None:
        """Operator-frame signs changed (direction check / hotkey)."""
        with self.lock:
            self.log_msg(f"directions: content->operator kx={self.kx:+.0f} ky={self.ky:+.0f}")

    def snapshot(self) -> Dict:
        with self.lock:
            return {
                "frame": self.frame, "frame_seq": self.frame_seq, "fps": self.fps,
                "motion_state": self.motion_state, "disp": self.disp,
                "pos": self.pos, "op_dx": self.op_dx, "op_dy": self.op_dy,
                "brightness": self.brightness, "contrast": self.contrast,
                "source_error": self.source_error, "source_label": self.source_label,
                "kx": self.kx, "ky": self.ky, "check": dict(self.check) if self.check else None,
                "model_state": self.model_state, "rule_state": self.rule_state, "busy": self.busy,
                "guidance": self.guidance, "result": self.result, "preview": self.preview,
                "motion_feedback": self.motion_feedback, "scan_summary": dict(self.scan_summary),
                "demo_perturb": self.demo_perturb, "live_preview": self.live_preview,
                "rule_every_field": self.rule_every_field, "analysis_paused": self.analysis_paused,
                "band_axis": self.band_axis, "n_fields": self.n_fields,
                "log": list(self.log),
            }


class App:
    """Owns the threads, the models and the navigation state."""

    def __init__(self, source_spec: str, session_dir: Optional[Path] = None,
                 device: str = "auto", live_cfg: Optional[dict] = None,
                 start_check: bool = False, cnn_only: bool = False) -> None:
        self.state = SharedState()
        self.cnn_only = bool(cnn_only)
        self.cfg = live_cfg or load_live_cfg()
        reg = self.cfg.get("registration", {})
        self.inv_x = -1.0 if reg.get("invert_map_x", True) else 1.0
        self.inv_y = -1.0 if reg.get("invert_map_y", False) else 1.0
        self.state.check = self._new_check() if start_check else None

        if source_spec.split(":")[0].strip().lower() == "strip":
            from .simsources import StripSource       # virtual microscope (no hardware)
            body = source_spec.split(":", 1)[1] if ":" in source_spec else ""
            layout, _, query = body.partition("?")
            q = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            self.source: FrameSource = StripSource(
                self, layout=(layout or "normal").strip().lower(),
                obedience=float(q.get("obedience", 1.0)), seed=int(q.get("seed", 0)))
        else:
            self.source = make_source(source_spec, self.cfg)
        self.source_spec = source_spec
        self.device = device

        self.controller = LiveFieldController(
            moving_disp_thresh_px=self.cfg["moving_disp_thresh_px"],
            stationary_frames=self.cfg["stationary_frames"],
            settle_frames=self.cfg["settle_frames"],
            motion_threshold_px=self.cfg["motion_threshold_px"],
            min_interval_sec=self.cfg["min_interval_sec"],
            heartbeat_sec=self.cfg["heartbeat_sec"],
            blur_guard=self.cfg["blur_guard"],
        )
        self.tracker = GlobalPoseTracker(self.cfg)
        self.motion = MotionEstimator(_MOTION_WIDTH)
        self.policy = QPolicy.load()
        self.nav = Navigator(self.policy, band_axis="horizontal")
        self.scanmap = ScanMapLite()
        self.classifier: Optional[SmearClassifier] = None
        self.segmenter = None
        self.screen = make_fast_screen(self.cfg)
        self.rule_event = threading.Event()

        self.session_dir = Path(session_dir) if session_dir else (
            OUTPUTS_DIR / "sessions" / time.strftime("rl_session_%Y%m%d_%H%M%S"))
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._csv_rows: list = []
        self._threads: list = []
        self._prev_job: Optional[FieldJob] = None
        self._prev_pos = (0.0, 0.0)
        self._last_field_pos = (0.0, 0.0)
        self._last_good_pos = (0.0, 0.0)       # last pose the tracker could actually measure
        self._prev_reg_ok = False
        self._prev_empty = False
        self._rule_lock = threading.Lock()
        self._k_prev: Tuple[float, float] = (self.state.kx, self.state.ky)
        self.frame_wh = (800, 448)

    # ------------------------------------------------------------- helpers
    def f_factors(self) -> Tuple[float, float]:
        """map-convention displacement -> operator frame."""
        return self.state.kx / self.inv_x, self.state.ky / self.inv_y

    def to_op(self, mx: float, my: float) -> Tuple[float, float]:
        fx, fy = self.f_factors()
        return fx * mx, fy * my

    def _new_check(self) -> Dict:
        return {"phase": "X", "acc": (0.0, 0.0), "msg": "DIRECTION CHECK: turn the knob RIGHT (about half a screen), then stop",
                "done": False}

    def _reset_scan(self, reason: str) -> None:
        st = self.state
        self.nav.reset()
        self.nav.band_axis = st.band_axis
        self.scanmap.reset()
        self.tracker.reset()
        self._prev_job = None
        self._prev_pos = (0.0, 0.0)
        self._last_field_pos = (0.0, 0.0)
        self._last_good_pos = (0.0, 0.0)
        self._prev_reg_ok = False
        self._prev_empty = False
        self.controller.reset_session()
        st.guidance = Guidance()
        st.result = None
        st.log_msg(f"scan reset ({reason})")

    # ------------------------------------------------------------ threads
    def start(self) -> None:
        t = threading.Thread(target=self._capture_loop, name="capture", daemon=True)
        t.start()
        self._threads.append(t)
        t = threading.Thread(target=self._field_loop, name="field", daemon=True)
        t.start()
        self._threads.append(t)
        t = threading.Thread(target=self._preview_loop, name="preview", daemon=True)
        t.start()
        self._threads.append(t)
        t = threading.Thread(target=self._rule_loader, name="rule-loader", daemon=True)
        t.start()
        self._threads.append(t)

    def stop(self) -> None:
        self.state.quit.set()
        with self.state.cond:
            self.state.cond.notify_all()
        for t in self._threads:
            t.join(timeout=6.0)
        try:
            self.source.close()
        except Exception:  # noqa: BLE001
            pass
        self.save_session()

    def save_session(self) -> None:
        try:
            self.scanmap.save(self.session_dir / "scan_map.json")
            if self._csv_rows:
                with open(self.session_dir / "fields.csv", "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(self._csv_rows[0].keys()))
                    w.writeheader()
                    for row in self._csv_rows:
                        w.writerow(row)
            with open(self.session_dir / "events.log", "w", encoding="utf-8") as fh:
                for t, msg in self.state.log:
                    fh.write(time.strftime("%H:%M:%S", time.localtime(t)) + "  " + msg + "\n")
        except Exception as exc:  # noqa: BLE001
            self.state.log_msg(f"could not save session: {exc}")

    # ------------------------------------------------------------ capture
    def _capture_loop(self) -> None:
        st = self.state
        opened = False
        detail = ""
        for attempt in range(1, 6):                     # 5 tries x 3 s (as the main app)
            if st.quit.is_set():
                return
            if self.source.open():
                opened = True
                break
            detail = getattr(self.source, "last_error", "") or "could not open source"
            st.source_error = f"camera busy or starting up - retrying ({attempt}/4)..."
            time.sleep(3.0)
        if not opened:
            st.source_error = f"{self.source.name}: {detail}"
            st.log_msg(f"SOURCE FAILED: {st.source_error}")
            return
        st.source_label = self.source.name
        st.log_msg(f"source opened: {self.source.name}")
        settings = self.source.actual_settings()
        st.log_msg(f"source settings: {settings}")

        prev_small = None
        seq = 0
        fps_ema = 0.0
        last_read_t = 0.0
        reconnects = 0
        scaled_for_width = None
        op_ema = (0.0, 0.0)
        try:
            while not st.quit.is_set():
                frame, t_src = self.source.read()
                if frame is None:
                    if getattr(self.source, "loop", False):
                        self.source.close()
                        if not self.source.open():
                            st.source_error = "source loop reopen failed"
                            break
                        prev_small = None
                        continue
                    if getattr(self.source, "reconnect", False) and reconnects < 5:
                        reconnects += 1
                        self.source.close()
                        time.sleep(1.0)
                        if self.source.open():
                            prev_small = None
                            continue
                    st.source_error = f"source ended ({getattr(self.source, 'last_error', '') or 'end of stream'})"
                    break
                seq += 1
                now = time.perf_counter()
                dt = now - last_read_t if last_read_t else 0.0
                last_read_t = now
                if dt > 0:
                    inst = 1.0 / dt
                    fps_ema = inst if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * inst

                if st.demo_perturb != "clean" and seq % 2 == 0:
                    from .preprocess import named_perturb
                    frame = named_perturb(frame, st.demo_perturb)
                h, w = frame.shape[:2]
                self.frame_wh = (w, h)
                if scaled_for_width != w:
                    self.controller.motion_threshold_px = float(
                        self.cfg["motion_threshold_px"]) * (w / 1920.0)
                    scaled_for_width = w

                small = self.motion.prep(frame)
                cdx = cdy = 0.0
                resp = 0.0
                if prev_small is not None:
                    cdx, cdy, resp = self.motion.displacement(prev_small, small, w)
                    if math.hypot(cdx, cdy) < float(reg_deadband(self.cfg)):
                        cdx = cdy = 0.0
                prev_small = small
                with st.lock:
                    kx, ky = st.kx, st.ky
                    check = st.check
                odx, ody = kx * cdx, ky * cdy          # operator frame
                disp = math.hypot(odx, ody)
                mdx, mdy = self.inv_x * cdx, self.inv_y * cdy   # tracker convention
                if disp > 8.0:
                    op_ema = (0.6 * op_ema[0] + 0.4 * odx, 0.6 * op_ema[1] + 0.4 * ody)
                else:
                    op_ema = (0.8 * op_ema[0], 0.8 * op_ema[1])

                sharp_small = float(cv2.Laplacian(small.astype(np.uint8), cv2.CV_64F).var())
                sharpness = sharp_small * (w / float(_MOTION_WIDTH)) ** 2
                with st.lock:
                    paused = st.analysis_paused
                decision = self.controller.update(
                    seq, t_src, 0.0 if paused else mdx, 0.0 if paused else mdy,
                    0.0 if paused else disp, sharpness)
                cx, cy, _ct = self.controller.cumulative
                opx, opy = self.to_op(cx, cy)

                # ---- direction check --------------------------------------
                fb = ("", "")
                if check is not None and not check["done"]:
                    ax, ay = check["acc"]
                    if decision.motion_state == MOVING:
                        ax, ay = ax + cdx, ay + cdy
                    check["acc"] = (ax, ay)
                    total = math.hypot(ax, ay)
                    if decision.motion_state == STATIONARY and total > 150.0:
                        if check["phase"] == "X":
                            if abs(ax) >= abs(ay):
                                kx = 1.0 if ax > 0 else -1.0
                                check["phase"] = "Y"
                                check["acc"] = (0.0, 0.0)
                                check["msg"] = ("RIGHT = content %s  OK. Now turn the knob UP "
                                                "(about half a screen), then stop" % ("+" if ax > 0 else "-"))
                                st.log_msg(f"direction check: RIGHT -> content dx {ax:+.0f} (kx={kx:+.0f})")
                            else:
                                check["acc"] = (0.0, 0.0)
                                check["msg"] = "That was an UP/DOWN move - please turn the knob RIGHT, then stop"
                        else:
                            if abs(ay) >= abs(ax):
                                ky = 1.0 if ay > 0 else -1.0
                                check["done"] = True
                                check["msg"] = "Directions verified"
                                st.log_msg(f"direction check: UP -> content dy {ay:+.0f} (ky={ky:+.0f})")
                            else:
                                check["acc"] = (0.0, 0.0)
                                check["msg"] = "That was a LEFT/RIGHT move - please turn the knob UP, then stop"
                    with st.lock:
                        st.kx, st.ky = kx, ky
                        st.check = check
                # ---- live wrong-way feedback while moving -------------------
                g = st.guidance
                if decision.motion_state == MOVING and math.hypot(*op_ema) > 3.0:
                    fb = self.nav.on_motion(op_ema[0], op_ema[1])

                with st.lock:
                    st.frame = frame
                    st.frame_seq = seq
                    st.fps = fps_ema
                    st.motion_state = decision.motion_state
                    st.disp = disp
                    st.op_dx, st.op_dy = op_ema
                    st.pos = (opx, opy)
                    st.brightness = float(small.mean())
                    st.contrast = float(small.std())
                    st.motion_feedback = fb
                if check is not None and not check.get("done") and decision.request_field:
                    decision.request_field = False     # no navigation before the check is done

                if decision.request_field and not paused:
                    st.put_job(FieldJob(seq=seq, t=t_src, frame=frame.copy(),
                                        cum_map=(cx, cy), reason=decision.request_reason))
        except Exception as exc:  # noqa: BLE001
            import traceback
            st.source_error = f"CAPTURE STOPPED: {exc}"
            st.log_msg("CAPTURE THREAD DIED: " + traceback.format_exc())
        finally:
            self.source.close()
            st.log_msg("capture stopped")

    # ------------------------------------------------------------ preview
    def _preview_loop(self) -> None:
        st = self.state
        last_seq = -1
        while not st.quit.is_set():
            time.sleep(0.22)
            if self.classifier is None:
                continue
            with st.lock:
                enabled = st.live_preview
                frame, seq = st.frame, st.frame_seq
            if not enabled or frame is None or seq == last_seq:
                continue
            last_seq = seq
            try:
                res = self.classifier.predict(frame)
                res["frame_seq"] = seq
                with st.lock:
                    st.preview = res
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------- rule loading
    def _rule_loader(self) -> None:
        st = self.state
        try:
            self.segmenter = make_segmenter(self.cfg)
            with st.lock:
                st.rule_state = "READY"
            st.log_msg(f"hard-coded rule ready: {self.segmenter.device_desc} "
                       f"(load {self.segmenter.model_load_s:.1f}s)")
        except Exception as exc:  # noqa: BLE001
            with st.lock:
                st.rule_state = "ERROR"
            st.log_msg(f"Cellpose load failed: {exc}")
        finally:
            self.rule_event.set()

    # -------------------------------------------------------------- field
    def _field_loop(self) -> None:
        st = self.state
        try:
            self.classifier = SmearClassifier(
                device=self.device, feature_weights=None if self.cnn_only else DEFAULT_FEATURE_WEIGHTS)
            with st.lock:
                st.model_state = "READY"
            st.log_msg("classifier ready (" + self.classifier.describe() + ")")
        except Exception as exc:  # noqa: BLE001
            with st.lock:
                st.model_state = "ERROR"
            st.log_msg(f"classifier load failed: {exc}")
            return
        while not st.quit.is_set():
            st.wait_job(0.25)
            with st.lock:
                reset = st.reset_request
                st.reset_request = False
            if reset:
                self._reset_scan("request")
            job = st.take_job()
            if job is None:
                continue
            try:
                self._analyze(job)
            except Exception as exc:  # noqa: BLE001
                import traceback
                st.log_msg("FIELD ANALYSIS ERROR: " + traceback.format_exc())
                with st.lock:
                    st.busy = "IDLE"

    def _analyze(self, job: FieldJob) -> None:
        st = self.state
        t0 = time.perf_counter()
        h, w = job.frame.shape[:2]
        with st.lock:
            st.busy = "CLASSIFYING"
            every = st.rule_every_field
            self.nav.band_axis = st.band_axis

        # ---- 1. registration against the previous field --------------------
        # Featureless glass (beyond the end of the smear) cannot be registered:
        # the last measured pose is kept, the field is not put on the map, and
        # the controller is told that the move leading to / from it is unknown.
        move, reg_txt = Move(), "first field"
        job_ns = SimpleNamespace(frame=job.frame, job_id=job.seq, frame_idx=job.seq,
                                 t_capture=job.t, cumulative_x=job.cum_map[0],
                                 cumulative_y=job.cum_map[1])
        reg = self.tracker.register_field(job_ns, job.frame)
        reg_ok = reg.state != REG_FAILED
        if reg_ok:
            pos = self.to_op(reg.global_x, reg.global_y)
            self._last_good_pos = pos
        else:
            pos = self._last_good_pos
        move_reliable = (reg_ok and self._prev_reg_ok and not self._prev_empty)
        if self._prev_job is not None:
            if move_reliable:
                move = Move(pos[0] - self._prev_pos[0], pos[1] - self._prev_pos[1],
                            min_px=max(30.0, 0.06 * w))
            reg_txt = (f"{reg.method} {reg.state.replace('REGISTRATION_', '')}" if reg_ok
                       else f"UNLOCALISED ({reg.method})")
        self._prev_job = job
        self._prev_pos = pos
        self._prev_reg_ok = reg_ok
        self._prev_empty = False

        # ---- 2. classifier ----------------------------------------------------
        rl = self.classifier.predict(job.frame)
        self._prev_empty = bool(rl.get("empty"))
        # ---- 3. hard-coded rule when wanted ------------------------------------
        rule = None
        overlay = None
        rule_ms = 0.0
        if self.nav.wants_rule(rl, every_field=every):
            if self.segmenter is None:
                self.rule_event.wait(timeout=20.0)
            if self.segmenter is not None:
                with st.lock:
                    st.busy = "CONFIRMING"
                    if st.job_is_latest(job):
                        st.guidance = Guidance(mode="SEARCH", action="HOLD",
                                               headline="HOLD STILL - CHECKING FOR MONOLAYER",
                                               detail="The model sees a monolayer candidate. The project's "
                                                      "hard-coded rule (Cellpose RBC count) is confirming it...",
                                               tone="warn", cls=rl["cls"], level=rl["level"])
                tr = time.perf_counter()
                with self._rule_lock:
                    r = hardcoded_field(job.frame, self.segmenter, self.screen, self.cfg)
                rule_ms = (time.perf_counter() - tr) * 1000.0
                try:
                    from src.ui.rendering import build_result_layers
                    layer, _ids = build_result_layers(r["labels"], r["rows"], debug_ids=False)
                    overlay = layer
                except Exception:  # noqa: BLE001
                    overlay = None
                f = r["features"]
                rule = {"raw_class": r["raw_class"], "rbc_count": r["rbc_count"],
                        "count_in_gate": r["count_in_gate"], "score": r["score"],
                        "screen_occupancy": f["screen_occupancy"], "coverage": f["coverage"],
                        "normalized_median_nn": f["normalized_median_nn"],
                        "mean_graph_degree": f["mean_graph_degree"],
                        "largest_cluster_fraction": f["largest_cluster_fraction"],
                        "cellpose_ms": r["cellpose_ms"], "features_ms": r["features_ms"],
                        "gate": (self.cfg["classification_cfg"]["prototype_count_min"],
                                 self.cfg["classification_cfg"]["prototype_count_max"],
                                 self.cfg["classification_cfg"].get("prototype_count_margin", 0))}
            else:
                rule = {"raw_class": "RULE_UNAVAILABLE", "rbc_count": -1, "count_in_gate": False,
                        "score": 0.0}

        # ---- 4. navigation decision -------------------------------------------
        rect = (pos[0] - w / 2, pos[1] - h / 2, pos[0] + w / 2, pos[1] + h / 2)
        mapped = self.scanmap.coverage_fraction(rect)
        step = {"RIGHT": (0.5 * w, 0.0), "LEFT": (-0.5 * w, 0.0), "UP": (0.0, 0.5 * h), "DOWN": (0.0, -0.5 * h)}
        neighbor = {}
        for d, (sx, sy) in step.items():
            tx, ty = pos[0] + sx, pos[1] + sy
            neighbor[d] = self.scanmap.coverage_fraction((tx - w / 2, ty - h / 2, tx + w / 2, ty + h / 2))
        ev = FieldEvent(frame_id=job.seq, t=job.t, rl=rl, move=move, rule=rule, pos=pos,
                        mapped_fraction=mapped, neighbor_mapped=neighbor,
                        move_reliable=move_reliable)
        with st.lock:
            self.nav.band_axis = st.band_axis
        g = self.nav.on_field(ev)

        # ---- 5. scan map -------------------------------------------------------
        cls = "EMPTY" if rl.get("empty") else ("MONO" if (rule and rule["raw_class"] == "MONOLAYER") else rl["cls"])
        if reg_ok:
            self.scanmap.add(pos[0], pos[1], w, h, cls, rule=(rule["raw_class"] if rule else ""),
                             confirmed=bool(rule and rule["raw_class"] == "MONOLAYER"),
                             level=g.level, rbc_count=(rule["rbc_count"] if rule else -1))
        summary = self.scanmap.summary()
        summary["unlocalised"] = summary.get("unlocalised", 0) + (0 if reg_ok else 1)

        # ---- 6. publish ----------------------------------------------------------
        moved_since = math.hypot(st.pos[0] - pos[0], st.pos[1] - pos[1])
        result = {"seq": job.seq, "t": job.t, "frame": job.frame, "pos": pos, "move": move,
                  "reg": reg_txt, "rl": rl, "rule": rule, "overlay": overlay,
                  "guidance": g, "ms": (time.perf_counter() - t0) * 1000.0, "rule_ms": rule_ms,
                  "stale": moved_since > 0.12 * w, "reason": job.reason}
        with st.lock:
            st.busy = "IDLE"
            if moved_since <= 0.12 * w or rule is None:
                st.guidance = g
                st.result = result
            else:
                st.result = result           # recorded, but the operator already moved on
            st.scan_summary = summary
            st.n_fields += 1
        st.log_msg(f"field #{job.seq} {rl['cls']} "
                   + (f"rule={rule['raw_class']} n={rule['rbc_count']} " if rule else "")
                   + f"move={move.dir} -> {g.mode} {g.action or ''} {g.headline}")
        self._csv_rows.append({
            "t": round(job.t, 3), "seq": job.seq, "reason": job.reason,
            "x": round(pos[0], 1), "y": round(pos[1], 1),
            "move_dir": move.dir, "move_dx": round(move.dx, 1), "move_dy": round(move.dy, 1),
            "reg": reg_txt,
            "cls": rl["cls"], "p_thin": round(rl["probs"]["THIN"], 3),
            "p_mono": round(rl["probs"]["MONO"], 3), "p_thick": round(rl["probs"]["THICK"], 3),
            "level": round(rl["level"], 3),
            "cnn_cls": (rl.get("cnn") or {}).get("cls", ""),
            "feat_cls": (rl.get("features") or {}).get("cls", ""),
            "empty": bool(rl.get("empty")), "registered": reg_ok,
            "rule_ran": bool(rule), "rule_class": (rule["raw_class"] if rule else ""),
            "rbc_count": (rule["rbc_count"] if rule else ""),
            "rule_score": (round(rule["score"], 3) if rule else ""),
            "trend": g.trend, "mode": g.mode, "action": (g.action or ""),
            "compliance": g.compliance, "headline": g.headline,
            "monolayer_frames": summary["confirmed_monolayer"], "blocks": summary["blocks"],
        })


def reg_deadband(cfg: dict) -> float:
    return float(cfg.get("registration", {}).get("motion_deadband_px", 2.0))
