"""Async workers: capture thread + configurable analysis pipeline (Phase G1-G8).

Pipeline (spec §7/§9 - GPU/CPU parallelism instead of N full model copies):

    CaptureWorker ──▶ JobManager (MANUAL > FORCED > AUTO, bounded) ──▶ GPUWorker(s)
                     (camera NEVER blocks; manual jobs never superseded)   │ Cellpose
                                                        MaskQueue ◀────────┘
                                                             │
                     GUI ◀── state/session ◀── FeatureWorker(s) (CPU pool)

  * CaptureWorker: reads the source, computes the CHEAP per-frame measurements
    (motion, sharpness, fast screen), fills AUTO jobs per the controller and
    MANUAL jobs on demand (CAPTURE & ANALYZE button / hotkey A). Manual
    requests are always honoured - even with Auto Analyze OFF (spec §3).
  * GPUWorker(s): ONE Cellpose model per worker (configurable count; benchmark
    before increasing - VRAM 11 GB), runs only inference, hands the mask on.
  * FeatureWorker(s): CPU pool - morphology, spatial features, merge suspects
    (manual/detailed jobs), score, classification; temporal smoothing is fed
    ONLY by fresh AUTO results of the reference objective (manual and high-mag
    results never affect navigation state, spec §28). Results belong to their
    captured snapshot (spec §15).
  * LIVE POSE (2026-12-03 one-map repair): pipeline 1 (camera -> lightweight
    movement tracking -> trusted live pose -> scan map, ``LivePoseTracker``)
    never waits for pipeline 2 (Cellpose -> features -> classification). The
    analysis side only hands the live pose TRUSTED anchors, and the GPU worker
    BLOCKS while idle instead of spinning (the spin loop starved the camera
    thread down to 3-7 fps on the 4-core i5-7400).
  * CUDA OOM is caught per job: job FAILED with the error, session intact,
    no infinite retries (spec §35).
"""

from __future__ import annotations

import copy
import logging
import math
import queue
import threading
import time
from typing import Dict, Optional

import cv2
import numpy as np

from src.analysis.cell_features import (
    compute_reference_stats,
    flag_cells,
    measure_instances,
)
from src.live.controller import FrameDecision, LiveFieldController
from src.live.live_pose import S_WAIT, SWITCHING_STATES, LivePoseTracker
from src.live.jobs import (
    AnalysisJob,
    JobManager,
    CELLPOSE,
    COMPLETE,
    FAILED,
    FEATURES,
    QUEUED,
)
from src.postprocessing.merged_cell_splitter import analyze_merge_suspicion
from src.segmentation.cellpose_segmenter import CellposeSegmenter
from src.video.fast_screen import FastScreen
from src.video.monolayer import (
    classify_field,
    compute_field_features,
    prototype_monolayer_score,
)
from src.live.coverage import (
    evaluate_coverage,
    ALREADY_SCANNED,
)
from src.video.motion import MotionEstimator
from src.video.temporal import TemporalSmoother

from .rendering import build_result_layers
from .state import SharedState, CELLPOSE_IDLE, CELLPOSE_LOADING, CELLPOSE_PROCESSING



def _warn_state(preview: Optional[Dict]) -> bool:
    """True when the operator captured against guidance (GAP/duplicate/etc.)."""
    if not preview:
        return False
    return preview.get("state") in ("GAP_RISK", "TOO_MUCH_OVERLAP",
                                    "ALREADY_SCANNED", "REGISTRATION UNCERTAIN")


def _state_of(preview: Optional[Dict]) -> str:
    return (preview or {}).get("state", "")

logger = logging.getLogger("live.capture")
logger_a = logging.getLogger("live.analysis")

_MOTION_WIDTH = 480




def _apply_coverage(job, preview: Optional[Dict]) -> None:
    if not preview:
        return
    job.coverage_state = preview.get("state", "")
    job.overlap_prev_pct = preview.get("overlap_prev_pct", 0.0)
    job.overlap_total_pct = preview.get("overlap_total_pct", 0.0)
    job.new_coverage_pct = preview.get("new_coverage_pct", 0.0)
    job.duplicate_pct = preview.get("duplicate_pct", 0.0)


class CaptureWorker(threading.Thread):
    def __init__(self, source, state: SharedState, controller: LiveFieldController,
                 cfg: Dict, jobmgr: JobManager, session=None, scan_map=None,
                 tracker=None, raster=None, pose: Optional[LivePoseTracker] = None,
                 exploration=None) -> None:
        super().__init__(name="capture", daemon=True)
        self.source = source
        self.state = state
        self.controller = controller
        self.cfg = cfg
        self.jobmgr = jobmgr
        self.session = session
        self.scan_map = scan_map
        self.tracker = tracker   # Phase 7 poses for live coverage preview
        self.raster = raster     # Phase 12 raster navigation assistant
        self.exploration = exploration   # switch-record bookkeeping (spec §16)
        # THE live map pose (pipeline 1). The per-axis view convention
        # (2026-12-02: only X is inverted on this optics) and the deadband live
        # in the tracker; every displacement it returns is already in MAP px
        # (reference objective) at the active objective's scale.
        self.pose = pose if pose is not None else LivePoseTracker(cfg, _MOTION_WIDTH)
        self._frame_wh = (0, 0)
        self._last_scale = None
        self._moving_thresh_base = float(cfg.get("moving_disp_thresh_px", 8.0))
        self._last_decision: Optional[FrameDecision] = None
        self.motion = MotionEstimator(_MOTION_WIDTH)
        self.screen = FastScreen(
            work_width=cfg.get("fast_screen_work_width", 480),
            **{k: v for k, v in cfg.items() if k.startswith(("thick_", "thin_"))},
        )
        self._prev_small: Optional[np.ndarray] = None
        self._fps_ema = 0.0
        self._last_read_t = 0.0
        self._recording_writer: Optional[cv2.VideoWriter] = None
        self.native_width = 1920
        self._threshold_scaled_for_width: Optional[int] = None
        self._reconnects = 0

    # ------------------------------------------------------------------
    def run(self) -> None:
        st = self.state
        detail = ""
        opened = False
        for attempt in range(1, 6):  # 5 tries x 3 s ~= 15 s of patience
            if st.quit_event.is_set():
                return
            if self.source.open():
                opened = True
                st.source_error = ""
                break
            detail = getattr(self.source, "last_error", "") or "could not open source"
            if attempt < 5:
                st.source_error = (
                    f"camera busy or starting up - retrying ({attempt}/4)..."
                )
                logger.warning("open attempt %d failed: %s", attempt, detail)
                time.sleep(3.0)
        if not opened:
            st.source_error = f"{self.source.name}: {detail}"
            logger.error(st.source_error)
            st.quit_event.set()
            return
        settings = self.source.actual_settings()
        logger.info("source opened: %s | %s", self.source.name, settings)
        st.lock.acquire()
        st.session_settings = settings  # type: ignore[attr-defined]
        st.lock.release()

        seq = 0
        try:
            while not st.quit_event.is_set():
                t0 = time.perf_counter()
                frame, t_src = self.source.read()
                if frame is None:
                    if getattr(self.source, "loop", False):
                        self.source.close()
                        if not self.source.open():
                            st.source_error = "source loop reopen failed"
                            break
                        continue
                    if getattr(self.source, "reconnect", False) and self._reconnects < 5:
                        self._reconnects += 1
                        logger.warning("camera returned no frame; re-opening (%d/5)",
                                       self._reconnects)
                        self.source.close()
                        time.sleep(1.0)
                        if self.source.open():
                            self._prev_small = None
                            continue
                    st.source_error = (
                        "camera stopped delivering frames "
                        f"({getattr(self.source, 'last_error', '') or 'device ended'})"
                    )
                    logger.info("capture stopping: %s", st.source_error)
                    break

                now = time.perf_counter()
                dt = now - self._last_read_t if self._last_read_t else 0.0
                self._last_read_t = now
                if dt > 0:
                    inst = 1.0 / dt
                    self._fps_ema = inst if self._fps_ema == 0 else (
                        0.9 * self._fps_ema + 0.1 * inst
                    )

                seq += 1
                try:
                    self._process_frame(frame, t_src, seq)
                except Exception as exc:  # noqa: BLE001 - never hang, but SHOUT
                    logger.exception("capture frame %d failed", seq)
                    st.last_error = f"capture frame error: {exc}"
                    st.source_error = f"CAPTURE STOPPED: {exc}"
                    break
                if (
                    self.cfg.get("max_analyses")
                    and st.analysis_count >= self.cfg["max_analyses"]
                ):
                    logger.info("max_analyses reached (%d); capture stopping", st.analysis_count)
                    break
        finally:
            self._stop_recording()
            self.source.close()
            logger.info("capture worker stopped (%d frames)", seq)

    def _process_frame(self, frame: np.ndarray, t_src: float, seq: int) -> None:
        st = self.state
        h, w = frame.shape[:2]
        self.native_width = w
        if self._frame_wh != (w, h):
            self._frame_wh = (w, h)
            self.pose.set_frame_size(w, h)

        if self._threshold_scaled_for_width != w:
            base = float(self.cfg.get("motion_threshold_px", 240.0))
            self.controller.motion_threshold_px = base * (w / 1920.0)
            self._threshold_scaled_for_width = w
            logger.info("motion threshold auto-scaled: %.0f px at width %d",
                        self.controller.motion_threshold_px, w)

        # ---- pipeline 1: live movement tracking (never waits for analysis) --
        # Measured against a STABLE short-term reference frame, confidence
        # gated, deadbanded on the reference-relative displacement and scaled
        # into MAP px (reference objective) exactly once - LivePoseTracker.
        small = self.motion.prep(frame)
        step = self.pose.feed(seq, t_src, small, w, float(small.std()))
        scale = self.pose.note_scale_change()
        if scale != self._last_scale:
            # the controller's per-frame MOVING threshold is configured in
            # camera px: keep its physical meaning at every objective
            self.controller.moving_disp_thresh_px = self._moving_thresh_base * scale
            self._last_scale = scale
        dx, dy, disp = step.dx, step.dy, step.disp          # MAP px

        sharp_small = float(
            cv2.Laplacian(small.astype(np.uint8), cv2.CV_64F).var()
        )
        scale_factor = (w / float(_MOTION_WIDTH)) ** 2
        sharpness = sharp_small * scale_factor
        brightness = float(small.mean())

        screen = self.screen.evaluate(frame)

        force = False
        manual = False
        with st.lock:
            if st.force_request:
                force = True
                st.force_request = False
            if st.manual_requests > 0:
                manual = True
                st.manual_requests -= 1

        if self.pose.is_switching() or self.pose.objective_state == S_WAIT:
            # objective transition (spec §17): no field decisions until the
            # operator confirms the new optics are in place
            decision = self._last_decision
        else:
            decision = self.controller.update(
                seq, t_src, dx, dy, disp, sharpness, force=force
            )
            self._last_decision = decision

        if decision is None or self.pose.is_switching() \
                or self.pose.objective_state == S_WAIT:
            # a frame captured mid-transition belongs to NEITHER objective's
            # view (spec §23): it must never enter either map layer
            if manual or force or (decision is not None and decision.request_field):
                with st.lock:
                    st.refused_switch += 1
                logger.info("capture refused: objective switch in progress")
            manual = force = False

        # ONE cumulative, in MAP px: jobs, staleness and the live pose read it
        cx, cy, ct = self.controller.cumulative
        self.pose.set_cum(cx, cy)
        live = self.pose.snapshot()
        st.set_frame(frame, seq, self._fps_ema, {
            "motion_state": decision.motion_state if decision is not None else "MOVING",
            "disp_px": disp,
            "cum_x": cx,
            "cum_y": cy,
            "cum_total": ct,
            "sharpness": sharpness,
            "brightness": brightness,
            "screen_result": screen["fast_screen_result"],
            "screen_occupancy": screen["screen_occupancy"],
        }, live=live)

        if self.state.recording:
            self._ensure_recording(w, h)
            if self._recording_writer is not None:
                self._recording_writer.write(frame)

        if self.session is not None and seq % 30 == 0:
            self.session.log_raw(seq, t_src, disp, sharpness, brightness,
                                 decision.motion_state if decision is not None else "-",
                                 screen["fast_screen_result"])

        with st.lock:
            want_snapshot = st.snapshot_requests > 0
            if want_snapshot:
                st.snapshot_requests -= 1
        if want_snapshot and self.session is not None:
            self.session.save_snapshot(frame, seq)
            logger.info("snapshot saved (frame %d)", seq)

        # ---- job submission (spec §2/§3/§8) ------------------------------
        off_x, off_y = (self.scan_map.current_offset()
                        if self.scan_map is not None else (0.0, 0.0))

        # ---- Phase 8: live coverage preview (every 5th frame, ~6 Hz) -----
        # 40x survey only: a 100x frame never compares against 40x footprints
        preview = None
        if seq % 5 == 0 and self.tracker is not None and scale == 1.0:
            preview = self.tracker.preview_coverage(frame, off_x, off_y,
                                                    self.scan_map)
            preview["dir_x"] = dx
            preview["dir_y"] = dy
            if self.raster is not None and preview.get("state") not in (
                    "FIRST_FIELD", "REGISTRATION UNCERTAIN"):
                rh = self.raster.guidance(
                    horizontal_overlap=preview.get("overlap_prev_pct", 0.0),
                    vertical_overlap=preview.get("vertical_overlap", 0.0),
                    moving_vertical=abs(dy) > abs(dx))
                preview["raster_hint"] = rh["hint"]
                preview["raster_phase"] = rh["phase"]
        with st.lock:
            if preview is not None:
                st.preview = preview
        base_meta = dict(
            cumulative_x=cx, cumulative_y=cy, cumulative_total=ct,
            screen_result=screen["fast_screen_result"],
            screen_occupancy=screen["screen_occupancy"],
            sharpness=sharpness, brightness=brightness,
            # capture-time facts (spec §16/§23): where the live FOV was and in
            # which objective session - a delayed worker never re-bases them
            map_x=float(live.get("x", cx + off_x)),
            map_y=float(live.get("y", cy + off_y)),
            objective=str(live.get("objective", "")),
            objective_session=int(live.get("session", 0)),
            pose_generation=int(live.get("generation", 0)),
            pose_quality=(str(live.get("anchor_quality", "")) if live.get("valid", True)
                          else "LOST"),
        )
        if self.jobmgr is None:
            return                      # view-only: no analysis pipeline
        if manual:
            job = self.jobmgr.submit("MANUAL", frame, seq, t_src,
                                     reason="MANUAL_CAPTURE", **base_meta)
            if job is None:
                logger.warning("MANUAL capture REFUSED: manual queue full")
            else:
                logger.info("manual job #%d queued (f%d)", job.job_id, seq)
            return

        if force:
            job = self.jobmgr.submit(
                "FORCED", frame, seq, t_src, reason="FORCED_A", **base_meta)
            if job is not None:
                logger.info("forced job #%d queued (f%d)", job.job_id, seq)
            return

        auto_on = st.analysis_enabled and st.auto_analysis_enabled
        if decision is not None and decision.request_field and auto_on \
                and self.pose.accepts_auto():
            hybrid = self.cfg.get("cellpose_mode", "benchmark") == "hybrid"
            if hybrid and screen["fast_screen_result"] != "UNCERTAIN":
                return  # Mode B: screening already decided - skip inference
            # Phase 8: skip near-duplicate AUTO fields - expensive Cellpose is
            # wasted when >= duplicate_overlap_threshold is already scanned and
            # the previous result was confidently registered (spec §5)
            dup_thr = float(self.cfg.get("duplicate_overlap_threshold", 0.90))
            if (preview is not None
                    and preview.get("state") == ALREADY_SCANNED
                    and preview.get("best_reg_conf", 1.0) >= 0.5):
                st.skipped_duplicates += 1
                logger.info("auto field f%d skipped: %.0f%% already scanned "
                            "(duplicate)", seq, preview.get("overlap_total_pct", 0) * 100)
                return
            job = self.jobmgr.submit(
                "AUTO", frame, seq, t_src, reason=decision.request_reason, **base_meta)
            if job is not None:
                logger.debug("auto job #%d queued (f%d, %s)",
                             job.job_id, seq, decision.request_reason)

    # ------------------------------------------------------------------
    def _ensure_recording(self, w: int, h: int) -> None:
        if self._recording_writer is not None or self.session is None:
            return
        path = self.session.recording_path()
        self._recording_writer = cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*"mp4v"),
            max(1.0, self.cfg.get("camera_fps", 30.0)), (w, h),
        )
        logger.info("recording -> %s", path)

    def _stop_recording(self) -> None:
        if self._recording_writer is not None:
            self._recording_writer.release()
            self._recording_writer = None


class _MaskQueue:
    """Bounded hand-off between GPU workers and CPU feature workers."""

    def __init__(self, maxsize: int = 8):
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)

    def put(self, job: AnalysisJob) -> bool:
        try:
            self._q.put_nowait(job)
            return True
        except queue.Full:
            logger.error("mask queue full - job #%d dropped (should not happen)", job.job_id)
            self.jobmgr_mark_failed(job, "mask queue overflow")
            return False

    def get(self, timeout: float) -> Optional[AnalysisJob]:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    @staticmethod
    def jobmgr_mark_failed(job: AnalysisJob, reason: str) -> None:
        job.status = FAILED
        job.error = reason


class GPUWorker(threading.Thread):
    """One resident Cellpose model; runs ONLY inference (spec §9)."""

    def __init__(self, worker_id: str, state: SharedState, cfg: Dict,
                 jobmgr: JobManager, maskq: _MaskQueue) -> None:
        super().__init__(name=worker_id, daemon=True)
        self.worker_id = worker_id
        self.state = state
        self.cfg = cfg
        self.jobmgr = jobmgr
        self.maskq = maskq

    def run(self) -> None:
        st = self.state
        st.cellpose_state = CELLPOSE_LOADING
        logger_a.info("[%s] loading Cellpose model '%s' ...",
                      self.worker_id, self.cfg.get("model_name", "cpsam_v2"))
        try:
            segmenter = CellposeSegmenter(
                model_name=self.cfg.get("model_name", "cpsam_v2"),
                gpu=self.cfg.get("gpu", "auto"),
                use_bfloat16=self.cfg.get("use_bfloat16", False),
                cellprob_threshold=self.cfg.get("cellprob_threshold", 0.0),
                flow_threshold=self.cfg.get("flow_threshold", 0.4),
                min_size=self.cfg.get("min_size", 15),
                diameter=self.cfg.get("diameter"),
                normalize=self.cfg.get("normalize", True),
                augment=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger_a.exception("[%s] model load failed", self.worker_id)
            st.last_error = f"Cellpose load failed: {exc}"
            st.cellpose_state = "ERROR"
            return

        logger_a.info("[%s] model ready on %s (%.1fs)",
                      self.worker_id, segmenter.device_desc, segmenter.model_load_s)
        st.cellpose_state = CELLPOSE_IDLE

        while not st.quit_event.is_set():
            # BLOCK while idle (2026-12-03): the former tight poll loop spun
            # at 100% of a core and starved the camera / feature / GUI threads
            job = self.jobmgr.take_next(timeout=0.25)
            if job is None:
                continue
            if not st.analysis_enabled:
                # master pause: leave QUEUED jobs queued (manual ones survive)
                self._requeue_paused(job)
                continue
            self._run_cellpose(segmenter, job)
        logger_a.info("[%s] stopped", self.worker_id)

    def _requeue_paused(self, job: AnalysisJob) -> None:
        # put it back at the FRONT of its own queue without losing order
        time.sleep(0.2)
        with self.jobmgr._lock:
            if job.priority == "AUTO":
                if self.jobmgr._auto_pending is None:
                    self.jobmgr._auto_pending = job
                else:
                    self.jobmgr._auto_pending = job  # replace - auto semantics
            else:
                self.jobmgr._manual[job.priority].appendleft(job)

    def _run_cellpose(self, segmenter: CellposeSegmenter, job: AnalysisJob) -> None:
        st = self.state
        with st.lock:
            st.cellpose_state = CELLPOSE_PROCESSING
            st.cellpose_field_idx = job.frame_idx
            st.cellpose_started_t = time.perf_counter()
        job.status = CELLPOSE
        job.worker_id = self.worker_id
        job.t_start = time.perf_counter()
        job.queue_wait_ms = (job.t_start - job.t_capture) * 1000.0

        rgb = cv2.cvtColor(job.frame, cv2.COLOR_BGR2RGB)
        target_w = self.cfg.get("cellpose_width") or job.frame.shape[1]
        try:
            if target_w < job.frame.shape[1]:
                scale = target_w / job.frame.shape[1]
                small = cv2.resize(rgb, (target_w, int(round(rgb.shape[0] * scale))),
                                   interpolation=cv2.INTER_AREA)
                seg = segmenter.segment(small)
                job.labels = cv2.resize(seg.labels, (job.frame.shape[1], job.frame.shape[0]),
                                        interpolation=cv2.INTER_NEAREST).astype(np.int32)
            else:
                seg = segmenter.segment(rgb)
                job.labels = np.asarray(seg.labels, dtype=np.int32)
        except Exception as exc:  # noqa: BLE001 - CUDA OOM etc. (spec §35)
            oom = "out of memory" in str(exc).lower()
            logger_a.error("[%s] job #%d inference failed: %s",
                           self.worker_id, job.job_id, exc)
            job.status = FAILED
            job.error = ("CUDA OOM" if oom else f"inference error: {exc}")
            job.t_end = time.perf_counter()
            self.jobmgr.mark(job, FAILED, self.worker_id)
            with st.lock:
                st.cellpose_state = CELLPOSE_IDLE
                st.last_error = f"job #{job.job_id} {job.error}"
            return

        job.cellpose_ms = seg.timings_ms["inference_ms"]
        job.first_inference = not st.first_inference_done
        st.first_inference_done = True
        job.status = FEATURES
        self.maskq.put(job)
        with st.lock:
            st.cellpose_state = CELLPOSE_IDLE
            st.cellpose_busy_sec += (time.perf_counter() - job.t_start)


class FeatureWorker(threading.Thread):
    """CPU-stage worker: features, merge suspects, score, artifacts (spec §9/§20)."""

    def __init__(self, worker_id: str, state: SharedState, cfg: Dict,
                 jobmgr: JobManager, maskq: _MaskQueue, session=None,
                 smoother: Optional[TemporalSmoother] = None,
                 scan_map=None, nav_machine=None, tracker=None,
                 mosaic=None, exploration=None, order_gate=None,
                 live_pose=None) -> None:
        super().__init__(name=worker_id, daemon=True)
        self.worker_id = worker_id
        self.state = state
        self.cfg = cfg
        self.jobmgr = jobmgr
        self.maskq = maskq
        self.session = session
        self.scan_map = scan_map
        self.nav_machine = nav_machine  # shared Phase 2 state machine
        self.tracker = tracker          # shared Phase 7 global pose tracker
        self.mosaic = mosaic            # shared Phase 9 RGB mosaic builder
        self.exploration = exploration  # Phase 13 high-mag exploration
        self.order_gate = order_gate    # capture-order spatial commit gate
        self.live_pose = live_pose      # the ONE live map pose (anchors only)

        self.smoother = smoother or TemporalSmoother(
            alpha=cfg.get("temporal_alpha", 0.4),
            window=cfg.get("temporal_window", 5),
            monolayer_score_min=cfg.get("monolayer_score_min", 0.60),
        )

    def run(self) -> None:
        st = self.state
        while not st.quit_event.is_set():
            job = self.maskq.get(timeout=0.5)
            if job is None:
                continue
            try:
                self._run_features(job)
            except Exception as exc:  # noqa: BLE001 - one job failing never kills the pool
                logger_a.exception("features for job #%d failed", job.job_id)
                job.status = FAILED
                job.error = f"feature error: {exc}"
                job.t_end = time.perf_counter()
                self.jobmgr.mark(job, FAILED, self.worker_id)
                if self.order_gate is not None:
                    self.order_gate.mark_never(job.job_id)

    def _run_features(self, job: AnalysisJob) -> None:
        st = self.state
        job.status = FEATURES
        job.feature_mode = st.feature_mode
        job.worker_id = f"{job.worker_id}+{self.worker_id}"
        t0 = time.perf_counter()

        labels = job.labels
        rows = measure_instances(labels)
        ref = compute_reference_stats(rows, stats_scope="interior")
        flag_cells(rows, ref,
                   small_area_factor=self.cfg.get("small_area_factor", 0.35),
                   wbc_area_factor=self.cfg.get("wbc_area_factor", 3.5))

        # MANUAL/FORCED captures get the full detailed treatment incl. merge
        # suspects (spec §20/§22); AUTO stays on the fast live path unless
        # detailed mode is forced.
        detailed = job.priority in ("MANUAL", "FORCED") or st.feature_mode == "detailed"
        merge_ran = detailed or st.merge_analysis_live
        if merge_ran:
            analyze_merge_suspicion(
                labels, rows, ref,
                area_factor_min=self.cfg.get("merge_area_factor_min", 1.6),
                solidity_max=self.cfg.get("merge_solidity_max", 0.90),
                elongation_min=self.cfg.get("merge_elongation_min", 1.5),
                min_signals=self.cfg.get("merge_min_signals", 2),
            )
        else:
            for row in rows:
                row["possible_merged_rbc"] = False
                row["n_dt_peaks"] = 0

        f_cfg = self.cfg
        ref_frame = f_cfg.get("reference_frame") or None
        features = compute_field_features(
            rows, labels, ref,
            valid_roi_margin=f_cfg.get("valid_roi_margin", 0.10),
            contact_margin_fraction=f_cfg.get("contact_margin_fraction", 0.15),
            neighbor_distance_threshold=f_cfg.get("neighbor_distance_threshold", 1.5),
            large_cluster_min_cells=f_cfg.get("large_cluster_min_cells", 30),
            uniformity_grid=f_cfg.get("uniformity_grid", 4),
            reference_shape=tuple(ref_frame) if ref_frame else None,
        )
        features["screen_occupancy"] = float(job.screen_occupancy)
        score, comps = prototype_monolayer_score(features, self.cfg["monolayer_score_cfg"])
        raw_class, _evidence = classify_field(
            features, score, self.cfg["classification_cfg"],
            screen_occupancy=job.screen_occupancy,
        )
        features_ms = (time.perf_counter() - t0) * 1000.0

        # ---- freshness: only AUTO results drive the live field (spec §15/§16)
        stale, stale_reason = False, ""
        if job.priority == "AUTO" and self._is_reference_job(job):
            now = time.perf_counter()
            net_x, net_y = st.current_net()
            stale = job.is_stale(net_x, net_y, now,
                                 self.cfg.get("result_stale_displacement", 160.0),
                                 self.cfg.get("result_stale_seconds", 25.0))
            stale_reason = "moved" if stale else ""
            if stale:
                smoothed_score = smoothed_class = None  # never smoothed when stale
            else:
                smoothed_score, smoothed_class = self.smoother.update(score, raw_class)
        else:
            # manual or high-mag capture: field-local result only (40x
            # thresholds never feed the smoother from a 100x field)
            smoothed_score = smoothed_class = None

        overlay_layer, id_layer = build_result_layers(labels, rows, debug_ids=True)

        job.rows = rows
        job.features = features
        job.score = score
        job.score_components = comps
        job.raw_class = raw_class
        job.smoothed_score = smoothed_score
        job.smoothed_class = smoothed_class
        job.stale = stale
        job.stale_reason = stale_reason
        job.overlay_layer = overlay_layer
        job.id_layer = id_layer
        job.features_ms = features_ms
        job.t_end = time.perf_counter()
        self.jobmgr.mark(job, COMPLETE, self.worker_id)

        # ---- capture-order spatial commit (2026-10-14 repair, R0/R18) -----
        # analysis finished out of order? fine - but the trusted map is
        # committed in CAPTURE order so the registration chain can never
        # anchor against a later capture's state.
        if self.order_gate is not None:
            in_order = self.order_gate.wait_turn(job.job_id, self.jobmgr)
            if not in_order:
                logger_a.warning("spatial order TIMEOUT at job #%d - "
                                 "committing out of capture order", job.job_id)
        try:
            self._commit_spatial(job, st)
        finally:
            if self.order_gate is not None:
                self.order_gate.finish_turn(job.job_id)

    def _commit_spatial(self, job: AnalysisJob, st: SharedState) -> None:
        """Registration -> global pose -> coverage -> mosaic -> scan map,
        serialized in capture order by the spatial order gate."""
        if not self._is_reference_job(job):
            # 100x (non-reference) capture: same map, dedicated explore layer
            self._commit_explore_field(job, st)
            return

        # ---- Phase 7: register the field into the global slide frame ------
        reg = None
        if self.tracker is not None:
            reg = self.tracker.register_field(job, job.frame)
            job.map_x, job.map_y = reg.global_x, reg.global_y
            job.reg_state = reg.state
            job.reg_method = reg.method
            job.reg_confidence = reg.confidence
            job.reg_dx, job.reg_dy = round(reg.dx, 1), round(reg.dy, 1)
            job.reg_ref_job_id = reg.ref_job_id if reg.ref_job_id is not None else -1
            job.drift_warning = reg.drift_warning
            job.provisional = bool(getattr(reg, "provisional", False))
            if reg.drift_warning:
                logger_a.warning("POSE_DRIFT_WARNING at job #%d: chained pose "
                                 "disagrees with map snap (f%d)", job.job_id, job.frame_idx)
            logger_a.info("reg job #%d [%s] via %s conf %.2f d=(%.0f,%.0f) "
                          "-> global (%.0f,%.0f)%s",
                          job.job_id, reg.state, reg.method, reg.confidence,
                          reg.dx, reg.dy, reg.global_x, reg.global_y,
                          " | DRIFT" if reg.drift_warning else
                          " | PROVISIONAL" if job.provisional else "")

        # ---- Phase 8: coverage metrics for the accepted field ------------
        if self.scan_map is not None:
            from src.live.coverage import ExistingFootprint, evaluate_coverage
            w, h = job.frame.shape[1], job.frame.shape[0]
            cand = (job.map_x - w / 2, job.map_y - h / 2,
                    job.map_x + w / 2, job.map_y + h / 2)
            existing = [ExistingFootprint(
                (f.x - f.w / 2, f.y - f.h / 2, f.x + f.w / 2, f.y + f.h / 2),
                f.job_id, f.reg_confidence, f.human_label)
                for f in self.scan_map.fields() if f.job_id != job.job_id]
            rep = evaluate_coverage(
                cand, existing,
                target_overlap_min=float(self.cfg.get("target_overlap_min", 0.20)),
                target_overlap_max=float(self.cfg.get("target_overlap_max", 0.30)),
                duplicate_overlap_threshold=float(self.cfg.get(
                    "duplicate_overlap_threshold", 0.90)),
                gap_risk_threshold=float(self.cfg.get("gap_risk_threshold", 0.35)),
            )
            job.coverage_state = rep.state
            job.overlap_prev_pct = rep.overlap_prev_pct
            job.overlap_total_pct = rep.overlap_total_pct
            job.new_coverage_pct = rep.new_coverage_pct
            job.duplicate_pct = rep.duplicate_pct
            job.features["overlap_prev_pct"] = rep.overlap_prev_pct
            job.features["overlap_total_pct"] = rep.overlap_total_pct
            job.features["new_coverage_pct"] = rep.new_coverage_pct
            job.features["duplicate_pct"] = rep.duplicate_pct

        provisional = bool(job.provisional)
        placed = reg is not None and reg.state != "REGISTRATION_FAILED"
        trusted = placed and not provisional

        # ---- Phase 9: blend accepted fields into the RGB mosaic ----------
        # semantic colors never enter the RGB canvas; failed registrations
        # are excluded (blending trusts registration quality, spec §5).
        # PROVISIONAL (cumulative-fallback) placements are kept out of the
        # trusted mosaic until a later registration verifies them (spec §32).
        fallback_ok = bool((self.cfg.get("registration", {}) or {})
                           .get("fallback_into_mosaic", False))
        if (self.mosaic is not None and placed and job.score is not None
                and (trusted or fallback_ok)):
            self.mosaic.place(job.frame, job.map_x, job.map_y,
                              confidence=max(0.15, job.reg_confidence),
                              job_id=job.job_id)

        # ---- persistent scan map (Phase 1) + monolayer evidence layer (Phase 3)
        # Placed fields enter the map (provisional ones flagged, dashed);
        # featureless / failed frames never do (spec §10).
        if self.scan_map is not None and job.score is not None and placed:
            source_image = f"keyframes/job_{job.job_id:04d}_f{job.frame_idx:06d}.jpg"
            self.scan_map.add_field(job, source_image=source_image)
            ml_summary = self.scan_map.update_monolayer_layer(
                job,
                contradictions_to_demote=self.cfg.get("contradictions_to_demote", 2),
                overlap_min_fraction=self.cfg.get("overlap_min_fraction", 0.25),
                human_label_weight=self.cfg.get("human_label_weight", 2),
            )
            if any(ml_summary.values()):
                logger_a.info("monolayer layer: %s", ml_summary)
            if self.session is not None:
                self.session.save_scan_map(self.scan_map)

        # ---- one live pose: a TRUSTED registration re-anchors it (§7/§23) --
        # anchor = (registered pose, capture-time cumulative): every movement
        # measured since the capture is kept, and a job from another objective
        # session / reset generation can never touch the current pose.
        if (reg is not None and reg.state == "REGISTRATION_GOOD"
                and self.live_pose is not None
                and getattr(job, "objective_session", 0) == self.live_pose.session
                and getattr(job, "pose_generation", 0) == self.live_pose.generation):
            corr = self.live_pose.set_anchor(
                (reg.global_x, reg.global_y),
                cum=(job.cumulative_x, job.cumulative_y),
                quality="REGISTERED", source=f"job #{job.job_id} {reg.method}")
            if math.hypot(*corr) >= 40.0:
                logger_a.warning("live pose corrected by (%.0f, %.0f) px from "
                                 "job #%d registration", corr[0], corr[1], job.job_id)
            self._try_promote_provisional(job, reg)
        if reg is not None:
            job.features["reg_state"] = reg.state
            job.features["reg_method"] = reg.method
            job.features["reg_confidence"] = round(reg.confidence, 3)
            job.features["reg_dx"] = round(reg.dx, 1)
            job.features["reg_dy"] = round(reg.dy, 1)
            job.features["screen_gross_thick"] = job.features.get("screen_gross_thick", False)
            job.features["provisional"] = bool(job.provisional)

        if job.priority == "AUTO" and not job.stale:
            # navigation state machine: fresh AUTO results only (spec Phase 2)
            if self.nav_machine is not None:
                transitions_before = len(self.nav_machine.transitions)
                view = self.nav_machine.update(
                    job.smoothed_score if job.smoothed_score is not None else job.score,
                    t=job.t_capture, frame_idx=job.frame_idx,
                    x=job.cumulative_x, y=job.cumulative_y,
                )
                with st.lock:
                    st.nav_state = view["state"]
                    st.nav_score = view["score"]
                    st.nav_transitions = self.nav_machine.transitions_as_dicts()
                if len(self.nav_machine.transitions) > transitions_before:
                    tr = self.nav_machine.transitions[-1]
                    logger_a.info("NAV %s -> %s (score %.2f, f%d)",
                                  tr.from_state, tr.to_state, tr.score, job.frame_idx)
                    if self.session is not None:
                        self.session.log_nav_transition(tr)

        if job.priority == "AUTO":
            st.publish_auto_result(job)
        else:
            st.publish_manual_result(job)

        logger_a.info(
            "job #%d [%s] %s | %-9s score %.2f smooth %s | RBC %d cov %.2f "
            "merges %s | cellpose %.0fms feat %.0fms%s",
            job.job_id, job.priority, ("STALE" if job.stale else "fresh"),
            job.raw_class, job.score,
            f"{job.smoothed_score:.2f}" if job.smoothed_score is not None else "n/a",
            job.features["rbc_candidate_count"], job.features["coverage"],
            (f"{job.features['merge_suspect_count']}" if job.merge_analysis_ran
             else "n/a"),
            job.cellpose_ms or 0.0, job.features_ms or 0.0,
            job.error or "",
        )
        if self.session is not None:
            self.session.log_accepted(job)
            self.session.save_field_artifacts(job, job.frame)

    # ------------------------------------------------------------------
    def _is_reference_job(self, job) -> bool:
        """A job belongs to the 40x survey when it was captured with the
        reference objective (jobs without a tag predate the one-map work)."""
        if self.live_pose is None:
            return True
        return (getattr(job, "objective", "") or self.live_pose.reference) \
            == self.live_pose.reference

    def _commit_explore_field(self, job: AnalysisJob, st: SharedState) -> None:
        """High-magnification capture (spec §13/§22/§29): recorded on the SAME
        map in the dedicated exploration layer at its CAPTURE-TIME live pose,
        scaled by the objective ratio exactly once. It never enters the 40x
        survey footprints, the RGB mosaic, the monolayer evidence layer or the
        navigation state machine, and it never re-bases the live pose."""
        scale = (self.exploration.objective_scale(getattr(job, "objective", None))
                 if self.exploration is not None else 1.0)
        x, y = float(job.map_x), float(job.map_y)
        w_map = job.frame.shape[1] * scale
        h_map = job.frame.shape[0] * scale
        quality = str(getattr(job, "pose_quality", "") or "")
        if quality == "ESTIMATED" and self.live_pose is not None:
            # spec §7/§23: the anchor of THIS session was verified after the
            # capture (post-switch verification / RELOCATE) - place the capture
            # with the unified formula on its own capture-time cumulative
            anc = self.live_pose.anchor
            if (anc["quality"] in ("VERIFIED", "REGISTERED")
                    and job.objective_session == anc["session"]
                    and job.pose_generation == anc["generation"]):
                x, y = self.live_pose.pose_at((job.cumulative_x, job.cumulative_y))
                quality = anc["quality"]
                job.map_x, job.map_y = x, y
                job.pose_quality = quality
        job.provisional = quality in ("", "LOST", "NONE")
        job.reg_state = "LIVE_POSE" if not job.provisional else "LIVE_POSE_UNVERIFIED"
        job.reg_method = f"live pose ({quality or 'n/a'})"
        job.reg_confidence = 0.9 if quality == "VERIFIED" else (
            0.6 if quality == "REGISTERED" else (0.3 if not job.provisional else 0.1))
        job.features["reg_state"] = job.reg_state
        job.features["reg_method"] = job.reg_method
        job.features["reg_confidence"] = round(job.reg_confidence, 3)
        job.features["provisional"] = bool(job.provisional)
        job.features["objective"] = str(getattr(job, "objective", ""))
        job.features["map_pose"] = [round(x, 1), round(y, 1)]
        state_txt = "EXPLORED (live pose)" if not job.provisional \
            else "EXPLORED (unverified pose)"
        job.features["exploration_state"] = state_txt
        if self.scan_map is not None and job.labels is not None and job.score is not None:
            self.scan_map.add_explore_field(
                job, x, y, w_map, h_map, objective=str(getattr(job, "objective", "")),
                source_image=f"keyframes/job_{job.job_id:04d}_f{job.frame_idx:06d}.jpg",
                analyzed=True)
            if self.session is not None:
                self.session.save_scan_map(self.scan_map)
        if self.exploration is not None:
            self.exploration.log_event(
                "field", job_id=job.job_id, objective=str(getattr(job, "objective", "")),
                x_scan=round(x, 1), y_scan=round(y, 1), state=state_txt,
                dist_um="", raw_class=job.raw_class or "",
                score=(round(job.score, 3) if job.score is not None else ""),
                reg_state=job.reg_state)
        with st.lock:
            st.exploration = {"pose_scan": (round(x, 1), round(y, 1)),
                              "objective": str(getattr(job, "objective", "")),
                              "state": state_txt, "provisional": bool(job.provisional)}
        if job.priority == "AUTO":
            st.publish_auto_result(job)
        else:
            st.publish_manual_result(job)
        logger_a.info("exploration job #%d [%s] %s (%.0f x %.0f map px) at (%.0f, %.0f)",
                      job.job_id, getattr(job, "objective", "?"), state_txt,
                      w_map, h_map, x, y)
        if self.session is not None:
            self.session.log_accepted(job)
            self.session.save_field_artifacts(job, job.frame)

    def _try_promote_provisional(self, job: AnalysisJob, reg) -> None:
        """Spec §32: a freshly GOOD-registered frame re-measures every
        cumulative-fallback field; verified ones join the trusted map/mosaic."""
        if self.tracker is None or self.scan_map is None:
            return
        try:
            hits = self.tracker.promote_provisional(job.frame, job.job_id)
        except Exception as exc:  # noqa: BLE001 - never fail a commit on this
            logger_a.warning("provisional promotion failed: %s", exc)
            return
        for hit in hits:
            self.scan_map.promote_field(hit["job_id"], hit["x"], hit["y"],
                                        "REGISTRATION_GOOD", "MAP_FIELD_SNAP_PROMO",
                                        hit["confidence"])
            pj = self.jobmgr.all_jobs.get(hit["job_id"]) if self.jobmgr else None
            if pj is not None:
                pj.provisional = False
                pj.map_x, pj.map_y = hit["x"], hit["y"]
                pj.reg_state, pj.reg_method = "REGISTRATION_GOOD", "MAP_FIELD_SNAP_PROMO"
                pj.reg_confidence = hit["confidence"]
                if (self.mosaic is not None and getattr(pj, "frame", None) is not None
                        and pj.score is not None):
                    self.mosaic.place(pj.frame, hit["x"], hit["y"],
                                      confidence=max(0.15, hit["confidence"]),
                                      job_id=pj.job_id)
            logger_a.info("provisional job #%d promoted to trusted map at "
                          "(%.0f, %.0f) conf %.2f", hit["job_id"], hit["x"], hit["y"],
                          hit["confidence"])
        if hits and self.session is not None:
            self.session.save_scan_map(self.scan_map)
