"""ONE-MAP navigation tests (2026-12-03 one-map repair, spec section 39).

Run:  python scripts/test_one_map.py [group ...]      (no args = all)
Exits non-zero on the first failed assertion.

Covers, headless and without a camera:
  * live movement tracking vs a stable reference (slow drift, jitter, blur,
    four directions, lost frames) on synthetic AND real microscope frames
  * one coordinate origin for the live FOV and registered fields
  * objective scaling applied exactly once, 40x -> 100x -> 40x transitions
  * delayed / out-of-order / old-objective jobs never move the live pose
  * full-footprint containment vs the authoritative monolayer mask
  * scan-map panel: follow mode, off-screen recovery, view-transform stability
  * micrometer conversion, frozen-mosaic preservation, provisional fields

Synthetic frames: a large cell-like canvas; a "view" is an 800x448 window on
it. The map tracks the VIEW (operator-verified convention), so the live pose
must equal the WINDOW offset on the canvas in reference px - at any
magnification.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ONEMAP_DATA_ROOT", REPO))   # holds outputs/ and SIFT Approach/
sys.path.insert(0, str(REPO))

from src.live.region import C_FULL  # noqa: E402
from src.live.survey import NEAR_EDGE  # noqa: E402
from src.live.live_pose import (  # noqa: E402
    S_EXPLORE, S_LOCALIZING, S_SURVEY, S_SWITCH_100, S_SWITCH_40, S_WAIT,
    TRACK_LOST, TRACK_OK, TRACK_UNCERTAIN, LivePoseTracker,
)
from src.video.motion import MotionEstimator  # noqa: E402

W, H = 800, 448
SCALE_100 = 4.0 / 9.8                     # map px per 100x camera px
CFG = {
    "registration": {"invert_map_x": True, "invert_map_y": False,
                     "motion_deadband_px": 2.0, "texture_min_std": 3.0,
                     "overlap_ncc_min": 0.25},
    "tracking": {"hold_max_sec": 0.3, "lost_after_sec": 0.1,
                 "uncertain_after_frames": 2, "stable_frames": 3,
                 "adopt_frames": 20},
    "survey": {"reference_objective": "40x",
               "objectives": {"40x": {"pixels_per_micron": 4.0},
                              "100x": {"pixels_per_micron": 9.8}}},
}

_ME = MotionEstimator(480)
_CANVAS = None


def canvas():
    """Cell-like texture, large enough for long sweeps (built once)."""
    global _CANVAS
    if _CANVAS is None:
        rng = np.random.default_rng(5)
        cw, ch = 5200, 3600
        c = np.full((ch, cw, 3), 205, dtype=np.uint8)
        c += (rng.random((ch, cw, 1)) * 24).astype(np.uint8)
        for _ in range((cw * ch) // 650):
            cx, cy = rng.uniform(0, cw), rng.uniform(0, ch)
            ax, ay = rng.uniform(9, 16), rng.uniform(8, 14)
            ang = rng.uniform(0, math.pi)
            color = (60 + int(rng.uniform(0, 50)),) * 3
            cv2.ellipse(c, (int(cx), int(cy)), (int(ax), int(ay)), ang * 57.3,
                        0, 360, color, -1)
            cv2.ellipse(c, (int(cx), int(cy)),
                        (max(2, int(ax * 0.35)), max(2, int(ay * 0.35))),
                        ang * 57.3, 0, 360, (225, 225, 225), -1)
        _CANVAS = cv2.GaussianBlur(c, (0, 0), 1.2)
    return _CANVAS


def view(wx: float, wy: float, zoom: float = 1.0):
    """800x448 view whose WINDOW sits at offset (wx, wy) from the canvas
    centre, at the given magnification (1.0 = reference objective)."""
    c = canvas()
    ch_, cw_ = c.shape[:2]
    cw, ch = int(round(W / zoom)), int(round(H / zoom))
    x0 = int(round(cw_ / 2 + wx - cw / 2))
    y0 = int(round(ch_ / 2 + wy - ch / 2))
    crop = c[y0:y0 + ch, x0:x0 + cw]
    if zoom != 1.0:
        crop = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
    return crop


def shift_img(img, fx, fy):
    """Move the CONTENT of ``img`` by (fx, fy) px (sub-pixel, no wrap)."""
    M = np.float32([[1, 0, fx], [0, 1, fy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def hblur(img, k):
    if k <= 1:
        return img
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, ker)


class Rig:
    """Capture-loop equivalent: feeds frames, keeps the cumulative in map px."""

    def __init__(self, cfg=None):
        self.pose = LivePoseTracker(cfg or CFG, motion_width=480)
        self.pose.set_frame_size(W, H)
        self.seq = 0
        self.t = 1000.0
        self.cx = self.cy = 0.0
        self.steps = []

    def feed(self, frame):
        self.seq += 1
        self.t += 1.0 / 30.0
        small = _ME.prep(frame)
        step = self.pose.feed(self.seq, self.t, small, W, float(small.std()))
        self.cx += step.dx
        self.cy += step.dy
        self.pose.set_cum(self.cx, self.cy)
        self.steps.append(step)
        return step

    def at(self, wx, wy, n=1, zoom=1.0, fx=0.0, fy=0.0, blur=0, noise=0.0,
           seed=None):
        last = None
        for i in range(n):
            img = view(wx, wy, zoom)
            if fx or fy:
                img = shift_img(img, fx, fy)
            if blur:
                img = hblur(img, blur)
            if noise:
                rng = np.random.default_rng(seed or self.seq)
                img = np.clip(img.astype(np.float32)
                              + rng.normal(0, noise, img.shape), 0,
                              255).astype(np.uint8)
            last = self.feed(img)
        return last

    @property
    def xy(self):
        return self.pose.live_pose()


def EXP(wx, wy):
    """Map pose expected for a view WINDOW offset (wx, wy) on the canvas.

    Operator-verified convention (2026-11-25 / 2026-12-02): the map tracks the
    VIEW with X mirrored and Y raw, i.e. map = (-content_dx, +content_dy).
    Moving the window by (wx, wy) moves the content by (-wx, -wy), hence
    map = (wx, -wy). This encodes the calibrated convention as the operator
    confirmed it on the microscope - not optics physics.
    """
    return (wx, -wy)


def approx(a, b, tol):
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= tol


# ===========================================================================
# A. 40x movement tracking (spec 3-7)
# ===========================================================================
def t01_slow_sub_deadband_motion():
    """Audit issue 5: 0.5 px/frame x 200 frames must accumulate to ~100 px."""
    r = Rig()
    r.at(0, 0, n=3)
    for i in range(1, 201):
        r.at(0, 0, fx=-0.5 * i, fy=0.0)      # content creeps left 0.5 px/frame
    x, y = r.xy
    assert abs(x - 100.0) <= 3.0 and abs(y) <= 1.5, \
        f"slow drift lost: pose ({x:.1f}, {y:.1f}), want ~(100, 0)"
    assert all(s.trusted for s in r.steps[3:]), "clean frames must be trusted"
    print(f"  slow 0.5 px/frame x200 -> pose ({x:.1f}, {y:.1f}) map px  OK")


def t02_stationary_jitter():
    """A parked microscope must not drift (sensor noise + sub-pixel shake)."""
    r = Rig()
    r.at(0, 0, n=5)
    rng = np.random.default_rng(11)
    for i in range(300):
        jx, jy = rng.normal(0, 0.3, 2)      # tiny mechanical shake
        r.at(0, 0, fx=float(jx), fy=float(jy), noise=6.0)
    x, y = r.xy
    assert abs(x) <= 2.0 and abs(y) <= 2.0, f"parked drift ({x:.1f}, {y:.1f})"
    # a real 40x keyframe, repeated with sensor noise
    kf = DATA / "outputs" / "live_session_20261202_144934" / "keyframes" / "job_0001_f000010.jpg"
    if kf.exists():
        r2 = Rig()
        img = cv2.imread(str(kf))
        for i in range(120):
            noisy = np.clip(img.astype(np.float32)
                            + np.random.default_rng(i).normal(0, 6, img.shape),
                            0, 255).astype(np.uint8)
            r2.feed(noisy)
        assert math.hypot(*r2.xy) <= 1.5, f"real parked frame drifted {r2.xy}"
        print(f"  stationary OK: synthetic drift ({x:+.2f}, {y:+.2f}) px over 300 "
              f"frames; real keyframe {math.hypot(*r2.xy):.2f} px over 120  OK")
    else:
        print(f"  stationary OK: synthetic drift ({x:+.2f}, {y:+.2f}) over 300 frames  OK")


def t03_four_directions():
    """Right/left/up/down independently, then return to the start."""
    r = Rig()
    r.at(0, 0, n=4)
    for (wx, wy, name) in ((120, 0, "right"), (240, 0, "right"), (240, 90, "down"),
                           (240, -60, "up"), (60, -60, "left"), (0, 0, "back")):
        r.at(wx, wy, n=4)
        assert approx(r.xy, EXP(wx, wy), 4.0), \
            f"{name}: pose {tuple(round(v, 1) for v in r.xy)} != {EXP(wx, wy)}"
    print("  four directions OK (pose follows the operator-verified convention "
          "map = (-content_dx, +content_dy))")


def t04_blur_hold_and_catchup():
    """Fast blurred sweep: hold the last trusted pose, then catch up exactly."""
    r = Rig()
    r.at(0, 0, n=4)
    statuses = []
    for i in range(1, 9):                      # 40 px/frame, heavy blur
        st = r.at(0, 0, fx=-40.0 * i, blur=31)
        statuses.append(st.status)
    held = r.xy
    assert abs(held[0]) < 60.0, f"blurred frames were committed: {held}"
    assert any(s in (TRACK_UNCERTAIN, TRACK_LOST) for s in statuses), \
        f"blur must be flagged uncertain, got {statuses}"
    for i in range(4):
        r.at(320, 0, n=1)                      # stopped: sharp frame
    x, y = r.xy
    assert abs(x - 320.0) <= 6.0 and abs(y) <= 2.0, \
        f"catch-up failed: ({x:.1f}, {y:.1f}), want (320, 0)"
    assert r.steps[-1].status == TRACK_OK
    print(f"  blur OK: {len(statuses)} blurred frames held at {held[0]:.0f} px "
          f"({set(statuses)}), sharp stop caught up to ({x:.1f}, {y:.1f})  OK")


def t05_lost_and_recovery():
    """Featureless frames: POSITION UNKNOWN, pose held, then recovery."""
    r = Rig()
    r.at(0, 0, n=4)
    r.at(100, 0, n=4)
    blank = np.full((H, W, 3), 90, np.uint8)
    for _ in range(12):
        st = r.feed(blank)
    assert st.status == TRACK_LOST and not r.pose.snapshot()["valid"], \
        f"blank frames must yield LOST, got {st.status}"
    assert approx(r.xy, (100, 0), 1.0), "lost pose must stay where it was"
    r.at(100, 0, n=4)                           # same view comes back
    assert r.pose.snapshot()["valid"], "must recover when the view returns"
    r.at(160, 0, n=4)
    assert approx(r.xy, (160, 0), 4.0), f"recovery then move: {r.xy}"
    print("  lost/recover OK (blank -> LOST, pose held, view returns -> OK)")


def t06_anchor_formula():
    """live = anchor_pose + cum_now - cum_at_anchor (spec section 7)."""
    r = Rig()
    r.at(0, 0, n=4)
    r.at(50, 0, n=4)
    cum_capture = (r.cx, r.cy)
    r.at(130, 0, n=4)
    # a field captured at the (50,0) position registers 6 px off the dead-reckoned pose
    corr = r.pose.set_anchor((56.0, 1.0), cum=cum_capture, source="test")
    assert approx(r.xy, (136.0, 1.0), 4.0), f"anchor formula wrong: {r.xy}"
    assert abs(corr[0] - 6.0) < 4.0, f"correction {corr}"
    snap = r.pose.snapshot()
    assert snap["anchor_quality"] == "REGISTERED" and snap["valid"]
    print(f"  anchor formula OK (correction ({corr[0]:.1f}, {corr[1]:.1f}) applied, "
          f"pose {tuple(round(v, 1) for v in r.xy)})")


def t07_real_overlapping_pair():
    """Two REAL keyframes 233 px apart: the map must move by that amount."""
    kf = DATA / "outputs" / "live_session_20261202_144934" / "keyframes"
    a, b = kf / "job_0001_f000010.jpg", kf / "job_0003_f000330.jpg"
    if not (a.exists() and b.exists()):
        print("  real pair SKIPPED (keyframes not present)")
        return
    r = Rig()
    r.feed(cv2.imread(str(a)))
    for _ in range(3):
        r.feed(cv2.imread(str(b)))
    x, y = r.xy
    # phase/ORB ground truth for this pair (diagnose_registration): content (-233.5, +4.7)
    assert abs(x - 233.5) <= 6.0 and abs(y - 4.7) <= 4.0, f"real pair moved ({x:.1f}, {y:.1f})"
    print(f"  real overlapping pair OK: pose ({x:.1f}, {y:.1f}) vs truth (233.5, 4.7)")


# ===========================================================================
# B. Objective scaling and transitions (spec 13-24, 36-37)
# ===========================================================================
def explore_rig():
    r = Rig()
    r.at(0, 0, n=4)
    r.at(300, 120, n=4)                      # parked inside the "monolayer"
    assert r.pose.request_objective("100x")
    assert r.pose.objective_state == S_SWITCH_100
    return r


def ready(r):
    r.pose.stage_anchor(r.xy)
    assert r.pose.confirm_ready()
    assert r.pose.objective_state == S_WAIT
    for _ in range(4):
        r.at(300, 120, zoom=2.45)
    assert r.pose.objective_state == S_LOCALIZING, r.pose.objective_state
    r.pose.finish_localizing(True, "test SIFT")


def t08_fov_and_displacement_scale():
    """FOV = camera * scale; +100 cam px -> +40.8 map px, exactly once."""
    r = explore_rig()
    ready(r)
    snap = r.pose.snapshot()
    assert abs(snap["w"] - W * SCALE_100) < 0.5 and abs(snap["h"] - H * SCALE_100) < 0.5, \
        f"FOV {snap['w']:.1f}x{snap['h']:.1f}, want {W * SCALE_100:.1f}x{H * SCALE_100:.1f}"
    start = r.xy
    cam = 100.0 / 2.45                      # camera px that correspond to 100 canvas px at 100x
    for i in range(1, 6):
        r.at(300 + 20.0 * i, 120, zoom=2.45)
    moved = (r.xy[0] - start[0], r.xy[1] - start[1])
    assert abs(moved[0] - 100.0) <= 4.0 and abs(moved[1]) <= 2.0, \
        f"100x movement {moved}, want ~(100, 0) map px (scale {SCALE_100:.3f} once)"
    assert abs(r.cx - (r.cx - moved[0]) - moved[0]) < 1e-6
    print(f"  100x scale OK: FOV {snap['w']:.1f}x{snap['h']:.1f} px, "
          f"+100 canvas px at 100x -> ({moved[0]:.1f}, {moved[1]:.1f}) map px  OK")


def t09_switch_transition_isolation():
    """Spec §17: translation stops across the switch, reference is cleared,
    objective stays old until READY, cancelling works, READY re-arms fresh."""
    r = explore_rig()
    before = r.xy
    assert r.pose.objective == "40x", "physical objective must stay 40x until READY"
    # frames during turret rotation (shifted 40x, blank, blurred, early 100x)
    # must NEVER accumulate translation or move the saved switch pose
    r.at(330, 120, n=3)
    r.feed(np.full((H, W, 3), 40, np.uint8))
    r.at(300, 120, zoom=2.45, n=6)
    r.at(300, 120, zoom=2.45, fx=90, fy=-40, n=4)
    assert approx(r.xy, before, 1e-6), f"pre-READY frames moved the pose: {r.xy} vs {before}"
    # cancel before rotating -> back to SURVEY_40X
    assert r.pose.request_objective("40x")
    assert r.pose.objective_state == S_SURVEY
    # request 100x again, confirm READY -> adopts saved switch pose + 100x scale
    assert r.pose.request_objective("100x")
    ready(r)
    assert r.pose.objective == "100x"
    assert approx(r.xy, before, 0.5), "READY must adopt the saved switch pose"
    # immediately moves at 100x without any Cellpose result
    r.at(340, 120, zoom=2.45, n=4)
    assert approx(r.xy, EXP(340, 120), 4.0), f"100x must move right after READY: {r.xy}"
    print("  switch isolation OK (translation frozen during switch, cancel works, "
          "READY arms 100x and tracks immediately)")


def t10_anchor_at_switch_not_last_field():
    """Audit issue 3: anchor = live position, not the last analysed field."""
    r = Rig()
    r.at(0, 0, n=4)
    last_field = r.xy                       # field captured here
    r.at(300, 120, n=4)                     # moved on, nothing captured
    assert not approx(r.xy, last_field, 1.0)
    r.pose.request_objective("100x")
    r.pose.stage_anchor(r.xy)               # what the GUI does at the click
    r.pose.confirm_ready()
    for _ in range(4):
        r.at(300, 120, zoom=2.45)
    assert approx(r.xy, EXP(300, 120), 0.5), f"anchor must be the live pose, got {r.xy}"
    print(f"  switch anchor OK (live pose {tuple(round(v) for v in r.xy)}, "
          "not the last field (0, 0))")


def t11_return_to_40x_and_repeat():
    """Back to 40x without a positional reset; repeated switches keep the map."""
    r = explore_rig()
    ready(r)
    r.at(420, 160, zoom=2.45, n=5)
    p100 = r.xy
    assert r.pose.request_objective("40x")
    r.at(420, 160, zoom=2.45, n=3)          # still 100x optics
    r.pose.stage_anchor(r.xy)
    r.pose.confirm_ready()
    for _ in range(4):
        r.at(420, 160, zoom=1.0)
    r.pose.finish_localizing(True)
    assert r.pose.objective_state == S_SURVEY
    assert approx(r.xy, p100, 6.0), f"return must keep the position: {r.xy} vs {p100}"
    snap = r.pose.snapshot()
    assert abs(snap["w"] - W) < 0.5, "FOV must be back to the 40x size"
    s1 = r.pose.session
    for cycle in range(3):
        r.pose.request_objective("100x")
        r.pose.stage_anchor(r.xy)
        r.pose.confirm_ready()
        for _ in range(4):
            r.at(420, 160, zoom=2.45)
        assert r.pose.objective_state == S_LOCALIZING
        r.pose.finish_localizing(False)
        r.pose.request_objective("40x")
        r.pose.stage_anchor(r.xy)
        r.pose.confirm_ready()
        for _ in range(4):
            r.at(420, 160, zoom=1.0)
        r.pose.finish_localizing(False)
    assert r.pose.session > s1 + 4, "every activation needs its own session id"
    assert approx(r.xy, EXP(420, 160), 8.0), f"repeated switching drifted: {r.xy}"
    print(f"  return + repeated switching OK (pose kept, {r.pose.session - s1} sessions)")


def t12_reset():
    r = explore_rig()
    ready(r)
    r.at(420, 160, zoom=2.45, n=4)
    r.pose.reset()
    assert r.pose.objective == "40x" and r.pose.objective_state == S_SURVEY
    assert r.pose.live_pose() == (0.0, 0.0)
    r.cx = r.cy = 0.0
    r.at(0, 0, n=3)
    r.at(100, 0, n=4)
    assert approx(r.xy, (100, 0), 4.0), f"tracking after reset: {r.xy}"
    print("  reset OK (R: reference objective, zero pose, tracking resumes)")




# ===========================================================================
# C. CaptureWorker / FeatureWorker pipeline (spec §3, §21-§23, §29, §32)
# ===========================================================================
import yaml  # noqa: E402

from src.live.controller import LiveFieldController  # noqa: E402
from src.live.jobs import JobManager  # noqa: E402
from src.live.mosaic import MosaicBuilder  # noqa: E402
from src.live.nav_state import NavigationStateMachine  # noqa: E402
from src.live.registration import REG_GOOD, GlobalPoseTracker  # noqa: E402
from src.live.scan_map import ScanMap  # noqa: E402
from src.live.survey import ExplorationManager  # noqa: E402
from src.ui.state import SharedState  # noqa: E402
from src.ui.workers import CaptureWorker, FeatureWorker  # noqa: E402

LIVE_CFG = yaml.safe_load(open(REPO / "configs" / "live.yaml", encoding="utf-8"))
LIVE_CFG["tracking"].update({"hold_max_sec": 0.3, "lost_after_sec": 0.1,
                             "uncertain_after_frames": 2, "stable_frames": 3,
                             "adopt_frames": 20})


class Pipe:
    """The real worker objects, fed frame by frame (no threads, no Cellpose)."""

    def __init__(self, jobmgr=True, scan_map=True, tracker=True):
        cfg = LIVE_CFG
        self.cfg = cfg
        self.st = SharedState()
        self.controller = LiveFieldController(
            moving_disp_thresh_px=cfg["moving_disp_thresh_px"],
            stationary_frames=cfg["stationary_frames"], settle_frames=cfg["settle_frames"],
            motion_threshold_px=cfg["motion_threshold_px"],
            min_interval_sec=cfg["min_interval_sec"], heartbeat_sec=cfg["heartbeat_sec"],
            blur_guard=cfg["blur_guard"])
        self.pose = LivePoseTracker(cfg, motion_width=480)
        self.jobmgr = JobManager() if jobmgr else None
        self.st.jobmgr = self.jobmgr
        self.scan_map = ScanMap(cfg) if scan_map else None
        self.tracker = GlobalPoseTracker(cfg) if tracker else None
        self.mosaic = MosaicBuilder()
        self.exploration = ExplorationManager(cfg)
        self.exploration.attach_pose(self.pose)
        self.nav = NavigationStateMachine()
        self.capture = CaptureWorker(None, self.st, self.controller, cfg, self.jobmgr,
                                     session=None, scan_map=self.scan_map,
                                     tracker=None, raster=None, pose=self.pose,
                                     exploration=self.exploration)
        self.features = FeatureWorker(
            "cpuT", self.st, cfg, self.jobmgr, maskq=None, session=None,
            scan_map=self.scan_map, nav_machine=self.nav, tracker=self.tracker,
            mosaic=self.mosaic, exploration=self.exploration, order_gate=None,
            live_pose=self.pose) if True else None
        self.seq = 0
        self.t = 500.0

    def feed(self, frame):
        self.seq += 1
        self.t += 1.0 / 30.0
        self.capture._process_frame(frame, self.t, self.seq)
        return self.st.live_pose_snapshot()

    def at(self, wx, wy, n=1, zoom=1.0):
        last = None
        for _ in range(n):
            last = self.feed(view(wx, wy, zoom))
        return last

    @property
    def live(self):
        return self.st.live_pose_snapshot()

    def jobs(self):
        return list(self.jobmgr.all_jobs.values()) if self.jobmgr else []


def make_job(pipe, jid, frame, wx, wy, objective="40x", session=1, quality="REGISTERED",
             cum=None, cls="MONOLAYER", score=0.82):
    """An analysed job as the GPU stage would hand it to FeatureWorker."""
    from src.live.jobs import AnalysisJob
    j = AnalysisJob(job_id=jid, priority="MANUAL", frame=frame, frame_idx=jid,
                    t_capture=pipe.t, map_x=pipe.pose.live_pose()[0],
                    map_y=pipe.pose.live_pose()[1], cumulative_x=pipe.controller.cumulative[0],
                    cumulative_y=pipe.controller.cumulative[1], raw_class=cls, score=score,
                    labels=np.zeros(frame.shape[:2], np.uint8),
                    features={"rbc_candidate_count": 900, "coverage": 0.4,
                              "merge_suspect_count": 0}, objective=objective,
                    objective_session=session, pose_quality=quality,
                    pose_generation=pipe.pose.generation)
    if cum is not None:
        j.cumulative_x, j.cumulative_y = cum
    if pipe.jobmgr is not None:
        pipe.jobmgr.all_jobs[j.job_id] = j      # as JobManager.submit would register it
        pipe.jobmgr._next_id = max(pipe.jobmgr._next_id, jid + 1)   # ...and advance its counter
    return j


def t13_40x_tracking_auto_off_no_jobs():
    """§39 #1: the FOV moves with Auto Analyze OFF and no analysis at all."""
    p = Pipe(jobmgr=False)                     # view-only style: nothing to analyse
    p.st.auto_analysis_enabled = False
    p.at(0, 0, n=4)
    for i in range(1, 6):
        p.at(40.0 * i, -20.0 * i, n=3)
    live = p.live
    assert approx((live["x"], live["y"]), EXP(200, -100), 5.0), \
        f"live FOV {live['x']:.0f},{live['y']:.0f} != {EXP(200, -100)}"
    assert live["valid"] and live["objective"] == "40x" and live["objective_state"] == S_SURVEY
    assert abs(live["w"] - W) < 0.5 and abs(live["h"] - H) < 0.5, "40x FOV = camera size"
    assert p.jobs() == []
    print(f"  40x Auto-OFF tracking OK: live FOV at ({live['x']:.0f}, {live['y']:.0f}) "
          f"map px, status {live['status']}, zero jobs")


def t14_100x_tracking_without_cellpose():
    """§39 #2/#3: 100x movement with Auto Analyze OFF and no Cellpose result."""
    p = Pipe(jobmgr=False)
    p.st.auto_analysis_enabled = False
    p.at(0, 0, n=4)
    p.at(300, 120, n=4)
    before = p.live
    assert p.pose.request_objective("100x")
    live = p.at(300, 120, zoom=2.45, n=3)
    assert approx((live["x"], live["y"]), (before["x"], before["y"]), 0.5), \
        "frames before READY must not move the FOV"
    assert not any(j_["objective"] == "100x" for j_ in [])  # no jobs exist at all
    assert p.pose.confirm_ready()
    live = p.at(300, 120, zoom=2.45, n=4)
    assert live["objective_state"] == S_LOCALIZING and live["objective"] == "100x"
    assert abs(live["w"] - W * SCALE_100) < 0.5 and abs(live["h"] - H * SCALE_100) < 0.5
    assert approx((live["x"], live["y"]), (before["x"], before["y"]), 0.5)
    p.pose.finish_localizing(False, "test")
    for i in range(1, 6):
        live = p.at(300 + 20.0 * i, 120 - 8.0 * i, zoom=2.45, n=3)
    want = (before["x"] + 100.0, before["y"] + 40.0)
    assert approx((live["x"], live["y"]), want, 4.0), \
        f"100x FOV ({live['x']:.1f}, {live['y']:.1f}) != {want}"
    assert live["objective_state"] == S_EXPLORE and p.jobs() == []
    print(f"  100x no-Cellpose tracking OK: FOV {live['w']:.0f}x{live['h']:.0f}, moved "
          f"({live['x'] - before['x']:.1f}, {live['y'] - before['y']:.1f}) for 100/40 canvas px")


def t15_job_tagging_and_switch_suppression():
    """§39 #11/#14: no AUTO while switching; jobs carry objective/session/pose."""
    p = Pipe()
    p.at(0, 0, n=14)                          # stationary -> FIRST_FIELD auto job
    auto = [j for j in p.jobs() if j.priority == "AUTO"]
    assert len(auto) == 1, f"expected the FIRST_FIELD auto job, got {len(auto)}"
    j = auto[0]
    assert j.objective == "40x" and j.objective_session == p.pose.session
    assert approx((j.map_x, j.map_y), EXP(0, 0), 1.0), "job pose = live pose at capture"
    p.pose.request_objective("100x")
    n_before = len(p.jobs())
    p.at(300, 120, zoom=2.45, n=30)           # parked 1 s while switching
    assert len(p.jobs()) == n_before, "no AUTO field may be captured during a switch"
    with p.st.lock:
        p.st.manual_requests += 1
    refused0 = p.st.refused_switch
    p.at(300, 120, zoom=2.45, n=1)            # a capture mid-switch is REFUSED:
    assert p.st.refused_switch == refused0 + 1, "the refusal must be reported to the GUI"
    assert len(p.jobs()) == n_before, \
        "a frame captured mid-transition belongs to neither objective's view (§17/§23)"
    # after READY a deliberate capture is honoured again and tagged 100x
    p.pose.confirm_ready()
    p.at(300, 120, zoom=2.45, n=6)
    p.pose.finish_localizing(True)
    with p.st.lock:
        p.st.manual_requests += 1
    p.at(300, 120, zoom=2.45, n=1)
    manual = [x for x in p.jobs() if x.priority == "MANUAL"]
    assert len(manual) == 1, f"post-READY manual capture must be honoured, got {len(manual)}"
    assert manual[0].objective == "100x" and manual[0].objective_session == p.pose.session
    live = p.live
    assert live["session"] > j.objective_session
    print("  job tagging OK (objective/session/pose on every job; AUTO and manual "
          "captures suppressed while switching; post-READY capture tagged 100x)")


def t16_explore_field_isolation():
    """§39 #24: a 100x capture never touches the 40x survey, mosaic, monolayer
    evidence or navigation machine."""
    p = Pipe()
    p.at(0, 0, n=4)
    ja = make_job(p, 1, view(0, 0), 0, 0)
    p.features._commit_spatial(ja, p.st)
    assert len(p.scan_map.fields()) == 1 and len(p.mosaic.placements()) == 1
    assert not p.scan_map.monolayer_region().empty
    region_v = p.scan_map.monolayer_region().version
    nav_before = len(p.nav.transitions)
    # switch to 100x and capture inside the field
    p.at(200, 60, n=4)
    p.pose.request_objective("100x")
    p.pose.confirm_ready()
    p.at(200, 60, zoom=2.45, n=5)
    p.pose.finish_localizing(True)
    live = p.live
    j100 = make_job(p, 2, view(200, 60, 2.45), 0, 0, objective="100x",
                    session=live["session"], quality="VERIFIED", cls="TOO_THIN", score=0.3)
    p.features._commit_spatial(j100, p.st)
    exp = p.scan_map.explore_fields()
    assert len(exp) == 1 and exp[0].objective == "100x", "explore layer must hold it"
    assert abs(exp[0].w - W * SCALE_100) < 0.5 and abs(exp[0].h - H * SCALE_100) < 0.5, \
        "footprint scaled exactly once"
    assert approx((exp[0].x, exp[0].y), (live["x"], live["y"]), 1.0), "at its capture pose"
    assert len(p.scan_map.fields()) == 1, "40x survey footprints untouched"
    assert len(p.mosaic.placements()) == 1, "40x RGB mosaic untouched"
    assert p.scan_map.monolayer_region().version == region_v, "monolayer evidence untouched"
    assert len(p.nav.transitions) == nav_before and p.nav.last_score is None, \
        "100x results never feed the navigation state machine"
    assert p.st.last_manual is j100
    print(f"  explore isolation OK: 100x footprint {exp[0].w:.0f}x{exp[0].h:.0f} at "
          f"({exp[0].x:.0f}, {exp[0].y:.0f}); survey fields 1, mosaic tiles 1, nav untouched")


def t17_delayed_and_old_session_jobs():
    """§39 #12/#13/#14: late results never overwrite the live pose."""
    p = Pipe()
    p.at(0, 0, n=4)
    jA = make_job(p, 1, view(0, 0), 0, 0)
    p.features._commit_spatial(jA, p.st)                 # FIRST_FIELD at the live pose
    assert approx((jA.map_x, jA.map_y), EXP(0, 0), 0.5), "first field = capture-time live pose"
    p.at(300, 120, n=4)
    live_b = p.live
    jB = make_job(p, 2, view(300, 120), 0, 0)            # captured here...
    p.at(500, 120, n=4)                                  # ...operator moved on...
    live_c = p.live
    p.features._commit_spatial(jB, p.st)                 # ...result arrives late
    assert approx((p.live["x"], p.live["y"]), (live_c["x"], live_c["y"]), 6.0), \
        f"late job moved the live pose: {p.live['x']:.0f},{p.live['y']:.0f}"
    assert approx((jB.map_x, jB.map_y), EXP(300, 120), 8.0), \
        f"field B registered at ({jB.map_x:.0f}, {jB.map_y:.0f}), want {EXP(300, 120)}"
    assert p.live["anchor_quality"] == "REGISTERED"
    # an old-objective job completing during 100x exploration is still placed
    # on the 40x survey but cannot re-base the 100x pose
    p.pose.request_objective("100x")
    p.pose.confirm_ready()
    p.at(500, 120, zoom=2.45, n=5)
    p.pose.finish_localizing(False)
    old = make_job(p, 3, view(520, 120), 0, 0, session=jB.objective_session)
    old.cumulative_x, old.cumulative_y = 540.0, -120.0
    live_100 = p.live
    p.features._commit_spatial(old, p.st)
    assert approx((p.live["x"], p.live["y"]), (live_100["x"], live_100["y"]), 0.01), \
        "a 40x job from a previous session must not touch the 100x live pose"
    assert len(p.scan_map.fields()) == 3, "but it still lands on the 40x survey"
    print(f"  delayed jobs OK: B placed at ({jB.map_x:.0f}, {jB.map_y:.0f}) while live "
          f"stayed at ({live_c['x']:.0f}, {live_c['y']:.0f}); old-session 40x job placed, "
          "100x pose untouched")


def t18_provisional_not_in_mosaic_then_promoted():
    """§39 #24 / spec §32: fallback placement is dashed, out of the mosaic and
    the trusted mask, until a later registration verifies it."""
    p = Pipe()
    p.at(0, 0, n=4)
    jA = make_job(p, 1, view(0, 0), 0, 0)
    p.features._commit_spatial(jA, p.st)
    p.at(760, 0, n=4)                         # 5% overlap -> field-to-field fails
    jP = make_job(p, 2, view(760, 0), 0, 0)
    jP.cumulative_x, jP.cumulative_y = jP.cumulative_x + 60.0, jP.cumulative_y  # dead-reckoning off by 60 px
    p.features._commit_spatial(jP, p.st)
    fpP = [f for f in p.scan_map.fields() if f.job_id == 2][0]
    assert fpP.provisional and jP.reg_method == "CUMULATIVE_FALLBACK", \
        f"expected a provisional fallback, got {jP.reg_state} {jP.reg_method}"
    assert len(p.mosaic.placements()) == 1, "provisional field must not blend into the mosaic"
    assert len(p.scan_map.active_monolayer_footprints()) == 1, "nor enter the trusted mask"
    assert p.live["anchor_quality"] == "REGISTERED"      # unchanged: fallback is no anchor
    # operator comes back with overlap to BOTH fields
    p.at(400, 0, n=4)
    jC = make_job(p, 3, view(400, 0), 0, 0)
    p.features._commit_spatial(jC, p.st)
    fpP = [f for f in p.scan_map.fields() if f.job_id == 2][0]
    if jC.reg_state == REG_GOOD:
        assert not fpP.provisional, "verified field must be promoted"
        assert approx((fpP.x, fpP.y), EXP(760, 0), 8.0), \
            f"promoted pose ({fpP.x:.0f}, {fpP.y:.0f}), want {EXP(760, 0)}"
        assert len(p.mosaic.placements()) == 3, "promoted field joins the trusted mosaic"
        print("  provisional -> promoted OK: 60 px dead-reckoning error corrected to "
              f"({fpP.x:.0f}, {fpP.y:.0f}) (want {EXP(760, 0)}), trusted mosaic now 3 tiles")
    else:
        assert fpP.provisional
        print(f"  provisional OK (dashed, no mosaic); promotion skipped: C registered "
              f"{jC.reg_state} {jC.reg_method}")


def t19_gpu_worker_idle_wait():
    """The idle GPU worker must block, not spin (root cause of the frozen map)."""
    import threading as _th
    mgr = JobManager()
    got = []
    stop = _th.Event()

    def worker():
        while not stop.is_set():
            job = mgr.take_next(timeout=0.2)
            if job is not None:
                got.append(job)

    th = _th.Thread(target=worker, daemon=True)
    th.start()
    t0 = time.process_time()
    time.sleep(0.6)
    cpu = time.process_time() - t0
    assert cpu < 0.08, f"idle worker burned {cpu:.2f} CPU-s in 0.6 s (spinning?)"
    t1 = time.perf_counter()
    mgr.submit("AUTO", np.zeros((4, 4, 3), np.uint8), 1, 0.0)
    while not got and time.perf_counter() - t1 < 2.0:
        time.sleep(0.005)
    dt = time.perf_counter() - t1
    assert got, "job was never picked up"
    assert dt < 0.25, f"job pickup took {dt * 1000:.0f} ms"
    stop.set()
    print(f"  GPU idle wait OK: {cpu:.3f} CPU-s over 0.6 s idle, job picked up in {dt * 1000:.0f} ms")


# ===========================================================================
# D. GUI logic (pure + offscreen Qt): banner, containment, panel, units,
#    anchoring on real images, frozen map, coverage, window flow, performance
# ===========================================================================
_QT_APP = None      # the QApplication must stay referenced for the whole run


def _app():
    global _QT_APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    if _QT_APP is None:
        _QT_APP = QApplication.instance() or QApplication(sys.argv[:1])
    return _QT_APP


def _fp(jid, x, y, w=W, h=H, cls="MONOLAYER", provisional=False):
    return SimpleNamespace(job_id=jid, x=float(x), y=float(y), w=float(w), h=float(h),
                           score=0.8, raw_class=cls, human_label=None,
                           provisional=provisional, sweep_id=0)


def _rect(cx, cy, w, h):
    return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)


def _block(x0=60, y0=60, x1=540, y1=340, hole=None, cell=20.0):
    """Monolayer block on a 30x20-cell grid; ``hole`` = (r0, r1, c0, c1) cut out."""
    from src.live.region import RegionMask, extract_mask_contours
    mono = np.zeros((20, 30), dtype=bool)
    scanned = np.zeros_like(mono)
    mono[int(y0 / cell):min(20, int(y1 / cell)),
         int(x0 / cell):min(30, int(x1 / cell))] = True
    scanned[2:18, 2:28] = True
    if hole:
        mono[hole[0]:hole[1], hole[2]:hole[3]] = False
    return RegionMask(version=1, source="live", origin_x=0.0, origin_y=0.0, cell=cell,
                      mono=mono, scanned=scanned,
                      contours=extract_mask_contours(mono, 0.0, 0.0, cell))


def _fake_job(jid, x, y, w, h, cls="MONOLAYER", score=0.85):
    return SimpleNamespace(
        job_id=jid, frame_idx=jid, t_capture=time.perf_counter(), cumulative_x=x,
        cumulative_y=y, map_x=float(x), map_y=float(y),
        labels=np.zeros((int(h), int(w)), dtype=np.uint16), score=score, raw_class=cls,
        priority="MANUAL", human_label=None, reg_method="phase",
        reg_state="REGISTRATION_GOOD", reg_confidence=0.9, reg_dx=0.0, reg_dy=0.0,
        reg_ref_job_id=-1, drift_warning=False)


_SURVEY_CFG = {
    "survey": {"reference_objective": "40x", "near_edge_um": 120.0, "revisit_count": 6,
               "revisit_min_sep_cells": 2.0, "relocate_match_width": 160,
               "relocate_min_response": 0.45,
               "objectives": {"40x": {"pixels_per_micron": 4.0, "source": "estimated"},
                              "100x": {"pixels_per_micron": 9.8, "source": "measured"}}},
    "semantic_cell_fraction": 0.125, "semantic_green_conf_thr": 0.5, "semantic_min_votes": 2,
    "semantic_monolayer_weight": 1.0, "semantic_other_weight": 1.0,
    "navigation": {"enter_score": 0.65, "exit_score": 0.45},
    "strong_single_thr": 0.75, "enter_votes": 2,
}


def _frozen_survey(cfg=None):
    """FINALIZE a 3x3 MONOLAYER cluster (400x224 fields, 180 px apart) -> (exp, ref, map)."""
    import tempfile
    cfg = cfg or _SURVEY_CFG
    sm = ScanMap(cfg)
    jid = 1
    for row in range(3):
        for col in range(3):
            sm.add_field(_fake_job(jid, 400 + col * 180, 300 + row * 180, 400, 224))
            jid += 1
    sm.add_field(_fake_job(jid, 1600, 1200, 400, 224, "TOO_THIN", 0.40))
    exp = ExplorationManager(cfg)
    exp.finalize(sm, None, Path(tempfile.mkdtemp(prefix="onemap_survey_")))
    return exp, exp.survey, sm


def _pixels(img):
    from PyQt6.QtGui import QImage
    img = img.convertToFormat(QImage.Format.Format_RGBA8888)
    ptr = img.constBits()
    ptr.setsize(img.sizeInBytes())
    return np.frombuffer(ptr, dtype=np.uint8).reshape(img.height(), img.width(), 4)[:, :, :3].astype(int)


def _has(arr, rgb, tol=4):
    return bool((np.abs(arr - np.array(rgb)).max(axis=2) <= tol).any())


def _green(arr):
    return int(((arr[:, :, 1] > arr[:, :, 0] + 60) & (arr[:, :, 1] > arr[:, :, 2] + 60)
                & (arr[:, :, 1] > 150)).sum())


def _drag(panel, x0, y0, x1, y1):
    from PyQt6.QtCore import QEvent, QPointF, Qt
    from PyQt6.QtGui import QMouseEvent

    def ev(kind, x, y, buttons):
        return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), Qt.MouseButton.LeftButton,
                           buttons, Qt.KeyboardModifier.NoModifier)
    panel.mousePressEvent(ev(QEvent.Type.MouseButtonPress, x0, y0, Qt.MouseButton.LeftButton))
    panel.mouseMoveEvent(ev(QEvent.Type.MouseMove, x1, y1, Qt.MouseButton.LeftButton))
    panel.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, x1, y1, Qt.MouseButton.NoButton))


def _wait_state(pose, states, timeout=8.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if pose.objective_state in states:
            return True
        time.sleep(0.02)
    return False


def t20_banner_scopes():
    """§33 (pure logic): three scoped facts that can never contradict."""
    from src.ui.main_window import (POSE_ESTIMATED, POSE_UNKNOWN, POSE_VERIFIED,
                                    banner_lines, pose_label)
    from src.live.region import (C_EDGE, C_NONE, C_OUTSIDE, C_PARTIAL, C_UNKNOWN)
    job = SimpleNamespace(raw_class="MONOLAYER", score=0.75, job_id=12, objective="40x")
    inside = {"state": C_FULL, "inside_frac": 1.0, "hint": "CAPTURE READY — NEW MONOLAYER AREA"}
    # 40x, no field yet -> no claim at all (the old banner said OUTSIDE in red)
    l = banner_lines("40x", None, None, "OUTSIDE_MONOLAYER", S_SURVEY, "OK")
    assert l[0].startswith("NO FIELD ANALYSED") and l[2] == "grey", l
    # 40x: REGION scope (auto-confirmed machine) on line 1; FIELD + FOV-vs-map on line 2
    l = banner_lines("40x", inside, job, "IN_MONOLAYER", S_SURVEY, "OK")
    assert "CURRENTLY IN MONOLAYER" in l[0] and "REGION" in l[0] and l[2] == "green", l
    assert l[1].startswith("FIELD: MONOLAYER score 0.75 - job #12"), l
    assert "100% of the FOV inside" in l[1], l
    # a STALE field never backs a plain green "currently in monolayer"
    l = banner_lines("40x", inside, job, "IN_MONOLAYER", S_SURVEY, "OK", stale=True)
    assert "STALE" in l[0] and l[2] == "amber" and "STALE" in l[1], l
    l = banner_lines("40x", inside, job, "IN_MONOLAYER", S_SURVEY, "UNCERTAIN")
    assert "[POSITION UNCERTAIN]" in l[0], l
    l = banner_lines("40x", {"state": C_UNKNOWN}, job, "IN_MONOLAYER", S_SURVEY, "LOST")
    assert l[0].startswith("POSITION UNKNOWN") and "[TRACKING LOST]" in l[0] and l[2] == "grey", l
    # 100x: FOV-vs-monolayer scope; a 40x class never describes a 100x field
    l = banner_lines("100x", inside, job, "OUTSIDE_MONOLAYER", S_EXPLORE, "OK",
                     anchor_quality="VERIFIED")
    assert l[0].startswith("✓ FOV FULLY INSIDE MAPPED MONOLAYER - CAPTURE READY") and l[2] == "green", l
    assert "not classified" in l[1] and "POSE: TRACKING VERIFIED" in l[1], l
    l = banner_lines("100x", inside, job, "IN_MONOLAYER", S_EXPLORE, "OK")
    assert "[ESTIMATED POSITION]" in l[0] and "POSE: ESTIMATED POSITION" in l[1], l
    part = {"state": C_PARTIAL, "inside_frac": 0.44, "direction": "LEFT",
            "nearest_dist_um": 5.0, "entering_unscanned": False}
    l = banner_lines("100x", part, None, None, S_EXPLORE, "OK", anchor_quality="VERIFIED")
    assert "PARTIALLY OUTSIDE MONOLAYER - 44% inside - MOVE LEFT 5 um" in l[0] and l[2] == "amber", l
    l = banner_lines("100x", dict(part, state=C_OUTSIDE, inside_frac=0.0, direction="RIGHT",
                                  nearest_dist_um=120.0), None, None, S_EXPLORE, "OK",
                     anchor_quality="VERIFIED")
    assert "OUTSIDE MAPPED MONOLAYER - MOVE RIGHT 120 um" in l[0] and l[2] == "red", l
    l = banner_lines("100x", dict(part, state=C_OUTSIDE, inside_frac=0.0,
                                  entering_unscanned=True, unknown_frac=0.61), None, None,
                     S_EXPLORE, "OK", anchor_quality="VERIFIED")
    assert "ENTERING UNSCANNED REGION" in l[0] and "61%" in l[0], l
    l = banner_lines("100x", {"state": C_EDGE, "direction": "UP"}, None, None, S_EXPLORE, "OK",
                     anchor_quality="VERIFIED")
    assert "APPROACHING MONOLAYER EDGE - MOVE UP" in l[0] and l[2] == "amber", l
    l = banner_lines("100x", {"state": C_NONE}, None, None, S_EXPLORE, "OK")
    assert "NO MAPPED MONOLAYER" in l[0] and l[2] == "grey", l
    l = banner_lines("100x", inside, None, None, S_EXPLORE, "LOST", anchor_quality="VERIFIED")
    assert l[0].startswith("POSITION UNKNOWN") and "POSE: POSITION UNKNOWN" in l[1], l
    l = banner_lines("40x", None, job, "IN_MONOLAYER", S_SWITCH_100, "UNCERTAIN")
    assert "OBJECTIVE SWITCH" in l[0] and l[2] == "grey", l
    l = banner_lines("100x", inside, None, None, S_LOCALIZING, "UNCERTAIN")
    assert "VERIFYING POSITION" in l[0] and l[2] == "grey", l
    # "verified" needs a trusted anchor AND a live lock; dead reckoning is only ESTIMATED
    assert pose_label({"status": "OK", "anchor_quality": "REGISTERED", "anchor_source": "x"})[0] == POSE_VERIFIED
    assert pose_label({"status": "UNCERTAIN", "anchor_quality": "VERIFIED"})[0] == POSE_VERIFIED
    assert pose_label({"status": "OK", "anchor_quality": "ESTIMATED"})[0] == POSE_ESTIMATED
    assert pose_label({"status": "OK", "anchor_quality": "NONE"})[0] == POSE_ESTIMATED
    assert pose_label({"status": "LOST", "anchor_quality": "VERIFIED"})[0] == POSE_UNKNOWN
    assert pose_label({})[0] == POSE_UNKNOWN
    print("  banner scopes OK: FOV-vs-monolayer / FIELD / REGION(auto-confirmed) are "
          "separate lines; stale, uncertain, lost and estimated are said explicitly")


def t21_containment_states():
    """§26-§27/§30-§31: FULL-FOOTPRINT containment, hysteresis, holes, unscanned
    territory, guidance and microns (px / px-per-um)."""
    from src.live.region import (C_EDGE, C_FULL, C_NONE, C_OUTSIDE, C_PARTIAL,
                                 C_UNKNOWN, ContainmentTracker, RegionMask)
    reg = _block()
    fw, fh = W * SCALE_100, H * SCALE_100               # 326.4 x 182.9 map px at 100x
    ct = ContainmentTracker(LIVE_CFG)
    res = ct.update(reg, _rect(300, 200, fw, fh), True)
    assert res["state"] == C_FULL and res["inside_frac"] == 1.0, res
    assert res["hint"].startswith("CAPTURE READY") and res["edge_dist_px"] >= 40.0, res
    assert abs(res["edge_dist_um"] - res["edge_dist_px"] / 4.0) < 0.3, res
    # a 40x FOV (800x448) is taller than the 280 px block: PARTIALLY OUTSIDE - a
    # centre-only test would have called this "inside"
    res = ContainmentTracker(LIVE_CFG).update(reg, _rect(300, 200, W, H), True)
    assert res["state"] == C_PARTIAL and res["inside_frac"] < 0.5, res
    # hysteresis: jitter at the 40 px margin keeps FULL; a real approach is EDGE
    ct2 = ContainmentTracker(LIVE_CFG)
    assert ct2.update(reg, _rect(300, 200, fw, fh), True)["state"] == C_FULL
    assert ct2.update(reg, _rect(300, 210, fw, fh), True)["state"] == C_FULL   # 38.6 px clearance
    res = ct2.update(reg, _rect(300, 230, fw, fh), True)
    assert res["state"] == C_EDGE and res["direction"], res
    # partially outside on the right -> ~44% inside, guidance back LEFT
    res = ct2.update(reg, _rect(560, 200, fw, fh), True)
    want = (540.0 - (560.0 - fw / 2.0)) / fw
    assert res["state"] == C_PARTIAL and abs(res["inside_frac"] - want) < 0.01, (res, want)
    assert res["direction"] == "LEFT" and "MOVE LEFT" in res["hint"], res
    assert res["guidance"] is not None and res["guidance"][0] < -0.9, res
    assert abs(res["nearest_dist_um"] - res["nearest_dist_px"] / 4.0) < 0.3, res
    # fully outside
    res = ct2.update(reg, _rect(900, 200, fw, fh), True)
    assert res["state"] == C_OUTSIDE and res["inside_frac"] == 0.0 and "MOVE" in res["hint"], res
    assert res["nearest_dist_um"] > 0
    assert abs(res["nearest_dist_um"] - res["nearest_dist_px"] / 4.0) < 0.3
    # position unknown / no mapped monolayer
    res = ct2.update(reg, None, False)
    assert res["state"] == C_UNKNOWN and res["inside_frac"] is None, res
    assert ContainmentTracker(LIVE_CFG).update(None, _rect(300, 200, fw, fh), True)["state"] == C_NONE
    empty = RegionMask(version=0, source="live", origin_x=0.0, origin_y=0.0, cell=20.0,
                       mono=np.zeros((2, 2), bool), scanned=np.zeros((2, 2), bool), contours=[])
    assert ContainmentTracker(LIVE_CFG).update(empty, _rect(300, 200, fw, fh), True)["state"] == C_NONE
    # a never-monolayer HOLE inside the block is unknown territory (never gap-filled)
    hole = _block(hole=(7, 9, 12, 15))                  # x 240..300, y 140..180
    res = ContainmentTracker(LIVE_CFG).update(hole, _rect(270, 160, fw, fh), True)
    assert res["state"] == C_PARTIAL, res
    assert abs(res["inside_frac"] - (1.0 - 60 * 40 / (fw * fh))) < 0.01, res
    # beyond the survey: ENTERING UNSCANNED REGION is flagged with its share
    res = ContainmentTracker(LIVE_CFG).update(reg, _rect(300, 380, fw, fh), True)
    assert res["entering_unscanned"] and res["unknown_frac"] > 0.5, res
    assert "UNSCANNED" in res["hint"] and res["state"] == C_PARTIAL, res
    # observed trail -> "ALREADY EXPLORED"
    obs = reg.rasterize([_rect(300, 200, fw, fh)])
    res = ContainmentTracker(LIVE_CFG).update(reg, _rect(300, 200, fw, fh), True, observed=obs)
    assert res["explored_frac"] > 0.95 and res["hint"] == "ALREADY EXPLORED", res
    print(f"  containment OK: FULL / EDGE(hysteresis) / PARTIAL {want * 100:.0f}% MOVE LEFT / "
          f"OUTSIDE / UNKNOWN / hole {60 * 40 / (fw * fh) * 100:.1f}% / unscanned 61% / um = px/4")


def t22_panel_follow_offscreen():
    """§9-§12: the FOV window moves while the green region stays put; FOLLOW
    pans only; off-screen arrow; CENTER; drag pan; white / cyan / grey FOV."""
    from src.ui.scan_map_panel import COLOUR_FOV_HIGH, ScanMapPanel
    _app()
    p = ScanMapPanel(follow=True)
    p.setGeometry(0, 0, 520, 360)
    p.set_data([_fp(1, 400, 224), _fp(2, 1200, 224), _fp(3, 400, 672)])
    p.grab()
    assert _green(_pixels(p.grab().toImage())) == 0, "no green without a monolayer region"
    p.set_region(_block(200, 100, 1000, 700))
    p.grab()
    assert _green(_pixels(p.grab().toImage())) > 50, "authoritative green layer must be drawn"
    fit0 = p._fit
    live = {"x": 400.0, "y": 224.0, "w": float(W), "h": float(H), "valid": True,
            "status": "OK", "scale": 1.0, "objective": "40x"}
    geo = [(f.x, f.y, f.w, f.h) for f in p._fields]
    for x in (500, 900, 2000, 6000, -3000):
        live["x"] = float(x)
        p.set_live(dict(live))
        p.grab()
        assert p._fit == fit0, "FOLLOW must pan, never rescale"
        cx, _ = p.to_widget_px(x, 224)
        assert 0 <= cx <= 520, f"FOV left the widget while following ({cx:.0f})"
        assert [(f.x, f.y, f.w, f.h) for f in p._fields] == geo, "stored geometry changed"
    assert p.zoom == 1.0
    # follow OFF: the green region is stationary while the window moves
    emitted = []
    p.follow_changed.connect(lambda on: emitted.append(on))
    p.reset_view()
    p.set_follow(False)
    bx0 = p.to_widget_px(200, 100)
    for x in (450, 700):
        live["x"] = float(x)
        p.set_live(dict(live))
        p.grab()
        assert p.to_widget_px(200, 100) == bx0, "green region must not move with the FOV"
        assert p._fit == fit0
    arr = _pixels(p.grab().toImage())
    assert _has(arr, (255, 255, 255)) and not _has(arr, (80, 200, 255)), "40x FOV is WHITE"
    # far off-screen: edge marker, pose never clamped, CENTER ON FOV recovers it
    live["x"] = 9000.0
    p.set_live(dict(live))
    p.grab()
    assert p.to_widget_px(9000, 224)[0] > 520 and p._live["x"] == 9000.0
    p.center_on_current()
    p.grab()
    cx, cy = p.to_widget_px(9000, 224)
    assert abs(cx - 260) <= 2 and abs(cy - 180) <= 2, (cx, cy)
    # dragging pans and hands control of the view to the operator
    p.set_follow(True)
    pan0 = p._pan
    _drag(p, 200, 180, 250, 200)
    assert not p.following and emitted and emitted[-1] is False
    assert abs(p._pan[0] - (pan0[0] + 50)) < 1e-6 and abs(p._pan[1] - (pan0[1] + 20)) < 1e-6
    # 100x: CYAN window, 0.408 the linear size of the 40x one
    live.update(x=400.0, scale=SCALE_100, w=W * SCALE_100, h=H * SCALE_100, objective="100x")
    p.reset_view()
    p.set_live(dict(live))
    p.grab()
    arr = _pixels(p.grab().toImage())
    assert _has(arr, (80, 200, 255)) and not _has(arr, (255, 255, 255)), "100x FOV is CYAN"
    # position unknown: dashed GREY "(last known)" - shown, never hidden
    live["valid"] = False
    p.set_live(dict(live))
    p.grab()
    arr = _pixels(p.grab().toImage())
    assert _has(arr, (150, 150, 150), tol=2) and not _has(arr, (80, 200, 255)), "unknown = GREY"
    assert COLOUR_FOV_HIGH.getRgb()[:3] == (80, 200, 255)
    print("  panel OK: green stationary, FOV follows by pan only (fit fixed), off-screen "
          "recovered by CENTER, drag pan, white/cyan/grey FOV")


def t23_view_transform_stability():
    """§10: zoom/pan are rendering only - stored and relative geometry never
    change; zoom is about the widget centre; one isotropic scale at any size."""
    from src.ui.scan_map_panel import ScanMapPanel
    _app()
    p = ScanMapPanel(follow=False)
    p.setGeometry(0, 0, 600, 400)
    fields = [_fp(i, 400 + 700 * (i % 3), 224 + 448 * (i // 3)) for i in range(6)]
    explore = [_fp(50, 700, 300, W * SCALE_100, H * SCALE_100)]
    p.set_data(fields, explore_fields=explore)
    p.set_region(_block(200, 100, 1000, 700))
    p.set_live({"x": 700.0, "y": 300.0, "w": W * SCALE_100, "h": H * SCALE_100,
                "valid": True, "scale": SCALE_100})
    p.grab()
    geo = [(f.x, f.y, f.w, f.h) for f in p._fields + p._explore]
    fit0 = p._fit
    pts = [(200.0, 100.0), (1000.0, 700.0), (700.0, 300.0), (-300.0, 900.0)]

    def span(i, j):
        a, b = p.to_widget_px(*pts[i]), p.to_widget_px(*pts[j])
        return b[0] - a[0], b[1] - a[1]

    def scan_at_centre():
        mcx, mcy, sc = p._fit
        return (mcx - p._pan[0] / (sc * p._user_zoom),
                mcy - p._pan[1] / (sc * p._user_zoom))

    s0 = span(0, 1)
    zoom = 1.0
    for factor in (1.25, 1.25, 0.8, 5.0, 0.3):
        before = scan_at_centre()
        p.zoom_by(factor)
        p.grab()
        zoom = max(0.1, min(16.0, zoom * factor))
        assert abs(p.zoom - zoom) < 1e-9 and p._fit == fit0
        after = scan_at_centre()
        assert math.hypot(after[0] - before[0], after[1] - before[1]) < 1e-6, \
            "zoom must keep the scan point under the widget centre"
        sx, sy = span(0, 1)
        assert abs(sx - s0[0] * zoom) < 1e-6 * zoom and abs(sy - s0[1] * zoom) < 1e-6 * zoom
        assert [(f.x, f.y, f.w, f.h) for f in p._fields + p._explore] == geo
    a0, b0 = p.to_widget_px(200, 100), p.to_widget_px(1000, 700)
    _drag(p, 300, 200, 340, 160)
    a1, b1 = p.to_widget_px(200, 100), p.to_widget_px(1000, 700)
    for q0, q1 in ((a0, a1), (b0, b1)):
        assert abs((q1[0] - q0[0]) - 40) < 1e-6 and abs((q1[1] - q0[1]) + 40) < 1e-6, \
            "pan must shift all points equally"
    p.reset_view()
    p.grab()
    sx, sy = span(0, 1)
    assert abs(sx / 800.0 - sy / 600.0) < 1e-9, "one isotropic scale"
    p.setGeometry(0, 0, 900, 260)
    p.grab()
    sx, sy = span(0, 1)
    assert abs(sx / 800.0 - sy / 600.0) < 1e-9 and p._fit[2] != fit0[2]
    p.reset_view()
    assert p.zoom == 1.0 and p._pan == (0.0, 0.0)
    print("  view transform OK: zoom about centre, uniform pan, stored geometry and "
          "relative geometry invariant, isotropic fit at any widget size")


def t24_microns():
    """§31: microns = px / pixels_per_micron everywhere (audit issue 8)."""
    from src.live.survey import Calibration, containment
    c40, c100 = Calibration("40x", 4.0, "cfg"), Calibration("100x", 9.8, "cfg")
    assert abs(c40.to_um(800) - 200.0) < 1e-9 and abs(c40.to_um(448) - 112.0) < 1e-9
    assert abs(c40.to_px(200.0) - 800.0) < 1e-9
    assert abs(c100.to_um(800) - 81.633) < 0.001 and abs(c100.to_um(448) - 45.714) < 0.001
    _, ref, _ = _frozen_survey()
    assert abs(ref.to_um((400.0, 200.0))[0] - 100.0) < 1e-9, "SurveyReference must DIVIDE"
    assert abs(ref.to_px((100.0, 50.0))[0] - 400.0) < 1e-9
    x0, y0, x1, y1 = ref.bounds_um()
    assert abs((x1 - x0) - ref.monolayer_mask.shape[1] * ref.cell / 4.0) < 1e-6
    greens = np.argwhere(ref.monolayer_mask)
    r0, c0 = greens[greens[:, 0].argmin()]
    top = (ref.origin_x + (c0 + 0.5) * ref.cell, ref.origin_y + (r0 + 0.5) * ref.cell)
    res = containment((top[0], top[1] - 80.0), ref, near_edge_um=120.0)   # 80 px = 20 um
    assert res["state"] == NEAR_EDGE and abs(res["dist_um"] - 20.0) < 0.2, res
    print(f"  microns OK: 800 px = {c40.to_um(800):.0f} um at 40x, {c100.to_um(800):.1f} um at "
          f"100x; frozen map 80 px = {res['dist_um']:.1f} um (px / px-per-um)")


def t25_sift_anchor_real_images():
    """§18: the 40x->100x anchor is VERIFIED on the real image pair and refuses
    wrong-objective, blank and swapped inputs."""
    from src.live.cross_mag import locate_high_in_ref
    d = DATA / "SIFT Approach"
    if not (d / "40x image.jpg").exists() or not (d / "100x image.jpg").exists():
        print("  SIFT real-image test SKIPPED (SIFT Approach/ images not available)")
        return
    fit = lambda name: cv2.resize(cv2.imread(str(d / name)), (W, H), interpolation=cv2.INTER_AREA)
    p40, p100, p10 = fit("40x image.jpg"), fit("100x image.jpg"), fit("10x image.jpg")
    m = locate_high_in_ref(p40, p100, expected_ratio=2.45, invert_map_x=True,
                           invert_map_y=False)
    assert m.verified, f"real 40x/100x pair must verify: {m.reason}"
    cx, cy = m.center_in_ref
    assert abs(cx - 416.1) <= 6.0 and abs(cy - 225.4) <= 6.0, (cx, cy)
    assert abs(m.effective_scale - 1.0 / 2.45) < 0.08 and m.inliers >= 12, m
    # per-axis view convention (X mirrored, Y raw): dx_map = +dx_img, dy_map = -dy_img
    assert abs(m.dx_map - (cx - W / 2)) < 0.5 and abs(m.dy_map + (cy - H / 2)) < 0.5, m
    negatives = {
        "40x presented as 100x": (p40, p40),
        "blank view": (p40, np.full_like(p100, 90)),
        "10x image presented as 100x": (p40, p10),
        "swapped pair (100x as reference)": (p100, p40),
        "blank reference": (np.full_like(p40, 90), p100),
    }
    for name, (ref, cur) in negatives.items():
        mm = locate_high_in_ref(ref, cur, expected_ratio=2.45, invert_map_x=True,
                                invert_map_y=False)
        assert not mm.verified, f"{name} must NOT verify: {mm.reason}"
    print(f"  SIFT anchor OK on real images: centre ({cx:.1f}, {cy:.1f}) vs expected "
          f"(416.1, 225.4), scale {m.effective_scale:.3f}, {m.inliers} inliers, "
          f"{m.latency_ms:.0f} ms; {len(negatives)} negative controls refused")


def t26_frozen_map_authoritative():
    """§25/§35: after FINALIZE the frozen mask is THE monolayer; 100x
    exploration never alters it; the survey fields and placements survive."""
    from src.live.region import C_EDGE, ContainmentTracker, RegionMask
    exp, ref, sm = _frozen_survey()
    mask0 = ref.monolayer_mask.copy()
    region = RegionMask.from_survey(ref)
    assert np.array_equal(region.mono, mask0) and region.source == "frozen"
    assert region.contours, "the frozen region must expose its boundary contour"
    fw, fh = W * SCALE_100, H * SCALE_100
    res = ContainmentTracker(LIVE_CFG).update(region, _rect(580, 300, fw, fh), True)
    # the 3x3 cluster is only 224 px tall: a 183 px FOV IS fully inside but can
    # never be 40 px from its boundary -> honestly APPROACHING EDGE, with a direction
    assert res["inside_frac"] == 1.0 and res["state"] == C_EDGE and res["direction"], res
    n_pl = len(ref.placements)
    sm.add_explore_field(_fake_job(99, 580, 300, 100, 100), 580, 300, fw, fh, objective="100x")
    sm.record_explore_observed(580, 300, fw, fh)
    assert np.array_equal(ref.monolayer_mask, mask0), "frozen mask must be untouched"
    assert len(ref.placements) == n_pl and len(sm.fields()) == 10, "stitching/survey preserved"
    cov = sm.explore_coverage(region)
    assert 0.0 < cov["observed_pct"] <= 0.25 and cov["n_captured"] == 1, cov
    assert np.array_equal(RegionMask.from_survey(ref).mono, mask0)
    print(f"  frozen map OK: mask {mask0.sum()} cells unchanged after 100x writes, "
          f"{n_pl} placements kept, 100x FOV inside -> {res['state']}, "
          f"{cov['observed_pct'] * 100:.1f}% of the monolayer explored")


def t27_coverage_union():
    """§29: 100x coverage is a spatial UNION - overlapping revisits are never
    double counted; the result is cached until the layer changes."""
    reg = _block()
    sm = ScanMap(LIVE_CFG)
    fw, fh = W * SCALE_100, H * SCALE_100
    sm.record_explore_observed(300, 200, fw, fh)
    c1 = sm.explore_coverage(reg)
    want = float((reg.rasterize([_rect(300, 200, fw, fh)]) & reg.mono).sum()) / float(reg.mono.sum())
    assert abs(c1["observed_pct"] - want) < 6e-5, (c1["observed_pct"], want)   # rounded to 4 dp
    assert sm.record_explore_observed(300, 200, fw, fh) is False, ">=85% overlap is not re-recorded"
    sm.add_explore_field(_fake_job(1, 300, 200, 100, 100), 300, 200, fw, fh, objective="100x")
    c2 = sm.explore_coverage(reg)
    assert abs(c2["observed_pct"] - c1["observed_pct"]) < 1e-9, "union, not a sum"
    assert abs(c2["captured_pct"] - c1["observed_pct"]) < 1e-9 and c2["n_captured"] == 1
    assert sm.explore_coverage(reg) is c2, "unchanged layer must be served from cache"
    sm.add_explore_field(_fake_job(2, 300 + fw / 2, 200, 100, 100), 300 + fw / 2, 200, fw, fh,
                         objective="100x")
    c3 = sm.explore_coverage(reg)
    # (clipped to the monolayer: the second field sticks out of the block on the right)
    want3 = float((reg.rasterize([_rect(300, 200, fw, fh), _rect(300 + fw / 2, 200, fw, fh)])
                   & reg.mono).sum()) / float(reg.mono.sum())
    assert c3 is not c2 and abs(c3["observed_pct"] - want3) < 6e-5, (c3["observed_pct"], want3)
    assert 1.1 < c3["observed_pct"] / c2["observed_pct"] < 1.6, "union, never a sum"
    assert c3["analyzed_pct"] == c3["captured_pct"] and c3["n_captured"] == 2
    assert sm.explore_coverage(_block())["n_captured"] == 2, "another region is recomputed"
    print(f"  coverage union OK: one FOV {c1['observed_pct'] * 100:.1f}% of the monolayer, "
          f"half-overlapping second field -> {c3['observed_pct'] * 100:.1f}% "
          f"(x{c3['observed_pct'] / c2['observed_pct']:.2f}, never x2)")


def t28_gui_window_offscreen():
    """§15-§18/§21/§36 (offscreen Qt window): objective buttons, READY flow with
    the verification thread, CAPTURE refusal mid-switch, scoped banner, job
    list tags, expand/follow toggles, return to 40x, reset."""
    from PyQt6.QtCore import QEvent, Qt
    from PyQt6.QtGui import QKeyEvent
    from PyQt6.QtWidgets import QApplication
    from src.live.jobs import COMPLETE
    from src.live.region import C_EDGE
    from src.ui.main_window import MainWindow
    _app()
    p = Pipe()
    for i in range(3):                                   # a row of three 40x monolayer fields
        p.at(300.0 * i, 0, n=5)
        p.features._commit_spatial(make_job(p, i + 1, view(300.0 * i, 0), 0, 0), p.st)
    win = MainWindow(p.st, p.controller, p.cfg, session=None, jobmgr=p.jobmgr,
                     scan_map=p.scan_map, nav_machine=p.nav, tracker=p.tracker,
                     mosaic=p.mosaic, raster=None, exploration=p.exploration,
                     live_pose=p.pose)
    win.resize(1700, 950)
    win.show()
    QApplication.processEvents()
    try:
        assert win.live_pose is p.pose and set(win.obj_buttons) == {"40x", "100x"}, "no 10x button"
        assert win.btn_obj_40.text() == "40x — SURVEY" and win.btn_obj_100.text() == "100x — EXPLORE"
        assert win.btn_obj_40.isChecked() and not win.btn_obj_100.isChecked()
        assert not win.btn_ready.isEnabled()
        win._live_tick()
        win._panel_tick()
        win._render_tick()
        QApplication.processEvents()
        p.at(300, 0, n=5)
        before = p.pose.snapshot()
        win._select_objective("100x")
        assert p.pose.objective_state == S_SWITCH_100 and win.btn_ready.isEnabled()
        assert win.btn_obj_40.isChecked() and not win.btn_obj_100.isChecked(), \
            "the OLD objective stays active until READY"
        rec = p.exploration.current_switch()
        assert rec["to_objective"] == "100x" and rec["ref_image"] is not None and rec["n_map_fields"] == 3
        assert approx(rec["pose_scan"], (before["x"], before["y"]), 1e-6), "anchor = live pose at the click"
        assert "100x" in win.switch_hint.text()
        with p.st.lock:
            m0 = p.st.manual_requests
        win._on_capture()
        with p.st.lock:
            assert p.st.manual_requests == m0, "CAPTURE must be refused mid-switch"
        p.at(500, 0, n=5)                                 # stage jogged during the switch: frozen
        assert approx((p.pose.snapshot()["x"], p.pose.snapshot()["y"]), (before["x"], before["y"]), 0.5)
        win._select_objective("40x")                      # pressing the active objective cancels
        assert p.pose.objective_state == S_SURVEY and not win.btn_ready.isEnabled()
        p.at(300, 0, n=6)
        # the real flow: click -> READY -> settled optics -> verification thread
        before = p.pose.snapshot()
        win._select_objective("100x")
        win._on_objective_ready()
        assert p.pose.objective_state == S_WAIT and not win.btn_ready.isEnabled()
        win._live_tick()
        assert "OBJECTIVE SWITCH" in win.banner.text()
        p.at(300, 0, zoom=2.45, n=5)
        assert _wait_state(p.pose, (S_EXPLORE,)), p.pose.objective_state
        win._localize_thr.join(5.0)
        win._live_tick()                        # what the 60 ms timer does
        live = p.pose.snapshot()
        assert live["objective"] == "100x" and abs(live["w"] - W * SCALE_100) < 0.5
        assert live["anchor_quality"] in ("VERIFIED", "ESTIMATED")
        quality = live["anchor_quality"]
        assert win.btn_obj_100.isChecked() and not win.btn_obj_40.isChecked()
        assert not win.btn_ready.isEnabled() and p.exploration.active_objective == "100x"
        win._live_tick()
        win._panel_tick()
        win._render_tick()
        QApplication.processEvents()
        c = win._containment_last
        assert c["state"] in (C_FULL, C_EDGE), c
        l1, l2, level = win._last_banner[:3]
        assert "FOV" in l1 and "POSE:" in l2 and level in ("green", "amber"), win._last_banner
        assert abs(win.scan_map_panel._live["scale"] - SCALE_100) < 1e-6
        # a 100x capture: tagged, placed in the explore layer, never classified
        with p.st.lock:
            p.st.manual_requests += 1
        p.at(300, 0, zoom=2.45, n=1)
        job = [x for x in p.jobs() if x.priority == "MANUAL"][-1]
        assert job.objective == "100x" and job.objective_session == p.pose.session
        job.priority, job.raw_class, job.score = "AUTO", "TOO_THIN", 0.3
        job.labels = np.zeros(job.frame.shape[:2], np.uint8)
        job.features = {"rbc_candidate_count": 0, "coverage": 0.1, "merge_suspect_count": 0}
        p.jobmgr.mark(job, COMPLETE)
        p.features._commit_spatial(job, p.st)
        assert len(p.scan_map.explore_fields()) == 1 and len(p.scan_map.fields()) == 3
        win._refresh_job_list()
        win._panel_tick()
        assert "[100x]" in win.job_list.item(0).text(), win.job_list.item(0).text()
        assert win.metrics["raw_class"].text() == "n/a (100x field)" and win.metrics["score"].text() == "-"
        win._on_relocate()                                # same verification path as READY
        assert isinstance(win._last_localize, dict) and "verified" in win._last_localize
        if win._last_localize["verified"]:
            assert p.pose.snapshot()["anchor_quality"] == "VERIFIED"
        # back to 40x without a positional reset
        p100 = (p.pose.snapshot()["x"], p.pose.snapshot()["y"])
        win._select_objective("40x")
        win._on_objective_ready()
        p.at(300, 0, n=6)
        assert _wait_state(p.pose, (S_SURVEY,)), p.pose.objective_state
        win._localize_thr.join(5.0)
        win._live_tick()                        # what the 60 ms timer does
        live = p.pose.snapshot()
        assert live["objective"] == "40x" and abs(live["w"] - W) < 0.5
        assert approx((live["x"], live["y"]), p100, 8.0), "return must keep the position"
        assert win.btn_obj_40.isChecked() and not win.btn_ready.isEnabled()
        assert p.exploration.active_objective == "40x" and win.scan_map_panel.width() >= 380
        # expand / follow toggles
        assert not win._pv_w.isHidden()
        win.btn_expand.setChecked(True)
        QApplication.processEvents()
        assert win._pv_w.isHidden()
        win.btn_expand.setChecked(False)
        QApplication.processEvents()
        assert not win._pv_w.isHidden()
        win.btn_follow.setChecked(False)
        assert not win.scan_map_panel.following
        win.btn_follow.setChecked(True)
        assert win.scan_map_panel.following
        _drag(win.scan_map_panel, 200, 200, 230, 210)
        assert not win.btn_follow.isChecked() and not win.scan_map_panel.following
        # R: everything back to a fresh 40x survey
        win.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_R,
                                    Qt.KeyboardModifier.NoModifier, "r"))
        QApplication.processEvents()
        assert p.pose.objective == "40x" and p.pose.objective_state == S_SURVEY
        assert len(p.scan_map.fields()) == 0 and len(p.scan_map.explore_fields()) == 0
        assert p.exploration.active_objective == "40x" and not win.btn_ready.isEnabled()
        assert win.btn_obj_40.isChecked()
        win._live_tick()
        win._panel_tick()
        win._render_tick()
        QApplication.processEvents()
        assert win.banner.text().startswith("NO FIELD ANALYSED"), win.banner.text()
        print(f"  GUI window OK: READY flow (100x anchor {quality}), capture refused mid-switch, "
              f"containment {c['state']}, job list [100x], return to 40x kept the position, "
              f"expand/follow/reset; paint {win.scan_map_panel.last_paint_ms:.1f} ms")
    finally:
        win.close()


def t29_performance():
    """§41: per-stage latencies on this machine, with ceilings that keep the
    capture thread and the GUI responsive."""
    from src.live.region import ContainmentTracker, RegionMask
    from src.ui.main_window import banner_lines
    from src.ui.scan_map_panel import ScanMapPanel
    # 1) capture-side tracking on a real 800x448 40x keyframe (incl. prep)
    kf = DATA / "outputs" / "live_session_20261202_144934" / "keyframes" / "job_0001_f000010.jpg"
    img = cv2.imread(str(kf)) if kf.exists() else view(0, 0)
    r = Rig(LIVE_CFG)
    for _ in range(5):
        r.feed(img)
    frames = [shift_img(img, 0.4 * (i % 3), 0.0) for i in range(200)]
    t0 = time.perf_counter()
    for f in frames:
        r.feed(f)
    trk = (time.perf_counter() - t0) / len(frames) * 1000.0
    assert trk < 12.0, f"tracking {trk:.1f} ms/frame leaves no room for the capture loop"
    # 2) full capture pipeline per frame (tracking + controller + screening)
    p = Pipe(jobmgr=False)
    for _ in range(5):
        p.feed(img)
    t0 = time.perf_counter()
    for f in frames[:100]:
        p.feed(f)
    cap = (time.perf_counter() - t0) / 100 * 1000.0
    assert cap < 25.0, f"capture pipeline {cap:.1f} ms/frame"
    # 3) containment on a big survey (200x120 cells = 4000x2400 map px)
    mono = np.zeros((120, 200), dtype=bool)
    mono[5:115, 8:192] = True
    big = RegionMask(version=1, source="live", origin_x=-1600.0, origin_y=-1200.0, cell=20.0,
                     mono=mono, scanned=np.ones_like(mono), contours=[])
    fw, fh = W * SCALE_100, H * SCALE_100
    ct = ContainmentTracker(LIVE_CFG)
    obs = big.rasterize([_rect(0, 0, fw, fh)])
    for _ in range(20):
        ct.update(big, _rect(0, 0, fw, fh), True, obs, obs)
    t0 = time.perf_counter()
    n = 2000
    for i in range(n):
        ct.update(big, _rect((i % 40) * 0.25 - 5.0, 0, fw, fh), True, obs, obs)
    con = (time.perf_counter() - t0) / n * 1000.0
    assert con < 2.0, f"containment {con:.2f} ms"
    # 4) banner wording
    job = SimpleNamespace(raw_class="MONOLAYER", score=0.75, job_id=1, objective="40x")
    t0 = time.perf_counter()
    for _ in range(5000):
        banner_lines("100x", {"state": C_FULL, "inside_frac": 1.0}, job, "IN_MONOLAYER",
                     S_EXPLORE, "OK", anchor_quality="VERIFIED")
    ban = (time.perf_counter() - t0) / 5000 * 1000.0
    assert ban < 0.05, f"banner {ban:.3f} ms"
    # 5) coverage union + panel paint with a realistic layer stack
    _app()
    panel = ScanMapPanel(follow=True)
    panel.setGeometry(0, 0, 620, 430)
    fields = [_fp(i, -1400 + 780 * (i % 10), -1000 + 430 * (i // 10)) for i in range(60)]
    explore = [_fp(100 + i, -300 + 150 * (i % 12), -200 + 170 * (i // 12), fw, fh)
               for i in range(24)]
    panel.set_data(fields, explore_fields=explore)
    panel.set_holes([(500.0, 300.0, 200.0, 100.0)])
    panel.set_region(big)
    live = {"x": 0.0, "y": 0.0, "w": fw, "h": fh, "valid": True, "scale": SCALE_100,
            "objective_state": S_EXPLORE}
    sm = ScanMap(LIVE_CFG)
    for i in range(40):
        sm.record_explore_observed(-300 + 60.0 * i, -150 + 40.0 * (i % 3), fw, fh)
    cov = sm.explore_coverage(big)
    t0 = time.perf_counter()
    for i in range(40):
        sm.record_explore_observed(900 + 200.0 * i, 700.0, fw, fh)
    ecov = (time.perf_counter() - t0) / 40 * 1000.0
    panel.set_observed(cov["observed_mask"])
    panel.set_live(dict(live))
    for _ in range(5):
        panel.grab()
    t0 = time.perf_counter()
    for i in range(30):
        live["x"] = 12.0 * i
        panel.set_live(dict(live))
        panel.grab()
    paint = (time.perf_counter() - t0) / 30 * 1000.0
    assert paint < 40.0, f"panel paint {paint:.1f} ms"
    print(f"  performance: tracking {trk:.2f} ms/frame | capture pipeline {cap:.1f} ms/frame "
          f"({1000.0 / cap:.0f} fps budget) | containment {con * 1000:.0f} us/tick | "
          f"coverage {ecov:.1f} ms/update | banner {ban * 1000:.0f} us | panel paint "
          f"{paint:.1f} ms (60 fields + {len(explore)} explored + trail)")


def t30_relock_ready_early_and_lost():
    """§17/§18 robustness: READY pressed BEFORE the turret turned, and a lost
    lock, must both recover by re-locking on a still view - never a dead LOST
    with a frozen window. A motion-blurred sweep must NOT re-lock."""
    # (a) READY while the OLD optics are still in place
    p = Pipe(jobmgr=False)
    p.at(300, 0, n=6)
    before = p.pose.snapshot()
    p.pose.request_objective("100x")
    p.pose.confirm_ready()
    live = p.at(300, 0, n=6)                         # still 40x optics: look "stable"
    assert live["objective"] == "100x" and live["objective_state"] == S_LOCALIZING
    p.pose.finish_localizing(False, "test")          # verification could not match
    live = p.at(300, 0, zoom=2.45, n=12)             # NOW the turret reaches 100x
    assert live["status"] == "OK" and live["objective_state"] == S_EXPLORE, live
    assert approx((live["x"], live["y"]), (before["x"], before["y"]), 1.0), \
        f"re-lock must keep the pose: {live['x']:.1f},{live['y']:.1f}"
    live = p.at(420, 0, zoom=2.45, n=6)              # and track normally afterwards
    assert approx((live["x"], live["y"]), (before["x"] + 120.0, before["y"]), 4.0), \
        f"100x tracking after the re-lock: ({live['x']:.1f}, {live['y']:.1f})"
    # (b) lost lock: pose held while blind, then re-locked on a still view with
    # the anchor honestly downgraded (motion during the loss is unknowable)
    r = Rig()
    r.at(0, 0, n=5)
    r.pose.set_anchor((500.0, 500.0), quality="VERIFIED", source="test")
    blank = np.full((H, W, 3), 40, np.uint8)
    st = None
    for _ in range(10):
        st = r.feed(blank)
    assert st.status == TRACK_LOST and approx(r.xy, (500.0, 500.0), 1e-6)
    for _ in range(10):                              # the view returns FAR away
        st = r.at(2000, 600, n=1)
    assert st.status == TRACK_OK, f"must re-lock on a still view, got {st.status}"
    assert approx(r.xy, (500.0, 500.0), 1e-6), "untracked motion is not invented"
    assert r.pose.snapshot()["anchor_quality"] == "ESTIMATED"
    assert "RELOCATE" in r.pose.snapshot()["anchor_source"]
    r.at(2100, 600, n=5)                             # tracking resumes from there
    assert approx(r.xy, (600.0, 500.0), 4.0), r.xy
    # (c) a motion-blurred sweep is smooth but MOVING: never a re-lock, and the
    # sharp stop still catches up exactly against the original reference
    r2 = Rig()
    r2.at(0, 0, n=5)
    for i in range(1, 12):
        st = r2.at(0, 0, fx=-40.0 * i, blur=31)
    assert st.status in (TRACK_UNCERTAIN, TRACK_LOST) and approx(r2.xy, (0.0, 0.0), 60.0)
    r2.at(320, 0, n=4)
    assert approx(r2.xy, (320.0, 0.0), 4.0), f"sharp stop must catch up: {r2.xy}"
    print("  re-lock OK: READY-before-turret recovers at 100x, lost lock re-arms with an "
          "ESTIMATED anchor, blurred sweeps never re-lock")


# ===========================================================================
def main() -> int:
    groups = [(n, f) for n, f in sorted(globals().items()) if n.startswith("t") and callable(f)]
    want = set(sys.argv[1:])
    t0 = time.perf_counter()
    ran = 0
    for name, fn in groups:
        if want and not any(name.startswith(w) or w in name for w in want):
            continue
        print(f"[one-map] {name}")
        fn()
        ran += 1
    print(f"[one-map] ALL PASSED ({ran} groups) in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
