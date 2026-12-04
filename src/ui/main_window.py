"""FYP live-perception GUI (PyQt6) - ONE map for both objectives.

Layout (one-map repair, 2026-12-03):
    +--------------------------------------------------+------------------------------+
    |  microscope viewport (live feed + overlays)      | LIVE ANALYSIS  |  SCAN MAP   |
    |                                                  | (collapsible)  |  (grows)    |
    +--------------------------------------------------+------------------------------+
    |  banner line 1: FOV vs mapped monolayer (100x) / REGION auto-confirmed (40x)   |
    |  banner line 2: FIELD result  |  POSE quality (100x) / FOV vs map (40x)        |
    +---------------------------------------------------------------------------------+
    | status: capture fps | motion | cellpose | last field | age                       |
    +---------------------------------------------------------------------------------+

The Qt thread NEVER runs Cellpose: a 33 ms timer composites the newest camera
frame with the cached result layers; a 60 ms timer updates the live FOV, the
containment and the banner; a 250 ms timer refreshes the analysis panel. All
cross-thread data flows through SharedState (poll, no signals).

Objective flow (spec §15-§18): the operator presses "100x - EXPLORE" (the map
FREEZES translation and keeps the old scale), turns the turret and focuses,
then presses "OBJECTIVE READY": the tracker waits for settled optics, adopts
the parcentric estimate and a background thread verifies the position against
trusted imagery (SIFT inside the saved 40x frame, else the frozen mosaic).
Nothing is ever presented as verified before that.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QMainWindow, QPushButton, QScrollArea,
    QSplitter, QVBoxLayout, QWidget,
)

from src.live.controller import LiveFieldController
from src.live.live_pose import (
    S_EXPLORE, S_LOCALIZING, S_SURVEY, S_WAIT, SWITCHING_STATES,
)
from src.live.region import (
    C_EDGE, C_FULL, C_NONE, C_OUTSIDE, C_PARTIAL, C_UNKNOWN,
    ContainmentTracker, RegionMask,
)
from src.live.survey import localize_after_switch, verify_pose
from src.ui.scan_map_panel import ScanMapPanel
from src.ui.rendering import (
    CLASS_COLOURS_BGR,
    draw_class_border,
    draw_live_hud,
    draw_stale_watermark,
    draw_valid_roi,
)
from src.ui.state import SharedState

logger = logging.getLogger(__name__)

_GREEN = (80, 220, 80)
_GREY = (150, 150, 150)
_QT_COLORS = {
    "TOO_THICK": "#d32f2f",
    "MONOLAYER": "#2e7d32",
    "TOO_THIN": "#1565c0",
    "UNCERTAIN": "#ef6c00",
    "STALE": "#9e9e9e",
}

# objectives that never get a button (spec §43: no 10x work)
EXCLUDED_OBJECTIVES = ("10x",)

# banner levels -> (background, border)
BANNER_GREEN, BANNER_AMBER, BANNER_RED, BANNER_GREY = "green", "amber", "red", "grey"
BANNER_STYLE = {
    BANNER_GREEN: ("#14532d", "#22c55e"),
    BANNER_AMBER: ("#7a4a08", "#f59e0b"),
    BANNER_RED: ("#7f1d1d", "#b91c1c"),
    BANNER_GREY: ("#374151", "#6b7280"),
}
POSE_VERIFIED, POSE_ESTIMATED, POSE_UNKNOWN = (
    "TRACKING VERIFIED", "ESTIMATED POSITION", "POSITION UNKNOWN")

# REGION scope (spec §33 concept 3): the hysteresis machine over fresh
# reference-objective AUTO results - only meaningful once a field exists
_NAV_TEXT = {
    "IN_MONOLAYER": ("✓ CURRENTLY IN MONOLAYER (REGION, auto-confirmed)", BANNER_GREEN),
    "ENTERING_MONOLAYER": ("ENTERING MONOLAYER ... (REGION)", BANNER_AMBER),
    "LEAVING_MONOLAYER": ("⚠ LEAVING MONOLAYER (REGION)", BANNER_AMBER),
    "OUTSIDE_MONOLAYER": ("OUTSIDE MONOLAYER (REGION)", BANNER_RED),
}
_STATE_TEXT = {
    "SURVEY_40X": "40x survey",
    "EXPLORING_100X": "100x explore",
    "LOCALIZING": "verifying position",
    "WAITING_FOR_STABLE_OPTICS": "waiting for stable optics",
    "SWITCHING_TO_100X": "switching to 100x - press OBJECTIVE READY when focused",
    "SWITCHING_TO_40X": "switching to 40x - press OBJECTIVE READY when focused",
}


def _np_to_qimage(frame_bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return img.copy()  # detach from the numpy buffer


def pose_label(live: Optional[Dict]) -> Tuple[str, str]:
    """(TRACKING VERIFIED | ESTIMATED POSITION | POSITION UNKNOWN, source).

    Spec §18: "verified" needs a trusted anchor (registered field,
    relocalization or SIFT/switch verification) AND live tracking that has
    not lost lock. Dead-reckoned poses are ESTIMATED, never dressed up."""
    if not live:
        return POSE_UNKNOWN, ""
    if live.get("status") == "LOST":
        return POSE_UNKNOWN, str(live.get("anchor_source") or "tracking lost")
    quality = str(live.get("anchor_quality") or "NONE")
    source = str(live.get("anchor_source") or "")
    if quality in ("VERIFIED", "REGISTERED"):
        return POSE_VERIFIED, source
    return POSE_ESTIMATED, source or "dead reckoning"


def _fov_headline(c: Dict, state: Optional[str]) -> Tuple[str, str]:
    """Scope 1 (spec §33): where the whole FOV is, relative to the mapped
    monolayer. Directions/distance come from the full-footprint geometry."""
    if state in (None, C_UNKNOWN):
        return "POSITION UNKNOWN - no verified location on the map", BANNER_GREY
    if state == C_NONE:
        return "NO MAPPED MONOLAYER YET - survey at the reference objective first", BANNER_GREY
    inside = c.get("inside_frac")
    dist = c.get("nearest_dist_um")
    direction = c.get("direction") or ""
    move = (f" - MOVE {direction}" if direction else "") + \
        (f" {dist:.0f} um" if (dist is not None and direction) else "")
    if state == C_FULL:
        return ("✓ FOV FULLY INSIDE MAPPED MONOLAYER"
                + (" - ALREADY EXPLORED" if c.get("hint") == "ALREADY EXPLORED"
                   else " - CAPTURE READY"), BANNER_GREEN)
    if state == C_EDGE:
        return ("⚠ FOV APPROACHING MONOLAYER EDGE" + move, BANNER_AMBER)
    unscanned = ""
    if c.get("entering_unscanned"):
        pct = c.get("unknown_frac")
        unscanned = (f" ({pct * 100:.0f}% of the FOV never scanned)"
                     if pct is not None else " (UNSCANNED REGION)")
    if state == C_PARTIAL:
        frac = f" - {inside * 100:.0f}% inside" if inside is not None else ""
        return ("⚠ FOV PARTIALLY OUTSIDE MONOLAYER" + frac + unscanned + move,
                BANNER_AMBER)
    if state == C_OUTSIDE and c.get("entering_unscanned"):
        return "⚠ ENTERING UNSCANNED REGION" + unscanned + move, BANNER_AMBER
    if state == C_OUTSIDE:
        return "✗ FOV OUTSIDE MAPPED MONOLAYER" + move, BANNER_RED
    return "POSITION UNKNOWN", BANNER_GREY


def _field_text(result, high: bool, objective: str, stale: bool) -> str:
    """Scope 2 (spec §33): what the classifier said about the last FIELD."""
    if result is None:
        return "none analysed yet"
    job_id = getattr(result, "job_id", "?")
    if getattr(result, "raw_class", None) is None or getattr(result, "score", None) is None:
        return f"job #{job_id} analysing ..."
    if high:
        return (f"{objective} capture job #{job_id} - not classified "
                "(reference-objective thresholds)")
    txt = f"{result.raw_class} score {result.score:.2f} - job #{job_id}"
    return txt + (" [STALE - moved since]" if stale else "")


def _fov_brief(c: Dict, state: Optional[str]) -> str:
    """Short FOV-vs-map phrase for the 40x second line."""
    if state in (None, C_UNKNOWN):
        return "unknown"
    if state == C_NONE:
        return "no mapped monolayer yet"
    inside = c.get("inside_frac")
    if inside is None:
        return "-"
    return f"{inside * 100:.0f}% of the FOV inside mapped monolayer"


def banner_lines(objective, containment, result, nav, switch_state, track_status,
                 reference="40x", stale=False, anchor_quality="") -> List:
    """The navigation banner as THREE scoped statements (spec §33), so a
    stale field can never contradict the live geometry again:

      line 1  FOV position vs mapped monolayer (100x) / REGION auto-confirmed
              state machine over fresh results (40x)  + tracking flags
      line 2  FIELD: last analysed field   |   POSE quality (100x) or FOV vs
              map (40x)
      level   green | amber | red | grey

    Pure function (no Qt) so the wording is unit-tested directly."""
    objective = str(objective or reference)
    reference = str(reference)
    high = objective != reference
    c = containment or {}
    state = c.get("state")
    if switch_state in SWITCHING_STATES + (S_WAIT,):
        target = ""
        line1 = "OBJECTIVE SWITCH IN PROGRESS - press OBJECTIVE READY once focused"
        line2 = ("tracking frozen: no position is accumulated across the "
                 "objective transition (spec §17)")
        return [line1, line2, BANNER_GREY]
    lost = track_status == "LOST" or state == C_UNKNOWN
    uncertain = track_status == "UNCERTAIN" and not lost
    estimated = high and not lost and anchor_quality not in ("VERIFIED", "REGISTERED")
    flags = ("  [POSITION UNCERTAIN]" if uncertain else "") + \
            ("  [TRACKING LOST]" if lost else "") + \
            ("  [ESTIMATED POSITION]" if estimated else "")

    if high:
        if lost:
            line1, level = ("POSITION UNKNOWN on the map - tracking lost", BANNER_GREY)
        elif switch_state == S_LOCALIZING:
            line1, level = ("VERIFYING POSITION against the trusted map ...", BANNER_GREY)
        else:
            line1, level = _fov_headline(c, state)
        line1 += flags
        if lost:
            label = POSE_UNKNOWN
        elif anchor_quality in ("VERIFIED", "REGISTERED"):
            label = POSE_VERIFIED
        else:
            label = POSE_ESTIMATED
        line2 = ("FIELD: " + _field_text(result, True, objective, stale)
                 + "  |  POSE: " + label)
        return [line1, line2, level]

    if result is None:
        line1, level = ("NO FIELD ANALYSED YET - survey at the reference objective",
                        BANNER_GREY)
    else:
        line1, level = _NAV_TEXT.get(str(nav), _NAV_TEXT["OUTSIDE_MONOLAYER"])
        if stale:
            line1 = line1.replace("✓ ", "") + " - last field STALE, awaiting a fresh one"
            level = BANNER_AMBER if level == BANNER_GREEN else level
    if lost:
        line1, level = "POSITION UNKNOWN on the map - tracking lost", BANNER_GREY
    line1 += flags
    line2 = ("FIELD: " + _field_text(result, False, objective, stale)
             + "  |  FOV vs map: " + _fov_brief(c, state))
    return [line1, line2, level]


def _objective_button_style(active: bool, pending: bool = False) -> str:
    base = "font-size:14px; font-weight:bold; padding:6px 10px;"
    if active:
        return base + "background:#2e7d32; color:white; border:2px solid #22c55e;"
    if pending:
        return base + "background:#92400e; color:white; border:2px dashed #f59e0b;"
    return base + "background:#333333; color:#dddddd; border:1px solid #555555;"


class _Viewport(QLabel):
    """Live view that scales its frame DOWN to the available space, so a
    large camera format never dictates the window size (rendering only - the
    analysis always sees the native frame)."""

    def __init__(self) -> None:
        super().__init__("waiting for source ...")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background:#0a0a0a; border:1px solid #333;")
        self._pixmap: Optional[QPixmap] = None
        self._shown: Optional[QPixmap] = None
        self._shown_key = None

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt naming)
        return QSize(960, 540)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt naming)
        return QSize(480, 270)

    def show_frame(self, pm: QPixmap) -> None:
        self._pixmap = pm
        self.setText("")
        self.update()

    def show_message(self, text: str) -> None:
        self._pixmap = None
        self.setText(text)
        self.update()

    def paintEvent(self, ev):  # noqa: N802 (Qt naming)
        pm = self._pixmap
        if pm is None or pm.isNull():
            super().paintEvent(ev)
            return
        w, h = max(1, self.width() - 4), max(1, self.height() - 4)
        if pm.width() > w or pm.height() > h:
            key = (pm.cacheKey(), w, h)
            if key != self._shown_key:
                self._shown = pm.scaled(
                    w, h, Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation)
                self._shown_key = key
            pm = self._shown
        p = QPainter(self)
        p.drawPixmap((self.width() - pm.width()) // 2,
                     (self.height() - pm.height()) // 2, pm)
        p.end()


class MainWindow(QMainWindow):
    def __init__(self, state: SharedState, controller: LiveFieldController,
                 cfg: Dict, session=None, view_only: bool = False, jobmgr=None,
                 scan_map=None, nav_machine=None, tracker=None, mosaic=None,
                 raster=None, exploration=None, live_pose=None):
        super().__init__()
        self.state = state
        self.controller = controller
        self.cfg = cfg
        self.session = session
        self.jobmgr = jobmgr
        self.scan_map = scan_map
        self.nav_machine = nav_machine
        self.tracker = tracker
        self.mosaic = mosaic
        self.raster = raster
        self.exploration = exploration   # frozen survey + exploration bookkeeping
        self.live_pose = live_pose       # LivePoseTracker: THE live map pose
        self.view_only = view_only
        self._reference = str(
            live_pose.reference if live_pose is not None
            else cfg.get("survey", {}).get("reference_objective", "40x"))
        self._containment = ContainmentTracker(cfg)
        self._containment_last: Optional[Dict] = None
        self._last_localize: Optional[Dict] = None
        self._obj_sig = None
        self._refused_seen = 0
        self._fov: Optional[Tuple[float, float]] = None
        self.ui_fps = 0.0
        self._ui_frames = 0
        self._ui_fps_t = time.perf_counter()
        self._selected_job_id: Optional[int] = None   # job viewer selection
        self._latest = {"snap": None, "stale": False, "age": None, "frame": None}
        self._region_frozen: Optional[RegionMask] = None
        self._explore_cov: Optional[Dict] = None
        self._last_banner: Optional[tuple] = None
        self._banner_level: Optional[str] = None
        self._localize_thr: Optional[threading.Thread] = None

        self.setWindowTitle("AI-Guided Microscope Navigation - live perception")
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        self.resize(min(1800, (avail.width() - 40) if avail else 1800),
                    min(1000, (avail.height() - 60) if avail else 1000))

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        self._split = split

        # ---- left column: controls + viewport + banner -------------------
        left_w = QWidget()
        left = QVBoxLayout(left_w)
        left.setContentsMargins(0, 0, 4, 0)
        controls = QHBoxLayout()
        self.btn_capture = QPushButton("  CAPTURE & ANALYZE  ")
        self.btn_capture.setStyleSheet(
            "background:#2e7d32; color:white; font-size:14px; font-weight:bold;"
            "padding:8px 18px; border:1px solid #1b5e20;"
        )
        self.btn_capture.setToolTip("Capture the current microscope field and "
                                    "analyze it in the background (camera stays live)")
        self.btn_capture.clicked.connect(self._on_capture)
        controls.addWidget(self.btn_capture)

        self.btn_auto = QPushButton("Auto Analyze: ON")
        self.btn_auto.setStyleSheet("padding:8px 12px;")
        self.btn_auto.setToolTip("Automatic field detection (motion-based). "
                                 "OFF = analyze only manual captures; the map "
                                 "and tracking keep running either way.")
        self.btn_auto.clicked.connect(self._on_toggle_auto)
        controls.addWidget(self.btn_auto)

        self.btn_live = QPushButton("● LIVE")
        self.btn_live.setStyleSheet("padding:8px 12px;")
        self.btn_live.setToolTip("Return the viewport to the live feed")
        self.btn_live.clicked.connect(self._on_view_live)
        controls.addWidget(self.btn_live)

        self.btn_snapshot = QPushButton("SAVE SNAPSHOT")
        self.btn_snapshot.setStyleSheet("padding:8px 12px;")
        self.btn_snapshot.setToolTip("Save the current frame WITHOUT Cellpose")
        self.btn_snapshot.clicked.connect(self._on_snapshot)
        controls.addWidget(self.btn_snapshot)

        self.btn_sweep = QPushButton("START NEW SWEEP")
        self.btn_sweep.setStyleSheet("padding:8px 12px;")
        self.btn_sweep.setToolTip(
            "Begin a new sweep trajectory on the SAME slide map. If a completed "
            "job is selected in the list, the new sweep is anchored to that "
            "field's location (position the microscope there first).")
        self.btn_sweep.clicked.connect(self._on_new_sweep)
        controls.addWidget(self.btn_sweep)
        controls.addStretch(1)
        left.addLayout(controls)

        self.viewport = _Viewport()
        left.addWidget(self.viewport, stretch=1)

        # navigation banner: THREE scoped statements (spec §33) - worded by the
        # pure banner_lines() so it is unit-tested without Qt
        banner_w = QFrame()
        bl = QVBoxLayout(banner_w)
        bl.setContentsMargins(8, 5, 8, 5)
        bl.setSpacing(0)
        self.banner = QLabel("WAITING FOR CAMERA")
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet("color:#ffffff; font-size:18px; font-weight:bold;")
        self.banner_sub = QLabel("")
        self.banner_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner_sub.setWordWrap(True)
        self.banner_sub.setStyleSheet("color:#e5e7eb; font-size:12px;")
        bl.addWidget(self.banner)
        bl.addWidget(self.banner_sub)
        self._banner_widget = banner_w
        self._apply_banner_style(BANNER_GREY)
        left.addWidget(banner_w)
        split.addWidget(left_w)

        # ---- analysis panel (scrollable; widens the map via the splitter) --
        panel = QWidget()
        panel.setStyleSheet("background:#111111;")
        cols = QHBoxLayout(panel)
        cols.setContentsMargins(4, 4, 4, 4)
        pv = QVBoxLayout()      # LEFT column: live analysis + metrics + jobs
        pv_w = QWidget()
        pv_w.setLayout(pv)
        cols.addWidget(pv_w, stretch=1)
        pvr = QVBoxLayout()     # RIGHT column: scan map + objective block
        pvr_w = QWidget()
        pvr_w.setLayout(pvr)
        cols.addWidget(pvr_w, stretch=2)
        self._pv_w = pv_w
        title = QLabel("LIVE ANALYSIS")
        title.setStyleSheet("color:#ececec; font-size:15px; font-weight:bold; padding:4px;")
        pv.addWidget(title)
        self.view_label = QLabel("VIEWING: LIVE")
        self.view_label.setStyleSheet(
            "color:#4fc3f7; font-size:13px; font-weight:bold; padding:2px 4px;")
        pv.addWidget(self.view_label)
        self.status_top = QLabel("")
        self.status_top.setStyleSheet("color:#bdbdbd; font-size:12px; padding:2px;")
        pv.addWidget(self.status_top)
        self.status_top.setWordWrap(True)

        self.metrics: Dict[str, QLabel] = {}
        grid = QGridLayout()
        grid.setVerticalSpacing(2)
        row = 0
        for key, label in [
            ("cellpose_instances", "Cellpose instances"),
            ("rbc_candidates", "RBC candidates"),
            ("valid_region_rbc", "Valid-region RBCs"),
            ("border_cells", "Border cells"),
            ("merge_suspects", "Merge suspects"),
            ("rbc_density", "RBC density (/Mpx)"),
            ("coverage", "Coverage"),
            ("normalized_nn", "NN distance (norm)"),
            ("contact", "Crowding / contact"),
            ("neighbors", "Close neighbours"),
            ("degree", "Mean graph degree"),
            ("cluster", "Largest cluster"),
            ("uniformity", "Uniformity (density CV)"),
            ("score", "Monolayer Score (exp.)"),
            ("smoothed", "Smoothed score"),
            ("raw_class", "Raw class"),
            ("smoothed_class", "Smoothed class"),
            ("age", "Result age"),
            ("meta", "Field / mode"),
        ]:
            name = QLabel(label)
            name.setStyleSheet("color:#9e9e9e; font-size:12px;")
            val = QLabel("-")
            val.setStyleSheet("color:#ececec; font-size:13px; font-weight:bold;")
            val.setObjectName(f"val_{key}")
            self.metrics[key] = val
            grid.addWidget(name, row, 0)
            grid.addWidget(val, row, 1)
            row += 1
        pv.addLayout(grid)

        pv.addWidget(QLabel(""))
        jobs_title = QLabel("ANALYSIS JOBS  (click a completed job to inspect it)")
        jobs_title.setStyleSheet("color:#9e9e9e; font-size:12px;")
        pv.addWidget(jobs_title)
        self.job_list = QListWidget()
        self.job_list.setFixedHeight(180)
        self.job_list.setStyleSheet(
            "background:#0d0d0d; color:#d6d6d6; font-size:12px; border:1px solid #333;")
        self.job_list.itemClicked.connect(self._on_job_selected)
        pv.addWidget(self.job_list)
        pv.addStretch(1)

        # ---- scan map + view controls (spec §9-§11) -----------------------
        self.scan_map_panel = ScanMapPanel(
            follow=bool((cfg.get("explore", {}) or {}).get("follow_default", True)))
        self.scan_map_panel.setStyleSheet("border:1px solid #333;")
        self.scan_map_panel.setMinimumHeight(300)
        map_row = QHBoxLayout()
        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_out.setFixedWidth(30)
        self.btn_zoom_out.setToolTip("Zoom the map out (rendering only)")
        self.btn_zoom_out.clicked.connect(lambda: self.scan_map_panel.zoom_by(0.8))
        map_row.addWidget(self.btn_zoom_out)
        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setFixedWidth(30)
        self.btn_zoom_in.setToolTip("Zoom the map in (rendering only; mouse wheel works too)")
        self.btn_zoom_in.clicked.connect(lambda: self.scan_map_panel.zoom_by(1.25))
        map_row.addWidget(self.btn_zoom_in)
        self.btn_fit_view = QPushButton("Fit")
        self.btn_fit_view.setToolTip("Fit the whole map - reset zoom/pan, does NOT "
                                     "delete scan history")
        self.btn_fit_view.clicked.connect(lambda: self.scan_map_panel.reset_view())
        map_row.addWidget(self.btn_fit_view)
        self.btn_follow = QPushButton("Follow")
        self.btn_follow.setCheckable(True)
        self.btn_follow.setChecked(self.scan_map_panel.following)
        self.btn_follow.setToolTip(
            "Follow Current Position: keep the live FOV in view by panning the map "
            "(the map is never rescaled by movement). Drag the map to pan yourself.")
        self.btn_follow.toggled.connect(self.scan_map_panel.set_follow)
        map_row.addWidget(self.btn_follow)
        self.btn_center = QPushButton("Center")
        self.btn_center.setToolTip("Center the map on the current FOV")
        self.btn_center.clicked.connect(lambda: self.scan_map_panel.center_on_current())
        map_row.addWidget(self.btn_center)
        self.btn_expand = QPushButton("⤢")
        self.btn_expand.setCheckable(True)
        self.btn_expand.setFixedWidth(30)
        self.btn_expand.setToolTip("Expand the scan map to the full panel width "
                                   "(hide the analysis column); drag the splitter "
                                   "to resize further")
        self.btn_expand.toggled.connect(self._on_toggle_expand)
        map_row.addWidget(self.btn_expand)
        map_row.addStretch(1)
        pvr.addLayout(map_row)
        self.scan_map_panel.follow_changed.connect(self.btn_follow.setChecked)
        pvr.addWidget(self.scan_map_panel, stretch=1)

        self.hint = QLabel(
            "keys: SPACE pause | A analyze now | D ids | O outlines | "
            "L live/detailed | S save frame | R reset | G record | "
            "M/T/N/U label | Q quit  ·  map: wheel zoom, drag pan"
        )
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#757575; font-size:11px;")
        pvr.addWidget(self.hint)

        # ---- objective block (spec §15-§17): ONE map, two buttons ----------
        obj_title = QLabel("OBJECTIVE  (one map - the view box follows the stage)")
        obj_title.setStyleSheet("color:#ce93d8; font-size:12px; font-weight:bold;")
        pvr.addWidget(obj_title)
        obj_btn_row = QHBoxLayout()
        self.obj_buttons: Dict[str, QPushButton] = {}
        names = list(live_pose.scales) if live_pose is not None else sorted(
            (self.exploration.objectives() if self.exploration is not None
             else (cfg.get("survey", {}).get("objectives") or {})))
        for name in names:
            name = str(name)
            if name in EXCLUDED_OBJECTIVES:
                continue
            high = name != self._reference
            btn = QPushButton(f"{name} — {'EXPLORE' if high else 'SURVEY'}")
            btn.setCheckable(True)
            btn.setMinimumHeight(40)
            btn.setStyleSheet(_objective_button_style(not high))
            btn.setToolTip(
                "Exploration objective: the view box on the map shrinks to "
                "camera x 0.408 linear (≈41% of the 40x frame); capture inside "
                "the green monolayer" if high else
                "Survey objective: scan and mark the monolayer block")
            btn.clicked.connect(lambda _=False, n=name: self._select_objective(n))
            self.obj_buttons[name] = btn
            obj_btn_row.addWidget(btn)
        self.btn_obj_40 = self.obj_buttons.get(self._reference)
        high_names = [n for n in self.obj_buttons if n != self._reference]
        self.btn_obj_100 = self.obj_buttons.get(high_names[0]) if high_names else None
        pvr.addLayout(obj_btn_row)

        ready_row = QHBoxLayout()
        self.btn_ready = QPushButton("✓ OBJECTIVE READY")
        self.btn_ready.setMinimumHeight(36)
        self.btn_ready.setEnabled(False)
        self.btn_ready.setStyleSheet(
            "font-size:14px; font-weight:bold; padding:4px 10px;"
            "background:#92400e; color:white; border:2px solid #f59e0b;")
        self.btn_ready.setToolTip(
            "Press AFTER turning the turret and focusing: the map then waits for "
            "the optics to settle and verifies the position against the trusted "
            "map (TRACKING VERIFIED) - or honestly reports an ESTIMATED position")
        self.btn_ready.clicked.connect(self._on_objective_ready)
        ready_row.addWidget(self.btn_ready)
        pvr.addLayout(ready_row)
        self.switch_hint = QLabel("")
        self.switch_hint.setStyleSheet("color:#f59e0b; font-size:11px;")
        self.switch_hint.setWordWrap(True)
        pvr.addWidget(self.switch_hint)

        self.exp_cal = QLabel("calibration: -")
        self.exp_cal.setStyleSheet("color:#b39ddb; font-size:11px;")
        self.exp_cal.setWordWrap(True)
        pvr.addWidget(self.exp_cal)

        self.exp_status = QLabel("tracking: -")
        self.exp_status.setStyleSheet("color:#ececec; font-size:12px;")
        self.exp_status.setWordWrap(True)
        pvr.addWidget(self.exp_status)

        self.btn_finalize = QPushButton("FINALIZE SURVEY MAP")
        self.btn_finalize.setStyleSheet("padding:6px 10px;")
        self.btn_finalize.setToolTip(
            "Freeze the current low-mag survey as the reference: writes the "
            "RGB mosaic, coverage, monolayer mask, transforms and calibration "
            "to survey_final/ - revisits then work against this frozen map")
        self.btn_finalize.clicked.connect(self._on_finalize_survey)
        pvr.addWidget(self.btn_finalize)

        self.exp_survey_status = QLabel("survey: NOT FINALIZED")
        self.exp_survey_status.setStyleSheet("color:#9e9e9e; font-size:11px;")
        self.exp_survey_status.setWordWrap(True)
        pvr.addWidget(self.exp_survey_status)

        self.exp_nav = QLabel("FOV: -")
        self.exp_nav.setStyleSheet("color:#ececec; font-size:12px; font-weight:bold;")
        self.exp_nav.setWordWrap(True)
        pvr.addWidget(self.exp_nav)

        rev_row = QHBoxLayout()
        self.exp_mode = QComboBox()
        self.exp_mode.addItems(["grid", "top_confidence", "centroid"])
        rev_row.addWidget(self.exp_mode)
        self.btn_generate = QPushButton("GENERATE")
        self.btn_generate.setStyleSheet("padding:6px 8px;")
        self.btn_generate.setToolTip(
            "Generate revisit points INSIDE the mapped monolayer (spec §6)")
        self.btn_generate.clicked.connect(self._on_generate_revisit)
        rev_row.addWidget(self.btn_generate)
        self.btn_goto = QPushButton("GO TO NEXT")
        self.btn_goto.setStyleSheet("padding:6px 8px;")
        self.btn_goto.setToolTip("Mark the next revisit point as the target")
        self.btn_goto.clicked.connect(self._on_goto_next)
        rev_row.addWidget(self.btn_goto)
        pvr.addLayout(rev_row)

        self.btn_relocate = QPushButton("RELOCATE HERE  (verify position)")
        self.btn_relocate.setStyleSheet("padding:6px 8px;")
        self.btn_relocate.setToolTip(
            "Re-register the CURRENT field against trusted imagery (frozen mosaic "
            "/ saved 40x frame / recent survey fields) and re-base the live pose - "
            "never assume mechanical centering (§7)")
        self.btn_relocate.clicked.connect(self._on_relocate)
        pvr.addWidget(self.btn_relocate)

        self.exp_points = QListWidget()
        self.exp_points.setFixedHeight(84)
        self.exp_points.setStyleSheet(
            "background:#0d0d0d; color:#e1bee7; font-size:11px; border:1px solid #333;")
        self.exp_points.itemClicked.connect(self._on_revisit_selected)
        pvr.addWidget(self.exp_points)
        pvr.addStretch(1)

        # LOCK the natural size (2026-12-02): on short windows the scroll
        # area still resized the panel below its content height and the
        # metrics grid collapsed into overlapping rows. With an explicit
        # minimum the scroll area MUST scroll instead of compressing.
        panel.setMinimumHeight(panel.sizeHint().height())
        panel.setMinimumWidth(900)        # a genuinely larger map (spec §9)

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(928)
        scroll.setMaximumWidth(1900)
        scroll.setStyleSheet("QScrollArea{border:none; background:#111111;}")
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        split.addWidget(scroll)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([900, 950])
        root.addWidget(split)

        self.setCentralWidget(central)
        self.statusBar().showMessage("starting ...")

        self._render_timer = QTimer(self)
        self._render_timer.timeout.connect(self._render_tick)
        self._render_timer.start(33)
        self._live_timer = QTimer(self)
        self._live_timer.timeout.connect(self._live_tick)
        self._live_timer.start(60)
        self._panel_timer = QTimer(self)
        self._panel_timer.timeout.connect(self._panel_tick)
        self._panel_timer.start(250)
        self._sync_objective_buttons(None)

    # ------------------------------------------------------------------
    # manual capture workflow (Phase G1/G3/G9)
    def _on_capture(self):
        if self.live_pose is not None and self.live_pose.is_switching():
            self.statusBar().showMessage(
                "CAPTURE refused: objective switch in progress - press OBJECTIVE "
                "READY first", 4000)
            return
        with self.state.lock:
            self.state.manual_requests += 1
        self.statusBar().showMessage("CAPTURE requested - job queued, camera stays live", 2000)

    def _on_toggle_auto(self):
        with self.state.lock:
            self.state.auto_analysis_enabled = not self.state.auto_analysis_enabled
            on = self.state.auto_analysis_enabled
        self.btn_auto.setText(f"Auto Analyze: {'ON' if on else 'OFF'}")
        self.statusBar().showMessage(
            "AUTO analysis enabled" if on else
            "AUTO analysis OFF - Cellpose runs only on CAPTURE & ANALYZE (map and "
            "tracking keep running)", 3000)

    def _on_view_live(self):
        self._selected_job_id = None
        with self.state.lock:
            self.state.view_job_id = None

    def _on_snapshot(self):
        with self.state.lock:
            self.state.snapshot_requests += 1
        self.statusBar().showMessage("snapshot will be saved (no Cellpose)", 2000)

    def _on_toggle_expand(self, on: bool) -> None:
        """⤢: hide/show the analysis column so the map gets the full panel."""
        self._pv_w.setVisible(not on)
        total = sum(self._split.sizes()) or 1850
        if on:
            self._split.setSizes([int(total * 0.40), int(total * 0.60)])
        else:
            self._split.setSizes([int(total * 0.55), int(total * 0.45)])

    def _on_new_sweep(self):
        """Phase 6/12: begin a new sweep row, keeping the same slide map.

        Anchored to the selected completed job when one is chosen (the
        operator declares the microscope is at that field's location): the
        live pose is re-based on that trusted field's position. The raster
        navigator alternates the row direction (boustrophedon)."""
        if self.scan_map is None:
            return
        if self.live_pose is not None and self.live_pose.is_switching():
            self.statusBar().showMessage(
                "START NEW SWEEP refused: objective switch in progress", 4000)
            return
        raster_dir = None
        if self.raster is not None:
            raster_dir = self.raster.start_sweep()["direction"]
        job = self._selected_completed_job()
        anchor = job.job_id if job is not None else None
        live = self.state.live_pose_snapshot()
        net_x, net_y = ((float(live["x"]), float(live["y"])) if live.get("x") is not None
                        else self.state.current_net())
        sweep = self.scan_map.start_sweep(time.perf_counter(), net_x, net_y,
                                          anchor_job_id=anchor,
                                          row_direction=raster_dir)
        if sweep is not None:
            if anchor is not None and self.live_pose is not None:
                # ONE origin (spec §7): the trusted field's pose is where the
                # stage is now - the map keeps every movement measured since
                self.live_pose.set_anchor((sweep["start_x"], sweep["start_y"]),
                                          quality="VERIFIED",
                                          source=f"sweep anchor job #{anchor}")
            self.statusBar().showMessage(
                f"sweep #{sweep['sweep_id']} ({raster_dir}) started at map "
                f"({sweep['start_x']:.0f}, {sweep['start_y']:.0f})"
                + (f", anchored to job #{anchor}" if anchor else ""),
                4000)

    def _on_job_selected(self, item):
        job_id = item.data(Qt.ItemDataRole.UserRole)
        if job_id is not None:
            self._selected_job_id = job_id
            with self.state.lock:
                self.state.view_job_id = job_id

    def _selected_completed_job(self):
        if self._selected_job_id is None or self.jobmgr is None:
            return None
        return self.jobmgr.get_completed(self._selected_job_id)

    def _is_high_job(self, job) -> bool:
        """A job captured at a non-reference objective (untagged = reference)."""
        return (getattr(job, "objective", "") or self._reference) != self._reference

    # ------------------------------------------------------------------
    # frozen survey / revisit (Phase 13)
    def _on_finalize_survey(self):
        if self.exploration is None or self.scan_map is None:
            return
        if not len(self.scan_map.fields()):
            self.statusBar().showMessage(
                "FINALIZE refused: survey map is empty - scan fields first", 4000)
            return
        from pathlib import Path
        out_dir = Path(self.state.session_dir or ".") / "survey_final"
        try:
            paths = self.exploration.finalize(
                self.scan_map, self.mosaic, out_dir,
                metadata={"session": self.state.session_dir,
                          "source": self.state.source_label})
        except ValueError as exc:
            self.statusBar().showMessage(f"FINALIZE failed: {exc}", 5000)
            return
        n = self.exploration.survey.monolayer_mask.sum() \
            if self.exploration.survey is not None else 0
        self.exp_survey_status.setText(
            f"survey: FROZEN -> {paths['survey_dir']} "
            f"({n} monolayer cells)")
        self.btn_finalize.setEnabled(False)
        self.statusBar().showMessage(
            "survey map FROZEN - switch objective and revisit the monolayer", 5000)

    def _update_cal_label(self):
        if self.exploration is None:
            return
        cal = self.exploration.active_cal()
        frame = self.state.frame_bgr
        fov = ""
        if frame is not None:
            fw, fh = frame.shape[1], frame.shape[0]
            # um = px / (px per um)  (spec §31)
            fov = f" | FOV {cal.to_um(fw):.0f}x{cal.to_um(fh):.0f} um"
        self.exp_cal.setText(
            f"calibration: {cal.pixels_per_micron:.3f} px/um "
            f"({cal.microns_per_pixel:.3f} um/px, {cal.source}){fov}")

    def _on_generate_revisit(self):
        if self.exploration is None:
            return
        if self.exploration.survey is None:
            self.statusBar().showMessage(
                "revisit needs a FINALIZED survey map", 4000)
            return
        count = int(self.cfg.get("survey", {}).get("revisit_count", 6))
        pts = self.exploration.generate_revisit(self.exp_mode.currentText(),
                                                count)
        self.exp_points.clear()
        for i, p in enumerate(pts):
            self.exp_points.addItem(
                f"#{i + 1}  ({p['x_um']:.0f}, {p['y_um']:.0f}) um  "
                f"conf {p['conf']:.2f}")
        self.scan_map_panel.set_revisit(pts,
                                        0 if pts else -1)
        self.statusBar().showMessage(
            f"{len(pts)} revisit point(s) generated ({self.exp_mode.currentText()})",
            4000)

    def _on_goto_next(self):
        if self.exploration is None:
            return
        t = self.exploration.advance_target()
        if t is None:
            self.statusBar().showMessage("no revisit points - GENERATE first", 4000)
            return
        self.exp_points.setCurrentRow(self.exploration.target_idx)
        self.scan_map_panel.set_revisit(self.exploration.revisit,
                                        self.exploration.target_idx)
        self.statusBar().showMessage(
            f"target #{self.exploration.target_idx + 1} at "
            f"({t['x_um']:.0f}, {t['y_um']:.0f}) um - move the stage there",
            6000)

    def _on_revisit_selected(self, item):
        if self.exploration is None:
            return
        idx = self.exp_points.row(item)
        t = self.exploration.set_target(idx)
        if t is not None:
            self.scan_map_panel.set_revisit(self.exploration.revisit, idx)
            self.statusBar().showMessage(
                f"target #{idx + 1} at ({t['x_um']:.0f}, {t['y_um']:.0f}) um", 4000)

    # ------------------------------------------------------------------
    # objective transitions (spec §15-§18)
    def _select_objective(self, name: str) -> None:
        """Objective button pressed. Saves the TRUSTED state (pose, frame,
        FOV, tracking quality), freezes translation until the operator
        confirms the new optics, and keeps the OLD objective/scale active
        until then. Pressing the active objective again cancels."""
        pose, exp = self.live_pose, self.exploration
        if pose is None or exp is None or name not in self.obj_buttons:
            return
        name = str(name)
        live = pose.snapshot()
        if live["objective"] == name and live["objective_state"] not in SWITCHING_STATES + (S_WAIT,):
            self.statusBar().showMessage(f"already at {name}", 2000)
            return
        if live["objective_state"] not in SWITCHING_STATES + (S_WAIT,):
            with self.state.lock:
                frame = (None if self.state.frame_bgr is None
                         else self.state.frame_bgr.copy())
            exp.record_switch(name, live, frame,
                              n_map_fields=len(self.scan_map.fields())
                              if self.scan_map is not None else 0)
        if pose.request_objective(name):
            if pose.objective_state in (S_SURVEY, S_EXPLORE):
                self.statusBar().showMessage(
                    f"objective switch cancelled - staying at {pose.objective}", 3000)
            else:
                self.statusBar().showMessage(
                    f"switching to {name}: translation frozen - turn the turret, "
                    f"focus, then press OBJECTIVE READY", 6000)
        self._sync_objective_buttons(pose.snapshot())

    def _sync_objective_buttons(self, live: Optional[Dict]) -> None:
        """Buttons + READY reflect the tracker's state (ONE authority)."""
        pose = self.live_pose
        if pose is None or not self.obj_buttons:
            return
        if live is None:
            live = pose.snapshot()
        active = str(live.get("objective") or pose.objective)
        state = str(live.get("objective_state") or pose.objective_state)
        target = live.get("target_objective")
        sig = (active, state, target)
        if sig == self._obj_sig:
            return
        self._obj_sig = sig
        for name, btn in self.obj_buttons.items():
            btn.setChecked(name == active)
            btn.setStyleSheet(_objective_button_style(
                name == active, bool(state in SWITCHING_STATES + (S_WAIT,)
                                     and name == target)))
        switching = state in SWITCHING_STATES
        self.btn_ready.setEnabled(switching)
        self.btn_ready.setStyleSheet(
            "font-size:14px; font-weight:bold; padding:4px 10px;"
            + ("background:#b45309; color:white; border:2px solid #fbbf24;"
               if switching else
               "background:#92400e; color:#bbbbbb; border:2px solid #f59e0b;"))
        if switching:
            self.switch_hint.setText(
                f"turret -> {target}, focus, then press OBJECTIVE READY  "
                f"(press {active} again to cancel)")
        elif state == S_WAIT:
            self.switch_hint.setText("waiting for the optics to settle ...")
        elif state == S_LOCALIZING:
            self.switch_hint.setText("verifying the position against the map ...")
        else:
            self.switch_hint.setText("")

    def _on_objective_ready(self) -> None:
        pose, exp = self.live_pose, self.exploration
        if pose is None or exp is None or not pose.confirm_ready():
            return
        self._sync_objective_buttons(pose.snapshot())
        self.statusBar().showMessage(
            "OBJECTIVE READY - waiting for stable optics, then verifying the "
            "position", 5000)
        self._localize_thr = threading.Thread(
            target=self._localize_thread, name="post-switch-localize", daemon=True)
        self._localize_thr.start()

    def _localize_thread(self) -> None:
        try:
            res = localize_after_switch(self.exploration, self.live_pose,
                                        self.tracker, self._latest_frame, self.cfg)
            if res is not None:
                self._last_localize = dict(res, t=time.time())
                logger.info("post-switch localization: %s", res)
        except Exception:  # noqa: BLE001 - report, never kill the app silently
            logger.exception("post-switch localization failed")
            self._last_localize = {"verified": False, "detail": "localization error",
                                   "latency_ms": None, "t": time.time()}

    def _latest_frame(self):
        """(frame, live_pose_snapshot) copied under the state lock."""
        with self.state.lock:
            frame = None if self.state.frame_bgr is None else self.state.frame_bgr.copy()
        if frame is None:
            return None
        return frame, self.state.live_pose_snapshot()

    def _on_relocate(self):
        """RELOCATE HERE: verify the current field's pose against trusted
        imagery (same code path as the post-switch verification)."""
        pose, exp = self.live_pose, self.exploration
        if pose is None or exp is None:
            return
        got = self._latest_frame()
        if got is None:
            self.statusBar().showMessage("relocate: no live frame", 4000)
            return
        if self.tracker is None and exp.survey is None:
            self.statusBar().showMessage(
                "relocate: nothing trusted to match against (no survey fields, "
                "no frozen map)", 5000)
            return
        frame, live = got
        res = verify_pose(exp, pose, self.tracker, frame, live)
        self._last_localize = dict(res, t=time.time())
        if res["verified"]:
            x, y = pose.live_pose()
            self.statusBar().showMessage(
                f"RELOCATED - TRACKING VERIFIED at map ({x:.0f}, {y:.0f}): "
                f"{res['detail']} ({res['latency_ms']:.0f} ms)", 6000)
        else:
            self.statusBar().showMessage(
                "RELOCATE FAILED - no pose assumed; position stays ESTIMATED "
                f"({res['detail']})", 6000)

    # ------------------------------------------------------------------
    # live tick: FOV, containment, banner (spec §26-§33)
    def _region(self):
        """THE authoritative monolayer region: the frozen survey when one
        exists, else the live trusted map. Same object feeds the green layer
        and the containment maths."""
        exp = self.exploration
        if exp is not None and exp.survey is not None:
            if self._region_frozen is None:
                self._region_frozen = RegionMask.from_survey(exp.survey)
            return self._region_frozen
        self._region_frozen = None
        if self.scan_map is not None:
            return self.scan_map.monolayer_region()
        return None

    def _live_tick(self) -> None:
        # the tracker itself is the authority (thread-safe snapshot): reading the
        # last FRAME's pose would lag a button press by up to one frame interval
        live = (self.live_pose.snapshot() if self.live_pose is not None
                else self.state.live_pose_snapshot())
        if not live:
            return
        exp, pose = self.exploration, self.live_pose
        self.scan_map_panel.set_live(live)
        self._sync_objective_buttons(live)
        if exp is not None and live.get("objective") \
                and exp.active_objective != live["objective"]:
            # the manager follows the ONE authority for the active objective
            exp.set_active_objective(live["objective"])
            self._update_cal_label()
        region = self._region()
        self.scan_map_panel.set_region(region)
        high = bool(live.get("objective")) and live["objective"] != self._reference
        observed = captured = None
        if (high and region is not None and not region.empty
                and self.scan_map is not None
                and live.get("objective_state") == S_EXPLORE):
            # 100x coverage layer (spec §29): observed trail as a spatial union
            if live.get("valid") and live.get("w"):
                self.scan_map.record_explore_observed(live["x"], live["y"],
                                                      live["w"], live["h"])
            cov = self.scan_map.explore_coverage(region)
            observed, captured = cov["observed_mask"], cov["captured_mask"]
            self._explore_cov = cov
        elif not high:
            self._explore_cov = None
        self.scan_map_panel.set_observed(observed)
        rect = None
        if live.get("w") and live.get("h"):
            rect = (live["x"] - live["w"] / 2.0, live["y"] - live["h"] / 2.0,
                    live["x"] + live["w"] / 2.0, live["y"] + live["h"] / 2.0)
        res = self._containment.update(region, rect, bool(live.get("valid")),
                                       observed, captured)
        self._containment_last = res
        self._update_nav_banner(live, res)
        self._update_exp_labels(live, res)
        refused = getattr(self.state, "refused_switch", 0)
        if refused != self._refused_seen:
            self._refused_seen = refused
            self.statusBar().showMessage(
                "capture refused: objective switch in progress - press OBJECTIVE "
                "READY first", 4000)

    def _result_stale(self, result, now: float, live: Optional[Dict]) -> bool:
        """Displacement/time staleness PLUS session isolation (spec §23): a
        result captured in another objective session or before a reset can
        never pass as the current field."""
        net_x, net_y = self.state.current_net()
        stale = result.is_stale(
            net_x, net_y, now,
            self.cfg.get("result_stale_displacement", 160.0),
            self.cfg.get("result_stale_seconds", 25.0))
        if not stale and live:
            if getattr(result, "objective_session", 0):
                stale = (result.objective_session != live.get("session")
                         or getattr(result, "pose_generation", 0) != live.get("generation"))
        return stale

    def _update_nav_banner(self, live: Dict, containment: Optional[Dict]) -> None:
        with self.state.lock:
            result = self.state.result
            nav = self.state.nav_state
        if result is not None and getattr(result, "pose_generation", 0) \
                not in (0, live.get("generation")):
            result = None          # a result from before a reset backs no claim
        high = bool(live.get("objective")) and live["objective"] != self._reference
        stale = (self._result_stale(result, time.perf_counter(), live)
                 if result is not None else False)
        line1, line2, level = banner_lines(
            live.get("objective"), containment, result, nav,
            live.get("objective_state"), live.get("status"),
            reference=self._reference, stale=stale,
            anchor_quality=live.get("anchor_quality", ""))
        if line1 != self.banner.text():
            self.banner.setText(line1)
        if line2 != self.banner_sub.text():
            self.banner_sub.setText(line2)
        self._apply_banner_style(level)
        self._last_banner = (line1, line2, level, stale, high)

    def _apply_banner_style(self, level: str) -> None:
        if level == getattr(self, "_banner_level", None):
            return
        self._banner_level = level
        bg, border = BANNER_STYLE.get(level, BANNER_STYLE[BANNER_GREY])
        self._banner_widget.setStyleSheet(
            f"QFrame{{background:{bg}; border:2px solid {border};}}")

    def _update_exp_labels(self, live: Dict, res: Dict) -> None:
        if self.exploration is None:
            return
        self._update_cal_label()
        objective = str(live.get("objective") or self._reference)
        high = objective != self._reference
        label, source = pose_label(live)
        state = live.get("objective_state") or ""
        state_txt = _STATE_TEXT.get(state, "")
        tracking = f"tracking: {label}" + (f" ({source})" if source else "")
        if state_txt and state not in (S_SURVEY, S_EXPLORE):
            tracking += f" - {state_txt}"
        if live.get("w"):
            tracking += (f"\nFOV {live['w']:.0f}x{live['h']:.0f} map px "
                         f"({live.get('cam_w', 0):.0f}x{live.get('cam_h', 0):.0f} "
                         f"camera px x {float(live.get('scale', 1.0)):.3f})")
        loc = self._last_localize
        if loc is not None and high and loc.get("latency_ms") is not None:
            tracking += (f"\nlast verification: {'VERIFIED' if loc['verified'] else 'FAILED'}"
                         f" {loc['latency_ms']:.0f} ms")
        self.exp_status.setText(tracking)

        c_state = res.get("state")
        colour = {C_FULL: "#66bb6a", C_EDGE: "#ffa726", C_PARTIAL: "#ffa726",
                  C_OUTSIDE: "#ef5350"}.get(c_state, "#bdbdbd")
        if c_state == C_UNKNOWN:
            line = "FOV: POSITION UNKNOWN - RELOCATE HERE or capture a field"
        elif c_state == C_NONE:
            line = "FOV: no mapped monolayer on this map yet"
        else:
            inside = res.get("inside_frac")
            line = f"FOV: {c_state} - {inside * 100:.0f}% inside" if inside is not None \
                else f"FOV: {c_state}"
            if res.get("edge_dist_um") is not None:
                line += f" | {res['edge_dist_um']:.0f} um from edge"
            elif res.get("nearest_dist_um") is not None:
                line += f" | {res['nearest_dist_um']:.0f} um to monolayer"
            unknown = res.get("unknown_frac")
            if unknown is not None and unknown >= 0.05:
                line += f" | {unknown * 100:.0f}% unscanned"
            cov = getattr(self, "_explore_cov", None)
            if high and cov:
                line += (f" | monolayer explored {cov['observed_pct'] * 100:.0f}% "
                         f"(captured {cov['captured_pct'] * 100:.0f}%)")
            if res.get("hint"):
                line += f"\n{res['hint']}"
        self.exp_nav.setText(line)
        self.exp_nav.setStyleSheet(f"color:{colour}; font-size:12px; font-weight:bold;")

    # ------------------------------------------------------------------
    def _render_tick(self) -> None:
        snap = self.state.snapshot_display()
        self._ui_frames += 1
        now = time.perf_counter()
        if now - self._ui_fps_t >= 1.0:
            self.ui_fps = self._ui_frames / (now - self._ui_fps_t)
            self._ui_frames = 0
            self._ui_fps_t = now
        live = snap.get("live_pose") or {}

        # ---- job viewer: a selected completed job owns the viewport ------
        viewing_job = self._selected_completed_job()
        if viewing_job is not None and viewing_job.frame is not None:
            img = viewing_job.frame.copy()
            if snap["outlines_on"] and viewing_job.overlay_layer is not None:
                img = cv2.bitwise_or(img, viewing_job.overlay_layer)
                if snap["debug_ids"] and viewing_job.id_layer is not None:
                    img = cv2.bitwise_or(img, viewing_job.id_layer)
            colour = CLASS_COLOURS_BGR.get(viewing_job.raw_class, _GREY)
            frame = draw_class_border(img, colour, thickness=6)
            merges = (viewing_job.features or {}).get("merge_suspect_count", "?")
            occ = (viewing_job.features or {}).get("screen_occupancy")
            gross = (viewing_job.features or {}).get("screen_gross_thick", False)
            high_job = self._is_high_job(viewing_job)
            if high_job:
                cls_txt = (f"{viewing_job.objective} field - not classified "
                           "(reference thresholds)")
                colour = (200, 160, 255)
            else:
                cls_txt = (f"{viewing_job.raw_class} (screen)" if gross
                           else str(viewing_job.raw_class))
            occ_txt = f"   screen occ {occ * 100:.0f}%" if occ is not None else ""
            reg = getattr(viewing_job, "reg_state", "")
            reg_txt = (f"{reg.split('_')[-1]} via {viewing_job.reg_method} "
                       f"conf {viewing_job.reg_confidence:.2f}") if reg else ""
            lines = [
                (f"JOB #{viewing_job.job_id}  [{viewing_job.priority}"
                 + (f" · {viewing_job.objective}" if high_job else "") + "]", _GREY),
                (f"RESULT: {cls_txt}   score "
                 + ("n/a" if high_job or viewing_job.score is None
                    else f"{viewing_job.score:.2f}"), colour),
                (f"RBCs {(viewing_job.features or {}).get('rbc_candidate_count', '?')}"
                 f"   coverage {(viewing_job.features or {}).get('coverage', 0) * 100:.0f}%"
                 f"   merge suspects {merges}{occ_txt}", _GREY),
            ]
            if getattr(viewing_job, "drift_warning", False):
                lines.append(("!! POSE DRIFT WARNING - revisit disagrees with chained pose",
                              (60, 90, 250)))
            if getattr(viewing_job, "provisional", False):
                lines.append(("PROVISIONAL placement (cumulative fallback) - not in the "
                              "trusted map yet", (0, 170, 255)))
            if reg:
                lines.append((f"registration: {reg_txt}"
                              f"   map ({viewing_job.map_x:.0f}, {viewing_job.map_y:.0f})",
                              _GREY))
            if reg == "REGISTRATION_FAILED":
                lines.append(("REGISTRATION FAILED - return to the previous known "
                              "field and capture again", (60, 60, 240)))
            lines.append((f"press ● LIVE to return to the camera feed", _GREY))
            frame = draw_live_hud(frame, lines)
            self.viewport.show_frame(QPixmap.fromImage(_np_to_qimage(frame)))
            self._latest = {"snap": snap, "stale": False, "age": None, "frame": frame,
                            "job": viewing_job}
            return

        frame = snap["frame"]
        if frame is not None:
            self._fov = (frame.shape[1], frame.shape[0])
        if frame is None:
            if self.state.source_error:
                self.viewport.show_message(f"source error: {self.state.source_error}")
            return

        result = snap["result"]
        frame = frame.copy()

        # staleness evaluated against the CURRENT position (spec §16/§23)
        stale = False
        result_age = None
        if result is not None:
            stale = self._result_stale(result, now, live)
            result_age = now - result.t_capture
            # The overlay (cell boundaries + centroid dots) describes the
            # ANALYZED snapshot - once the result is STALE the microscope has
            # moved, so the contours no longer match what the camera sees and
            # must be cleared from the live view (watermark keeps the notice).
            if ((not stale) and snap["outlines_on"]
                    and result.overlay_layer is not None):
                frame = cv2.bitwise_or(frame, result.overlay_layer)
                if snap["debug_ids"] and result.id_layer is not None:
                    frame = cv2.bitwise_or(frame, result.id_layer)

        smoothed_class = result.smoothed_class if result else None
        high = bool(live.get("objective")) and live["objective"] != self._reference
        monolayer_now = (
            result is not None and not stale
            and result.smoothed_class == "MONOLAYER"
        )

        # valid ROI + class highlight (visual only - never logic, spec §33)
        roi_colour = _GREEN if monolayer_now else _GREY
        frame = draw_valid_roi(
            frame, self.cfg.get("valid_roi_margin", 0.10), roi_colour,
            thickness=2 if not monolayer_now else 4,
            fill_alpha=0.12 if monolayer_now else 0.0,
        )
        if monolayer_now:
            frame = draw_class_border(frame, _GREEN, thickness=8)
        if result is not None and stale:
            frame = draw_stale_watermark(frame)

        # HUD lines
        cp = snap["cellpose_state"]
        if cp == "PROCESSING":
            cp_txt = f"PROCESSING field f{snap['cellpose_field_idx']} ... ({now - snap['cellpose_started_t']:.0f}s)"
        else:
            cp_txt = cp
        lines = [
            (f"capture {snap['capture_fps']:.1f} fps | ui {self.ui_fps:.0f} fps", _GREY),
            (f"motion: {snap['motion_state']} | disp {snap['disp_px']:.0f} px/frame", _GREY),
            (f"fast screen: {snap['screen_result'] or '-'}", _GREY),
            (f"cellpose: {cp_txt}", (90, 170, 250) if cp == "PROCESSING" else _GREY),
        ]
        # ---- live map pose (spec §18) --------------------------------------
        if live:
            label, source = pose_label(live)
            if label == POSE_VERIFIED:
                p_colour = (80, 220, 130)
            elif label == POSE_ESTIMATED:
                p_colour = (250, 170, 60)
            else:
                p_colour = (80, 80, 240)
            state = live.get("objective_state") or ""
            state_txt = _STATE_TEXT.get(state, "")
            pose_txt = f"map pose: {label}"
            if state_txt and state not in (S_SURVEY, S_EXPLORE):
                pose_txt += f" - {state_txt}"
            elif source:
                pose_txt += f" ({source})"
            lines.append((pose_txt, p_colour))
        # ---- Phase 8/12: live movement guidance (coverage + raster) ----
        preview = getattr(self.state, "preview", {}) or {}
        if preview.get("raster_hint"):
            lines.append((f"RASTER: {preview['raster_hint']}", (170, 200, 250)))
        if preview.get("move_hint"):
            pv_state = preview.get("state", "")
            colour = ((80, 220, 130) if pv_state == "CAPTURE_READY"
                      else (250, 170, 60) if pv_state == "GAP_RISK"
                      else (90, 170, 250))
            lines.append((f"{preview['move_hint']}  |  scanned-overlap "
                          f"{preview.get('overlap_prev_pct', 0) * 100:.0f}%", colour))
        result_reg = snap.get("result")
        if result_reg is not None and getattr(result_reg, "reg_state", ""):
            reg_line = (f"registration: {result_reg.reg_state.split('_')[-1]} "
                        f"({result_reg.reg_method}, conf "
                        f"{result_reg.reg_confidence:.2f})")
            if getattr(result_reg, "drift_warning", False):
                reg_line += "  !! POSE DRIFT"
            lines.append((reg_line,
                          (80, 220, 130) if result_reg.reg_state in (
                              "REGISTRATION_GOOD", "LIVE_POSE")
                          else (90, 170, 250) if result_reg.reg_state in (
                              "REGISTRATION_WEAK", "LIVE_POSE_UNVERIFIED")
                          else (90, 90, 240)))
        if result is None:
            lines.append(("detailed analysis: waiting for first field ...", _GREY))
        elif high and not self._is_high_job(result):
            # a reference-objective result can never describe a 100x field
            lines.append((f"{live['objective']} field: not analysed yet (the last "
                          f"40x result does not apply here)", _GREY))
        elif stale:
            lines.append((f"last field ({result_age:.0f}s old): {result.raw_class} - STALE, awaiting analysis", (90, 90, 240)))
        elif high:
            lines.append((f"{live['objective']} capture #{result.job_id}: not classified "
                          f"(reference thresholds) | age {result_age:.1f}s", (200, 160, 255)))
        else:
            cls_txt = result.raw_class
            if result.smoothed_class and result.smoothed_class != result.raw_class:
                cls_txt += f" (smoothed {result.smoothed_class})"
            lines.append((f"verified field: {cls_txt} | score {result.score:.2f} | age {result_age:.1f}s",
                          CLASS_COLOURS_BGR.get(result.raw_class, _GREY)))
        if not snap["analysis_enabled"]:
            lines.append(("ANALYSIS PAUSED", (60, 160, 255)))
        frame = draw_live_hud(frame, lines)

        # ---- Phase 8: CAPTURE button guidance coloring ----------------
        prev = getattr(self.state, "preview", {}) or {}
        pv_state = prev.get("state", "")
        if pv_state:
            self._apply_capture_button_style(pv_state)

        self.viewport.show_frame(QPixmap.fromImage(_np_to_qimage(frame)))

        self._latest = {"snap": snap, "stale": stale, "age": result_age,
                        "frame": frame}

    # ------------------------------------------------------------------
    def _panel_tick(self) -> None:
        snap = self.state.snapshot_display()
        now = time.perf_counter()
        live = snap.get("live_pose") or {}

        # ---- explicit UI context (Phase 0): the panel shows exactly ONE
        # result object - the selected completed job when one is chosen,
        # otherwise the last valid live analysis. Never a mixture.
        viewing_job = self._selected_completed_job()
        selected_id = self._selected_job_id
        if viewing_job is not None:
            result = viewing_job
            context = f"VIEWING: JOB #{viewing_job.job_id}"
            stale = False            # a job's result belongs to its own snapshot
            age = now - viewing_job.t_capture
        elif snap["result"] is not None:
            result = snap["result"]
            context = "VIEWING: LIVE"
            stale = self._result_stale(result, now, live)
            age = now - result.t_capture
        else:
            result = None
            context = "VIEWING: LIVE"
            stale = False
            age = None

        if selected_id is not None and viewing_job is None:
            context += f"  (job #{selected_id} not finished - live shown)"
        self.view_label.setText(context)
        self.view_label.setStyleSheet(
            "color:#4fc3f7; font-size:13px; font-weight:bold; padding:2px 4px;"
            if viewing_job is None else
            "color:#ffb74d; font-size:13px; font-weight:bold; padding:2px 4px;")

        if result is None:
            for v in self.metrics.values():
                v.setText("-")
            self.status_top.setText("no detailed result yet")
        else:
            # defensive: a COMPLETE-marked job reaches the registry before its
            # result fields populate - never crash the tick on that window
            f = result.features or {}
            rows = result.rows or []
            border = sum(1 for x in rows
                         if x.get("rbc_candidate") and x.get("touches_border"))
            if result.raw_class is None or result.score is None:
                self._set("raw_class", "analyzing ...")
                self.metrics["raw_class"].setStyleSheet("color:#bdbdbd;")
                self._set("age", "-")
                self._set("meta",
                          f"job #{result.job_id} queued for registration/results")
            else:
                self._render_result_metrics(result, f, border, stale, age)

        cp = snap["cellpose_state"]
        cp_txt = ("PROCESSING previous field ..." if cp == "PROCESSING"
                  else "loading model ..." if cp == "LOADING_MODEL" else cp)

        # manual workflow status (Phase G1/G3)
        jobs_txt = ""
        if self.jobmgr is not None:
            stats = self.jobmgr.stats()
            jobs_txt = (f"jobs: {stats['total_jobs']} total | queue: "
                        f"manual {stats['waiting_manual']}, "
                        f"auto pending {1 if stats['waiting_auto'] else 0}")
            last_m = snap["last_manual"]
            if last_m is not None and last_m.raw_class:
                lbl = f" | human: {last_m.human_label}" if last_m.human_label else ""
                jobs_txt += (f"\nlatest capture: job #{last_m.job_id} "
                             f"{last_m.raw_class} score {last_m.score:.2f}{lbl}")

        if viewing_job is not None:
            scope = (f"all metrics belong to job #{viewing_job.job_id} "
                     f"(captured at frame {viewing_job.frame_idx}) - "
                     f"press \u25cf LIVE to return to the live analysis")
        elif stale:
            scope = ("live result is STALE - microscope has moved; "
                     "capture or wait for a new analysis")
        else:
            scope = "live result - metrics describe the current field"

        self.status_top.setText(
            f"{scope}\n"
            f"Cellpose: {cp_txt} | analyses: {snap['analysis_count']} | "
            f"superseded auto: {self.jobmgr.superseded_auto if self.jobmgr else 0}"
            + (f"\n{jobs_txt}" if jobs_txt else "")
        )
        self._apply_capture_button_style(
            (getattr(self.state, "preview", {}) or {}).get("state", ""))
        self._refresh_job_list()
        last_reg = snap.get("result")
        if last_reg is not None and getattr(last_reg, "reg_state", ""):
            reg_line = (f"registration: {last_reg.reg_state.split('_')[-1]} via "
                        f"{last_reg.reg_method} conf {last_reg.reg_confidence:.2f}"
                        + (" | !! POSE DRIFT" if getattr(last_reg, "drift_warning", False) else ""))
            self.status_top.setText(self.status_top.text() + "\n" + reg_line)

        # ---- frozen-survey status (written here; the live labels are in
        # _live_tick) --------------------------------------------------------
        if self.exploration is not None:
            if self.exploration.survey is None:
                n = len(self.scan_map.fields()) if self.scan_map is not None else 0
                self.exp_survey_status.setText(
                    "survey: NOT FINALIZED" + (f" ({n} live fields on the map)"
                                               if n else ""))
            else:
                self.exp_survey_status.setText(
                    f"survey: FROZEN ({self.exploration.survey.monolayer_mask.sum()} "
                    "monolayer cells) - green layer + containment come from it")

        # ---- scan map data (250 ms): survey fields, holes, sweeps ----------
        if self.scan_map is not None:
            if self.mosaic is not None:
                ov = self.mosaic.overview()
                if ov is not None:
                    rgb, mox, moy, msc = ov
                    self.scan_map_panel.set_mosaic_overview(rgb, mox, moy, msc)
            # Phase 6: per-sweep trajectories (fields ordered by capture time)
            trails: Dict[int, list] = {}
            for fp in self.scan_map.fields():
                trails.setdefault(fp.sweep_id, []).append(
                    (fp.t_capture, fp.x, fp.y))
            sweep_trails = [
                [(x, y) for _, x, y in sorted(trail)] for trail in trails.values()
            ]
            cov = self.scan_map.coverage_summary(
                cell_fraction=float(self.cfg.get("boundary_cell_fraction", 0.125)),
                min_hole_cells=int(self.cfg.get("min_hole_cells", 2)))
            self.scan_map_panel.set_holes(
                [(hd["x"], hd["y"], hd["w"], hd["h"]) for hd in cov["holes"]])
            self._coverage_stats = cov
            self.scan_map_panel.set_data(
                self.scan_map.fields(),
                explore_fields=self.scan_map.explore_fields(),
                sweeps=self.scan_map.sweeps(), sweep_trails=sweep_trails)
        cov_stats = getattr(self, "_coverage_stats", None)
        cov_line = ""
        if cov_stats:
            cov_line = (f" | coverage {cov_stats['coverage_pct'] * 100:.0f}%"
                        f" | unscanned gaps: {len(cov_stats['holes'])}")
        self.statusBar().showMessage(
            f"● {self.state_source} | capture {snap['capture_fps']:.1f} fps | "
            f"ui {self.ui_fps:.0f} fps | motion {snap['motion_state']} | "
            f"cellpose {cp} | analyses {snap['analysis_count']}" + cov_line
        )

    def _render_result_metrics(self, result, f: Dict, border: int,
                               stale: bool, age) -> None:
        """Sidebar metrics for one fully-analyzed result object."""
        high = self._is_high_job(result)
        self._set("cellpose_instances", f.get("cellpose_instance_count"))
        self._set("rbc_candidates", f.get("rbc_candidate_count"))
        self._set("valid_region_rbc", f.get("valid_region_rbc_count"))
        self._set("border_cells", border)
        self._set("merge_suspects",
                  f.get("merge_suspect_count") if result.merge_analysis_ran else "n/a (live mode)")
        self._set("rbc_density", f"{f.get('rbc_density', float('nan')):.0f}")
        self._set("coverage", f"{f.get('coverage', float('nan')) * 100:.1f}%")
        self._set("normalized_nn", f"{f.get('normalized_median_nn', float('nan')):.2f}")
        self._set("contact", f"{f.get('contact_ratio', float('nan')) * 100:.0f}%")
        self._set("neighbors",
                  f"0:{f.get('pct_0_neighbors', 0):.0f}% 1:{f.get('pct_1_neighbor', 0):.0f}% "
                  f"2:{f.get('pct_2_neighbors', 0):.0f}% 3+: {f.get('pct_3plus_neighbors', 0):.0f}%")
        self._set("degree", f"{f.get('mean_graph_degree', float('nan')):.2f}")
        self._set("cluster", f"{f.get('largest_cluster_fraction', float('nan')) * 100:.0f}% of cells")
        self._set("uniformity", f"{f.get('density_cv', float('nan')):.2f}")
        if high:
            # spec §20-§21: the class thresholds were built for the reference
            # objective - a 100x field is recorded, never classified
            self._set("score", "-")
            self._set("smoothed", "-")
            self._set("raw_class", f"n/a ({result.objective} field)")
            self.metrics["raw_class"].setStyleSheet(
                "color:#ce93d8; font-size:14px; font-weight:bold;")
            self._set("smoothed_class", "-")
        else:
            colour = _QT_COLORS.get(result.raw_class, "#ececec")
            self._set("score", f"{result.score:.3f}")
            self._set("smoothed",
                      "-" if result.smoothed_score is None else f"{result.smoothed_score:.3f}")
            cls_display = ("STALE " if stale else "") + result.raw_class
            self._set("raw_class", cls_display)
            self.metrics["raw_class"].setStyleSheet(
                f"color:{colour}; font-size:14px; font-weight:bold;")
            self._set("smoothed_class", result.smoothed_class or ("n/a (stale)" if stale else "-"))
        self._set("age", f"{age:.1f} s{'  [STALE]' if stale else ''}")
        self._set("meta",
                  f"job #{result.job_id} f{result.frame_idx} | {result.feature_mode} mode | "
                  f"cellpose {(result.cellpose_ms or 0) / 1000:.1f}s | "
                  f"features {(result.features_ms or 0) / 1000:.1f}s"
                  + (f" | map ({result.map_x:.0f}, {result.map_y:.0f})"
                     if getattr(result, "reg_state", "") else ""))

    BTN_STYLES = {
        "CAPTURE_READY": ("background:#2e7d32; color:white; font-size:14px; "
                          "font-weight:bold; padding:8px 18px; border:1px solid #1b5e20;"),
        "TOO_MUCH_OVERLAP": ("background:#92400e; color:white; font-size:14px; "
                             "font-weight:bold; padding:8px 18px; border:1px solid #f59e0b;"),
        "GAP_RISK": ("background:#7f1d1d; color:white; font-size:14px; "
                     "font-weight:bold; padding:8px 18px; border:1px solid #b91c1c;"),
        "ALREADY_SCANNED": ("background:#37474f; color:white; font-size:14px; "
                            "font-weight:bold; padding:8px 18px; border:1px solid #607d8b;"),
    }

    def _apply_capture_button_style(self, pv_state: str) -> None:
        style = self.BTN_STYLES.get(pv_state)
        if style:
            self.btn_capture.setStyleSheet(style)

    def _set(self, key: str, value) -> None:
        self.metrics[key].setText(str(value))

    def _refresh_job_list(self) -> None:
        if self.jobmgr is None:
            return
        rows = self.jobmgr.snapshot_jobs(10)
        signature = "|".join(
            f"{r['job_id']}:{r['status']}:{r['raw_class']}:{r['human_label']}:"
            f"{r.get('objective', '')}"
            for r in rows)
        if signature == getattr(self, "_job_sig", None):
            return
        self._job_sig = signature
        self.job_list.clear()
        for r in rows:   # snapshot_jobs is newest first: the latest results stay visible
            status = r["status"]
            obj = r.get("objective") or ""
            tag = f"[{obj}] " if obj and obj != self._reference else ""
            if status == "COMPLETE":
                text = (f"#{r['job_id']:03d}  ✓ {tag}{r['raw_class']}   "
                        f"score {r['score']:.2f}"
                        + (f"  [human: {r['human_label']}]" if r["human_label"] else ""))
                colour = _QT_COLORS.get(r["raw_class"] or "", "#d6d6d6")
            elif status == "FAILED":
                text = f"#{r['job_id']:03d}  FAILED - {r['error']}"
                colour = "#d32f2f"
            else:
                text = f"#{r['job_id']:03d}  {status}  [{r['priority']}]"
                colour = "#9e9e9e"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, r["job_id"])
            item.setForeground(self._qt_colour(colour))
            self.job_list.addItem(item)

    @staticmethod
    def _qt_colour(hex_colour: str):
        return QColor(hex_colour)

    @property
    def state_source(self) -> str:
        return getattr(self.state, "source_label", "source")

    # ------------------------------------------------------------------
    def keyPressEvent(self, ev):  # noqa: N802 (Qt naming)
        key = ev.text().lower()
        st = self.state
        if key in ("q", "\x1b"):
            self.close()
        elif key == " ":
            with st.lock:
                st.analysis_enabled = not st.analysis_enabled
            self.statusBar().showMessage(
                "analysis PAUSED" if not st.analysis_enabled else "analysis resumed", 2000)
        elif key == "a":
            if self.live_pose is not None and self.live_pose.is_switching():
                self.statusBar().showMessage(
                    "analyze refused: objective switch in progress - press "
                    "OBJECTIVE READY first", 4000)
            else:
                with st.lock:
                    st.force_request = True
        elif key == "d":
            with st.lock:
                st.debug_ids = not st.debug_ids
        elif key == "o":
            with st.lock:
                st.outlines_on = not st.outlines_on
        elif key == "l":
            with st.lock:
                st.feature_mode = "detailed" if st.feature_mode == "live" else "live"
        elif key == "r":
            self.controller.reset_session()
            if self.live_pose is not None:
                # back to the reference objective with a fresh pose session
                self.live_pose.reset()
            with st.lock:
                st.history.clear()
                st.nav_state = "OUTSIDE_MONOLAYER"
                st.nav_score = None
                st.nav_transitions.clear()
            if self.scan_map is not None:
                self.scan_map.reset()
            if self.nav_machine is not None:
                self.nav_machine.reset()
            if self.tracker is not None:
                self.tracker.reset()
            if self.mosaic is not None:
                self.mosaic.reset()
            if self.exploration is not None:
                self.exploration.reset_session()
                self.exploration.set_active_objective(self._reference)
            self._containment.reset()
            self._last_localize = None
            self._explore_cov = None
            self._region_frozen = None
            self._sync_objective_buttons(None)
            self.statusBar().showMessage("scan reset - map cleared, back to the "
                                         f"{self._reference} survey", 3000)
        elif key == "g":
            with st.lock:
                st.recording = not st.recording
        elif key in ("m", "t", "n", "u"):
            if self.session is None:
                return
            # label the SELECTED completed job when one is chosen (spec §29);
            # otherwise label the current live frame as before
            job = self._selected_completed_job()
            if job is not None:
                self.session.save_label(key, job.frame, job)
                if self.scan_map is not None:
                    self.scan_map.set_human_label(job.job_id, key.upper())
            elif self._latest.get("frame") is not None:
                self.session.save_label(key, self._latest["frame"],
                                        self._latest["snap"]["result"])
            self.statusBar().showMessage(
                f"human label '{key.upper()}' saved", 2000)
        else:
            super().keyPressEvent(ev)

    def closeEvent(self, ev):  # noqa: N802 (Qt naming)
        self.state.quit_event.set()
        super().closeEvent(ev)
