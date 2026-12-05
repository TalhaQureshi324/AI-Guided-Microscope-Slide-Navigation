"""Main window of the RL navigation app (see gui_widgets for the painted ones)."""
from __future__ import annotations

import html
from typing import Dict

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout,
                             QLabel, QMainWindow, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from .navlogic import ACTIONS
from .preprocess import PERTURB_NAMES
from .pipeline import App
from .gui_widgets import CLS_COLORS, RULE_COLORS, ScanMapPanel, TONES, Viewport


def _label(text: str = "", size: int = 10, bold: bool = False, color: str = "#e0e0e0") -> QLabel:
    lab = QLabel(text)
    lab.setTextFormat(Qt.TextFormat.RichText)
    lab.setWordWrap(True)
    f = QFont("Segoe UI")
    f.setPointSize(size)
    f.setBold(bold)
    lab.setFont(f)
    lab.setStyleSheet(f"color: {color};")
    return lab


class MainWindow(QMainWindow):
    # dark theme: the labels use light text colours throughout
    THEME = """
        QWidget { background: #0f1115; color: #e0e0e0; font-family: "Segoe UI"; }
        QMainWindow { background: #0f1115; }
        QStatusBar { background: #0f1115; color: #9e9e9e; }
        QGroupBox { border: 1px solid #333a44; border-radius: 6px; margin-top: 10px;
                    padding: 8px 4px 4px 4px; }
        QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px;
                           color: #9ad0ff; font-weight: bold; }
        QPushButton { background: #1e2630; border: 1px solid #3a4656; border-radius: 4px;
                      padding: 4px 8px; }
        QPushButton:hover { background: #2a3646; }
        QPushButton:pressed { background: #1565c0; }
        QComboBox { background: #1e2630; border: 1px solid #3a4656; border-radius: 4px;
                    padding: 2px 6px; }
        QComboBox QAbstractItemView { background: #1e2630; color: #e0e0e0;
                                      selection-background-color: #2a6db0; }
        QCheckBox { color: #e0e0e0; }
        QPlainTextEdit { background: #0a0c10; color: #c8d0d8; border: 1px solid #333a44; }
        QLabel { background: transparent; }
    """

    def __init__(self, app: App) -> None:
        super().__init__()
        self.app = app
        self.setWindowTitle("RL Smear Navigation - thick / monolayer / thin")
        self.setStyleSheet(self.THEME)
        self.resize(1560, 980)
        self._log_n = 0
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        self.viewport = Viewport()
        root.addWidget(self.viewport, 1)

        side = QWidget()
        side.setFixedWidth(450)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(4, 0, 0, 0)
        sv.setSpacing(6)
        root.addWidget(side, 0)

        # ---- model verdict -------------------------------------------------
        box = QGroupBox("MODEL VERDICT  (trained on the labelled dataset)")
        v = QVBoxLayout(box)
        self.l_cls = _label("waiting for the first field ...", 20, True, "#bdbdbd")
        v.addWidget(self.l_cls)
        self.l_models = _label("CNN: -    geometric features: -", 10, False, "#9e9e9e")
        v.addWidget(self.l_models)
        self.l_live = _label("", 10, False, "#ce93d8")
        v.addWidget(self.l_live)
        sv.addWidget(box)

        # ---- hard-coded rule -----------------------------------------------
        box = QGroupBox("HARD-CODED RULE  (the project's own monolayer confirmation)")
        v = QVBoxLayout(box)
        self.l_rule = _label("not run yet", 13, True, "#9e9e9e")
        v.addWidget(self.l_rule)
        self.l_rule2 = _label("Runs when the model says MONO. MONOLAYER = Cellpose RBC count "
                              "785-1015 (800-1000 +/- 15).", 9, False, "#9e9e9e")
        v.addWidget(self.l_rule2)
        sv.addWidget(box)

        # ---- RL policy -----------------------------------------------------
        box = QGroupBox("RL POLICY  (Q-learning - what it decided and why)")
        v = QVBoxLayout(box)
        self.l_policy = _label("-", 10)
        v.addWidget(self.l_policy)
        sv.addWidget(box)

        # ---- scan map ------------------------------------------------------
        box = QGroupBox("SCAN MAP  (adjacent monolayer frames merge into ONE block)")
        v = QVBoxLayout(box)
        self.scanmap = ScanMapPanel()
        v.addWidget(self.scanmap, 1)
        sv.addWidget(box, 1)

        # ---- controls ------------------------------------------------------
        box = QGroupBox("CONTROLS  (hotkeys)")
        grid = QGridLayout(box)
        b_reset = QPushButton("RESET SCAN  [R]")
        b_check = QPushButton("DIRECTION CHECK  [D]")
        b_flipx = QPushButton("FLIP LEFT/RIGHT  [X]")
        b_flipy = QPushButton("FLIP UP/DOWN  [Y]")
        b_pause = QPushButton("PAUSE ANALYSIS  [SPACE]")
        for b in (b_reset, b_check, b_flipx, b_flipy, b_pause):
            b.setMinimumHeight(34)
            f = QFont("Segoe UI"); f.setPointSize(10); f.setBold(True)
            b.setFont(f)
        b_reset.clicked.connect(self.reset_scan)
        b_check.clicked.connect(self.direction_check)
        b_flipx.clicked.connect(lambda: self.flip("x"))
        b_flipy.clicked.connect(lambda: self.flip("y"))
        b_pause.clicked.connect(self.toggle_pause)
        grid.addWidget(b_reset, 0, 0)
        grid.addWidget(b_check, 0, 1)
        grid.addWidget(b_flipx, 1, 0)
        grid.addWidget(b_flipy, 1, 1)
        grid.addWidget(b_pause, 2, 0, 1, 2)
        self.cb_live = QCheckBox("Show the model's read-out while moving  [P]")
        self.cb_live.setChecked(True)
        self.cb_live.stateChanged.connect(
            lambda s: setattr(self.app.state, "live_preview", s == Qt.CheckState.Checked.value))
        self.cb_rule = QCheckBox("Run the hard-coded rule on EVERY field (slower)  [C]")
        self.cb_rule.stateChanged.connect(
            lambda s: setattr(self.app.state, "rule_every_field", s == Qt.CheckState.Checked.value))
        grid.addWidget(self.cb_live, 3, 0, 1, 2)
        grid.addWidget(self.cb_rule, 4, 0, 1, 2)
        grid.addWidget(QLabel("Simulate a capture problem:"), 5, 0)
        self.combo_perturb = QComboBox()
        self.combo_perturb.addItems(PERTURB_NAMES)
        self.combo_perturb.currentTextChanged.connect(
            lambda name: setattr(self.app.state, "demo_perturb", name))
        grid.addWidget(self.combo_perturb, 5, 1)
        grid.addWidget(QLabel("Smear direction on the stage:"), 6, 0)
        self.combo_axis = QComboBox()
        self.combo_axis.addItems(["horizontal (thick <-> thin left-right)", "vertical (thick <-> thin up-down)"])
        self.combo_axis.currentIndexChanged.connect(
            lambda i: setattr(self.app.state, "band_axis", "horizontal" if i == 0 else "vertical"))
        grid.addWidget(self.combo_axis, 6, 1)
        sv.addWidget(box)

        # ---- event log -----------------------------------------------------
        box = QGroupBox("EVENT LOG")
        v = QVBoxLayout(box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(300)
        f = QFont("Consolas"); f.setPointSize(8)
        self.log_view.setFont(f)
        self.log_view.setMinimumHeight(90)
        v.addWidget(self.log_view)
        sv.addWidget(box)

        self.status = self.statusBar()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)

    # ------------------------------------------------------------- actions
    def reset_scan(self) -> None:
        self.app.state.reset_request = True

    def direction_check(self) -> None:
        st = self.app.state
        with st.lock:
            if st.check is not None and not st.check.get("done"):
                st.check["done"] = True                 # pressed again: skip
                st.check["msg"] = "direction check skipped"
                st.log_msg("direction check skipped by the operator")
            else:
                st.check = self.app._new_check()
                st.log_msg("direction check started")

    def flip(self, axis: str) -> None:
        st = self.app.state
        with st.lock:
            if axis == "x":
                st.kx = -st.kx
            else:
                st.ky = -st.ky
            st.log_msg(f"{axis.upper()} direction flipped by the operator "
                       f"(kx={st.kx:+.0f}, ky={st.ky:+.0f})")

    def toggle_pause(self) -> None:
        st = self.app.state
        with st.lock:
            st.analysis_paused = not st.analysis_paused
            st.log_msg("analysis paused" if st.analysis_paused else "analysis resumed")

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        k = ev.key()
        if k == Qt.Key.Key_R:
            self.reset_scan()
        elif k == Qt.Key.Key_D:
            self.direction_check()
        elif k == Qt.Key.Key_X:
            self.flip("x")
        elif k == Qt.Key.Key_Y:
            self.flip("y")
        elif k == Qt.Key.Key_P:
            self.cb_live.setChecked(not self.cb_live.isChecked())
        elif k == Qt.Key.Key_C:
            self.cb_rule.setChecked(not self.cb_rule.isChecked())
        elif k == Qt.Key.Key_Space:
            self.toggle_pause()
        elif k == Qt.Key.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(ev)

    def closeEvent(self, ev) -> None:  # noqa: N802
        self.timer.stop()
        self.app.stop()
        ev.accept()

    # ---------------------------------------------------------------- tick
    def tick(self) -> None:
        try:
            snap = self.app.state.snapshot()
            self.viewport.set_snap(snap)
            g, res = snap["guidance"], snap["result"]
            self.scanmap.set_data(self.app.scanmap, snap["pos"], self.app.frame_wh, g.action,
                                  snap["scan_summary"])
            # verdict
            if res is not None:
                rl = res["rl"]
                if rl.get("empty"):
                    self.l_cls.setText("<span style='color:#ffb74d; font-size:22pt'>NO CELLS - "
                                       "EMPTY GLASS</span>&nbsp;&nbsp;<span style='color:#e0e0e0'>"
                                       "(edge of the smear)</span>")
                else:
                    c = CLS_COLORS.get(rl["cls"], "#bdbdbd")
                    self.l_cls.setText(f"<span style='color:{c.name()}; font-size:26pt'>{rl['cls']}</span>"
                                       f"&nbsp;&nbsp;<span style='color:#e0e0e0'>mono "
                                       f"{rl['probs']['MONO'] * 100:.0f}% / thick "
                                       f"{rl['probs']['THICK'] * 100:.0f}% / thin "
                                       f"{rl['probs']['THIN'] * 100:.0f}%</span>")
                cnn, feat = rl.get("cnn"), rl.get("features")
                parts = ([f"CNN: {cnn['cls']}"] if cnn else []) + \
                        ([f"geometric + texture features: {feat['cls']}"] if feat else [])
                agree = "" if rl.get("agree", True) else "   (models disagree)"
                self.l_models.setText("&nbsp; ".join(parts) + agree
                                      + f" &nbsp; analysis {res['ms']:.0f} ms")
            else:
                self.l_cls.setText("<span style='color:#bdbdbd; font-size:16pt'>waiting for the first field - "
                                   "stop the stage on the smear</span>")
                self.l_models.setText("classifier: -")
            prev = snap.get("preview")
            if prev is not None and snap.get("motion_state") == "MOVING" and snap.get("live_preview"):
                c = CLS_COLORS.get(prev["cls"], "#e0e0e0")
                self.l_live.setText(f"<span style='color:{c.name()}'>LIVE while moving: <b>{prev['cls']}</b></span>"
                                    f" ({prev['ms']:.0f} ms)")
            else:
                self.l_live.setText("")
            # rule
            rule = res.get("rule") if res is not None else None
            if rule is None:
                self.l_rule.setText("<span style='color:#9e9e9e'>not run for this field</span>")
            elif rule["rbc_count"] < 0:
                self.l_rule.setText(f"<span style='color:{RULE_COLORS['RULE_UNAVAILABLE'].name()}'>"
                                    f"{rule['raw_class']}</span>")
            else:
                c = RULE_COLORS.get(rule["raw_class"], "#e0e0e0").name()
                self.l_rule.setText(
                    f"<span style='color:{c}'>{rule['raw_class']}</span>"
                    f"&nbsp;&nbsp;<span style='color:#e0e0e0'>RBC count <b>{rule['rbc_count']}</b> "
                    f"(monolayer = {rule['gate'][0] - rule['gate'][2]:.0f}.."
                    f"{rule['gate'][1] + rule['gate'][2]:.0f}) &nbsp; score {rule['score']:.2f} "
                    f"&nbsp; Cellpose {rule['cellpose_ms'] / 1000:.1f}s</span>")
            # policy
            if res is not None and g.state and g.state[0]:
                b, m, t = g.state
                q = g.q or {}
                qtxt = " &nbsp; ".join(
                    f"<span style='color:{'#ffd600' if a == g.action else '#bdbdbd'}'>{a} "
                    f"{q.get(a, 0):+.2f}</span>" for a in ACTIONS)
                if g.net:
                    decision = f"controller safety net ({g.net})"
                elif g.rule_forced:
                    decision = "your gradient rule (compulsory here: turn around / go back)"
                elif g.policy_used:
                    decision = "learned Q-table"
                else:
                    decision = "hand-written gradient rule (safety net)"
                self.l_policy.setText(
                    f"state: <b>{b}</b> &middot; last move <b>{m}</b> &middot; trend <b>{t}</b><br>"
                    f"action values: {qtxt}<br>"
                    f"<span style='color:#9e9e9e'>trend = did the last move bring the field closer to "
                    f"or farther from the monolayer (level {g.level:.2f}: 0 thin, 1 monolayer, 2 thick). "
                    f"AWAY means the slide is reversed - the policy turns around.</span><br>"
                    f"<span style='color:{'#bdbdbd' if g.policy_used else '#ffe082'}'>decision from: "
                    f"{decision}</span>")
            else:
                if g is not None and g.mode == "MAPPING":
                    self.l_policy.setText(
                        "search policy idle - the monolayer is confirmed. Directions now come from the "
                        "mapping logic (continue along the band, then try up / down).")
                else:
                    self.l_policy.setText("the policy acts once the first field is analysed")
            self.status.showMessage(
                f"models: {snap['model_state']} | rule: {snap['rule_state']} | {snap['busy']} | "
                f"source: {snap['source_label']} | directions kx={snap['kx']:+.0f} ky={snap['ky']:+.0f} | "
                f"fields analysed: {snap['n_fields']}")
            # log (only when it changed)
            log = snap["log"]
            if len(log) != self._log_n:
                import time
                for tstamp, msg in log[self._log_n:]:
                    self.log_view.appendPlainText(time.strftime("%H:%M:%S", time.localtime(tstamp)) + "  " + msg)
                self._log_n = len(log)
        except Exception:  # noqa: BLE001 - a paint/tick bug must never kill the window silently
            import traceback
            import sys
            sys.excepthook(*sys.exc_info())
