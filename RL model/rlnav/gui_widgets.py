"""PyQt6 window of the RL navigation app.

Layout
  ┌──────────────────────────────┬──────────────────────┐
  │  live view                   │ MODEL VERDICT        │
  │  ┌ MOVE RIGHT → ┐  (banner)  │ HARD-CODED RULE      │
  │  explanation + notes         │ RL POLICY (Q-values) │
  │  class bars, rule result     │ SCAN MAP (merged)    │
  │  live wrong-way feedback     │ CONTROLS, EVENT LOG  │
  └──────────────────────────────┴──────────────────────┘

The GUI only READS snapshots of the pipeline state on a 30 Hz timer; no Qt
object is touched from worker threads.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath,
                         QPen, QPolygonF)
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                             QMainWindow, QPlainTextEdit, QPushButton, QSizePolicy, QVBoxLayout,
                             QWidget)

from .navlogic import ARROW, Guidance
from .preprocess import PERTURB_NAMES

TONES = {"info": QColor("#1565c0"), "ok": QColor("#1b8a3a"), "warn": QColor("#e07b00"),
         "error": QColor("#c62828"), "hold": QColor("#5e35b1")}
CLS_COLORS = {"THICK": QColor("#e53935"), "MONO": QColor("#43a047"), "THIN": QColor("#1e88e5"),
              "MONOLAYER": QColor("#43a047")}
RULE_COLORS = {"MONOLAYER": QColor("#43a047"), "TOO_THICK": QColor("#e53935"),
               "TOO_THIN": QColor("#1e88e5"), "UNCERTAIN": QColor("#fbab18"),
               "RULE_UNAVAILABLE": QColor("#9e9e9e")}
ARROW_BY_DIR = dict(ARROW)


def _with_alpha(c: QColor, a: int) -> QColor:
    c = QColor(c)
    c.setAlpha(a)
    return c


def wrap_text(fm: QFontMetrics, text: str, max_width: int) -> List[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if fm.horizontalAdvance(trial) <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def fit_rect(widget_w: float, widget_h: float, img_w: int, img_h: int, top: float,
             bottom: float) -> QRectF:
    avail_h = max(10.0, widget_h - top - bottom)
    scale = min(widget_w / max(1, img_w), avail_h / max(1, img_h))
    w, h = img_w * scale, img_h * scale
    x = (widget_w - w) / 2.0
    y = top + (avail_h - h) / 2.0
    return QRectF(x, y, w, h)


def fit_font(text: str, max_width: int, max_px: int, min_px: int = 20) -> QFont:
    """Largest bold font (at most ``max_px``) whose text fits on one line."""
    px = max_px
    while px > min_px:
        f = QFont("Segoe UI")
        f.setBold(True)
        f.setPixelSize(px)
        if QFontMetrics(f).horizontalAdvance(text) <= max_width:
            return f
        px -= 2
    f = QFont("Segoe UI")
    f.setBold(True)
    f.setPixelSize(min_px)
    return f


# ------------------------------------------------------------------ widgets
class Viewport(QWidget):
    """Live frame + banner + notes + live read-outs."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 420)
        self.snap: Dict = {}
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_snap(self, snap: Dict) -> None:
        self.snap = snap
        self.update()

    @staticmethod
    def _banner_layout(g, W: int) -> Dict:
        """Geometry of the instruction banner (height follows its text)."""
        inner_w = W - 40
        small = QFont("Segoe UI")
        small.setPixelSize(15)
        fm_s = QFontMetrics(small)
        head = g.headline or ""
        step_lines = wrap_text(fm_s, "STEP: " + g.step, int(inner_w * 0.24)) if g.step else []
        head_w = int(inner_w * 0.72) if step_lines else inner_w - 36
        big = fit_font(head, head_w, max(24, min(44, int(W / 22))))
        detail_lines = wrap_text(fm_s, g.detail or "", int(inner_w * 0.70))
        note_lines = wrap_text(fm_s, g.note or "", int(inner_w * 0.70)) if g.note else []
        box_h = 18 + 52 + 20 * len(detail_lines) + 20 * len(note_lines) + 10
        return {"head": head, "big": big, "small": small, "step_lines": step_lines,
                "detail_lines": detail_lines, "note_lines": note_lines, "box_h": box_h,
                "box": QRectF(20, 14, inner_w, box_h)}

    # ------------------------------------------------------------------
    def _compose(self, snap: Dict) -> Optional[Tuple[np.ndarray, int, int]]:
        frame = snap.get("frame")
        if frame is None:
            return None
        img = frame
        res = snap.get("result")
        if res is not None and res.get("overlay") is not None:
            moved = math.hypot(snap["pos"][0] - res["pos"][0], snap["pos"][1] - res["pos"][1])
            if moved < 25.0 and res["overlay"].shape[:2] == img.shape[:2]:
                img = cv2.add(img, res["overlay"])
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        return rgb, w, h

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(14, 16, 20))
        snap = self.snap
        W, H = self.width(), self.height()
        g = snap.get("guidance") or Guidance()

        # ---- video area: everything that belongs to the current field -----
        res = snap.get("result")
        border = QColor("#455a64")
        rl_cls = (res or {}).get("rl", {}).get("cls") if res else None
        if rl_cls in CLS_COLORS:
            border = CLS_COLORS[rl_cls]
        comp = self._compose(snap)
        ban = self._banner_layout(g, W)
        top = 14.0 + ban["box_h"] + 8.0
        rect = fit_rect(W, H, comp[1], comp[2], top, 150.0) if comp else QRectF(10, top, W - 20, H - top - 150.0)
        if comp is not None:
            rgb, w, h = comp
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            p.drawImage(rect, qimg)
        p.setPen(QPen(border, 5))
        p.drawRect(rect)

        # ---- banner: the instruction --------------------------------------
        tone = TONES.get(g.tone, TONES["info"]) if (g is not None and g.tone) else TONES["info"]
        if g is not None and g.action == "HOLD":
            tone = TONES["hold"]
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_with_alpha(tone, 235))
        p.drawRoundedRect(ban["box"], 12, 12)
        # headline (font shrinks until it fits on one line)
        p.setPen(QPen(QColor("#ffffff")))
        p.setFont(ban["big"])
        p.drawText(QRectF(ban["box"].left() + 18, ban["box"].top() + 8, W - 40 - 36, 52),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, ban["head"])
        # step-size advice on the right
        if ban["step_lines"]:
            p.setFont(ban["small"])
            p.drawText(QRectF(ban["box"].right() - (W - 40) * 0.27, ban["box"].top() + 8, (W - 40) * 0.25, 52),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                       "\n".join(ban["step_lines"]))
        y = ban["box"].top() + 66
        p.setFont(ban["small"])
        p.setPen(QPen(QColor("#ffffff")))
        for line in ban["detail_lines"]:
            p.drawText(QPointF(ban["box"].left() + 18, y), line)
            y += 20
        if ban["note_lines"]:
            p.setPen(QPen(QColor("#ffe082")))
            for line in ban["note_lines"]:
                p.drawText(QPointF(ban["box"].left() + 18, y), line)
                y += 20

        # ---- "no cells" tag over the video --------------------------------
        if res is not None and res["rl"].get("empty"):
            fe = QFont("Segoe UI")
            fe.setPixelSize(20)
            fe.setBold(True)
            p.setFont(fe)
            tag = "NO CELLS IN THIS FIELD"
            fm = QFontMetrics(fe)
            b = QRectF(rect.left() + 10, rect.top() + 10, fm.horizontalAdvance(tag) + 28, 36)
            p.setBrush(QColor(230, 81, 0, 225))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(b, 8, 8)
            p.setPen(QPen(QColor("white")))
            p.drawText(b, Qt.AlignmentFlag.AlignCenter, tag)

        # ---- read-out panel (bottom-left): sized to its longest line --------
        prev = snap.get("preview")
        rule = res.get("rule") if res is not None else None
        probs, cls = (res["rl"]["probs"], res["rl"]["cls"]) if res is not None else (None, "")
        f = QFont("Segoe UI")
        f.setPixelSize(14)
        p.setFont(f)
        fm_p = QFontMetrics(f)
        line_mode = (f"mode {g.mode if g is not None else '-'}   |   stage: {snap.get('motion_state', '')}   |   "
                     f"fps {snap.get('fps', 0):.0f}   |   brightness {snap.get('brightness', 0):.0f}   "
                     f"contrast {snap.get('contrast', 0):.0f}")
        line_model, col_model = "", QColor("#bdbdbd")
        if prev is not None and snap.get("motion_state") == "MOVING":
            line_model = (f"LIVE while moving: {prev['cls']}  (mono {prev['probs']['MONO'] * 100:.0f}% / "
                          f"thick {prev['probs']['THICK'] * 100:.0f}% / thin {prev['probs']['THIN'] * 100:.0f}%)")
            col_model = CLS_COLORS.get(prev["cls"], QColor("#e0e0e0"))
        elif res is not None:
            cnn, feat = res["rl"].get("cnn"), res["rl"].get("features")
            parts = ([f"CNN {cnn['cls']}"] if cnn else []) + \
                    ([f"features {feat['cls']}"] if feat else [])
            line_model = f"{'   '.join(parts) or 'no model output'}   registration: {res['reg']}"
        if rule is None:
            line_rule, col_rule = f"hard-coded rule: not run for this field ({snap.get('rule_state', '')})", \
                QColor("#9e9e9e")
        else:
            col_rule = RULE_COLORS.get(rule["raw_class"], QColor("#e0e0e0")).lighter(150)
            line_rule = f"hard-coded rule: {rule['raw_class']}" if rule["rbc_count"] < 0 else (
                f"hard-coded rule: {rule['raw_class']}   RBC count {rule['rbc_count']} "
                f"(monolayer gate {rule['gate'][0] - rule['gate'][2]:.0f}-"
                f"{rule['gate'][1] + rule['gate'][2]:.0f})   score {rule['score']:.2f}")
        texts = ["THICK   " + "x" * 26 + "  100%   <- this field", line_mode, line_model, line_rule]
        panel_w = min(rect.width() - 16,
                      max(330, max(fm_p.horizontalAdvance(t) for t in texts) + 24))
        row_h = 20
        panel_h = 3 * row_h + 4 + (3 if line_model else 2) * row_h + 12
        panel = QRectF(rect.left() + 8, rect.bottom() - 8 - panel_h, panel_w, panel_h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 205))
        p.drawRect(panel)
        x0 = panel.left() + 12
        y = panel.top() + 16
        # class probability bars (one per row)
        for name in ("THICK", "MONO", "THIN"):
            val = probs.get(name, 0.0) if probs else 0.0
            p.setPen(QPen(QColor("#e0e0e0")))
            p.drawText(QPointF(x0, y), name)
            bar = QRectF(x0 + 56, y - 12, 150, 13)
            p.setBrush(QColor(255, 255, 255, 28))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRect(bar)
            p.setBrush(CLS_COLORS[name])
            p.drawRect(QRectF(bar.left(), bar.top(), bar.width() * val, bar.height()))
            p.setPen(QPen(QColor("#e0e0e0")))
            p.drawText(QPointF(bar.right() + 8, y), f"{val * 100:3.0f}%")
            if res is not None and cls == name and not res["rl"].get("empty"):
                p.setPen(QPen(CLS_COLORS[name].lighter(150)))
                p.drawText(QPointF(bar.right() + 56, y), "<- this field")
            y += row_h
        y += 4
        for text, col in ((line_mode, QColor("#bdbdbd")), (line_model, col_model), (line_rule, col_rule)):
            if text:
                p.setPen(QPen(col))
                p.drawText(QPointF(x0, y), text)
                y += row_h

        # ---- live wrong-way feedback (middle of the view) ------------------
        fb_text, fb_tone = snap.get("motion_feedback") or ("", "")
        if fb_text:
            f2 = QFont("Segoe UI")
            f2.setPixelSize(22)
            f2.setBold(True)
            p.setFont(f2)
            col = TONES.get(fb_tone, TONES["info"])
            fm = QFontMetrics(f2)
            tw = fm.horizontalAdvance(fb_text)
            b = QRectF(rect.center().x() - tw / 2 - 18, rect.top() + rect.height() * 0.34 - 20, tw + 36, 40)
            p.setBrush(_with_alpha(col, 225))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(b, 8, 8)
            p.setPen(QPen(QColor("white")))
            p.drawText(b, Qt.AlignmentFlag.AlignCenter, fb_text)

        # ---- "move further" hint (just under the banner) --------------------
        if (g is not None and g.action in ARROW_BY_DIR and res is not None
                and snap.get("motion_state") == "STATIONARY" and not (snap.get("check"))):
            dx = snap["pos"][0] - res["pos"][0]
            dy = snap["pos"][1] - res["pos"][1]
            moved = math.hypot(dx, dy)
            if moved < 30.0 and g.compliance != "no_move":
                f3 = QFont("Segoe UI")
                f3.setPixelSize(17)
                f3.setBold(True)
                p.setFont(f3)
                hint = (f"Turn the stage knob {g.action.lower()} {ARROW_BY_DIR[g.action]} "
                        f"({g.step or 'about 1/2 screen'}), then stop")
                fmh = QFontMetrics(f3)
                hb = QRectF(rect.center().x() - fmh.horizontalAdvance(hint) / 2 - 14, rect.top() + 12,
                            fmh.horizontalAdvance(hint) + 28, 30)
                p.setBrush(QColor(255, 224, 130, 215))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(hb, 8, 8)
                p.setPen(QPen(QColor("#1a1a1a")))
                p.drawText(hb, Qt.AlignmentFlag.AlignCenter, hint)

        # ---- direction check overlay --------------------------------------
        chk = snap.get("check")
        if chk and not chk.get("done"):
            f4 = QFont("Segoe UI")
            f4.setPixelSize(20)
            f4.setBold(True)
            p.setFont(f4)
            fm = QFontMetrics(f4)
            lines = wrap_text(fm, chk["msg"], int(rect.width() * 0.8))
            b = QRectF(rect.center().x() - rect.width() * 0.42, rect.top() + 24,
                       rect.width() * 0.84, 44 + 26 * len(lines))
            p.setBrush(QColor(94, 53, 177, 225))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(b, 10, 10)
            p.setPen(QPen(QColor("white")))
            p.drawText(QRectF(b.left(), b.top() + 8, b.width(), 26), Qt.AlignmentFlag.AlignCenter,
                       "DIRECTION CHECK (press D to skip)")
            y = b.top() + 44
            for line in lines:
                p.drawText(QPointF(b.left() + 16, y), line)
                y += 26
        elif chk and chk.get("done"):
            f5 = QFont("Segoe UI")
            f5.setPixelSize(15)
            p.setFont(f5)
            p.setPen(QPen(QColor("#a5d6a7")))
            p.drawText(QPointF(rect.left() + 12, rect.top() + 24), "Directions verified ✓")

        # ---- source problems -----------------------------------------------
        err = snap.get("source_error") or ""
        if err:
            p.setFont(QFont("Segoe UI", 14))
            p.setPen(QPen(QColor("#ef9a9a")))
            p.drawText(QRectF(rect.left() + 10, rect.top() + 10, rect.width() - 20, rect.height() - 20),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, err)
        p.end()


class ScanMapPanel(QWidget):
    """Footprints + merged monolayer blocks in the operator's frame (y up)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(250)
        self.fields: List = []
        self.blocks: List = []
        self.pos = (0.0, 0.0)
        self.fov = (800, 448)
        self.action: Optional[str] = None
        self.summary: Dict = {}

    def set_data(self, scanmap, pos, fov, action, summary) -> None:
        self.fields = scanmap.fields()
        self.blocks = scanmap.blocks()
        self.pos, self.fov, self.action, self.summary = tuple(pos), tuple(fov), action, summary
        self.update()

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(14, 16, 20))
        W, H = self.width(), self.height()
        fs = self.fields
        if not fs:
            p.setPen(QPen(QColor("#9e9e9e")))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Stop on a field - analysed fields appear here.\n"
                       "Monolayer frames merge into one green block.")
            p.end()
            return
        x0 = min(f.x - f.w / 2 for f in fs); x1 = max(f.x + f.w / 2 for f in fs)
        y0 = min(f.y - f.h / 2 for f in fs); y1 = max(f.y + f.h / 2 for f in fs)
        for (bx0, by0, bx1, by1) in self.blocks:
            x0, y0, x1, y1 = min(x0, bx0), min(y0, by0), max(x1, bx1), max(y1, by1)
        px, py = self.pos
        fw, fh = self.fov
        x0, y0 = min(x0, px - fw / 2), min(y0, py - fh / 2)
        x1, y1 = max(x1, px + fw / 2), max(y1, py + fh / 2)
        span_x, span_y = max(1.0, x1 - x0), max(1.0, y1 - y0)
        scale = min((W - 30) / span_x, (H - 46) / span_y)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

        def to_px(x: float, y: float) -> QPointF:
            return QPointF(W / 2.0 + (x - cx) * scale, H / 2.0 + 18 - (y - cy) * scale)

        # footprints (class colours)
        for f in fs:
            a = to_px(f.x - f.w / 2, f.y + f.h / 2)
            b = to_px(f.x + f.w / 2, f.y - f.h / 2)
            col = CLS_COLORS.get(f.cls, QColor("#9e9e9e"))
            p.setBrush(_with_alpha(col, 70 if not f.confirmed else 40))
            p.setPen(QPen(_with_alpha(col, 170), 1))
            p.drawRect(QRectF(a, b).normalized())
        # merged monolayer blocks: ONE fill + ONE outline each
        for (bx0, by0, bx1, by1) in self.blocks:
            a = to_px(bx0, by1)
            b = to_px(bx1, by0)
            r = QRectF(a, b).normalized()
            p.setBrush(_with_alpha(QColor("#2e7d32"), 150))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRect(r)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#66e07a"), 3))
            p.drawRect(r)
        # current field of view + suggested direction
        a = to_px(px - fw / 2, py + fh / 2)
        b = to_px(px + fw / 2, py - fh / 2)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#80cfff"), 2, Qt.PenStyle.DashLine))
        p.drawRect(QRectF(a, b).normalized())
        if self.action in ("RIGHT", "LEFT", "UP", "DOWN"):
            d = {"RIGHT": (1, 0), "LEFT": (-1, 0), "UP": (0, 1), "DOWN": (0, -1)}[self.action]
            start = to_px(px, py)
            L = 0.9 * fw * scale
            end = QPointF(start.x() + d[0] * L, start.y() - d[1] * L)
            p.setPen(QPen(QColor("#ffd600"), 5))
            p.drawLine(start, end)
            ang = math.atan2(end.y() - start.y(), end.x() - start.x())
            head = QPolygonF([end,
                              QPointF(end.x() - 16 * math.cos(ang - 0.45), end.y() - 16 * math.sin(ang - 0.45)),
                              QPointF(end.x() - 16 * math.cos(ang + 0.45), end.y() - 16 * math.sin(ang + 0.45))])
            p.setBrush(QColor("#ffd600"))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPolygon(head)
        # header
        p.setPen(QPen(QColor("#ce93d8")))
        p.setFont(QFont("Segoe UI", 9))
        s = self.summary or {}
        p.drawText(8, 15, f"SCAN MAP  (up = your UP)   fields {s.get('fields', 0)}   "
                          f"monolayer frames {s.get('confirmed_monolayer', 0)}   "
                          f"merged block(s) {s.get('blocks', 0)}")
        p.end()


class ProbBars(QWidget):
    """Not used directly (bars are drawn in the viewport) - kept for reuse."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.probs = {"THICK": 0.0, "MONO": 0.0, "THIN": 0.0}
        self.setFixedHeight(64)

    def set_probs(self, probs: Dict[str, float]) -> None:
        self.probs = dict(probs)
        self.update()

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        f = QFont("Segoe UI")
        f.setPixelSize(13)
        p.setFont(f)
        y = 6.0
        for name in ("THICK", "MONO", "THIN"):
            v = float(self.probs.get(name, 0.0))
            p.setPen(QPen(QColor("#e0e0e0")))
            p.drawText(QPointF(4, y + 14), name)
            p.setBrush(QColor(255, 255, 255, 30))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRect(QRectF(64, y, self.width() - 130, 16))
            p.setBrush(CLS_COLORS[name])
            p.drawRect(QRectF(64, y, (self.width() - 130) * v, 16))
            p.setPen(QPen(QColor("#e0e0e0")))
            p.drawText(QPointF(self.width() - 60, y + 14), f"{v * 100:3.0f}%")
            y += 20
        p.end()
