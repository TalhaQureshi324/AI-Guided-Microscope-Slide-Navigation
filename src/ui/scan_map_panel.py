"""Persistent scan-map panel with an explicit view transform (Phase 5) and
ONE-map navigation (one-map repair, 2026-12-03).

ALL geometry (40x survey footprints, the monolayer region, 100x exploration
fields, the live field of view, sweep trails) is stored in SCAN/WORLD
coordinates - reference-objective camera px. Rendering passes through ONE
explicit transform:

    widget_px = center + (fit_px(scan) - center) * user_zoom + pan

so zoom and pan are pure rendering - the stored geometry never touches
screen pixels, and every zoom level shows the exact same region, aligned.

One-map navigation (spec §9-§12, §25, §29, §34):

  * ONE authoritative monolayer layer: the green fill and outline are drawn
    from the SAME RegionMask that computes 100x containment - never from a
    second contour source, and with no gap filling;
  * the live FOV rectangle: white at the reference objective, cyan at a
    higher one, dashed grey while the position is unknown;
  * FOLLOW CURRENT POSITION keeps the FOV in view by panning only (the map is
    never rescaled by movement); when following is off an edge arrow points
    to the off-screen FOV and CENTER ON FOV brings it back;
  * 100x exploration: captured fields (purple) and the observed trail (faint);
  * provisional (cumulative-fallback) 40x fields keep their class colour but
    get a dashed outline.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import Qt, QPointF, QRectF, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget

from src.live.scan_map import CLASS_COLORS, FieldFootprint

COLOUR_FOV_REF = QColor(255, 255, 255)          # current 40x FOV outline
COLOUR_FOV_HIGH = QColor(80, 200, 255)          # current 100x FOV outline
COLOUR_FOV_LOST = QColor(150, 150, 150)         # position unknown
COLOUR_MONO_FILL = QColor(46, 204, 113)         # mapped monolayer fill
COLOUR_MONO_LINE = QColor(40, 200, 90)          # monolayer boundary (above all)
COLOUR_EXPLORE = QColor(178, 102, 255)          # previously explored 100x fields
COLOUR_OBSERVED = QColor(190, 140, 255)         # trail observed at 100x
FOLLOW_MARGIN_PX = 40


def merge_close_rects(rects, tol):
    """Absorb sliver/staircase fragments: rects whose boxes touch within
    ``tol`` (scan px) merge into their bounding union. Misaligned footprints
    otherwise decompose into thin vertical slices whose outlines read as
    dangling green "legs" under the monolayer (2026-12-02)."""
    rects = [list(r) for r in rects]
    changed = True
    while changed:
        changed = False
        out = []
        while rects:
            r = rects.pop()
            i = 0
            while i < len(rects):
                o = rects[i]
                if (r[0] - tol <= o[2] and o[0] - tol <= r[2]
                        and r[1] - tol <= o[3] and o[1] - tol <= r[3]):
                    r = [min(r[0], o[0]), min(r[1], o[1]),
                         max(r[2], o[2]), max(r[3], o[3])]
                    rects.pop(i)
                    changed = True
                    i = 0
                else:
                    i += 1
            out.append(r)
        rects = out
    return [tuple(r) for r in rects]


def _mask_image(mask: np.ndarray, colour: QColor) -> QImage:
    """RGBA image: ``colour`` where mask is True, transparent elsewhere."""
    h, w = mask.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask] = (colour.red(), colour.green(), colour.blue(), 255)
    return QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


class ScanMapPanel(QWidget):
    """Canvas of the ONE map in scan (reference-objective) coordinates."""

    follow_changed = pyqtSignal(bool)

    def __init__(self, parent=None, follow: bool = True):
        super().__init__(parent)
        self._fields: List[FieldFootprint] = []
        self._explore: List[FieldFootprint] = []
        self._sweeps: List[dict] = []
        self._sweep_trails: List[List[Tuple[float, float]]] = []
        self._holes: List[Tuple[float, float, float, float]] = []
        self._revisit: List[dict] = []
        self._revisit_target: int = -1
        # authoritative monolayer region (rendered green == containment geometry)
        self._region = None
        self._region_key = None
        self._region_img: Optional[QImage] = None
        self._region_polys: List[QPolygonF] = []
        self._observed: Optional[np.ndarray] = None
        self._observed_key = None
        self._observed_img: Optional[QImage] = None
        self._mosaic_qimg = None
        self._mosaic_rect_scan: Optional[tuple] = None
        self._pending_mosaic = None
        # live FOV (LivePoseTracker.snapshot())
        self._live: Optional[dict] = None

        # explicit view transform state (Phase 5)
        self._fit: Optional[Tuple[float, float, float]] = None  # (center_x, center_y, scale)
        self._user_zoom: float = 1.0
        self._pan: Tuple[float, float] = (0.0, 0.0)  # widget px
        self._drag_last: Optional[Tuple[float, float]] = None
        self._follow: bool = bool(follow)
        self.last_paint_ms: float = 0.0
        self.setMinimumHeight(300)
        self.setMinimumWidth(240)
        self.setMouseTracking(True)

    # -------------------------------------------------------------- view
    def reset_view(self) -> None:
        """Fit Map: reset zoom/pan to the default fit - scan data untouched."""
        self._user_zoom = 1.0
        self._pan = (0.0, 0.0)
        self.update()

    def zoom_by(self, factor: float) -> None:
        """Zoom about the widget centre; factor > 1 magnifies."""
        self._set_zoom(self._user_zoom * factor)

    def _set_zoom(self, new_zoom: float) -> None:
        new_zoom = max(0.1, min(16.0, new_zoom))
        ratio = new_zoom / max(1e-9, self._user_zoom)
        # widget = centre + (fit - centre)*zoom + pan  (pan applied AFTER zoom)
        # => a zoom by `ratio` about the centre simply scales the pan too
        self._pan = (self._pan[0] * ratio, self._pan[1] * ratio)
        self._user_zoom = new_zoom
        self.update()

    def to_widget_px(self, x: float, y: float) -> Tuple[float, float]:
        """The single explicit transform: scan coordinates -> widget pixels."""
        fx, fy = self._fit_to_widget(x, y)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        return (cx + (fx - cx) * self._user_zoom + self._pan[0],
                cy + (fy - cy) * self._user_zoom + self._pan[1])

    def _fit_to_widget(self, x: float, y: float) -> Tuple[float, float]:
        if self._fit is None:
            return (x, y)
        mcx, mcy, scale = self._fit
        return (self.width() / 2.0 + (x - mcx) * scale,
                self.height() / 2.0 + (y - mcy) * scale)

    @property
    def zoom(self) -> float:
        return self._user_zoom

    @property
    def following(self) -> bool:
        return self._follow

    def set_follow(self, on: bool) -> None:
        self._follow = bool(on)
        self.update()

    def center_on_current(self) -> None:
        """CENTER ON CURRENT FOV: pan so the live FOV sits in the middle."""
        live = self._live
        if live is None or self._fit is None:
            return
        cx, cy = self.to_widget_px(live["x"], live["y"])
        w, h = self.width(), self.height()
        self._pan = (self._pan[0] + (w / 2.0 - cx), self._pan[1] + (h / 2.0 - cy))
        self.update()

    # ------------------------------------------------------------ events
    def wheelEvent(self, ev):  # noqa: N802 (Qt naming)
        delta = ev.angleDelta().y()
        if delta:
            self._set_zoom(self._user_zoom * (1.2 if delta > 0 else 1 / 1.2))

    def mousePressEvent(self, ev):  # noqa: N802
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drag_last = (ev.position().x(), ev.position().y())

    def mouseMoveEvent(self, ev):  # noqa: N802 (Qt naming)
        last = self._drag_last
        if last is not None and ev.buttons() & Qt.MouseButton.LeftButton:
            dx = ev.position().x() - last[0]
            dy = ev.position().y() - last[1]
            # dragging the map is presentation only (spec §10): it never moves
            # the microscope pose, and it hands control of the view to the user
            if self._follow and (abs(dx) > 0.5 or abs(dy) > 0.5):
                self._follow = False
                self.follow_changed.emit(False)
            self._pan = (self._pan[0] + dx, self._pan[1] + dy)
            self._drag_last = (ev.position().x(), ev.position().y())
            self.update()

    def mouseReleaseEvent(self, ev):  # noqa: N802 (Qt naming)
        self._drag_last = None

    # -------------------------------------------------------------- data
    def set_mosaic_layer(self, rgb: np.ndarray, origin_x: float, origin_y: float,
                         scan_per_px: float) -> None:
        """Phase 9: stitched RGB mosaic base layer in scan coordinates."""
        h, w = rgb.shape[:2]
        self._mosaic_qimg = QImage(rgb.data, w, h, 3 * w,
                                   QImage.Format.Format_RGB888).copy()
        self._mosaic_rect_scan = (origin_x, origin_y,
                                  origin_x + w * scan_per_px,
                                  origin_y + h * scan_per_px)

    def set_mosaic_overview(self, rgb: np.ndarray, origin_x: float,
                            origin_y: float, scan_per_px: float) -> None:
        self._pending_mosaic = (np.ascontiguousarray(rgb), origin_x, origin_y,
                                scan_per_px)

    def set_live(self, live: Optional[dict]) -> None:
        """Live FOV from LivePoseTracker.snapshot(): x, y, w, h (map px),
        valid, status, scale (1.0 at the reference objective)."""
        self._live = live
        self.update()

    def set_region(self, region) -> None:
        """The ONE authoritative monolayer region (RegionMask). Its image is
        rebuilt only when the scan map version changes."""
        self._region = region
        self.update()

    def set_observed(self, mask: Optional[np.ndarray]) -> None:
        """Trail observed at 100x (bool mask on the region grid) or None."""
        self._observed = mask
        self.update()

    def set_holes(self, holes: List[Tuple[float, float, float, float]]) -> None:
        """Interior UNSCANNED gaps as (cx, cy, w, h) scan-coord tuples - Phase 10 §2."""
        self._holes = list(holes)
        self._hole_rects = [
            (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
            for (cx, cy, w, h) in holes
        ]
        self.update()

    def set_revisit(self, points: List[dict], target_idx: int = -1) -> None:
        """Phase 13: revisit candidates ({x_scan, y_scan, ...}) + the active
        target, drawn as numbered magenta markers (§6)."""
        self._revisit = list(points)
        self._revisit_target = int(target_idx)
        self.update()

    def set_data(self, fields: List[FieldFootprint],
                 monolayer_rects=None,
                 current_pos: Optional[Tuple[float, float]] = None,
                 explore_fields: Optional[List[FieldFootprint]] = None,
                 sweeps: Optional[List[dict]] = None,
                 sweep_trails: Optional[List[List[Tuple[float, float]]]] = None) -> None:
        """40x survey ``fields`` (provisional ones dashed), the 100x
        ``explore_fields`` layer and the multi-sweep trajectories. The
        monolayer region itself arrives via set_region (one source)."""
        self._fields = fields
        self._explore = explore_fields or []
        self._sweeps = sweeps or []
        self._sweep_trails = sweep_trails or []
        if self._pending_mosaic is not None:
            rgb, ox, oy, sc = self._pending_mosaic
            h8, w8 = rgb.shape[:2]
            self._mosaic_qimg = QImage(rgb.data, w8, h8, 3 * w8,
                                       QImage.Format.Format_RGB888).copy()
            self._mosaic_rect_scan = (ox, oy, ox + w8 * sc, oy + h8 * sc)
            self._pending_mosaic = None
        if current_pos is not None and not self._live:
            self._live = {"x": float(current_pos[0]), "y": float(current_pos[1]),
                          "w": 0.0, "h": 0.0, "valid": True, "status": "OK",
                          "scale": 1.0}
        self.update()

    # -------------------------------------------------------------- paint
    def _rebuild_region_cache(self) -> None:
        region = self._region
        key = (id(region), region.version, region.cell, region.origin_x, region.origin_y)
        if key == self._region_key:
            return
        self._region_key = key
        self._region_img = None
        self._region_polys = []
        self._observed_key = None
        if region is None or region.empty:
            return
        self._region_img = _mask_image(region.mono, COLOUR_MONO_FILL)
        polys = []
        for contour in getattr(region, "contours", []) or []:
            if len(contour) < 3:
                continue
            poly = QPolygonF([QPointF(float(x), float(y)) for x, y in contour])
            poly.append(poly.first())            # closed outline
            polys.append(poly)
        self._region_polys = polys

    def _follow_pan(self, live: dict, w: int, h: int) -> None:
        """Pan (never rescale) so the live FOV stays inside a margin."""
        if self._fit is None:
            return
        s = self._fit[2] * self._user_zoom
        cx, cy = self.to_widget_px(live["x"], live["y"])
        hw = max(8.0, live.get("w", 0.0) / 2.0 * s)
        hh = max(8.0, live.get("h", 0.0) / 2.0 * s)
        m = FOLLOW_MARGIN_PX
        left, right, top, bottom = cx - hw, cx + hw, cy - hh, cy + hh
        sx = sy = 0.0
        if right > w - m:
            sx = (w - m) - right
        if left + sx < m:
            sx = m - left
        if (right - left) > w - 2 * m:
            sx = w / 2.0 - cx                    # FOV wider than the view: centre it
        if bottom > h - m:
            sy = (h - m) - bottom
        if top + sy < m:
            sy = m - top
        if (bottom - top) > h - 2 * m:
            sy = h / 2.0 - cy
        if sx or sy:
            self._pan = (self._pan[0] + sx, self._pan[1] + sy)

    def paintEvent(self, ev):  # noqa: N802 (Qt naming)
        t0 = time.perf_counter()
        p = QPainter(self)
        try:
            self._paint(p)
        finally:
            p.end()
            self.last_paint_ms = (time.perf_counter() - t0) * 1000.0

    def _paint(self, p: QPainter) -> None:
        p.fillRect(self.rect(), QColor(16, 16, 16))
        w, h = self.width(), self.height()
        live = self._live
        region = self._region
        region_ok = region is not None and not region.empty
        state_txt = ""
        if live:
            state_txt = {"SURVEY_40X": "40x survey", "EXPLORING_100X": "100x explore",
                         "LOCALIZING": "verifying position"}.get(
                live.get("objective_state", ""), "switching objective")
        p.setPen(QPen(QColor(120, 120, 120), 1))
        p.drawText(6, 14, f"SCAN MAP - view {self._user_zoom * 100:.0f}% - "
                          f"{'FOLLOW' if self._follow else 'drag pan'}"
                          + (f" - {state_txt}" if state_txt else "")
                          + ("" if (live and live.get("valid", True)) else
                             " - POSITION UNKNOWN"))
        if w < 40 or h < 40:
            return

        # ---- fit transform over COMMITTED content ------------------------
        xs0: List[float] = []
        ys0: List[float] = []
        xs1: List[float] = []
        ys1: List[float] = []
        for f in self._fields:
            xs0 += [f.x - f.w / 2]; ys0 += [f.y - f.h / 2]
            xs1 += [f.x + f.w / 2]; ys1 += [f.y + f.h / 2]
        for f in self._explore:
            xs0 += [f.x - f.w / 2]; ys0 += [f.y - f.h / 2]
            xs1 += [f.x + f.w / 2]; ys1 += [f.y + f.h / 2]
        if region_ok:
            bx0, by0, bx1, by1 = region.bbox
            xs0 += [bx0]; ys0 += [by0]; xs1 += [bx1]; ys1 += [by1]
        for trail in self._sweep_trails:
            for pt in trail:
                xs0.append(pt[0]); ys0.append(pt[1])
                xs1.append(pt[0]); ys1.append(pt[1])
        for rp in self._revisit:
            xs0.append(rp["x_scan"]); ys0.append(rp["y_scan"])
            xs1.append(rp["x_scan"]); ys1.append(rp["y_scan"])
        # The fit covers COMMITTED content only. The live FOV deliberately does
        # NOT take part: chasing it rescaled the whole map on every step
        # (2026-10-14 repair). FOLLOW mode keeps it visible by panning instead.
        if not xs0:
            if live and live.get("w"):
                # nothing committed yet: frame the FOV itself with room to move
                fw, fh = live["w"], live["h"]
                xs0, xs1 = [live["x"] - 1.6 * fw], [live["x"] + 1.6 * fw]
                ys0, ys1 = [live["y"] - 1.6 * fh], [live["y"] + 1.6 * fh]
            else:
                p.setPen(QPen(QColor(140, 140, 140), 1))
                p.drawText(8, h // 2, "waiting for the camera - the white frame is your live field of view")
                return
        min_x, min_y = min(xs0), min(ys0)
        span_x = max(1.0, max(xs1) - min_x)
        span_y = max(1.0, max(ys1) - min_y)
        scale = min(w / span_x, h / span_y)
        # CENTER-anchored fit: scan bbox centre -> widget centre, so the
        # zoom anchor (widget centre) is a pure scale of the fit (Phase 5)
        self._fit = ((min_x + max(xs1)) / 2.0, (min_y + max(ys1)) / 2.0, scale)
        if self._follow and live and live.get("valid", True):
            self._follow_pan(live, w, h)

        def to_px(x, y):
            return self.to_widget_px(x, y)

        # ---- Phase 9: stitched RGB mosaic base layer (scan-coord placement) ----
        mrect = self._mosaic_rect_scan
        if self._mosaic_qimg is not None and mrect:
            p0x, p0y = to_px(mrect[0], mrect[1])
            p1x, p1y = to_px(mrect[2], mrect[3])
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            p.drawImage(QRectF(p0x, p0y, p1x - p0x, p1y - p0y), self._mosaic_qimg)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # ---- Phase 6: sweep trajectories (faint polylines + start markers) ----
        for trail in self._sweep_trails:
            if len(trail) >= 2:
                p.setPen(QPen(QColor(120, 120, 150), 1, Qt.PenStyle.DashLine))
                pts_px = [to_px(x, y) for x, y in trail]
                for (ax, ay), (bx, by) in zip(pts_px, pts_px[1:]):
                    p.drawLine(int(ax), int(ay), int(bx), int(by))
        for sw in self._sweeps:
            sx, sy = to_px(sw["start_x"], sw["start_y"])
            p.setPen(QPen(QColor(200, 200, 255), 1))
            p.setBrush(QColor(60, 60, 110))
            p.drawEllipse(int(sx) - 7, int(sy) - 7, 14, 14)
            p.drawText(int(sx) - 3, int(sy) + 4, str(sw.get("sweep_id", "?")))

        # ---- Phase 10: UNSCANNED GAP holes (red translucent + hatch ticks) ----
        for hx0, hy0, hx1, hy1 in getattr(self, "_hole_rects", []) or []:
            ax0, ay0 = to_px(hx0, hy0)
            ax1, ay1 = to_px(hx1, hy1)
            fill = QColor("#b91c1c"); fill.setAlpha(56)
            p.fillRect(int(ax0), int(ay0),
                       max(2, int(ax1 - ax0)), max(2, int(ay1 - ay0)), fill)
            p.setPen(QPen(QColor(185, 28, 28), 1, Qt.PenStyle.DashLine))
            p.drawRect(int(ax0), int(ay0),
                       max(2, int(ax1 - ax0)), max(2, int(ay1 - ay0)))
            p.setPen(QPen(QColor(185, 28, 28), 1))
            p.drawText(int(ax0) + 4, int(ay0) + 6, "UNSCANNED GAP")

        # ---- 40x survey footprints (class colours; provisional = dashed) ----
        # (below the green monolayer layer, which is painted after them)
        for f in self._fields:
            colour = QColor(CLASS_COLORS.get(f.raw_class, "#888888"))
            alpha = 90 if f.raw_class == "MONOLAYER" else 130
            colour.setAlpha(alpha)
            x0, y0 = to_px(f.x - f.w / 2, f.y - f.h / 2)
            x1, y1 = to_px(f.x + f.w / 2, f.y + f.h / 2)
            p.fillRect(int(x0), int(y0),
                       max(2, int(x1 - x0)), max(2, int(y1 - y0)), colour)
            style = (Qt.PenStyle.DashLine if getattr(f, "provisional", False)
                     else Qt.PenStyle.SolidLine)
            p.setPen(QPen(QColor(colour.red(), colour.green(), colour.blue(), 255), 1, style))
            p.drawRect(int(x0), int(y0),
                       max(2, int(x1 - x0)), max(2, int(y1 - y0)))
            if f.human_label:
                p.setPen(QPen(QColor(255, 255, 255), 2))
                p.drawLine(int(x0) + 2, int(y0) + 6, int(x0) + 6, int(y0) + 2)
                p.setPen(QPen(QColor(200, 200, 200), 1))

        # ---- ONE authoritative monolayer layer (spec §25/§34) --------------
        if region_ok:
            self._rebuild_region_cache()
            bx0, by0, bx1, by1 = region.bbox
            gx0, gy0 = to_px(bx0, by0)
            gx1, gy1 = to_px(bx1, by1)
            target = QRectF(gx0, gy0, gx1 - gx0, gy1 - gy0)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            if self._observed is not None:
                if self._observed_key != id(self._observed):
                    self._observed_img = _mask_image(self._observed, COLOUR_OBSERVED)
                    self._observed_key = id(self._observed)
                if self._observed_img is not None:
                    p.setOpacity(0.28)
                    p.drawImage(target, self._observed_img)
            if self._region_img is not None:
                p.setOpacity(0.45)
                p.drawImage(target, self._region_img)
            p.setOpacity(1.0)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            # green boundary ON TOP of the survey footprints (spec §12/§34): the
            # operator always sees where the mapped monolayer ends
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setPen(QPen(COLOUR_MONO_LINE, 2))
            for poly in self._region_polys:
                pts = [to_px(pt.x(), pt.y()) for pt in poly]
                for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                    p.drawLine(QPointF(ax, ay), QPointF(bx, by))
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        # ---- 100x exploration: previously captured fields (purple) ----------
        for f in self._explore:
            x0, y0 = to_px(f.x - f.w / 2, f.y - f.h / 2)
            x1, y1 = to_px(f.x + f.w / 2, f.y + f.h / 2)
            fill = QColor(COLOUR_EXPLORE); fill.setAlpha(70)
            p.fillRect(int(x0), int(y0),
                       max(2, int(x1 - x0)), max(2, int(y1 - y0)), fill)
            p.setPen(QPen(COLOUR_EXPLORE, 1))
            p.drawRect(int(x0), int(y0), max(2, int(x1 - x0)), max(2, int(y1 - y0)))

        # ---- Phase 13: revisit points (numbered magenta) + active target ----
        for ri, rp in enumerate(self._revisit):
            rx, ry = to_px(rp["x_scan"], rp["y_scan"])
            is_target = (ri == self._revisit_target)
            ring = QColor(220, 60, 220) if is_target else QColor(170, 80, 170)
            p.setPen(QPen(ring, 2 if is_target else 1))
            p.setBrush(QColor(16, 16, 16))
            r = 8 if is_target else 6
            p.drawEllipse(int(rx) - r, int(ry) - r, 2 * r, 2 * r)
            p.setPen(QPen(ring, 1))
            p.drawText(int(rx) - 3, int(ry) + 4, str(ri + 1))
            if is_target:
                p.setPen(QPen(QColor(220, 60, 220), 1, Qt.PenStyle.DashLine))
                p.drawLine(int(rx) - 14, int(ry), int(rx) + 14, int(ry))
                p.drawLine(int(rx), int(ry) - 14, int(rx), int(ry) + 14)

        # ---- current live FOV (spec §11/§12) --------------------------------
        if live is not None and live.get("w"):
            self._paint_fov(p, live, w, h, to_px)
        elif live is not None:
            cx0, cy0 = to_px(live["x"], live["y"])
            ix, iy = int(min(max(cx0, 12), w - 12)), int(min(max(cy0, 12), h - 12))
            p.setPen(QPen(COLOUR_FOV_REF, 2))
            p.drawLine(ix - 6, iy, ix + 6, iy)
            p.drawLine(ix, iy - 6, ix, iy + 6)

    def _paint_fov(self, p: QPainter, live: dict, w: int, h: int, to_px) -> None:
        high = float(live.get("scale", 1.0)) < 0.999
        valid = bool(live.get("valid", True))
        colour = COLOUR_FOV_LOST if not valid else (COLOUR_FOV_HIGH if high else COLOUR_FOV_REF)
        label = ("100x" if high else "40x") + ("" if valid else " (last known)")
        fx0, fy0 = to_px(live["x"] - live["w"] / 2, live["y"] - live["h"] / 2)
        fx1, fy1 = to_px(live["x"] + live["w"] / 2, live["y"] + live["h"] / 2)
        style = Qt.PenStyle.SolidLine if valid else Qt.PenStyle.DashLine
        if fx1 < 0 or fx0 > w or fy1 < 0 or fy0 > h:
            # off-screen (follow off): marker pinned to the edge + arrow toward
            # the true direction (spec §11) - the pose itself is never clamped
            m = 16
            cx0, cy0 = to_px(live["x"], live["y"])
            ix, iy = int(min(max(cx0, m), w - m)), int(min(max(cy0, m), h - m))
            dx_real, dy_real = cx0 - ix, cy0 - iy
            n = (dx_real ** 2 + dy_real ** 2) ** 0.5 or 1.0
            p.setPen(QPen(colour, 2))
            p.drawLine(ix, iy, int(ix + dx_real / n * 12), int(iy + dy_real / n * 12))
            p.setPen(QPen(colour, 1))
            p.drawText(ix + 6 if dx_real <= 0 else ix - 92, iy - 6,
                       f"{label} FOV off-view ->" if dx_real > 0 else f"<- {label} FOV off-view")
            return
        p.setPen(QPen(colour, 2, style))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(fx0, fy0, fx1 - fx0, fy1 - fy0))
        # centre tick (continuity with the long-standing crosshair)
        cx0, cy0 = to_px(live["x"], live["y"])
        p.setPen(QPen(colour, 1))
        p.drawLine(int(cx0) - 6, int(cy0), int(cx0) + 6, int(cy0))
        p.drawLine(int(cx0), int(cy0) - 6, int(cx0), int(cy0) + 6)
        p.drawText(int(fx0) + 3, max(12, int(fy0) - 4), f"{label} FOV")
