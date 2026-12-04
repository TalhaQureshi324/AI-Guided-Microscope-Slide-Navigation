"""Authoritative monolayer region + FULL-FOOTPRINT containment (spec §25-30).

One mask is the single source of truth for both the green area drawn on the
scan map and the 100x navigation warnings:

  * live survey  -> ``ScanMap.monolayer_region()`` rasterizes the CONFIDENTLY
    registered, non-demoted MONOLAYER footprints (same rule that owns the
    green boundary: ``scan_map.green_min_reg_confidence``);
  * frozen survey -> ``RegionMask.from_survey()`` wraps the finalized
    semantic mask.

Containment is computed over the WHOLE current field of view, not its centre:

    inside_frac          = area(FOV intersect monolayer)            / area(FOV)
    outside_scanned_frac = area(FOV intersect scanned & ~monolayer) / area(FOV)
    unknown_frac         = area(FOV outside scanned territory)      / area(FOV)

using exact per-cell fractional overlap (no bounding-rectangle approximation),
so holes, disconnected regions and curved boundaries are honoured. Unknown
gaps are never filled to make the boundary look continuous.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

C_UNKNOWN = "POSITION UNKNOWN"
C_NONE = "NO MAPPED MONOLAYER"
C_FULL = "FULLY INSIDE MONOLAYER"
C_EDGE = "APPROACHING MONOLAYER EDGE"
C_PARTIAL = "PARTIALLY OUTSIDE MONOLAYER"
C_OUTSIDE = "OUTSIDE MAPPED MONOLAYER"
C_UNSCANNED = "ENTERING UNSCANNED REGION"


def direction_word(ux: float, uy: float) -> str:
    """Operator-facing direction words in calibrated MAP coordinates (+x right,
    +y down - the operator-verified view convention)."""
    if abs(ux) < 1e-6 and abs(uy) < 1e-6:
        return ""
    ang = math.degrees(math.atan2(-uy, ux))          # map y grows downward
    table = [(0, "RIGHT"), (45, "UP-RIGHT"), (90, "UP"), (135, "UP-LEFT"),
             (180, "LEFT"), (-135, "DOWN-LEFT"), (-90, "DOWN"), (-45, "DOWN-RIGHT")]
    return min(table, key=lambda t: min(abs(ang - t[0]), 360 - abs(ang - t[0])))[1]


@dataclass
class RegionMask:
    version: int
    source: str                                   # "live" | "frozen"
    origin_x: float
    origin_y: float
    cell: float                                   # scan px per cell
    mono: np.ndarray                              # bool (gh, gw): mapped monolayer
    scanned: Optional[np.ndarray] = None          # bool: captured (40x) territory
    contours: List[List[Tuple[float, float]]] = field(default_factory=list)
    _dist_in: Optional[np.ndarray] = field(default=None, repr=False)
    _dist_out: Optional[np.ndarray] = field(default=None, repr=False)
    _cells: Optional[np.ndarray] = field(default=None, repr=False)
    _fit_cache: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------
    @property
    def empty(self) -> bool:
        return self.mono is None or self.mono.size == 0 or not bool(self.mono.any())

    @property
    def bbox(self):
        """(x0, y0, x1, y1) scan px of the whole grid."""
        gh, gw = (self.mono.shape if self.mono is not None and self.mono.ndim == 2
                  else (0, 0))
        return (self.origin_x, self.origin_y,
                self.origin_x + gw * self.cell, self.origin_y + gh * self.cell)

    @classmethod
    def from_survey(cls, ref) -> "RegionMask":
        """Wrap a finalized SurveyReference (frozen geometry)."""
        scanned = None
        if ref.coverage_grid is not None:
            try:
                scanned = np.asarray(ref.coverage_grid) > 0
            except Exception:  # noqa: BLE001
                scanned = None
        mono = np.asarray(ref.monolayer_mask, dtype=bool)
        if scanned is not None and scanned.shape != mono.shape:
            scanned = None
        contours = extract_mask_contours(mono, float(ref.origin_x),
                                         float(ref.origin_y), float(ref.cell))
        return cls(version=-1, source="frozen", origin_x=float(ref.origin_x),
                   origin_y=float(ref.origin_y), cell=float(ref.cell),
                   mono=mono, scanned=scanned, contours=contours)

    # ------------------------------------------------------------------
    def dist_in(self) -> np.ndarray:
        """Distance (in grid cells) from each monolayer cell centre to the
        nearest boundary of the monolayer mask. 1-cell False padding ensures
        array borders always act as outside."""
        if self._dist_in is None:
            padded = np.pad(self.mono.astype(np.uint8), 1, constant_values=0)
            dt = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
            # outer boundary cell has dt=1.0 -> its centre is 0.5 cells from edge
            self._dist_in = np.where(self.mono, np.maximum(0.0, dt - 0.5), 0.0)
        return self._dist_in

    def dist_out(self) -> np.ndarray:
        """Distance (in grid cells) from each non-monolayer cell to monolayer."""
        if self._dist_out is None:
            if not self.mono.any():
                self._dist_out = np.full(self.mono.shape, float("inf"), dtype=np.float32)
            else:
                self._dist_out = cv2.distanceTransform(
                    (~self.mono).astype(np.uint8), cv2.DIST_L2, 5)
        return self._dist_out

    def mono_cells(self) -> np.ndarray:
        """(N, 2) scan-px centres of all monolayer cells (cached)."""
        if self._cells is None:
            rc = np.argwhere(self.mono)
            self._cells = np.column_stack((
                self.origin_x + (rc[:, 1] + 0.5) * self.cell,
                self.origin_y + (rc[:, 0] + 0.5) * self.cell)) if rc.size else \
                np.zeros((0, 2), np.float64)
        return self._cells

    def safe_centers(self, fov_w: float, fov_h: float) -> np.ndarray:
        """(M, 2) scan-px centres where the FULL FOV fits inside the monolayer
        (spec §30). Falls back to deepest interior / all monolayer cells when
        the monolayer is narrower than one FOV."""
        kw = max(1, int(math.ceil(fov_w / max(self.cell, 1e-6))))
        kh = max(1, int(math.ceil(fov_h / max(self.cell, 1e-6))))
        key = (kw, kh)
        cached = self._fit_cache.get(key)
        if cached is not None:
            return cached
        # Eroding with an odd (2*hr+1, 2*hc+1) box kernel guarantees that a FOV
        # centred at any surviving cell lies completely inside self.mono.
        hc = max(0, int(math.ceil((fov_w / 2.0) / max(self.cell, 1e-6))))
        hr = max(0, int(math.ceil((fov_h / 2.0) / max(self.cell, 1e-6))))
        padded = np.pad(self.mono.astype(np.uint8), ((hr + 1, hr + 1), (hc + 1, hc + 1)),
                        constant_values=0)
        kernel = np.ones((2 * hr + 1, 2 * hc + 1), dtype=np.uint8)
        eroded = cv2.erode(padded, kernel)[hr + 1:hr + 1 + self.mono.shape[0],
                                           hc + 1:hc + 1 + self.mono.shape[1]] > 0
        rc = np.argwhere(eroded)
        if rc.size:
            pts = np.column_stack((
                self.origin_x + (rc[:, 1] + 0.5) * self.cell,
                self.origin_y + (rc[:, 0] + 0.5) * self.cell))
        else:
            pts = self.mono_cells()
        self._fit_cache[key] = pts
        return pts

    # ------------------------------------------------------------------
    def weights(self, rect):
        """(r0, r1, c0, c1, w): exact overlap AREA of each grid cell with
        ``rect``, or None when the rect misses the grid entirely."""
        if self.mono is None or self.mono.ndim != 2:
            return None
        x0, y0, x1, y1 = rect
        gh, gw = self.mono.shape
        c0 = max(0, int(math.floor((x0 - self.origin_x) / self.cell)))
        c1 = min(gw, int(math.ceil((x1 - self.origin_x) / self.cell)))
        r0 = max(0, int(math.floor((y0 - self.origin_y) / self.cell)))
        r1 = min(gh, int(math.ceil((y1 - self.origin_y) / self.cell)))
        if c1 <= c0 or r1 <= r0:
            return None
        xe = self.origin_x + np.arange(c0, c1 + 1) * self.cell
        ye = self.origin_y + np.arange(r0, r1 + 1) * self.cell
        ox = np.clip(np.minimum(x1, xe[1:]) - np.maximum(x0, xe[:-1]), 0.0, None)
        oy = np.clip(np.minimum(y1, ye[1:]) - np.maximum(y0, ye[:-1]), 0.0, None)
        return r0, r1, c0, c1, oy[:, None] * ox[None, :]

    def rasterize(self, rects) -> np.ndarray:
        """Bool mask of ``rects`` on this grid (cells whose centre lies in a rect)."""
        mask = np.zeros(self.mono.shape, dtype=bool)
        for (x0, y0, x1, y1) in rects:
            c0 = int(math.ceil((x0 - self.origin_x) / self.cell - 0.5))
            c1 = int(math.ceil((x1 - self.origin_x) / self.cell - 0.5))
            r0 = int(math.ceil((y0 - self.origin_y) / self.cell - 0.5))
            r1 = int(math.ceil((y1 - self.origin_y) / self.cell - 0.5))
            c0, c1 = max(0, c0), min(mask.shape[1], c1)
            r0, r1 = max(0, r0), min(mask.shape[0], r1)
            if c1 > c0 and r1 > r0:
                mask[r0:r1, c0:c1] = True
        return mask


def extract_mask_contours(mask: np.ndarray, origin_x: float, origin_y: float,
                          cell: float) -> List[List[Tuple[float, float]]]:
    """Exact outer + interior-hole contours of a boolean mask in scan coords.

    No morphological closing or gap filling (spec §25/§34). Uses pixel-edge
    coordinates so the drawn green contour aligns directly with the mask."""
    if mask is None or mask.ndim != 2 or not bool(mask.any()):
        return []
    # Upscale 2x so every 1-cell border traces its true outer rectangle edges
    # cleanly without collapsing 1-cell-thin strips or shifting by 0.5 cell.
    up = np.repeat(np.repeat(mask.astype(np.uint8) * 255, 2, axis=0), 2, axis=1)
    padded = np.pad(up, 1, constant_values=0)
    found = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cnts = found[0] if isinstance(found, tuple) else found
    out: List[List[Tuple[float, float]]] = []
    for cnt in cnts:
        pts = [(origin_x + (float(pt[0][0]) - 0.5) * (cell * 0.5),
                origin_y + (float(pt[0][1]) - 0.5) * (cell * 0.5)) for pt in cnt]
        if len(pts) >= 3:
            out.append(pts)
    return out


def footprint_containment(region: Optional[RegionMask], rect, *,
                          ppm: float = 4.0,
                          edge_margin_px: float = 40.0,
                          fully_inside_frac: float = 0.99,
                          partial_min_frac: float = 0.01,
                          unscanned_warn_frac: float = 0.05,
                          observed: Optional[np.ndarray] = None,
                          captured: Optional[np.ndarray] = None) -> Dict:
    """Pure full-footprint geometry for one FOV rect ``(x0, y0, x1, y1)`` in
    scan px (spec §26-30). Physical distances use ``px / ppm`` (spec §31)."""
    ppm = max(1e-9, float(ppm))
    out: Dict = {
        "state": C_NONE,
        "inside_frac": 0.0,
        "outside_frac": 1.0,
        "outside_scanned_frac": 0.0,
        "unknown_frac": 1.0,
        "entering_unscanned": False,
        "margin_frac": 0.0,
        "explored_frac": None,
        "captured_frac": None,
        "edge_dist_px": None,
        "edge_dist_um": None,
        "nearest_dist_px": None,
        "nearest_dist_um": None,
        "guidance": None,
        "direction": "",
        "hint": "",
        "source": region.source if region is not None else "",
    }
    if region is None or region.empty or rect is None:
        return out

    x0, y0, x1, y1 = rect
    fov_w, fov_h = max(1e-6, x1 - x0), max(1e-6, y1 - y0)
    area = fov_w * fov_h
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    wt = region.weights(rect)
    if wt is None:
        inside = 0.0
        scanned_f = 0.0
        unknown = 1.0
        outside_scanned = 0.0
        margin = 0.0
        explored = 0.0 if observed is not None else None
        captured_f = 0.0 if captured is not None else None
        edge = 0.0
        cells = region.mono_cells()
        near = float(np.hypot(cells[:, 0] - cx, cells[:, 1] - cy).min()) if cells.size else float("inf")
    else:
        r0, r1, c0, c1, w = wt
        sub = (slice(r0, r1), slice(c0, c1))

        def frac(mask):
            return float((w * (mask[sub] if mask is not None else False)).sum() / area)

        inside = min(1.0, max(0.0, frac(region.mono)))
        if region.scanned is not None:
            scanned_f = min(1.0, max(0.0, frac(region.scanned)))
            # Area outside the grid bbox is ALSO unscanned territory
            unknown = max(0.0, 1.0 - scanned_f)
            outside_scanned = max(0.0, scanned_f - inside)
        else:
            unknown = max(0.0, 1.0 - inside)
            outside_scanned = 0.0

        din_px = region.dist_in()[sub] * region.cell
        safe = (din_px >= edge_margin_px) & region.mono[sub]
        margin = min(1.0, max(0.0, float((w * safe).sum() / area)))
        explored = min(1.0, max(0.0, frac(observed))) if observed is not None else None
        captured_f = min(1.0, max(0.0, frac(captured))) if captured is not None else None

        has = w > 0
        if inside >= fully_inside_frac:
            # Minimum clearance from ANY covered cell of the FOV to the edge
            edge = float(np.where(has, din_px, np.inf).min())
        else:
            edge = 0.0
        near = float(np.where(has, region.dist_out()[sub] * region.cell, np.inf).min())

    outside = max(0.0, 1.0 - inside)
    entering_unscanned = bool(unknown >= unscanned_warn_frac)

    # Guidance vector toward the nearest location where the FULL FOV fits (§30).
    # Average cells tied at the minimum distance so symmetric centres (e.g.
    # between two grid rows) yield a clean axis-aligned direction.
    targets = region.safe_centers(fov_w, fov_h)
    if targets.size:
        dt = np.hypot(targets[:, 0] - cx, targets[:, 1] - cy)
        dmin = float(dt.min())
        tied = targets[dt <= dmin + 0.25 * region.cell]
        tx, ty = float(tied[:, 0].mean()), float(tied[:, 1].mean())
        vx, vy = tx - cx, ty - cy
        vn = math.hypot(vx, vy)
        if vn > 1e-6:
            out["guidance"] = (vx / vn, vy / vn)
        if not math.isfinite(near):
            near = dmin

    # State classification (spec §27 & Test E §40)
    if inside >= fully_inside_frac:
        state = C_FULL if edge >= edge_margin_px else C_EDGE
    elif inside >= partial_min_frac:
        state = C_PARTIAL
    else:
        state = C_OUTSIDE

    near_val = round(near, 1) if math.isfinite(near) else None
    out.update({
        "state": state,
        "inside_frac": round(inside, 4),
        "outside_frac": round(outside, 4),
        "outside_scanned_frac": round(outside_scanned, 4),
        "unknown_frac": round(unknown, 4),
        "entering_unscanned": entering_unscanned,
        "margin_frac": round(margin, 4),
        "explored_frac": (round(explored, 4) if explored is not None else None),
        "captured_frac": (round(captured_f, 4) if captured_f is not None else None),
        "edge_dist_px": round(edge, 1),
        "edge_dist_um": round(edge / ppm, 1),
        "nearest_dist_px": near_val,
        "nearest_dist_um": (round(near_val / ppm, 1) if near_val is not None else None),
    })

    g = out["guidance"]
    if state in (C_OUTSIDE, C_PARTIAL) and g is not None:
        out["direction"] = direction_word(*g)
        suffix = " (UNSCANNED REGION)" if entering_unscanned else ""
        out["hint"] = f"MOVE {out['direction']} — RETURN TOWARD MAPPED MONOLAYER{suffix}"
    elif state == C_EDGE:
        # Move away from the portion of the FOV that entered the warning margin
        if wt is not None:
            out["direction"] = _away_from_edge(region, sub, has, cx, cy, edge_margin_px)
        elif g is not None:
            out["direction"] = direction_word(*g)
        out["hint"] = (f"MOVE {out['direction']} — APPROACHING BOUNDARY"
                       if out["direction"] else "APPROACHING BOUNDARY")
    elif state == C_FULL:
        if explored is not None and explored >= 0.85:
            out["hint"] = "ALREADY EXPLORED"
        else:
            out["hint"] = "CAPTURE READY — NEW MONOLAYER AREA"
    return out


def _away_from_edge(region: RegionMask, sub, has, cx: float, cy: float,
                    edge_margin_px: float = 40.0) -> str:
    din_px = region.dist_in()[sub] * region.cell
    near_mask = has & (din_px < edge_margin_px)
    if not near_mask.any():
        r, c = np.unravel_index(np.argmin(np.where(has, din_px, np.inf)), din_px.shape)
        rs, cs = np.array([r]), np.array([c])
    else:
        rs, cs = np.where(near_mask)
    rr0, cc0 = sub[0].start, sub[1].start
    px = region.origin_x + (cc0 + float(cs.mean()) + 0.5) * region.cell
    py = region.origin_y + (rr0 + float(rs.mean()) + 0.5) * region.cell
    ux, uy = cx - px, cy - py
    n = math.hypot(ux, uy)
    return direction_word(ux / n, uy / n) if n > 1e-6 else ""


class ContainmentTracker:
    """Stateful wrapper: thresholds + modest hysteresis so the banner cannot
    flicker on 1-2 px jitter without hiding real boundary crossings (spec §27)."""

    def __init__(self, cfg: Optional[Dict] = None) -> None:
        ex = (cfg or {}).get("explore", {}) or {}
        survey = (cfg or {}).get("survey", {}) or {}
        ref_name = str(survey.get("reference_objective", "40x"))
        ref_spec = (survey.get("objectives") or {}).get(ref_name, {})
        self.ppm = float(ref_spec.get("pixels_per_micron", 4.0)
                         if isinstance(ref_spec, dict) else (ref_spec or 4.0))
        self.edge_margin_px = float(ex.get("edge_margin_px", 40.0))
        self.fully_inside_frac = float(ex.get("fully_inside_frac", 0.99))
        self.partial_min_frac = float(ex.get("partial_min_frac", 0.01))
        self.partial_exit_frac = float(ex.get("partial_exit_frac", 0.005))
        self.unscanned_warn_frac = float(ex.get("unscanned_warn_frac", 0.05))
        self.hysteresis_px = float(ex.get("hysteresis_px", 4.0))
        self.state: Optional[str] = None

    def reset(self) -> None:
        self.state = None

    def update(self, region: Optional[RegionMask], rect, valid: bool,
               observed: Optional[np.ndarray] = None,
               captured: Optional[np.ndarray] = None) -> Dict:
        if not valid or rect is None:
            self.state = C_UNKNOWN
            return {
                "state": C_UNKNOWN, "inside_frac": None, "outside_frac": None,
                "outside_scanned_frac": None, "unknown_frac": None,
                "entering_unscanned": False, "margin_frac": None,
                "explored_frac": None, "captured_frac": None,
                "edge_dist_px": None, "edge_dist_um": None,
                "nearest_dist_px": None, "nearest_dist_um": None,
                "guidance": None, "direction": "", "hint": "", "source": "",
            }
        res = footprint_containment(
            region, rect, ppm=self.ppm, edge_margin_px=self.edge_margin_px,
            fully_inside_frac=self.fully_inside_frac,
            partial_min_frac=self.partial_min_frac,
            unscanned_warn_frac=self.unscanned_warn_frac,
            observed=observed, captured=captured,
        )
        prev, raw = self.state, res["state"]
        state = raw
        if raw in (C_FULL, C_EDGE, C_PARTIAL, C_OUTSIDE) and prev is not None:
            # clearances are quantised in grid cells, so the hysteresis must be
            # at least one cell wide or it never engages (measured: a 4 px
            # hysteresis against 20 px cells let the banner flicker)
            hyst = (max(self.hysteresis_px, float(region.cell))
                    if region is not None else self.hysteresis_px)
            if (prev == C_FULL and raw == C_EDGE
                    and (res["edge_dist_px"] or 0.0)
                    >= self.edge_margin_px - hyst):
                state = C_FULL
            elif (prev in (C_FULL, C_EDGE, C_PARTIAL) and raw == C_OUTSIDE
                  and (res["inside_frac"] or 0.0) >= self.partial_exit_frac):
                state = C_PARTIAL
        self.state = state
        res["state"] = state
        return res
