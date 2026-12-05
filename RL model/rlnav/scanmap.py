"""Scan map of analysed fields with MERGED monolayer blocks.

Every analysed field is a footprint rectangle in the operator's frame
(x right, y up, pixels of the capture resolution), centred on the field's
position. Monolayer-confirmed footprints that overlap or touch are merged
into ONE block (a single outline) - two neighbouring monolayer frames are
shown as one bigger frame, never as two outlines with a seam.

The union geometry re-uses the project's proven helpers from the copied
``src/live/scan_map.py`` (``union_rects``, ``point_in_any``) and the
``merge_close_rects`` tolerance merge of the copied scan-map panel.
"""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .paths import use_project_copy

use_project_copy()

from src.live.scan_map import union_rects  # noqa: E402  (copied project module)

Rect = Tuple[float, float, float, float]       # x0, y0, x1, y1

CLASS_COLORS = {"THICK": "#d32f2f", "MONO": "#2e7d32", "THIN": "#1565c0"}


@dataclass
class Footprint:
    id: int
    t: float
    x: float
    y: float
    w: float
    h: float
    cls: str                       # model class: THICK / MONO / THIN
    rule: str = ""                 # hard-coded verdict (TOO_THICK / MONOLAYER / ...)
    confirmed: bool = False        # monolayer confirmed by the hard-coded rule
    level: float = 1.0
    rbc_count: int = -1


def merge_close_rects(rects, tol):
    """Absorb sliver/staircase fragments: rects whose boxes touch within ``tol``
    merge into their bounding union (copied from the project's scan-map panel)."""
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


class ScanMapLite:
    """Thread-safe list of footprints + merged monolayer blocks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fields: List[Footprint] = []
        self._next_id = 1

    # ------------------------------------------------------------------
    def reset(self) -> None:
        with self._lock:
            self._fields.clear()
            self._next_id = 1

    def add(self, x: float, y: float, w: float, h: float, cls: str, rule: str = "",
            confirmed: bool = False, level: float = 1.0, rbc_count: int = -1) -> Footprint:
        fp = Footprint(id=self._next_id, t=time.time(), x=float(x), y=float(y), w=float(w),
                       h=float(h), cls=cls, rule=rule or "", confirmed=bool(confirmed),
                       level=float(level), rbc_count=int(rbc_count))
        with self._lock:
            self._next_id += 1
            self._fields.append(fp)
        return fp

    def fields(self) -> List[Footprint]:
        with self._lock:
            return list(self._fields)

    def count(self) -> int:
        with self._lock:
            return len(self._fields)

    # ------------------------------------------------------------------
    @staticmethod
    def rect_of(fp: Footprint) -> Rect:
        return (fp.x - fp.w / 2.0, fp.y - fp.h / 2.0, fp.x + fp.w / 2.0, fp.y + fp.h / 2.0)

    def monolayer_rects(self) -> List[Rect]:
        return [self.rect_of(f) for f in self.fields() if f.confirmed]

    def blocks(self) -> List[Rect]:
        """Merged monolayer blocks (one rectangle per connected group)."""
        rects = self.monolayer_rects()
        if not rects:
            return []
        union = union_rects(rects)
        x0 = min(r[0] for r in union); y0 = min(r[1] for r in union)
        x1 = max(r[2] for r in union); y1 = max(r[3] for r in union)
        tol = max(24.0, 0.06 * ((x1 - x0) + (y1 - y0)))
        return merge_close_rects(union, tol)

    def coverage_fraction(self, rect: Rect) -> float:
        """Fraction of ``rect`` already covered by merged monolayer blocks."""
        blocks = self.blocks()
        rx0, ry0, rx1, ry1 = rect
        area = max(1e-6, (rx1 - rx0) * (ry1 - ry0))
        covered = 0.0
        for bx0, by0, bx1, by1 in blocks:
            ix = max(0.0, min(rx1, bx1) - max(rx0, bx0))
            iy = max(0.0, min(ry1, by1) - max(ry0, by0))
            covered += ix * iy
        return min(1.0, covered / area)

    def bounds(self) -> Optional[Tuple[float, float, float, float]]:
        fs = self.fields()
        if not fs:
            return None
        return (min(f.x - f.w / 2 for f in fs), min(f.y - f.h / 2 for f in fs),
                max(f.x + f.w / 2 for f in fs), max(f.y + f.h / 2 for f in fs))

    def summary(self) -> Dict:
        fs = self.fields()
        conf = [f for f in fs if f.confirmed]
        return {"fields": len(fs), "confirmed_monolayer": len(conf), "blocks": len(self.blocks()),
                "block_area_px2": float(sum((r[2] - r[0]) * (r[3] - r[1]) for r in self.blocks()))}

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "frame": "operator frame: x right, y up, px at capture resolution",
            "saved_at": time.time(),
            "fields": [asdict(f) for f in self.fields()],
            "blocks": [list(b) for b in self.blocks()],
            "summary": self.summary()}, indent=2), encoding="utf-8")
