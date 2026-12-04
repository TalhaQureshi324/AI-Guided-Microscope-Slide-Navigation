#!/usr/bin/env python
"""Export a stitched mosaic of ONLY the monolayer fields from a live session.

Reads <session>/scan_map.json, takes every field classified MONOLAYER (not
demoted), loads its saved keyframe and composites them at their registered
map positions.

Composition = PAINTER'S ALGORITHM (2026-12-02): frames are applied in
capture order, each fully opaque in its interior with a narrow feathered
edge. The old weighted-average blend averaged overlapping frames with
slightly different exposure/registration -> washed colours and ghosted
"moved" cells. Sequential compositing keeps every cell crisp and at full
colour; seams blend only across a narrow band.

Usage (cellpose_env python):
    python scripts\\export_monolayer_stitch.py                # latest session
    python scripts\\export_monolayer_stitch.py <session_dir>  # specific one

Output: <session_dir>/monolayer_stitch/mosaic.png (+ coverage mask +
placements.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

FEATHER_FRAC = 0.12   # narrow soft edge between neighbouring fields


def latest_session() -> Path:
    root = REPO_ROOT / "outputs"
    cands = sorted(root.glob("live_session_*/scan_map.json"),
                   key=lambda p: p.stat().st_mtime)
    if not cands:
        raise SystemExit("no sessions with scan_map.json found in outputs/")
    return cands[-1].parent


def edge_alpha(w: int, h: int, frac: float) -> np.ndarray:
    """1.0 in the interior, linear ramp to 0 across `frac` at each edge."""
    fx, fy = max(1, int(w * frac)), max(1, int(h * frac))
    ax = np.minimum(np.arange(w) / fx, np.arange(w)[::-1] / fx)[:w]
    ay = np.minimum(np.arange(h) / fy, np.arange(h)[::-1] / fy)[:h]
    ax = np.clip(ax, 0.0, 1.0)
    ay = np.clip(ay, 0.0, 1.0)
    return np.outer(ay, ax).astype(np.float32)


def main() -> int:
    session = (Path(sys.argv[1]) if len(sys.argv) > 1
               else latest_session()).resolve()
    scan_map_path = session / "scan_map.json"
    if not scan_map_path.exists():
        raise SystemExit(f"no scan_map.json in {session}")
    fields = json.loads(scan_map_path.read_text(encoding="utf-8")).get("fields", [])

    mono = [f for f in fields
            if f.get("raw_class") == "MONOLAYER" and not f.get("ml_demoted")]
    mono.sort(key=lambda f: int(f["job_id"]))   # capture order: newest on top
    print(f"session: {session}")
    print(f"fields: {len(fields)} total, {len(mono)} monolayer (not demoted)")
    if not mono:
        raise SystemExit("no monolayer fields to stitch")

    # world bounds
    x0 = min(int(f["x"]) - int(f["w"]) // 2 for f in mono)
    y0 = min(int(f["y"]) - int(f["h"]) // 2 for f in mono)
    x1 = max(int(f["x"]) + int(f["w"]) // 2 for f in mono)
    y1 = max(int(f["y"]) + int(f["h"]) // 2 for f in mono)
    W, H = x1 - x0, y1 - y0
    canvas = np.zeros((H, W, 3), np.uint8)
    weight = np.zeros((H, W), np.float32)

    placed = 0
    for f in mono:
        img_path = session / f.get("source_image", "")
        img = cv2.imread(str(img_path)) if img_path.exists() else None
        if img is None:
            print(f"  job {f['job_id']}: keyframe missing ({img_path.name}) - skipped")
            continue
        fh, fw = img.shape[:2]
        px = int(f["x"]) - fw // 2 - x0
        py = int(f["y"]) - fh // 2 - y0
        sx0, sy0 = max(0, px), max(0, py)
        sx1, sy1 = min(W, px + fw), min(H, py + fh)
        if sx1 <= sx0 or sy1 <= sy0:
            print(f"  job {f['job_id']}: outside canvas - skipped")
            continue
        fx0, fy0 = sx0 - px, sy0 - py
        fx1, fy1 = fx0 + (sx1 - sx0), fy0 + (sy1 - sy0)
        alpha = edge_alpha(fw, fh, FEATHER_FRAC)[fy0:fy1, fx0:fx1] * \
            max(0.15, float(f.get("reg_confidence", 0.5)))
        region = canvas[sy0:sy1, sx0:sx1]
        wreg = weight[sy0:sy1, sx0:sx1]
        fr = img[fy0:fy1, fx0:fx1].astype(np.float32)
        a3 = alpha[..., None]
        canvas[sy0:sy1, sx0:sx1] = (fr * a3 + region * (1.0 - a3)).astype(np.uint8)
        weight[sy0:sy1, sx0:sx1] = np.maximum(wreg, alpha)
        placed += 1
        print(f"  job {f['job_id']}: composited at ({f['x']:.0f}, {f['y']:.0f}) "
              f"conf {f.get('reg_confidence', 0):.2f}")

    out_dir = session / "monolayer_stitch"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "mosaic.png"), canvas)
    cv2.imwrite(str(out_dir / "coverage_mask.png"),
                (weight > 0.05).astype(np.uint8) * 255)
    (out_dir / "placements.json").write_text(json.dumps(
        [{"job_id": int(f["job_id"]), "x": f["x"], "y": f["y"],
          "w": f["w"], "h": f["h"], "confidence": f.get("reg_confidence"),
          "source_image": f.get("source_image")} for f in mono], indent=2),
        encoding="utf-8")
    print(f"placed {placed}/{len(mono)} monolayer fields")
    print(f"stitched monolayer -> {out_dir / 'mosaic.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
