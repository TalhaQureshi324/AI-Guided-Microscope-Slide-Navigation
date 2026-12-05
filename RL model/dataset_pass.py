"""Run the project's EXACT hard-coded monolayer rule over the labelled dataset.

Usage:
    python -I dataset_pass.py --variant live     # images downscaled to 800x448 (= live camera)
    python -I dataset_pass.py --variant native   # images at their native 1920x1080

Writes outputs/hardcoded_pass_<variant>.csv and prints a label x rule table.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402

from rlnav import paths  # noqa: E402

paths.use_project_copy()
from rlnav.hardcoded import hardcoded_field, load_live_cfg, make_fast_screen, make_segmenter  # noqa: E402

LABEL_MAP = {"THICK": "TOO_THICK", "MONO": "MONOLAYER", "THIN": "TOO_THIN"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["live", "native"], default="live")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = load_live_cfg()
    paths.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    names = sorted(p for p in paths.DATA_DIR.iterdir() if p.suffix.lower() == ".jpg")
    if args.limit:
        names = names[: args.limit]

    print(f"[pass] variant={args.variant} images={len(names)} model={cfg.get('model_name')}", flush=True)
    segmenter = make_segmenter(cfg)
    screen = make_fast_screen(cfg)
    print(f"[pass] model loaded in {segmenter.model_load_s:.1f}s on {segmenter.device_desc}", flush=True)

    cols = ["name", "label", "slide", "cls", "idx", "shape", "rbc_count", "count_in_gate",
            "raw_class", "score", "coverage", "screen_occupancy", "median_diam",
            "norm_nn", "contact_ratio", "mean_degree", "largest_cluster_frac", "density_cv",
            "cellpose_ms", "features_ms"]
    out = paths.OUTPUTS_DIR / f"hardcoded_pass_{args.variant}.csv"
    rows_out = []
    t_start = time.perf_counter()
    for i, p in enumerate(names, 1):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        parts = p.stem.split("_")
        label, slide, idx = parts[1], parts[2], parts[3]
        if args.variant == "live":
            img = cv2.resize(img, (800, 448), interpolation=cv2.INTER_AREA)
        try:
            r = hardcoded_field(img, segmenter, screen, cfg)
            f = r["features"]
            rows_out.append({
                "name": p.name, "label": label, "slide": slide, "cls": parts[0], "idx": idx,
                "shape": f"{img.shape[1]}x{img.shape[0]}",
                "rbc_count": r["rbc_count"], "count_in_gate": r["count_in_gate"],
                "raw_class": r["raw_class"], "score": round(r["score"], 4),
                "coverage": round(f["coverage"], 4),
                "screen_occupancy": round(f["screen_occupancy"], 4),
                "median_diam": round(f["median_rbc_diameter"], 2),
                "norm_nn": round(f["normalized_median_nn"], 3),
                "contact_ratio": round(f["contact_ratio"], 3),
                "mean_degree": round(f["mean_graph_degree"], 3),
                "largest_cluster_frac": round(f["largest_cluster_fraction"], 3),
                "density_cv": round(f["density_cv"], 3),
                "cellpose_ms": round(r["cellpose_ms"]), "features_ms": round(r["features_ms"]),
            })
            last = rows_out[-1]
            print(f"[{i:3d}/{len(names)}] {p.name:24s} label={label:5s} rule={r['raw_class']:9s} "
                  f"count={r['rbc_count']:5d} score={r['score']:.2f} occ={f['screen_occupancy']:.2f} "
                  f"diam={f['median_rbc_diameter']:.1f} cp={r['cellpose_ms']:.0f}ms feat={r['features_ms']:.0f}ms "
                  f"[{time.perf_counter() - t_start:5.0f}s]", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[{i:3d}/{len(names)}] {p.name} FAILED: {exc}", flush=True)
        # write after every image so a crash never loses the pass
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for row in rows_out:
                w.writerow({k: row.get(k, "") for k in cols})

    # summary: label x rule
    print("\n=== label x hard-coded rule ===")
    labels = ["THICK", "MONO", "THIN"]
    rules = ["TOO_THICK", "MONOLAYER", "TOO_THIN", "UNCERTAIN"]
    print(f"{'label':6s} {'n':>3s} " + " ".join(f"{r:>10s}" for r in rules) + "   count range")
    for lab in labels:
        sub = [r for r in rows_out if r["label"] == lab]
        cnt = " ".join(f"{sum(1 for r in sub if r['raw_class'] == rule):10d}" for rule in rules)
        rng = f"{min(r['rbc_count'] for r in sub)}..{max(r['rbc_count'] for r in sub)}" if sub else "-"
        print(f"{lab:6s} {len(sub):3d} {cnt}   {rng}")
    print("\nper slide:")
    for lab in labels:
        for sl in ("S001", "S002", "S003"):
            sub = [r for r in rows_out if r["label"] == lab and r["slide"] == sl]
            if not sub:
                continue
            cnt = " ".join(f"{sum(1 for r in sub if r['raw_class'] == rule):5d}" for rule in rules)
            rng = f"{min(r['rbc_count'] for r in sub)}..{max(r['rbc_count'] for r in sub)}"
            diam = f"{min(r['median_diam'] for r in sub):.1f}..{max(r['median_diam'] for r in sub):.1f}"
            print(f"{lab:6s} {sl} {cnt}   count {rng}  diam {diam}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
