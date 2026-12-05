"""The project's EXACT hard-coded monolayer rule, re-used unchanged.

This reproduces - step by step, with the same copied functions and the same
configuration values - what ``FeatureWorker._run_features`` in the main
project's live app does for every accepted field:

    Cellpose (cpsam_v2) -> per-cell morphology -> RBC candidate flagging
    -> field features -> monolayer score -> classify_field()

Rule (copied ``configs/live.yaml``): count-priority mode, RBC count inside
800..1000 (+/-15 margin) => MONOLAYER outright; out-of-gate counts need a
supporting signal; a mostly-dark frame is TOO_THICK.

Nothing in here is re-implemented: only the copied functions are called.
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import cv2
import numpy as np
import yaml

from .paths import LIVE_CFG

_LIVE_CFG_CACHE: Optional[dict] = None


def load_live_cfg() -> dict:
    """The copied, unmodified configs/live.yaml (+ the flattening live_app does)."""
    global _LIVE_CFG_CACHE
    if _LIVE_CFG_CACHE is None:
        cfg = yaml.safe_load(open(LIVE_CFG, encoding="utf-8"))
        analysis = cfg.get("analysis", {})
        cfg.setdefault("gpu_workers", analysis.get("gpu_workers", 1))
        cfg.setdefault("cpu_feature_workers", analysis.get("cpu_feature_workers", 2))
        _LIVE_CFG_CACHE = cfg
    return _LIVE_CFG_CACHE


def make_segmenter(cfg: dict):
    """Same construction as GPUWorker in the main live app."""
    from src.segmentation.cellpose_segmenter import CellposeSegmenter

    return CellposeSegmenter(
        model_name=cfg.get("model_name", "cpsam_v2"),
        gpu=cfg.get("gpu", "auto"),
        use_bfloat16=cfg.get("use_bfloat16", False),
        cellprob_threshold=cfg.get("cellprob_threshold", 0.0),
        flow_threshold=cfg.get("flow_threshold", 0.4),
        min_size=cfg.get("min_size", 15),
        diameter=cfg.get("diameter"),
        normalize=cfg.get("normalize", True),
        augment=False,
    )


def make_fast_screen(cfg: dict):
    """Same construction as CaptureWorker in the main live app."""
    from src.video.fast_screen import FastScreen

    return FastScreen(
        work_width=cfg.get("fast_screen_work_width", 480),
        **{k: v for k, v in cfg.items() if k.startswith(("thick_", "thin_"))},
    )


def _cellpose_labels(frame_bgr: np.ndarray, segmenter, cfg: dict) -> tuple:
    """Same call as GPUWorker._run_cellpose (native unless cellpose_width set)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    target_w = cfg.get("cellpose_width") or frame_bgr.shape[1]
    t0 = time.perf_counter()
    if target_w < frame_bgr.shape[1]:
        scale = target_w / frame_bgr.shape[1]
        small = cv2.resize(rgb, (target_w, int(round(rgb.shape[0] * scale))),
                           interpolation=cv2.INTER_AREA)
        seg = segmenter.segment(small)
        labels = cv2.resize(seg.labels, (frame_bgr.shape[1], frame_bgr.shape[0]),
                            interpolation=cv2.INTER_NEAREST).astype(np.int32)
    else:
        seg = segmenter.segment(rgb)
        labels = np.asarray(seg.labels, dtype=np.int32)
    return labels, (time.perf_counter() - t0) * 1000.0


def hardcoded_field(frame_bgr: np.ndarray, segmenter, screen, cfg: dict) -> Dict:
    """Full hard-coded analysis of ONE frame. Returns the rule's verdict.

    Keys: raw_class, score, components, evidence, features, rbc_count,
    count_in_gate, cellpose_ms, features_ms, labels, rows.
    """
    from src.analysis.cell_features import (
        compute_reference_stats,
        flag_cells,
        measure_instances,
    )
    from src.video.monolayer import (
        classify_field,
        compute_field_features,
        prototype_monolayer_score,
    )

    scr = screen.evaluate(frame_bgr)
    labels, cellpose_ms = _cellpose_labels(frame_bgr, segmenter, cfg)

    t0 = time.perf_counter()
    rows = measure_instances(labels)
    ref = compute_reference_stats(rows, stats_scope="interior")
    flag_cells(rows, ref,
               small_area_factor=cfg.get("small_area_factor", 0.35),
               wbc_area_factor=cfg.get("wbc_area_factor", 3.5))
    # live AUTO fast path: no merge analysis (never used by the classifier)
    for row in rows:
        row["possible_merged_rbc"] = False
        row["n_dt_peaks"] = 0

    ref_frame = cfg.get("reference_frame") or None
    features = compute_field_features(
        rows, labels, ref,
        valid_roi_margin=cfg.get("valid_roi_margin", 0.10),
        contact_margin_fraction=cfg.get("contact_margin_fraction", 0.15),
        neighbor_distance_threshold=cfg.get("neighbor_distance_threshold", 1.5),
        large_cluster_min_cells=cfg.get("large_cluster_min_cells", 30),
        uniformity_grid=cfg.get("uniformity_grid", 4),
        reference_shape=tuple(ref_frame) if ref_frame else None,
    )
    features["screen_occupancy"] = float(scr["screen_occupancy"])
    score, comps = prototype_monolayer_score(features, cfg["monolayer_score_cfg"])
    raw_class, evidence = classify_field(
        features, score, cfg["classification_cfg"],
        screen_occupancy=scr["screen_occupancy"],
    )
    features_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "raw_class": raw_class,
        "score": score,
        "components": comps,
        "evidence": evidence,
        "features": features,
        "rbc_count": int(features["rbc_candidate_count"]),
        "count_in_gate": bool(evidence.get("count_in_gate", False)),
        "screen": scr,
        "cellpose_ms": cellpose_ms,
        "features_ms": features_ms,
        "labels": labels,
        "rows": rows,
    }
