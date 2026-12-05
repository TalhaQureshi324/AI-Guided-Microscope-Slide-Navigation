"""Scale- and stain-independent GEOMETRY of a blood-smear field.

The three classes are defined by how cells are arranged, not by how they are
stained:

    THIN   : few cells, large empty background
    MONO   : many SINGLE cells, separated by a network of thin gaps
    THICK  : cells touching / overlapping / agglutinated -> big irregular
             blobs, background reduced to small isolated holes

Working on a binary cell mask removes stain colour and darkness, so features
computed here transfer between slides. All lengths are expressed relative to
the median single-cell size, so the features do not depend on magnification.

``mask_from_normalized`` : Otsu on the normalised image (dark = cell), with
                           guards for featureless frames, speck removal and
                           intracellular hole filling.
``geometric_features``   : mask descriptors used by the feature classifier;
``texture_features``     : descriptors of the normalised image itself (the
                           fine edges of single cells vs the smooth blobs of
                           clumps) - these add ~14 points of unseen-slide
                           accuracy on top of the mask geometry alone.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import cv2
import numpy as np

from .preprocess import IN_H, IN_W, NO_CELL_DEV, dark_deviation, normalize_frame

MASK_NAMES = (
    "occ",            # foreground (cell) fraction
    "log_cells",      # log number of blobs ("cells" - clumps count as one)
    "cells_rel",      # blob count x single-cell area / image area
    "large_frac",     # fraction of cell area sitting in clumps (> 1.8 x single cell)
    "blob_area_cv",   # spread of blob sizes (clumps make it large)
    "bg_main",        # fraction of background in the largest background component
    "hole_frac",      # fraction of background locked in small enclosed holes
    "gap_med",        # median background gap width / single-cell radius
    "gap_p90",        # 90th percentile of the gap width / radius
    "thick_med",      # median blob half-thickness / radius (clumps are thicker)
    "grid_cv",        # spatial variation of the local density (4 x 8 grid)
    "edge_density",   # perimeter per unit cell area (single cells: high)
)
# texture of the ILLUMINATION-NORMALISED image: brightness, contrast, gamma,
# colour cast and uneven light are already divided out, so what is left is
# the structure of the cells themselves (single cells = many fine edges,
# clumps = smooth blobs). Relative quantities (variance-normalised).
TEXTURE_NAMES = (
    "sharp_rel",      # Laplacian variance / variance^2  (fine detail relative to contrast)
    "grad_energy",    # mean squared gradient / variance^2
    "tile_cv",        # spatial variation of the local texture strength (8 x 8 tiles)
    "dark_frac",      # fraction of dark pixels after normalisation
    "dark_clump",     # how clustered the dark (cell) pixels are
    "lap_var",        # absolute Laplacian variance of the normalised image
)
FEATURE_NAMES = MASK_NAMES + TEXTURE_NAMES

_EMPTY = {"occ": 0.0, "log_cells": 0.0, "cells_rel": 0.0, "large_frac": 0.0,
          "blob_area_cv": 0.0, "bg_main": 1.0, "hole_frac": 0.0,
          "gap_med": 6.0, "gap_p90": 6.0, "thick_med": 0.0, "grid_cv": 0.0,
          "edge_density": 0.0}
# a field completely covered by cells (no background left at all)
_FULL = {"occ": 1.0, "log_cells": 0.69, "cells_rel": 1.0, "large_frac": 1.0,
         "blob_area_cv": 0.0, "bg_main": 0.0, "hole_frac": 0.0,
         "gap_med": 0.0, "gap_p90": 0.0, "thick_med": 8.0, "grid_cv": 0.0,
         "edge_density": 0.0}


def mask_from_normalized(norm01: np.ndarray, local_sigma: float = 18.0,
                         dark_dev: float = 255.0) -> np.ndarray:
    """Binary cell mask (bool) from a normalised image (float in [0, 1]).

    The normalised image is divided by a LOCAL background estimate (sigma ~ 2
    cell diameters at the network input scale) so that pale cells and dark
    cells end up with a comparable contrast; Otsu then splits cells from
    background. Guards: a frame with no dark objects (``dark_dev`` <
    NO_CELL_DEV: empty glass / pure noise) gives an empty mask; specks are
    removed; tiny enclosed holes (light cell centres) are filled.
    """
    if dark_dev < NO_CELL_DEV:
        return np.zeros(norm01.shape, dtype=bool)
    h, w = norm01.shape
    ds = 4 if min(h, w) >= 160 else 1          # background estimated on a 1/4-size copy
    small_bg = cv2.resize(norm01, (max(8, w // ds), max(8, h // ds)), interpolation=cv2.INTER_AREA)
    small_bg = cv2.GaussianBlur(small_bg, (0, 0), local_sigma / ds)
    bg = cv2.resize(small_bg, (w, h), interpolation=cv2.INTER_LINEAR) if ds > 1 else small_bg
    f = norm01 / np.maximum(bg, 1e-3)
    u8 = (np.clip(f / 1.25 * 255.0, 0, 255) + 0.5).astype(np.uint8)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = u8 < t
    frac = float(m.mean())
    if frac < 0.002:
        return np.zeros_like(m)
    if frac > 0.97:
        return np.ones_like(m)                  # the whole field is cells (very thick)
    # guard: on a featureless frame Otsu splits background noise. Noise
    # specks are thinner than 3 px and vanish under a morphological opening;
    # real cells (>= ~4 px across at the network input scale) survive.
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(bool)
    if float(m.mean()) < 0.001:
        return np.zeros_like(m)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    # fill tiny enclosed holes (light cell centres / ring interiors)
    bgm = (~m).astype(np.uint8)
    nb, lab_bg, st_bg, _ = cv2.connectedComponentsWithStats(bgm, connectivity=4)
    a_med = float(np.median(areas[areas >= 6]))
    fill = np.concatenate([[False], st_bg[1:, cv2.CC_STAT_AREA] < 0.30 * a_med])
    return m | fill[lab_bg]


def geometric_features(mask: np.ndarray) -> Dict[str, float]:
    """Geometric descriptors of a cell mask (see FEATURE_NAMES)."""
    mask = mask.astype(bool)
    h, w = mask.shape
    occ = float(mask.mean())
    if occ <= 0.0:
        return dict(_EMPTY)
    if occ >= 0.995:
        return dict(_FULL)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    nb = int(len(areas))
    a_med = float(np.median(areas))
    r = max(0.5, math.sqrt(a_med / math.pi))
    large = areas > 1.8 * a_med
    large_frac = float(areas[large].sum() / areas.sum())
    blob_cv = float(areas.std() / max(1e-6, areas.mean()))

    bg = (~mask).astype(np.uint8)
    nbg, lab_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    bg_areas = st_bg[1:, cv2.CC_STAT_AREA].astype(np.float64)
    bg_total = float(bg_areas.sum())
    bg_main = float(bg_areas.max() / bg_total) if len(bg_areas) else 0.0
    hole_frac = float(bg_areas[bg_areas < 0.5 * a_med].sum() / bg_total) if bg_total > 0 else 0.0

    dt_bg = cv2.distanceTransform(bg, cv2.DIST_L2, 3)
    dt_fg = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    gvals = dt_bg[bg.astype(bool)]
    gap_med = float(np.median(gvals) / r) if gvals.size else 0.0
    gap_p90 = float(np.percentile(gvals, 90) / r) if gvals.size else 0.0
    thick_med = float(np.median(dt_fg[mask]) / r)

    gh, gw = 4, 8
    grid = mask.reshape(gh, h // gh, gw, w // gw).mean(axis=(1, 3))
    grid_cv = float(grid.std() / max(1e-6, grid.mean()))

    # perimeter proxy from the mask boundary
    edges = cv2.Laplacian(mask.astype(np.uint8), cv2.CV_8U) > 0
    edge_density = float(edges.sum() / max(1.0, mask.sum()))
    return {
        "occ": occ,
        "log_cells": math.log1p(nb),
        "cells_rel": float(nb * a_med / (h * w)),
        "large_frac": large_frac,
        "blob_area_cv": blob_cv,
        "bg_main": bg_main,
        "hole_frac": hole_frac,
        "gap_med": gap_med,
        "gap_p90": gap_p90,
        "thick_med": thick_med,
        "grid_cv": grid_cv,
        "edge_density": edge_density,
    }


def texture_features(norm01: np.ndarray) -> Dict[str, float]:
    """Texture of the normalised image (see TEXTURE_NAMES)."""
    g = norm01.astype(np.float32) * np.float32(255.0)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    lap_var = float(lap.var())
    var = float(g.var()) + 1e-6
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    grad_energy = float((gx * gx + gy * gy).mean()) / (var * var) * 1e3
    h, w = g.shape
    tiles = g[:h // 8 * 8, :w // 8 * 8].reshape(8, h // 8, 8, w // 8)
    local_std = tiles.std(axis=(1, 3))
    dark = (g < 127).astype(np.float32)
    dark_blur = cv2.blur(dark, (15, 15))
    return {
        "sharp_rel": lap_var / (var * var) * 1e3,
        "grad_energy": grad_energy,
        "tile_cv": float(local_std.std() / (local_std.mean() + 1e-6)),
        "dark_frac": float(dark.mean()),
        "dark_clump": float(dark_blur.std()),
        "lap_var": lap_var,
    }


def features_from_input(x: np.ndarray) -> Dict[str, float]:
    """All features of a (2, H, W) network input: mask geometry + texture."""
    feat = geometric_features(x[1])
    feat.update(texture_features(x[0]))
    return feat


def features_from_frame(frame_bgr: np.ndarray) -> Dict[str, float]:
    """Features of a real BGR frame (any size)."""
    return features_from_input(frame_inputs(frame_bgr)[0])


def frame_inputs(frame_bgr: np.ndarray) -> tuple:
    """(CNN input (2, IN_H, IN_W) float32, info dict).

    input: [0] = normalised image, [1] = cell mask.
    info["dark_dev"]: how far the darkest pixels lie below the background, in
    gray levels; info["empty"]: no cell in the frame (edge of the smear).
    """
    norm, gray01 = normalize_frame(frame_bgr, return_gray=True)
    dark_dev = dark_deviation(gray01)
    return two_channel(norm[0], gray01, dark_dev), {"dark_dev": dark_dev, "empty": dark_dev < NO_CELL_DEV}


def model_input(frame_bgr: np.ndarray) -> np.ndarray:
    """CNN input (2, IN_H, IN_W) float32: [0] = normalised image, [1] = cell mask."""
    return frame_inputs(frame_bgr)[0]


def two_channel(norm01: np.ndarray, gray01: np.ndarray, dark_dev: Optional[float] = None) -> np.ndarray:
    """CNN input (2, H, W) from an already normalised image + its gray image."""
    if dark_dev is None:
        dark_dev = dark_deviation(gray01)
    mask = mask_from_normalized(norm01, dark_dev=dark_dev)
    return np.stack([norm01, mask], 0).astype(np.float32)


def feature_vector(feat: Dict[str, float]) -> np.ndarray:
    return np.array([feat[k] for k in FEATURE_NAMES], dtype=np.float64)
