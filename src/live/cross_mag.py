"""Focused local 40x <-> 100x visual anchoring via scale-assisted SIFT (spec §18).

Uses the exact SIFT + Lowe ratio + RANSAC + geometric sanity checks validated
in ``SIFT Approach/cross_magnification_register.py`` (2026-10-14 Experiment C),
distilled to a fast, self-contained helper for ONE local objective switch:

    locate_high_in_ref(ref_40x_bgr, high_100x_bgr, expected_ratio=2.45, ...)
      -> AnchorMatch(verified, dx_map, dy_map, effective_scale, inliers, ...)

Coordinate sign convention (verified against the operator's optics):
  * SIFT locates the 100x frame's centre ``(cx, cy)`` inside the 40x reference
    image (pixel coords: +x right, +y down, image centre at ``(W/2, H/2)``).
  * An offset ``(cx - W/2, cy - H/2)`` in the 40x image means the 100x view is
    shifted toward that image pixel relative to the 40x frame's centre.
  * Look at how the map tracks the VIEW: when the view shifts toward the RIGHT
    side of the 40x image, content moves LEFT (``content_dx < 0``), and under
    ``invert_map_x=True`` the map X increases (``+dx_img``). Under
    ``invert_map_y=False``, content moving UP (view toward bottom, ``+dy_img``)
    gives ``content_dy < 0`` -> map Y DECREASES (``-dy_img``).
  * Therefore the view-offset from the 40x frame centre to the 100x centre in
    MAP coordinates is:
        dx_map = (+dx_img if invert_map_x else -dx_img)
        dy_map = (+dy_img if invert_map_y else -dy_img)
    Check: when the 100x view is centred in the 40x image, ``dx_img = dy_img
    = 0`` -> ``dx_map = dy_map = 0`` regardless of sign flags. When the 100x
    view sits 100 px to the right in the 40x image, that matches moving the
    stage so content shifts -100 px -> ``_to_map_disp(-100, 0) = (+100, 0)``.
    Passing ``(-dx_img, -dy_img)`` through the SAME per-axis sign convention
    guarantees 100% consistency with ``LivePoseTracker`` and ``GlobalPoseTracker``.

Negative controls enforced by geometric sanity:
  * Rejects a 40x frame presented as 100x (effective scale ~1.0 outside the
    expected 1/ratio band, footprint area > 85% of the reference).
  * Rejects blank, blurred, non-convex, mirrored, or low-inlier matches.
  * Never claims TRACKING VERIFIED without passing every check.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass
class AnchorMatch:
    verified: bool
    dx_map: float = 0.0             # map-coord offset from ref_40x centre to 100x centre
    dy_map: float = 0.0
    center_in_ref: Optional[Tuple[float, float]] = None
    effective_scale: float = 0.0    # ref_px / child_px (~0.408 for 100x in 40x)
    inliers: int = 0
    inlier_ratio: float = 0.0
    reproj_mean_px: float = float("inf")
    strategy: str = ""
    latency_ms: float = 0.0
    reason: str = ""


def _clahe_gray(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _xform(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def _local_det_and_scales(H: np.ndarray, x: float, y: float, eps: float = 2.0):
    pts = _xform(H, np.array([[x, y], [x + eps, y], [x, y + eps]], np.float64))
    J = np.column_stack(((pts[1] - pts[0]) / eps, (pts[2] - pts[0]) / eps))
    sx = float(np.linalg.norm(J[:, 0]))
    sy = float(np.linalg.norm(J[:, 1]))
    det = float(np.linalg.det(J))
    return sx, sy, det


def _attempt(sift, flann, kp_p, des_p, parent_shape, child_bgr,
             scale: Optional[float], expected_scale: float,
             min_inliers: int, min_ratio: float, max_reproj: float,
             scale_tol: float) -> Tuple[Optional[AnchorMatch], str]:
    ch, cw = child_bgr.shape[:2]
    ph, pw = parent_shape[:2]
    if scale is None:
        view = child_bgr
    else:
        vw = max(16, int(round(cw / scale)))
        vh = max(16, int(round(ch / scale)))
        view = cv2.resize(child_bgr, (vw, vh), interpolation=cv2.INTER_AREA)
    gray_c = _clahe_gray(view)
    if float(gray_c.std()) < 3.0:
        return None, "featureless high-mag frame"
    kp_c, des_c = sift.detectAndCompute(gray_c, None)
    if des_c is None or len(kp_c) < 8:
        return None, f"too few keypoints ({0 if des_c is None else len(kp_c)})"
    raw = flann.knnMatch(des_c, des_p, k=2)
    good = [m for pair in raw if len(pair) == 2
            for m, n in (pair,) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None, f"too few good matches ({len(good)})"

    src = np.float32([kp_c[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_p[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    try:
        H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 4.0,
                                     maxIters=8000, confidence=0.999)
    except Exception:
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0,
                                     maxIters=4000, confidence=0.999)
    if H is None or mask is None:
        return None, "homography failed"
    m_bool = mask.ravel().astype(bool)
    inliers = int(m_bool.sum())
    inlier_ratio = inliers / float(len(good))
    if inliers < min_inliers or inlier_ratio < min_ratio:
        return None, f"weak consensus (inliers {inliers}, ratio {inlier_ratio:.2f})"

    # Compose back to full child coordinates when scale-assisted
    if scale is None:
        H_full = H
    else:
        S = np.diag([1.0 / scale, 1.0 / scale, 1.0])
        H_full = H @ S

    mapped = _xform(H, np.array([kp_c[m.queryIdx].pt for m in good], np.float64))
    target = np.array([kp_p[m.trainIdx].pt for m in good], np.float64)
    errs = np.linalg.norm(mapped - target, axis=1)[m_bool]
    reproj = float(errs.mean()) if errs.size else float("inf")
    if reproj > max_reproj:
        return None, f"reprojection error too high ({reproj:.1f} px)"

    corners = np.array([[0.0, 0.0], [cw, 0.0], [cw, ch], [0.0, ch]], np.float64)
    quad = _xform(H_full, corners)
    if not np.all(np.isfinite(quad)):
        return None, "non-finite projection"
    sx, sy, det = _local_det_and_scales(H_full, cw / 2.0, ch / 2.0)
    if det <= 0:
        return None, "mirrored projection"
    if not cv2.isContourConvex(quad.astype(np.float32)):
        return None, "non-convex footprint"
    area = float(cv2.contourArea(quad.astype(np.float32)))
    frac = area / float(pw * ph)
    if frac < 0.01 or frac > 0.85:
        return None, f"footprint area fraction {frac:.2f} out of bounds"
    eff_scale = math.sqrt(max(area / float(cw * ch), 1e-12))
    # Reject wrong-objective matches (e.g. a 40x frame presented as 100x -> scale ~1.0)
    if expected_scale > 0:
        rel = max(eff_scale / expected_scale, expected_scale / max(eff_scale, 1e-9))
        if rel > scale_tol:
            return None, (f"measured scale {eff_scale:.3f} disagrees with expected "
                          f"{expected_scale:.3f}")
    ctr = quad.mean(axis=0)
    if not (-0.25 * pw <= ctr[0] <= 1.25 * pw and -0.25 * ph <= ctr[1] <= 1.25 * ph):
        return None, "projected centre outside reference"

    return AnchorMatch(
        verified=True,
        center_in_ref=(float(ctr[0]), float(ctr[1])),
        effective_scale=eff_scale,
        inliers=inliers,
        inlier_ratio=round(inlier_ratio, 3),
        reproj_mean_px=round(reproj, 2),
        strategy="clahe/native" if scale is None else f"clahe/1:{scale:g}",
    ), "ok"


def locate_high_in_ref(
    ref_bgr: np.ndarray,
    high_bgr: np.ndarray,
    expected_ratio: float = 2.45,
    invert_map_x: bool = True,
    invert_map_y: bool = False,
    min_inliers: int = 12,
    min_ratio: float = 0.25,
    max_reproj: float = 4.0,
    scale_tol: float = 1.45,
    nfeatures: int = 4000,
) -> AnchorMatch:
    """Locate ``high_bgr`` (e.g. 100x) inside ``ref_bgr`` (e.g. 40x).

    Tries scale-assisted SIFT at ``expected_ratio`` first (fast, ~0.8 s at
    800x448), then native SIFT if needed. Returns ``AnchorMatch(verified=True,
    dx_map, dy_map, ...)`` on geometric verification, or ``verified=False``
    with a plain reason string otherwise.
    """
    t0 = time.perf_counter()
    if ref_bgr is None or high_bgr is None or ref_bgr.size == 0 or high_bgr.size == 0:
        return AnchorMatch(False, reason="missing reference or live image")
    gray_p = _clahe_gray(ref_bgr)
    if float(gray_p.std()) < 3.0:
        return AnchorMatch(False, reason="featureless reference image")

    sift = cv2.SIFT_create(nfeatures=int(nfeatures))
    kp_p, des_p = sift.detectAndCompute(gray_p, None)
    if des_p is None or len(kp_p) < 8:
        return AnchorMatch(False, reason="too few reference keypoints")

    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=48))
    expected_scale = 1.0 / max(1e-6, float(expected_ratio))

    last_reason = "no match"
    best: Optional[AnchorMatch] = None
    for sc in (float(expected_ratio), None):
        hit, reason = _attempt(
            sift, flann, kp_p, des_p, ref_bgr.shape, high_bgr,
            scale=sc, expected_scale=expected_scale,
            min_inliers=min_inliers, min_ratio=min_ratio,
            max_reproj=max_reproj, scale_tol=scale_tol,
        )
        if hit is not None and hit.verified:
            best = hit
            break
        last_reason = reason

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if best is None:
        return AnchorMatch(False, latency_ms=round(elapsed_ms, 1), reason=last_reason)

    ph, pw = ref_bgr.shape[:2]
    dx_img = best.center_in_ref[0] - pw / 2.0
    dy_img = best.center_in_ref[1] - ph / 2.0
    # Consistent with _to_map_disp(content_dx, content_dy) where content_dx = -dx_img:
    best.dx_map = dx_img if invert_map_x else -dx_img
    best.dy_map = dy_img if invert_map_y else -dy_img
    best.latency_ms = round(elapsed_ms, 1)
    best.reason = (f"SIFT {best.strategy} ({best.inliers} inliers, "
                   f"scale {best.effective_scale:.3f})")
    return best


def refine_return_40x(
    live_40x_bgr: np.ndarray,
    mosaic_bgr: Optional[np.ndarray],
    mosaic_origin: Tuple[float, float],
    expected_pose: Tuple[float, float],
    search_radius_px: float = 600.0,
    min_ncc: float = 0.45,
) -> Optional[Dict]:
    """Best-effort refinement when returning from 100x to 40x (spec §36):
    search a local patch of the saved 40x RGB mosaic around ``expected_pose``
    using normalized template matching. Returns ``{x, y, response}`` or None."""
    if mosaic_bgr is None or live_40x_bgr is None:
        return None
    mh, mw = mosaic_bgr.shape[:2]
    fh, fw = live_40x_bgr.shape[:2]
    if mh < fh or mw < fw:
        return None
    ox, oy = mosaic_origin
    # Search window in mosaic pixel coords around expected_pose
    cx_m = expected_pose[0] - ox
    cy_m = expected_pose[1] - oy
    x0 = max(0, int(round(cx_m - fw / 2.0 - search_radius_px)))
    y0 = max(0, int(round(cy_m - fh / 2.0 - search_radius_px)))
    x1 = min(mw, int(round(cx_m + fw / 2.0 + search_radius_px)))
    y1 = min(mh, int(round(cy_m + fh / 2.0 + search_radius_px)))
    if (x1 - x0) < fw or (y1 - y0) < fh:
        return None
    patch = cv2.cvtColor(mosaic_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    tmpl = cv2.cvtColor(live_40x_bgr, cv2.COLOR_BGR2GRAY)
    if float(tmpl.std()) < 3.0 or float(patch.std()) < 3.0:
        return None
    # Downscale both by 0.5 for speed (~15 ms)
    s = 0.5
    p_s = cv2.resize(patch, (max(8, int(patch.shape[1] * s)),
                             max(8, int(patch.shape[0] * s))),
                     interpolation=cv2.INTER_AREA)
    t_s = cv2.resize(tmpl, (max(8, int(tmpl.shape[1] * s)),
                            max(8, int(tmpl.shape[0] * s))),
                     interpolation=cv2.INTER_AREA)
    if p_s.shape[0] < t_s.shape[0] or p_s.shape[1] < t_s.shape[1]:
        return None
    res = cv2.matchTemplate(p_s, t_s, cv2.TM_CCOEFF_NORMED)
    _minv, maxv, _minl, maxl = cv2.minMaxLoc(res)
    if float(maxv) < min_ncc:
        return None
    x_scan = ox + x0 + (maxl[0] + t_s.shape[1] / 2.0) / s
    y_scan = oy + y0 + (maxl[1] + t_s.shape[0] / 2.0) / s
    return {"x": round(float(x_scan), 1), "y": round(float(y_scan), 1),
            "response": round(float(maxv), 3)}
