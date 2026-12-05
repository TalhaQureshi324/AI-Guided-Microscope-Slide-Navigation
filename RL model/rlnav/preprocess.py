"""Illumination / brightness / contrast normalisation + photometric augmentation.

Why: blood-smear captures vary in brightness, contrast, gamma, vignetting and
uneven backlight. The classifier must see the SAME image regardless. Two
defences are combined:

1. a deterministic NORMALISATION front-end applied identically at training
   and inference time (``normalize_frame``):
      a. flatten the illumination: divide by a smooth surface fitted to the
         bright background -> removes vignetting, uneven backlight and global
         brightness;
      b. robust contrast stretch: centre on the median, scale by the MAD with
         a NOISE FLOOR (an almost-empty field is never contrast-stretched into
         pure noise).
2. heavy PHOTOMETRIC AUGMENTATION during training (``photometric_perturb``):
   the network additionally learns to ignore whatever the front-end leaves.
"""
from __future__ import annotations

import math
import zlib
from typing import Tuple

import cv2
import numpy as np

# model input size (16:9 - the camera's aspect ratio)
IN_W, IN_H = 512, 288
_ENV_W, _ENV_H = 64, 36   # illumination envelope is fitted on a tiny thumbnail
_NOISE_FLOOR = 0.035      # minimum MAD scale (never amplify background noise)
_Z_SCALE = np.float32(40.0 / 255.0)   # z = +/-3.2 saturates

_basis_cache: dict = {}
_grid_cache: dict = {}


def _quadratic_basis(w: int, h: int) -> np.ndarray:
    """Design matrix of a 2-D quadratic surface on a w x h grid -> (h*w, 6)."""
    key = (w, h)
    B = _basis_cache.get(key)
    if B is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        x = xx / max(1, w - 1) * 2.0 - 1.0
        y = yy / max(1, h - 1) * 2.0 - 1.0
        B = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1).reshape(-1, 6)
        _basis_cache[key] = np.ascontiguousarray(B)
    return B


def _centred_grid(h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    key = (h, w)
    g = _grid_cache.get(key)
    if g is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        g = (xx / max(1, w - 1) - 0.5, yy / max(1, h - 1) - 0.5)
        _grid_cache[key] = g
    return g


def illumination_envelope(gray: np.ndarray) -> np.ndarray:
    """Smooth multiplicative illumination of a gray image (same shape).

    An UPPER-ENVELOPE quadratic surface is fitted to a thumbnail of the
    frame: pixels darker than the current surface (cells, clumps) are
    down-weighted and the fit is repeated, so the surface follows the bright
    background even where half the frame is covered by cells. A global
    polynomial fit has no border bias (a blurred background is biased at
    the image edges under any illumination gradient).
    """
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (_ENV_W, _ENV_H), interpolation=cv2.INTER_AREA).reshape(-1)
    A = _quadratic_basis(_ENV_W, _ENV_H)
    wgt = np.ones_like(small)
    coef = np.zeros(6, np.float32)
    coef[0] = max(1e-3, float(np.median(small)))
    for _ in range(3):
        Aw = A * wgt[:, None]
        normal = Aw.T @ A                       # 6 x 6
        rhs = Aw.T @ small
        normal[np.diag_indices_from(normal)] += 1e-6
        coef = np.linalg.solve(normal, rhs).astype(np.float32)
        resid = small - A @ coef
        wgt = np.where(resid < 0.0, 0.08, 1.0).astype(np.float32)
    env = (_quadratic_basis(w, h) @ coef).reshape(h, w)
    floor = max(1e-3, 0.15 * float(env.mean()))
    return np.maximum(env, floor)


NO_CELL_DEV = 18.0      # gray levels: below this dark tail there is no cell in the frame


def dark_deviation(gray01: np.ndarray) -> float:
    """How far the darkest 0.5 % of a gray image (0..1) lie below the median,
    in gray levels. Real stained cells are 25-80 levels darker than the
    background; pure noise never exceeds ~2.6 x its std (<= 13 levels)."""
    return float(np.median(gray01) - np.percentile(gray01, 0.5)) * 255.0


def normalize_frame(frame_bgr: np.ndarray, out_w: int = IN_W, out_h: int = IN_H,
                    return_gray: bool = False) -> np.ndarray:
    """BGR frame of any size -> float32 (1, out_h, out_w) in [0, 1].

    Steps: resize -> gray -> divide by the illumination envelope -> robust
    contrast stretch (median / MAD with a noise floor). ~2 ms per frame.
    With ``return_gray`` the resized gray image (0..1) is returned as well.
    """
    small = cv2.resize(frame_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray *= np.float32(1.0 / 255.0)
    gray01 = gray
    flat = np.true_divide(gray, illumination_envelope(gray))
    sub = flat[::2, ::2]                        # 1/4 of the pixels: plenty for the stats
    med = np.float32(np.median(sub))
    mad = np.float32(np.median(np.abs(sub - med))) * np.float32(1.4826)
    scale = max(float(mad), _NOISE_FLOOR)
    flat -= med
    flat /= np.float32(scale)
    flat *= _Z_SCALE
    flat += np.float32(0.5)
    np.clip(flat, 0.0, 1.0, out=flat)
    out = flat[None].astype(np.float32)
    return (out, gray01) if return_gray else out


def frame_stats(frame_bgr: np.ndarray) -> dict:
    """Cheap per-frame descriptors used by the HUD / logs."""
    gray = cv2.cvtColor(cv2.resize(frame_bgr, (480, 270), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    return {"brightness": float(gray.mean()), "contrast": float(gray.std()),
            "focus": float(cv2.Laplacian(gray, cv2.CV_64F).var())}


# ---------------------------------------------------------------- augmentation
def _illumination_field(h: int, w: int, rng: np.random.Generator, strength: float) -> np.ndarray:
    """Smooth multiplicative illumination: linear gradient + radial vignette."""
    xn, yn = _centred_grid(h, w)
    gx = np.float32(rng.uniform(-1, 1) * 0.55 * strength)
    gy = np.float32(rng.uniform(-1, 1) * 0.55 * strength)
    field = 1.0 + gx * xn + gy * yn
    r2 = (xn * xn + yn * yn) * np.float32(2.0)
    field *= 1.0 - np.float32(rng.uniform(0.0, 0.55) * strength) * r2
    np.clip(field, 0.15, None, out=field)
    return field.astype(np.float32)


def photometric_perturb(img_bgr: np.ndarray, rng: np.random.Generator,
                        strength: float = 1.0) -> np.ndarray:
    """Simulate a badly exposed / badly lit capture (uint8 BGR in and out).

    Applied BEFORE normalisation, so it emulates real camera variation:
    brightness, gamma, contrast, colour cast, noise, blur, JPEG, uneven light.
    """
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float32)
    out *= np.float32(1.0 / 255.0)

    # virtual stain: random mixing of the colour channels -> the network
    # cannot rely on one stain's colour-to-gray relationship
    if rng.random() < 0.7:
        mix = rng.uniform(0.0, 1.0, (3, 3)).astype(np.float32)
        mix /= mix.sum(axis=1, keepdims=True)
        out = cv2.transform(out, mix)
    # cell contrast: pale <-> dark staining (cells pulled towards / pushed
    # away from the background brightness)
    if rng.random() < 0.7:
        k = np.float32(np.clip(np.exp(rng.normal(0.0, 0.45)) * strength, 0.35, 2.2))
        sub = out[::4, ::4].reshape(-1, 3)
        bg = np.percentile(sub, 90, axis=0).astype(np.float32)[None, None, :]
        out -= bg
        out *= k
        out += bg

    # colour cast (stain / white-balance differences)
    if rng.random() < 0.7:
        out *= (1.0 + rng.uniform(-0.18, 0.18, 3) * strength).astype(np.float32)[None, None, :]
    # brightness (global, occasionally per channel)
    if rng.random() < 0.9:
        if rng.random() < 0.3:
            out *= (2.0 ** (rng.uniform(-0.9, 0.9, 3) * strength)).astype(np.float32)[None, None, :]
        else:
            out *= np.float32(2.0 ** (rng.uniform(-0.9, 0.9) * strength))
    # gamma
    if rng.random() < 0.8:
        out = cv2.pow(out, math.exp(rng.uniform(-0.75, 0.75) * strength))
    # contrast
    if rng.random() < 0.8:
        c = np.float32(math.exp(rng.uniform(-0.9, 0.55) * strength))
        mean = np.float32(out.mean())
        out -= mean
        out *= c
        out += mean
    # uneven illumination / vignette
    if rng.random() < 0.7:
        out *= _illumination_field(h, w, rng, strength)[..., None]
    # sensor noise (one noise plane for all channels: cheaper, same effect)
    if rng.random() < 0.6:
        out += rng.standard_normal((h, w, 1), dtype=np.float32) * np.float32(
            rng.uniform(0.0, 0.03) * strength)
    np.clip(out, 0.0, 1.0, out=out)
    u8 = cv2.convertScaleAbs(out, alpha=255.0)     # round + saturate to uint8

    # defocus / motion softness
    if rng.random() < 0.4:
        u8 = cv2.GaussianBlur(u8, (0, 0), float(rng.uniform(0.2, 2.5) * strength))
    # JPEG compression artefacts
    if rng.random() < 0.25:
        ok, enc = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(35, 95))])
        if ok:
            u8 = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return u8


# named test-time perturbations (robustness report + GUI demo button)
def named_perturb(img_bgr: np.ndarray, name: str) -> np.ndarray:
    """Deterministic, named 'bad capture' variants."""
    rng = np.random.default_rng(zlib.crc32(name.encode("utf-8")))
    f = img_bgr.astype(np.float32) / 255.0
    if name == "dark":
        f = f * 0.55
    elif name == "bright":
        f = np.clip(f * 1.6, 0, 1)
    elif name == "low_contrast":
        m = f.mean()
        f = m + (f - m) * 0.45
    elif name == "high_contrast":
        m = f.mean()
        f = m + (f - m) * 1.7
    elif name == "gamma_dark":
        f = np.clip(f, 1e-4, None) ** 1.8
    elif name == "gamma_bright":
        f = np.clip(f, 1e-4, None) ** 0.55
    elif name == "uneven_light":
        h, w = f.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        g = 0.62 + 0.75 * (xx / max(1, w - 1))              # dark left -> bright right
        r2 = ((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2) / 0.5
        f = f * (g * (1.0 - 0.45 * r2))[..., None]
    elif name == "colour_cast":
        f = f * np.array([0.80, 1.0, 1.20], np.float32)[None, None, :]
    elif name == "blurry":
        return cv2.GaussianBlur(img_bgr, (0, 0), 2.2)
    elif name == "noisy":
        f = f + rng.normal(0.0, 0.04, f.shape).astype(np.float32)
    elif name == "jpeg":
        ok, enc = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 30])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img_bgr.copy()
    elif name == "all_bad":
        h, w = f.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        g = 0.55 + 0.6 * (yy / max(1, h - 1))
        f = (f * 0.8) ** 1.5 * g[..., None] * np.array([0.85, 1.0, 1.12], np.float32)[None, None, :]
        f = f + rng.normal(0.0, 0.03, f.shape).astype(np.float32)
        out = cv2.GaussianBlur((np.clip(f, 0, 1) * 255).astype(np.uint8), (0, 0), 1.4)
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 40])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else out
    else:
        return img_bgr.copy()
    return (np.clip(f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


PERTURB_NAMES = ["clean", "dark", "bright", "low_contrast", "high_contrast", "gamma_dark",
                 "gamma_bright", "uneven_light", "colour_cast", "blurry", "noisy", "jpeg", "all_bad"]
