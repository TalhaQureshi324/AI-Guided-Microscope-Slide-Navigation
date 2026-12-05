"""Dataset + sampling for training the THICK / MONO / THIN classifier.

File naming: BS_<CLASS>_S<slide>_I<idx>.jpg   (CLASS in THICK | MONO | THIN)

Samples are augmented crops of the 1920x1080 source frames:
  * zoom: full frame (the live-camera scale, ~9 px cells in the network
    input), zoom-in crops (bigger cells) and virtual zoom-out (smaller
    cells) so the model is not tied to one magnification;
  * random crop position + horizontal / vertical flips;
  * photometric perturbation (brightness, gamma, contrast, colour cast,
    uneven light, noise, blur, JPEG) BEFORE normalisation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .geometry import model_input, two_channel
from .model import CLASSES
from .preprocess import IN_H, IN_W, normalize_frame, photometric_perturb

_NAME_RE = re.compile(r"^BS_(THICK|MONO|THIN)_S(\d+)_I(\d+)\.jpg$", re.IGNORECASE)


@dataclass
class Sample:
    path: Path
    label: str
    slide: str
    idx: int
    image: Optional[np.ndarray] = None       # BGR uint8 (native resolution)
    image_half: Optional[np.ndarray] = None  # BGR uint8, half size (fast path)


def discover(data_dir: Path) -> List[Sample]:
    out: List[Sample] = []
    for p in sorted(Path(data_dir).iterdir()):
        m = _NAME_RE.match(p.name)
        if not m:
            continue
        out.append(Sample(p, m.group(1).upper(), f"S{int(m.group(2)):03d}", int(m.group(3))))
    if not out:
        raise FileNotFoundError(f"no BS_<CLASS>_S<slide>_I<idx>.jpg images in {data_dir}")
    return out


def load_images(samples: List[Sample]) -> List[Sample]:
    for s in samples:
        img = cv2.imread(str(s.path), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"cannot read {s.path}")
        s.image = img
        s.image_half = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2),
                                  interpolation=cv2.INTER_AREA)
    return samples


def live_frame(img: np.ndarray, width: int = 800, height: int = 448) -> np.ndarray:
    """Downscale a 1920x1080 capture to the live camera's 800x448 (same FOV)."""
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def make_training_sample(img: np.ndarray, rng: np.random.Generator,
                         img_half: Optional[np.ndarray] = None,
                         photometric: bool = True, photometric_strength: float = 1.0,
                         zoom_out_prob: float = 0.2, zoom_in_prob: float = 0.3
                         ) -> np.ndarray:
    """One augmented network input (1, IN_H, IN_W) float32 from a source frame."""
    h, w = img.shape[:2]
    u = rng.random()
    if u < zoom_out_prob:
        # virtual lower magnification: shrink the whole frame first
        f = float(rng.uniform(0.6, 0.85))
        base = img_half if img_half is not None else img
        crop = cv2.resize(base, (max(16, int(round(base.shape[1] * f))),
                                 max(9, int(round(base.shape[0] * f)))),
                          interpolation=cv2.INTER_AREA)
    elif u < zoom_out_prob + zoom_in_prob:
        f = float(rng.uniform(0.4, 1.0))          # crop width as a fraction of the frame
        cw, ch = max(32, int(round(w * f))), max(18, int(round(h * f)))
        x0 = int(rng.integers(0, w - cw + 1))
        y0 = int(rng.integers(0, h - ch + 1))
        crop = np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw])
    else:
        crop = img_half if img_half is not None else img   # the live scale, untouched
    small = cv2.resize(crop, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        small = cv2.flip(small, 1)
    if rng.random() < 0.5:
        small = cv2.flip(small, 0)
    if photometric:
        small = photometric_perturb(small, rng, photometric_strength)
    norm, gray01 = normalize_frame(small, return_gray=True)
    return two_channel(norm[0], gray01)


def eval_input(frame_bgr: np.ndarray) -> np.ndarray:
    """Network input (2, IN_H, IN_W) for one real frame (no augmentation)."""
    return model_input(frame_bgr)


class BalancedSampler:
    """Draws (class, slide) roughly uniformly so no slide dominates a class."""

    def __init__(self, samples: List[Sample], rng: np.random.Generator) -> None:
        self.rng = rng
        self.by_class: Dict[str, List[Sample]] = {c: [] for c in CLASSES}
        for s in samples:
            self.by_class[s.label].append(s)

    def draw(self) -> Sample:
        cls = CLASSES[int(self.rng.integers(0, len(CLASSES)))]
        pool = self.by_class[cls]
        return pool[int(self.rng.integers(0, len(pool)))]


def split_by_slide(samples: List[Sample], holdout: str) -> Tuple[List[Sample], List[Sample]]:
    train = [s for s in samples if s.slide != holdout]
    test = [s for s in samples if s.slide == holdout]
    return train, test


def confusion(y_true: List[int], y_pred: List[int], k: int = 3) -> np.ndarray:
    cm = np.zeros((k, k), np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm
