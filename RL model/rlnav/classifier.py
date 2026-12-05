"""Inference wrapper: THICK / MONO / THIN field classification of one frame.

Two trained models can be combined (weighted mean of their class probabilities):

* CNN ensemble  (``models/smear_cnn_ensemble.pt``) on the 2-channel input
  [illumination-normalised image, cell mask];
* logistic regression (``models/smear_feature_lr.npz``) on 18 hand-designed
  features (12 of the cell-mask geometry + 6 texture features of the
  normalised image) - a model that cannot memorise slide appearance.

The CNN weight is chosen on the leave-one-slide-out predictions during
training and stored in the CNN checkpoint (``w_cnn``). With 100 labelled
images from 3 slides the feature model generalises far better to an unseen
slide (~85% vs ~60%), so cross-validation sets ``w_cnn = 0``: the live app
then does not even load the CNN.

    clf = SmearClassifier()
    r = clf.predict(frame_bgr)
    r["cls"], r["probs"], r["level"], r["confidence"], r["empty"]

``level`` is the expected ordinal class (0 = THIN, 1 = MONO, 2 = THICK): a
continuous density estimate the RL policy uses to sense the trend between
consecutive fields (towards / away from the monolayer band).

``empty`` is True when the frame contains no cell at all (empty glass: the
operator reached the edge of the smear). Such a frame is reported as THIN
with near-certainty without consulting the models.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .geometry import FEATURE_NAMES, frame_inputs
from .model import CLASSES, SmearCNN

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DEFAULT_WEIGHTS = MODELS_DIR / "smear_cnn_ensemble.pt"
DEFAULT_FEATURE_WEIGHTS = MODELS_DIR / "smear_feature_lr.npz"
DEFAULT_LEVEL_SCALE = MODELS_DIR / "level_scale.json"


def load_level_scale(path: Optional[Path] = DEFAULT_LEVEL_SCALE) -> Optional[Dict[str, float]]:
    """Mean held-out level of each class (written by train_classifier.py)."""
    import json
    if path is None or not Path(path).exists():
        return None
    try:
        sc = json.loads(Path(path).read_text(encoding="utf-8"))
        return {k: float(sc[k]) for k in ("thin", "mono", "thick")}
    except Exception:  # noqa: BLE001
        return None


def to_density(level: float, scale: Optional[Dict[str, float]] = None) -> float:
    """Calibrated density (0 = thin, 1 = monolayer, 2 = thick).

    The raw expected class of this classifier is compressed: on unseen slides
    thin fields score ~0.8, monolayer ~1.0 and thick ~1.14. The navigation
    logic needs the classes one unit apart, so the raw level is stretched
    piecewise-linearly with the measured class means."""
    if not scale:
        return level
    mono, thin, thick = scale["mono"], scale["thin"], scale["thick"]
    span = (mono - thin) if level < mono else (thick - mono)
    return 1.0 + (level - mono) / max(1e-6, span)


def pick_device(requested: str = "auto") -> torch.device:
    if requested == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


def summarise(probs: np.ndarray, scale: Optional[Dict[str, float]] = None) -> Dict:
    k = int(np.argmax(probs))
    level = float(np.dot(probs, (0.0, 1.0, 2.0)))     # raw expected class
    density = to_density(level, scale)
    return {
        "cls": CLASSES[k],
        "probs": {c: float(p) for c, p in zip(CLASSES, probs)},
        "confidence": float(probs[k]),
        "level": level,                         # raw: 0 = thin ... 1 = band ... 2 = thick
        "density": density,                     # calibrated (classes one unit apart)
        "dist": abs(density - 1.0),             # distance from the band centre
        "side": "THICK" if density > 1.0 else "THIN",
    }


class SmearClassifier:
    def __init__(self, weights: Optional[Path] = DEFAULT_WEIGHTS, device: str = "auto",
                 tta: bool = True, feature_weights: Optional[Path] = DEFAULT_FEATURE_WEIGHTS,
                 w_cnn: Optional[float] = None) -> None:
        self.device = pick_device(device)
        self.tta = tta
        ckpt, self.meta = None, {}
        if weights is not None and Path(weights).exists():
            ckpt = torch.load(str(weights), map_location="cpu", weights_only=True)
            self.meta = {k: v for k, v in ckpt.items() if k not in ("models", "model_kwargs")}

        self.scale = load_level_scale()
        self.feature_model = None
        if feature_weights is not None and Path(feature_weights).exists():
            from .feature_model import FeatureClassifier
            self.feature_model = FeatureClassifier.load(Path(feature_weights))
        if self.feature_model is None and ckpt is None:
            raise FileNotFoundError("no trained classifier - run train_classifier.py first")
        if self.feature_model is None:
            self.w_cnn = 1.0                     # CNN only
        elif w_cnn is not None:
            self.w_cnn = float(w_cnn)
        else:
            self.w_cnn = float(self.meta.get("w_cnn", 0.0))
        if ckpt is None:
            self.w_cnn = 0.0                     # features only
        self.w_features = 1.0 - self.w_cnn

        # the CNN is only built (and run) when it has a weight in the mean
        self.models: List[SmearCNN] = []
        self.in_channels = 2
        if ckpt is not None and self.w_cnn > 0.0:
            kwargs = dict(ckpt.get("model_kwargs", {}))
            self.in_channels = int(ckpt.get("in_channels", 2))
            kwargs.setdefault("in_channels", self.in_channels)
            for sd in ckpt["models"]:
                m = SmearCNN(**kwargs)
                m.load_state_dict(sd)
                m.to(self.device).eval()
                self.models.append(m)

    def describe(self) -> str:
        """Human-readable description of what is deployed."""
        if self.feature_model is None:
            return f"CNN x{len(self.models)} only"
        if not self.models:
            return f"feature model only ({len(FEATURE_NAMES)} hand-designed features)"
        return (f"{self.w_cnn:.1f} x CNN x{len(self.models)} + "
                f"{self.w_features:.1f} x features ({len(FEATURE_NAMES)})")

    # ------------------------------------------------------------------
    def _cnn_probs(self, inputs: Sequence[np.ndarray]) -> np.ndarray:
        x = torch.from_numpy(np.stack(inputs).astype(np.float32)).to(self.device)
        assert x.ndim == 4 and x.shape[1] == self.in_channels, tuple(x.shape)
        if self.tta:
            x = torch.cat([x, torch.flip(x, dims=[3])], 0)
        acc = None
        with torch.inference_mode():
            for m in self.models:
                p = torch.softmax(m(x), dim=1)
                acc = p if acc is None else acc + p
        acc = acc / len(self.models)
        n = len(inputs)
        acc = (acc[:n] + acc[n:]) / 2 if self.tta else acc
        return acc.float().cpu().numpy()

    def _feature_probs(self, inputs: Sequence[np.ndarray]) -> List[Optional[np.ndarray]]:
        if self.feature_model is None:
            return [None] * len(inputs)
        X = np.stack([self.feature_model.features_of_input(x) for x in inputs])
        return list(self.feature_model.predict_proba(X))

    def predict_many(self, frames: Sequence[np.ndarray], batch: int = 12) -> List[Dict]:
        out: List[Dict] = []
        for i in range(0, len(frames), batch):
            pairs = [frame_inputs(f) for f in frames[i:i + batch]]     # computed once
            inputs = [x for x, _ in pairs]
            cnn = self._cnn_probs(inputs) if self.models else [None] * len(inputs)
            feat = self._feature_probs(inputs)
            for (_, info), c, f in zip(pairs, cnn, feat):
                out.append(self._make_result(c, f, info))
        return out

    def predict(self, frame_bgr: np.ndarray) -> Dict:
        t0 = time.perf_counter()
        r = self.predict_many([frame_bgr])[0]
        r["ms"] = (time.perf_counter() - t0) * 1000.0
        return r

    def _make_result(self, cnn: Optional[np.ndarray], feat: Optional[np.ndarray], info: Dict) -> Dict:
        sc = self.scale
        if info.get("empty"):
            probs = np.array([0.97, 0.02, 0.01])       # no cell in the field: thinner than thin
        elif cnn is None:
            probs = feat
        elif feat is None:
            probs = cnn
        else:
            probs = self.w_cnn * cnn + self.w_features * feat
        r = summarise(probs, sc)
        if info.get("empty"):
            r["density"] = 0.0
        r["cnn"] = summarise(cnn, sc) if cnn is not None else None
        r["features"] = summarise(feat, sc) if feat is not None else None
        r["agree"] = (cnn is None or feat is None) or (r["cnn"]["cls"] == r["features"]["cls"])
        r["empty"] = bool(info.get("empty"))
        r["dark_dev"] = float(info.get("dark_dev", 0.0))
        return r


def describe(result: Dict) -> str:
    p = result["probs"]
    return (f"{result['cls']} (mono {p['MONO'] * 100:.0f}% / thick {p['THICK'] * 100:.0f}% / "
            f"thin {p['THIN'] * 100:.0f}%)")
