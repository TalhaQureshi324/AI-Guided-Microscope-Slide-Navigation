"""Interpretable, robust classifier: logistic regression on hand-designed
features (rlnav.geometry).

18 descriptors - 12 of the cell-mask GEOMETRY (occupancy, clump fraction,
gap widths relative to the cell size, ...) and 6 TEXTURE features of the
illumination-normalised image - with only ~100 labelled frames, a strongly
regularised linear model is the right tool: it cannot memorise slide
appearance the way a CNN can. Leave-one-slide-out it reaches ~85% (the CNN
trained on the same data: ~60%), which is why the live app relies on it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .geometry import FEATURE_NAMES, geometric_features, texture_features
from .model import CLASSES

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "smear_feature_lr.npz"


class FeatureClassifier:
    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = float(l2)
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.W: Optional[np.ndarray] = None          # (3, d)
        self.b: Optional[np.ndarray] = None          # (3,)

    # ------------------------------------------------------------------
    @staticmethod
    def features_of_input(x: np.ndarray) -> np.ndarray:
        """Feature vector of a (2, H, W) network input (mask = channel 1)."""
        feat = geometric_features(x[1])
        feat.update(texture_features(x[0]))
        return np.array([feat[k] for k in FEATURE_NAMES], dtype=np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray, iterations: int = 300) -> "FeatureClassifier":
        import torch

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-6
        # squash the heavy-tailed features
        Z = np.tanh((X - self.mean) / self.std)
        zt = torch.tensor(Z, dtype=torch.float64)
        yt = torch.tensor(y)
        W = torch.zeros(3, Z.shape[1], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=0.5, max_iter=iterations,
                                tolerance_grad=1e-7, tolerance_change=1e-10)

        def closure():
            opt.zero_grad()
            logits = zt @ W.T + b
            loss = torch.nn.functional.cross_entropy(logits, yt) + self.l2 * (W * W).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.W = W.detach().numpy()
        self.b = b.detach().numpy()
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        Z = np.tanh((np.asarray(X, dtype=np.float64) - self.mean) / self.std)
        return Z @ self.W.T + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.decision(X)
        logits = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> List[str]:
        return [CLASSES[k] for k in self.predict_proba(X).argmax(axis=1)]

    # ------------------------------------------------------------------
    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(path), W=self.W, b=self.b, mean=self.mean, std=self.std,
                 names=np.array(FEATURE_NAMES), l2=self.l2)

    @classmethod
    def load(cls, path: Path = DEFAULT_WEIGHTS) -> "FeatureClassifier":
        z = np.load(str(path), allow_pickle=False)
        names = [str(n) for n in z["names"]] if "names" in z.files else []
        if names and names != list(FEATURE_NAMES):
            raise ValueError(f"{path} was trained on other features - retrain it "
                             f"(python train_classifier.py --no-cnn)")
        m = cls(l2=float(z["l2"]))
        m.W, m.b, m.mean, m.std = z["W"], z["b"], z["mean"], z["std"]
        return m

    def coefficients(self) -> Dict[str, Dict[str, float]]:
        return {c: {n: float(w) for n, w in zip(FEATURE_NAMES, self.W[k])}
                for k, c in enumerate(CLASSES)}
