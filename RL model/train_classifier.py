"""Train the THICK / MONO / THIN field classifier on the labelled dataset.

Models
  * logistic regression on 18 hand-designed features (12 of the cell-mask
    geometry + 6 texture features of the illumination-normalised image);
  * CNN ensemble on the 2-channel input [normalised image, cell mask];
  * their probability mean, weighted by leave-one-slide-out accuracy.

Honest protocol - images of one slide are near-duplicates of each other, so a
random split would leak. The reported accuracy is therefore LEAVE-ONE-SLIDE-
OUT: train on two slides, test on the third (3 folds), on full frames at the
live camera's 800x448 resolution, clean AND under 12 named photometric
perturbations (dark / bright / low contrast / uneven light / ... ).

Usage:
    python -I train_classifier.py              # cross-validation + final models (~50 min)
    python -I train_classifier.py --no-cnn     # feature model only (~3 min)
    python -I train_classifier.py --epochs 15 --tag quick
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from rlnav import paths  # noqa: E402
from rlnav.classifier import SmearClassifier, pick_device, summarise  # noqa: E402
from rlnav.dataset import (  # noqa: E402
    BalancedSampler,
    confusion,
    discover,
    eval_input,
    live_frame,
    load_images,
    make_training_sample,
)
from rlnav.feature_model import FeatureClassifier  # noqa: E402
from rlnav.geometry import FEATURE_NAMES  # noqa: E402
from rlnav.model import CLASSES, SmearCNN, count_parameters  # noqa: E402
from rlnav.preprocess import PERTURB_NAMES, named_perturb  # noqa: E402

IN_CHANNELS = 2
ORDINAL_WEIGHT = 0.5      # auxiliary "density order" loss (thin 0 < mono 1 < thick 2)


# ----------------------------------------------------------------- training
class _Producer(threading.Thread):
    """Background batch generator so the GPU never waits for OpenCV."""

    def __init__(self, fn, out_q: "queue.Queue", stop: threading.Event) -> None:
        super().__init__(daemon=True)
        self.fn, self.out_q, self.stop = fn, out_q, stop

    def run(self) -> None:
        while not self.stop.is_set():
            item = self.fn()
            while not self.stop.is_set():
                try:
                    self.out_q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue


def train_one(train_samples, seed: int, epochs: int, steps: int, batch: int, lr: float,
              device: torch.device, log=print, width_mult: float = 1.0,
              photometric_strength: float = 1.0) -> SmearCNN:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sampler = BalancedSampler(train_samples, rng)
    model = SmearCNN(width_mult=width_mult, in_channels=IN_CHANNELS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total = epochs * steps
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total, pct_start=0.15)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    ordinal_target = torch.tensor([0.0, 1.0, 2.0], device=device)

    def make_batch():
        xs, ys = [], []
        for _ in range(batch):
            s = sampler.draw()
            xs.append(make_training_sample(s.image, rng, img_half=s.image_half,
                                           photometric_strength=photometric_strength))
            ys.append(CLASSES.index(s.label))
        return (torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long))

    q: "queue.Queue" = queue.Queue(maxsize=4)
    stop = threading.Event()
    errors: List[str] = []

    def guarded():
        try:
            return make_batch()
        except Exception:  # noqa: BLE001 - a dead producer must not hang the GPU loop
            import traceback
            errors.append(traceback.format_exc())
            stop.set()
            return None

    workers = [_Producer(guarded, q, stop) for _ in range(2)]
    for w in workers:
        w.start()

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        tot = corr = 0
        losss = 0.0
        for _ in range(steps):
            try:
                item = q.get(timeout=120)
            except queue.Empty:
                item = None
            if item is None or stop.is_set():
                stop.set()
                raise RuntimeError("batch producer died:\n" + ("\n".join(errors) or "timeout"))
            x, y = item
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if ORDINAL_WEIGHT:
                level = torch.softmax(logits, 1) @ ordinal_target
                loss = loss + ORDINAL_WEIGHT * (level - y.float()).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            corr += int((logits.argmax(1) == y).sum())
            tot += len(y)
            losss += float(loss) * len(y)
        log(f"    epoch {ep + 1:3d}/{epochs}  train-acc {corr / max(1, tot):.3f}  "
            f"loss {losss / max(1, tot):.3f}  lr {sched.get_last_lr()[0]:.2e}  "
            f"[{time.perf_counter() - t0:5.0f}s]")
    stop.set()
    return model


# --------------------------------------------------------------- evaluation
@torch.no_grad()
def model_probs(model: nn.Module, inputs: Sequence[np.ndarray], device, batch: int = 12) -> np.ndarray:
    """Class probabilities for precomputed network inputs (each (2, H, W))."""
    out = []
    for i in range(0, len(inputs), batch):
        xs = np.stack(inputs[i:i + batch]).astype(np.float32)
        assert xs.ndim == 4 and xs.shape[1] == IN_CHANNELS, xs.shape
        x = torch.from_numpy(xs).to(device)
        x = torch.cat([x, torch.flip(x, dims=[3])], 0)
        p = torch.softmax(model(x), dim=1)
        n = len(xs)
        out.append(((p[:n] + p[n:]) / 2).cpu().numpy())
    return np.concatenate(out, 0)


def frame_feature_matrix(inputs: Sequence[np.ndarray]) -> np.ndarray:
    """Feature vectors of precomputed network inputs (mask = channel 1)."""
    return np.stack([FeatureClassifier.features_of_input(x) for x in inputs])


def acc_of(y_true: List[int], probs: np.ndarray) -> Dict:
    y_pred = probs.argmax(1).tolist()
    cm = confusion(y_true, y_pred)
    return {"acc": float(np.mean(np.array(y_true) == np.array(y_pred))), "cm": cm,
            "per_class": [float(cm[i, i] / cm[i].sum()) if cm[i].sum() else float("nan")
                          for i in range(3)]}


def evaluate_all(model, feat_model: Optional[FeatureClassifier], samples, device,
                 perturb: Optional[str] = None, w_cnn: float = 0.6) -> Dict:
    """``model`` may be None (feature model only)."""
    frames = [live_frame(s.image) for s in samples]
    if perturb and perturb != "clean":
        frames = [named_perturb(f, perturb) for f in frames]
    y_true = [CLASSES.index(s.label) for s in samples]
    inputs = [eval_input(f) for f in frames]                 # computed once, used by both models
    cnn = model_probs(model, inputs, device) if model is not None else None
    res: Dict = {}
    if cnn is not None:
        res["cnn"] = acc_of(y_true, cnn)
    if feat_model is not None:
        feat = feat_model.predict_proba(frame_feature_matrix(inputs))
        res["features"] = acc_of(y_true, feat)
        if cnn is not None:
            res["fusion"] = acc_of(y_true, w_cnn * cnn + (1 - w_cnn) * feat)
    return res


def fmt_cm(cm: np.ndarray) -> str:
    lines = ["true\\pred   THIN  MONO THICK"]
    for i, name in enumerate(CLASSES):
        lines.append(f"{name:9s}  " + " ".join(f"{v:5d}" for v in cm[i]))
    return "\n".join(lines)


def train_feature_model(train_samples, rng, n_aug: int = 25) -> FeatureClassifier:
    """Logistic regression on the training slides + augmented crops of them."""
    X, y = [], []
    for s in train_samples:
        X.append(frame_feature_matrix([eval_input(live_frame(s.image))])[0])
        y.append(CLASSES.index(s.label))
        for _ in range(n_aug):
            X.append(frame_feature_matrix([make_training_sample(
                s.image, rng, img_half=s.image_half)])[0])
            y.append(CLASSES.index(s.label))
    return FeatureClassifier(l2=1.0).fit(np.stack(X), np.array(y))


# -------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=20, help="optimizer steps per epoch")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seeds", type=int, default=3, help="ensemble members for the final model")
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--folds", type=int, default=1, help="1 = run leave-one-slide-out CV")
    ap.add_argument("--no-cnn", action="store_true",
                    help="train / evaluate the feature model only (fast); the CNN weights on disk are kept")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--n-aug", type=int, default=0,
                    help="augmented crops per training image for the feature model (0 = clean frames "
                         "only: cross-validation showed augmentation HURTS this linear model: 72%% vs 85%%)")
    ap.add_argument("--n-aug-final", type=int, default=0, help="same for the final model on all slides")
    args = ap.parse_args()

    # this machine has 4 logical cores: keep every CPU pool single-threaded and
    # let the 2 augmentation producers + the GPU-feeding thread share them
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    device = pick_device("auto")
    print(f"[train] device={device} no_cnn={args.no_cnn} epochs={args.epochs} "
          f"steps={args.steps} batch={args.batch}", flush=True)

    samples = load_images(discover(paths.DATA_DIR))
    slides = sorted({s.slide for s in samples})
    counts = ", ".join(f"{c}: {sum(1 for s in samples if s.label == c)}" for c in CLASSES)
    print(f"[train] {len(samples)} images, slides={slides}, classes: {counts}")
    print(f"[train] feature model: {len(FEATURE_NAMES)} features {FEATURE_NAMES}")

    MODEL_KEYS = ("features",) if args.no_cnn else ("cnn", "features", "fusion")
    MODEL_LABEL = {"cnn": "CNN ensemble", "features": "features + logistic regression",
                   "fusion": "weighted mean of both"}
    report: Dict = {"protocol": "leave-one-slide-out, full frames 800x448, hflip TTA",
                    "feature_names": list(FEATURE_NAMES),
                    "epochs": args.epochs, "steps": args.steps, "batch": args.batch,
                    "lr": args.lr, "cnn_evaluated": not args.no_cnn,
                    "n_aug": args.n_aug, "n_aug_final": args.n_aug_final,
                    "folds": {}, "misclassified": []}

    best_w = 0.0
    if args.folds:
        pooled_true = {k: [] for k in MODEL_KEYS}
        pooled_pred = {k: [] for k in MODEL_KEYS}
        pooled_cnn_probs: List[np.ndarray] = []
        pooled_feat_probs: List[np.ndarray] = []
        level_samples: List[List[float]] = [[], [], []]      # held-out "level" per true class
        pert_acc = {k: {p: [] for p in PERTURB_NAMES} for k in MODEL_KEYS}
        for hold in slides:
            train, test = [s for s in samples if s.slide != hold], [s for s in samples if s.slide == hold]
            print(f"\n[fold] hold out {hold}: train {len(train)} / test {len(test)}")
            model = None if args.no_cnn else train_one(
                train, seed=1000 + int(hold[1:]), epochs=args.epochs, steps=args.steps,
                batch=args.batch, lr=args.lr, device=device, width_mult=args.width)
            feat_model = train_feature_model(train, np.random.default_rng(int(hold[1:])), n_aug=args.n_aug)
            res = evaluate_all(model, feat_model, test, device)
            print(f"  [fold {hold}] clean accuracy: " + "  ".join(
                f"{MODEL_LABEL[k]} {res[k]['acc'] * 100:5.1f}%" for k in res))
            if "cnn" in res:
                print("  CNN confusion:\n  " + fmt_cm(res["cnn"]["cm"]).replace("\n", "\n  "))
            print("  feature-model confusion:\n  " + fmt_cm(res["features"]["cm"]).replace("\n", "\n  "))
            fold_pert = {k: {} for k in MODEL_KEYS}
            for p in PERTURB_NAMES:
                rp = evaluate_all(model, feat_model, test, device, perturb=p)
                for k in rp:
                    pert_acc[k][p].append(rp[k]["acc"])
                    fold_pert[k][p] = rp[k]["acc"]
            report["folds"][hold] = {
                "n_test": len(test),
                **{f"{k}_acc": res[k]["acc"] for k in res},
                **{f"{k}_per_class": res[k]["per_class"] for k in res},
                "features_cm": res["features"]["cm"].tolist(),
                "cnn_cm": res["cnn"]["cm"].tolist() if "cnn" in res else None,
                "perturbation_acc": fold_pert}
            # per-image predictions (pooled statistics + misclassified list)
            inputs = [eval_input(live_frame(s.image)) for s in test]
            pc = model_probs(model, inputs, device) if model is not None else [None] * len(test)
            pf = feat_model.predict_proba(frame_feature_matrix(inputs))
            for s, c, f in zip(test, pc, pf):
                level_samples[CLASSES.index(s.label)].append(float(np.dot(f, (0.0, 1.0, 2.0))))
                pred = {"features": f}
                if c is not None:
                    pred["cnn"] = c
                    pred["fusion"] = 0.6 * c + 0.4 * f
                for k, pr in pred.items():
                    pooled_true[k].append(CLASSES.index(s.label))
                    pooled_pred[k].append(int(pr.argmax()))
                if c is not None:
                    pooled_cnn_probs.append(c)
                pooled_feat_probs.append(f)
                key = "fusion" if c is not None else "features"
                if s.label != CLASSES[int(pred[key].argmax())]:
                    report["misclassified"].append({
                        "fold": hold, "name": s.path.name, "label": s.label,
                        f"pred_{key}": CLASSES[int(pred[key].argmax())],
                        "cnn": None if c is None else {c_: round(float(v), 2) for c_, v in zip(CLASSES, c)},
                        "features": {c_: round(float(v), 2) for c_, v in zip(CLASSES, f)}})

        print("\n[CV] leave-one-slide-out, pooled over the 3 folds (clean frames):")
        for k in MODEL_KEYS:
            cm = confusion(pooled_true[k], pooled_pred[k])
            r = acc_of(pooled_true[k], np.eye(3)[pooled_pred[k]])
            print(f"  {MODEL_LABEL[k]:42s} accuracy {r['acc'] * 100:5.1f}%   per-class THIN/MONO/THICK = "
                  + "/".join(f"{a * 100:.0f}" for a in r["per_class"]))
            if k in ("fusion", "features"):
                print(f"  {k} confusion (rows = truth):\n  " + fmt_cm(cm).replace("\n", "\n  "))
            report[f"pooled_{k}"] = {"acc": r["acc"], "cm": cm.tolist(), "per_class": r["per_class"]}
        # what the classifier actually outputs on an UNSEEN slide: the RL simulator
        # samples its observations from these instead of assuming class centres
        report["cv_level_samples"] = {c: level_samples[k] for k, c in enumerate(CLASSES)}
        # calibration of the raw level: the mean held-out level of each class. The
        # live app and the RL simulator stretch the level with it so that the
        # classes are one unit apart (0 thin, 1 monolayer, 2 thick).
        scale = {c.lower(): float(np.mean(level_samples[k])) for k, c in enumerate(CLASSES)}
        report["level_scale"] = scale
        paths.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        (paths.MODELS_DIR / "level_scale.json").write_text(json.dumps(scale, indent=2), encoding="utf-8")
        print(f"  level calibration (models/level_scale.json): {scale}")
        for k, c in enumerate(CLASSES):
            v = np.array(level_samples[k])
            print(f"  held-out level of true {c:5s}: mean {v.mean():.2f}  std {v.std():.2f}  "
                  f"min {v.min():.2f}  max {v.max():.2f}")
        print("\n[CV] robustness to bad captures (mean accuracy over folds, %):")
        print(f"  {'perturbation':13s} " + " ".join(f"{MODEL_LABEL[k][:26]:>26s}" for k in MODEL_KEYS))
        for p in PERTURB_NAMES:
            print(f"  {p:13s} " + " ".join(f"{np.mean(pert_acc[k][p]) * 100:25.1f}%" for k in MODEL_KEYS))
        report["perturbation_acc_mean"] = {k: {p: float(np.mean(v)) for p, v in d.items()}
                                           for k, d in pert_acc.items()}

        if not args.no_cnn:
            # ---- fusion weight chosen on the cross-validated predictions -------
            C = np.stack(pooled_cnn_probs)
            F = np.stack(pooled_feat_probs)
            yv = np.array(pooled_true["cnn"])
            acc_by_w = {}
            for w in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
                acc_by_w[w] = float(np.mean((w * C + (1 - w) * F).argmax(1) == yv))
            best_w = max(acc_by_w, key=lambda w: (round(acc_by_w[w], 4), -w))
            print("\n[CV] CNN weight in the probability mean (leave-one-slide-out accuracy):")
            print("  " + "   ".join(f"w={w:.1f}: {a * 100:.1f}%" for w, a in acc_by_w.items()))
            print(f"  -> deployed fusion weight w_cnn = {best_w}")
            report["fusion_weight_cv"] = {"acc_by_w": {str(k): v for k, v in acc_by_w.items()},
                                          "w_cnn": best_w}
        else:
            print("\n[CV] CNN skipped (--no-cnn): the feature model alone is deployed (w_cnn = 0)")

    # ---- final models on ALL slides (deployment) --------------------------
    paths.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_pt = paths.MODELS_DIR / "smear_cnn_ensemble.pt"
    if args.no_cnn:
        print(f"\n[final] CNN training skipped; existing CNN weights (if any) kept in {out_pt}")
    else:
        print(f"\n[final] training {args.seeds} CNN ensemble members on all {len(samples)} images")
        models = []
        for k in range(args.seeds):
            print(f"  member {k + 1}/{args.seeds}")
            models.append(train_one(samples, seed=7000 + k, epochs=args.epochs, steps=args.steps,
                                    batch=args.batch, lr=args.lr, device=device,
                                    width_mult=args.width, log=lambda m: None))
        torch.save({
            "models": [m.state_dict() for m in models],
            "model_kwargs": {"width_mult": args.width},
            "in_channels": IN_CHANNELS,
            "w_cnn": best_w,                     # CNN weight in the mean with the feature model
            "classes": list(CLASSES),
            "input_hw": [288, 512],
            "input": "rlnav.geometry.model_input: [0] illumination-normalised image, [1] cell mask",
            "training": {"epochs": args.epochs, "steps": args.steps, "batch": args.batch, "lr": args.lr,
                         "slides": slides, "n_images": len(samples)},
        }, out_pt)
        print(f"[final] saved {out_pt}")
    if args.no_cnn and out_pt.exists():
        # keep the trained CNN for reference, but it gets no weight in the live app
        ck = torch.load(str(out_pt), map_location="cpu", weights_only=True)
        ck["w_cnn"] = 0.0
        torch.save(ck, out_pt)

    print("  feature model (all slides)")
    feat_model = train_feature_model(samples, np.random.default_rng(99), n_aug=args.n_aug_final)
    feat_model.save(paths.MODELS_DIR / "smear_feature_lr.npz")
    print(f"[final] saved {paths.MODELS_DIR / 'smear_feature_lr.npz'}")
    print("  feature coefficients (standardised, tanh-squashed features):")
    for c in CLASSES:
        co = feat_model.coefficients()[c]
        top = sorted(co.items(), key=lambda kv: -abs(kv[1]))[:5]
        print(f"    {c:5s}: " + ", ".join(f"{n}={v:+.2f}" for n, v in top))
    report["feature_coefficients"] = feat_model.coefficients()

    # in-sample behaviour (optimistic - flagged as such)
    clf = SmearClassifier(out_pt if out_pt.exists() else None, device=str(device))
    print(f"[final] live classifier: {clf.describe()}")
    frames = [live_frame(s.image) for s in samples]
    res = clf.predict_many(frames)
    y_true = [CLASSES.index(s.label) for s in samples]
    print("[final] TRAINING-FRAME accuracy (in-sample, optimistic):")
    keys = [k for k in ("cnn", "features", "fusion") if (k == "features" or res[0]["cnn"] is not None)]
    for key in keys:
        probs = np.stack([[(r[key]["probs"][c] if key != "fusion" else r["probs"][c]) for c in CLASSES]
                          for r in res])
        a = acc_of(y_true, probs)
        print(f"  {MODEL_LABEL[key]:42s} {a['acc'] * 100:5.1f}%   per-class "
              + "/".join(f"{v * 100:.0f}" for v in a["per_class"]))
        report[f"final_train_acc_{key}"] = a["acc"]
        if key == keys[-1]:
            print("  confusion (rows = truth):\n  " + fmt_cm(a["cm"]).replace("\n", "\n  "))
    disagreements = [{"name": s.path.name, "label": s.label, "pred": r["cls"],
                      "probs": {c: round(v, 2) for c, v in r["probs"].items()},
                      "cnn": None if r["cnn"] is None else r["cnn"]["cls"],
                      "features": None if r["features"] is None else r["features"]["cls"]}
                     for s, r in zip(samples, res) if s.label != r["cls"]]
    print(f"[final] {len(disagreements)} training frames the classifier still disagrees with "
          f"(label noise candidates):")
    for d in disagreements:
        print(f"  {d['name']:24s} label={d['label']:5s} pred={d['pred']:5s} cnn={str(d['cnn']):5s} "
              f"features={str(d['features']):5s} " + " ".join(f"{c}={v:.2f}" for c, v in d["probs"].items()))
    report["final_label_disagreements"] = disagreements

    t0 = time.perf_counter()
    for f in frames[:20]:
        clf.predict(f)
    ms = (time.perf_counter() - t0) / 20 * 1000
    print(f"[final] live inference: {ms:.1f} ms/frame on {device} ({clf.describe()})")
    report["inference_ms"] = ms
    report["live_classifier"] = clf.describe()

    paths.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    (paths.OUTPUTS_DIR / f"classifier_report{tag}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] report -> {paths.OUTPUTS_DIR / f'classifier_report{tag}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
