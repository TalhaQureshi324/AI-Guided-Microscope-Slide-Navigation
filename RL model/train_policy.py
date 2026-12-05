"""Train the RL navigation policy (tabular Q-learning) and evaluate it.

The agent learns by trial and error in a SIMULATED smear (thick -> monolayer
-> thin, random band width / start / step size, normal AND reversed slides,
empty glass past both ends). Its observation noise is calibrated from the
classifier's measured leave-one-slide-out confusion matrix when
outputs/classifier_report.json exists. The learned Q-table is saved to
models/nav_policy.npz and loaded by the live app.

Usage:
    python -I train_policy.py                    # 300k episodes, ~10 min
    python -I train_policy.py --episodes 5000    # quick
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

from rlnav import paths  # noqa: E402
import rlnav.policy as _pol  # noqa: E402
from rlnav.policy import (  # noqa: E402
    BINS,
    INFORMATIVE,
    MOVES,
    N_STATES,
    SEARCH_ACTIONS,
    TRENDS,
    EnvConfig,
    QPolicy,
    compare_policies,
    encode_state,
    evaluate,
    hand_rule_policy,
    naive_policy,
    policy_table_markdown,
    rl_policy,
    shielded_action,
    train_q_learning,
)

LEVEL_OF = {"EMPTY": 0.0, "THIN_FAR": 0.0, "THIN_NEAR": 0.7, "MONO": 1.0,
            "THICK_NEAR": 1.3, "THICK_FAR": 2.0}


def confusion_from_classifier_report() -> list:
    """Row-normalised P(predicted | true) of the classifier's leave-one-slide-out CV."""
    rep_path = paths.OUTPUTS_DIR / "classifier_report.json"
    if not rep_path.exists():
        print("[policy] no classifier_report.json yet - using the default noise model")
        return None
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    cm = None
    for key in ("pooled_fusion", "pooled_features", "pooled_cnn"):
        if key in rep and "cm" in rep[key]:
            cm = np.asarray(rep[key]["cm"], dtype=float)
            print(f"[policy] observation noise calibrated from the classifier's CV confusion matrix ({key}):")
            break
    if cm is None:
        return None
    cm = cm / cm.sum(axis=1, keepdims=True)
    for name, row in zip(("THIN", "MONO", "THICK"), cm):
        print("    true %-5s -> P(thin %.2f, mono %.2f, thick %.2f)" % (name, *row))
    return [tuple(float(v) for v in r) for r in cm]


def level_samples_from_classifier_report():
    """The classifier's held-out "level" of every dataset field, per true class."""
    rep_path = paths.OUTPUTS_DIR / "classifier_report.json"
    if not rep_path.exists():
        return None
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    samples = rep.get("cv_level_samples")
    if not samples:
        return None
    print("[policy] observation model = the classifier's measured output on unseen slides "
          "(leave-one-slide-out levels):")
    for c in ("THIN", "MONO", "THICK"):
        v = np.asarray(samples[c], dtype=float)
        print(f"    true {c:5s}: level mean {v.mean():.2f}  std {v.std():.2f}  "
              f"min {v.min():.2f}  max {v.max():.2f}  (n={len(v)})")
    return {c: tuple(float(x) for x in samples[c]) for c in ("THIN", "MONO", "THICK")}


def relevant(bin_name: str, trend: str) -> bool:
    """Rows of the table that can actually occur."""
    if bin_name == "EMPTY":
        return trend in ("AT_END", "STILL_END")
    if bin_name == "MONO":
        return trend in ("UNKNOWN", "TOWARD", "FLAT", "FROM_END")
    return True


def learned_table(policy: QPolicy, out_rows: list) -> None:
    """Print the learned policy next to the hand-written expectation."""
    header = (f"{'level':10s} {'last move':9s} {'trend':10s} | {'RL action':9s} {'hand rule':9s} "
              f"{'decided by':10s} | " + " ".join(f"{a:>7s}" for a in SEARCH_ACTIONS))
    print(header)
    out_rows.append(header)
    agree = total = by_rule = 0
    for b in BINS:
        for m in MOVES:
            for t in TRENDS:
                if not relevant(b, t):
                    continue
                empty = b == "EMPTY"
                lvl = LEVEL_OF[b]
                rl = policy.decide(lvl, m, t, empty)["action"]
                hand = hand_rule_policy(lvl, m, t, empty)
                idx = encode_state(lvl, m, t, empty)[0]
                q = policy.q_values(idx)
                if shielded_action(lvl, m, t, empty) is not None:
                    source = "rule"            # the operator's rule decides (rule shield)
                    by_rule += 1
                elif policy.trained(idx):
                    source = "Q-table"
                else:
                    source = "fallback"        # state the agent never saw
                line = (f"{b:10s} {m:9s} {t:10s} | {rl:9s} {hand:9s} {source:10s} | "
                        + " ".join(f"{q[a]:7.2f}" for a in SEARCH_ACTIONS))
                print(line)
                out_rows.append(line)
                if m in SEARCH_ACTIONS and t in INFORMATIVE and source != "rule":
                    total += 1
                    agree += rl == hand
    line = (f"decided by the operator's rule (shield): {by_rule} rows; the learned table agrees with the "
            f"hand-written gradient rule on {agree}/{total} informative states it decides itself")
    print(line)
    out_rows.append(line)


def sanity_checks(policy: QPolicy) -> list:
    """The behaviours the user asked for MUST be there - assert them."""
    checks = []

    def act(level, move, trend, empty=False):
        return policy.decide(level, move, trend, empty)["action"]

    def add(name, ok):
        checks.append({"check": name, "ok": bool(ok)})
        print(("  PASS  " if ok else "  FAIL  ") + name)

    add("first field is THICK, no history -> MOVE RIGHT", act(1.8, "NONE", "UNKNOWN") == "RIGHT")
    add("first field is THIN, no history -> MOVE LEFT", act(0.2, "NONE", "UNKNOWN") == "LEFT")
    add("THICK, moved RIGHT, getting thinner -> keep RIGHT", act(1.6, "RIGHT", "TOWARD") == "RIGHT")
    add("THICK, moved RIGHT, getting THICKER (reversed slide) -> GO LEFT",
        act(1.9, "RIGHT", "AWAY") == "LEFT")
    add("THIN, moved LEFT, getting sparser (reversed slide) -> GO RIGHT",
        act(0.1, "LEFT", "AWAY") == "RIGHT")
    add("THICK, moved LEFT, getting thinner -> keep LEFT", act(1.6, "LEFT", "TOWARD") == "LEFT")
    add("overshot: was THICK, now THIN after moving RIGHT -> GO LEFT",
        act(0.2, "RIGHT", "CROSSED") == "LEFT")
    add("THICK, still THICK (flat) after moving RIGHT -> keep RIGHT", act(1.8, "RIGHT", "FLAT") == "RIGHT")
    add("THICK, still THICK (flat) after moving LEFT (reversed slide) -> keep LEFT",
        act(1.8, "LEFT", "FLAT") == "LEFT")
    add("end of the smear: empty glass after moving RIGHT -> TURN AROUND, GO LEFT",
        act(0.0, "RIGHT", "AT_END", empty=True) == "LEFT")
    add("still empty after turning around -> keep going LEFT",
        act(0.0, "LEFT", "STILL_END", empty=True) == "LEFT")
    add("back inside the smear after the end -> keep going LEFT",
        act(1.8, "LEFT", "FROM_END") == "LEFT")
    for mv in ("UP", "DOWN"):
        add(f"THICK but operator moved {mv} (wrong way) -> answer is horizontal, never {mv}",
            act(1.8, mv, "FLAT") in ("RIGHT", "LEFT"))
        add(f"THIN but operator moved {mv} (wrong way) -> answer is horizontal, never {mv}",
            act(0.2, mv, "FLAT") in ("RIGHT", "LEFT"))
    add("every state the agent answers with a move ALONG the smear",
        all(policy.act(i) in SEARCH_ACTIONS for i in range(N_STATES)))
    return checks


def plot_learning_curve(hist: list, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["episode"] for h in hist]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(ep, [h["success_rate"] * 100 for h in hist], "o-", color="#2e7d32", label="all slides")
    ax1.plot(ep, [h["normal_success"] * 100 for h in hist], "--", color="#1565c0", label="normal slides")
    ax1.plot(ep, [h["reversed_success"] * 100 for h in hist], "--", color="#d32f2f", label="reversed slides")
    ax1.set_xlabel("training episode"); ax1.set_ylabel("success rate (%)")
    ax1.set_title("Q-learning: monolayer reached & confirmed (60-step limit)")
    ax1.grid(alpha=0.3); ax1.legend()
    ax2.plot(ep, [h["mean_steps"] for h in hist], "o-", color="#ef6c00", label="mean steps to success")
    ax2.set_xlabel("training episode"); ax2.set_ylabel("steps to success")
    ax2.set_title("Efficiency of the learned policy")
    ax2.grid(alpha=0.3); ax2.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    print(f"[policy] learning curve -> {out_png}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=600_000,
                    help="maximum; training stops earlier when the validation score stops improving")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="", help="suffix for the report files")
    ap.add_argument("--fresh", action="store_true", help="ignore (and delete) an earlier checkpoint")
    ap.add_argument("--tau", type=float, default=None,
                    help="trend threshold on the density scale (default %.2f)" % _pol.TREND_TAU)
    args = ap.parse_args()
    if args.tau is not None:
        _pol.TREND_TAU = float(args.tau)
        print(f"[policy] trend threshold TREND_TAU = {_pol.TREND_TAU}")

    t0 = time.perf_counter()
    samples = level_samples_from_classifier_report()
    if samples is not None:
        scale = tuple(float(np.mean(samples[c])) for c in ("THIN", "MONO", "THICK"))
        print(f"[policy] level calibration (thin, mono, thick raw means): "
              f"{tuple(round(v, 3) for v in scale)}")
        cfg = EnvConfig(level_samples=samples, level_scale=scale)
    else:
        conf = confusion_from_classifier_report()
        cfg = EnvConfig(confusions=conf) if conf is not None else EnvConfig()
    ckpt = paths.OUTPUTS_DIR / (f"policy_ckpt{('_' + args.tag) if args.tag else ''}.npz")
    if args.fresh and ckpt.exists():
        ckpt.unlink()

    print(f"[policy] training Q-learning for {args.episodes} episodes "
          f"({N_STATES} states x {len(SEARCH_ACTIONS)} actions)")
    policy, hist = train_q_learning(cfg, episodes=args.episodes, seed=args.seed,
                                    log_every=max(1000, args.episodes // 15), ckpt=ckpt)

    print("\n[policy] learned policy:")
    rows: list = []
    learned_table(policy, rows)
    print("\n[policy] sanity checks:")
    checks = sanity_checks(policy)

    print("\n[evaluation] 6000 fresh simulated slides per policy, nominal conditions")
    nominal = compare_policies(policy, n_episodes=6000, seed=777, cfg=cfg)
    # the same learned table with the rule shield switched off, on the same slides:
    # shows what the shield costs or gains
    bare = QPolicy(policy.q, policy.tie_eps, policy.meta, policy.visits,
                   min_visits=policy.min_visits, shield=False)
    nominal.insert(1, {"name": "same Q-table WITHOUT the rule shield",
                       **evaluate(rl_policy(bare), n_episodes=6000, seed=777, cfg=cfg)})
    md = policy_table_markdown(nominal)
    print(md)
    rl_row = nominal[0]
    print(f"  RL by start zone: thick {rl_row['start_thick']['success_rate'] * 100:.1f}% / "
          f"thin {rl_row['start_thin']['success_rate'] * 100:.1f}%   "
          f"false confirmations {rl_row['all']['false_confirm_rate'] * 100:.2f}%")

    stress = {}
    print("\n[evaluation] stress tests (6000 slides each)")
    base = dict(level_samples=cfg.level_samples, level_scale=cfg.level_scale,
                confusions=cfg.confusions)
    stress_cfgs = {
        "noisier level estimates": EnvConfig(**base, level_noise=0.40, sigma_soft=0.35),
        "less discriminative classifier": EnvConfig(**base, level_gain=0.5),
        "narrow band + big steps (overshoot-prone)": EnvConfig(
            **base, band_width=(1.0, 4.0), step_len=(1.0, 2.2)),
        "rule confirms only 70% of true monolayers": EnvConfig(**base, p_confirm=0.7),
        "empty glass often missed (70%)": EnvConfig(**base, p_empty_detect=0.7),
        "long thick zone, far start": EnvConfig(**base, head_len=(12.0, 24.0), tail_len=(6.0, 12.0)),
    }
    for name, scfg in stress_cfgs.items():
        ev = compare_policies(policy, n_episodes=6000, seed=991, cfg=scfg)
        r, h, n = ev[0], ev[1], ev[2]
        stress[name] = {"rl": r, "hand": h, "naive": n}
        print(f"  {name:46s} RL {r['all']['success_rate'] * 100:5.1f}% "
              f"({r['all']['mean_steps']:.2f} steps) | hand rule {h['all']['success_rate'] * 100:5.1f}% | "
              f"naive {n['all']['success_rate'] * 100:.1f}%")

    paths.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    policy.save(paths.MODELS_DIR / f"nav_policy{'_' + args.tag if args.tag else ''}.npz",
                extra={"trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "observation_model": "measured held-out levels" if samples is not None else "class confusion",
                       "trend_tau": _pol.TREND_TAU})

    paths.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {"env": cfg.__dict__, "episodes": args.episodes, "seed": args.seed,
              "n_states": N_STATES, "learning_curve": hist, "learned_table": rows,
              "sanity_checks": checks, "nominal": nominal, "stress": stress,
              "all_checks_passed": all(c["ok"] for c in checks),
              "rule_shield": "AWAY / CROSSED / EMPTY: the operator's gradient rule decides",
              "train_seconds": time.perf_counter() - t0}
    (paths.OUTPUTS_DIR / f"policy_report{args.tag}.json").write_text(
        json.dumps(report, indent=2, default=lambda o: list(o) if isinstance(o, tuple) else str(o)),
        encoding="utf-8")
    plot_learning_curve(hist, paths.OUTPUTS_DIR / "policy_learning_curve.png")

    md_full = ["# RL navigation policy - training report", "",
               f"Tabular Q-learning, {args.episodes} episodes, {N_STATES} states "
               f"(6 level bins x 5 last moves x 8 trends) x 2 actions (RIGHT / LEFT), gamma 0.95, "
               f"trend threshold {_pol.TREND_TAU:.2f}. "
               f"Trained in {report['train_seconds']:.0f} s. The table is left/right-symmetrised "
               f"(the simulator is mirror-symmetric). Deployed under the rule shield: in AWAY / "
               f"CROSSED / EMPTY states the operator's gradient rule decides (see rlnav/policy.py).", "",
               "## Learned policy", "```", *rows, "```", "",
               "## Sanity checks", *[f"- {'PASS' if c['ok'] else 'FAIL'}: {c['check']}" for c in checks], "",
               "## Evaluation - 6000 fresh simulated slides per policy", md, "",
               "## Stress tests (success rate)", "",
               "| condition | RL agent | hand-written gradient rule | naive fixed rule |", "|---|---|---|---|"]
    for name, s in stress.items():
        md_full.append(f"| {name} | {s['rl']['all']['success_rate'] * 100:.1f}% "
                       f"({s['rl']['all']['mean_steps']:.2f} steps) | "
                       f"{s['hand']['all']['success_rate'] * 100:.1f}% | "
                       f"{s['naive']['all']['success_rate'] * 100:.1f}% |")
    (paths.OUTPUTS_DIR / f"policy_report{args.tag}.md").write_text("\n".join(md_full) + "\n", encoding="utf-8")

    print(f"\n[policy] saved {paths.MODELS_DIR / 'nav_policy.npz'}")
    print(f"[policy] all sanity checks passed: {report['all_checks_passed']}   "
          f"({time.perf_counter() - t0:.0f} s)")
    return 0 if report["all_checks_passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
