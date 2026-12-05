"""Offscreen GUI + closed-loop test on the virtual stage (no camera, no window).

Runs the REAL app - threads, motion tracking, classifier, the project's
hard-coded Cellpose rule, the RL policy, scan map and every Qt widget - with
the scripted operator of the ``strip`` source, grabs screenshots and prints a
short report.  The window is rendered with Qt's offscreen platform.

    python -I tests/run_gui_smoke.py                          # normal slide, ~100 s
    python -I tests/run_gui_smoke.py --layout reversed --check
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

from rlnav import paths  # noqa: E402

paths.bootstrap()

from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from rlnav.gui import MainWindow  # noqa: E402
from rlnav.pipeline import App  # noqa: E402
from rlnav.simsources import StripSource  # noqa: E402


def episode_lines(src: StripSource) -> list:
    out = []
    for i, ep in enumerate(src.episodes, 1):
        moves = " ".join((m["asked"][0] if m["obeyed"] else m["asked"][0].lower() + ">" + m["did"][0])
                         for m in ep["moves"])
        out.append(f"  #{i} start {ep['start_zone']:5s} x={ep['start_x']:5d} | moves {len(ep['moves']):2d}: {moves} "
                   f"| confirmed in zone {ep.get('confirmed_zone', '-'):5s} after {ep.get('moves_to_confirm', '-')} "
                   f"moves | {ep.get('result', '-')}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="normal", choices=["normal", "reversed"])
    ap.add_argument("--seconds", type=float, default=100.0)
    ap.add_argument("--episodes", type=int, default=3, help="stop after this many completed episodes")
    ap.add_argument("--obedience", type=float, default=1.0, help="probability that the operator obeys")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="run the direction check first")
    ap.add_argument("--perturb", default="clean", help="simulated capture problem (dark, blurry, ...)")
    ap.add_argument("--out", default="gui_smoke")
    ap.add_argument("--axis", default="horizontal", choices=["horizontal", "vertical"])
    a = ap.parse_args()

    out = paths.OUTPUTS_DIR / a.out
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    appqt = QApplication(sys.argv[:1])
    spec = f"strip:{a.layout}?obedience={a.obedience}&seed={a.seed}"
    app = App(spec, session_dir=paths.OUTPUTS_DIR / "sessions" / f"gui_{a.layout}",
              start_check=a.check)
    app.state.demo_perturb = a.perturb
    app.state.band_axis = a.axis
    errors: list = []

    def on_exc(t, v, tb):
        errors.append("".join(traceback.format_exception(t, v, tb)))
        sys.__stderr__.write(errors[-1])

    sys.excepthook = on_exc
    win = MainWindow(app)
    win.resize(1500, 940)
    win.show()
    app.start()

    src = app.source
    st = {"t0": time.perf_counter(), "n": 0, "last_head": None, "last_shot": 0.0, "heads": []}
    done = {"flag": False}

    def finish():
        if done["flag"]:
            return
        done["flag"] = True
        timer.stop()
        app.stop()
        src.finish()
        print(f"\nscreenshots -> {out}")
        print("headlines shown (in order of first appearance):")
        for h in st["heads"]:
            print("   ", h)
        print("\nepisodes (virtual stage):")
        print("\n".join(episode_lines(src)) or "  (none completed)")
        print(f"fields analysed: {app.state.n_fields} | moves: {src.moves_done} | "
              f"scan map: {app.scanmap.summary()}")
        print(f"classifier: {app.classifier.describe() if app.classifier else 'NOT LOADED'} | "
              f"rule: {app.state.rule_state} | source error: {app.state.source_error or '-'}")
        print(f"session files  : {app.session_dir}")
        print("THREAD EXCEPTIONS:", len(errors))
        appqt.quit()

    def step():
        el = time.perf_counter() - st["t0"]
        g = app.state.guidance
        if app.state.result is not None and g.headline != st["last_head"] and el - st["last_shot"] > 1.0:
            st["last_head"], st["last_shot"] = g.headline, el
            if g.headline not in st["heads"]:
                st["heads"].append(g.headline)
            name = re.sub(r"[^A-Za-z0-9]+", "_", g.headline)[:48]
            win.grab().save(str(out / f"{st['n']:02d}_{name}.png"))
            st["n"] += 1
        if el > a.seconds or len(src.episodes) >= a.episodes or app.state.source_error:
            finish()

    timer = QTimer()
    timer.timeout.connect(step)
    timer.start(250)
    appqt.exec()
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
