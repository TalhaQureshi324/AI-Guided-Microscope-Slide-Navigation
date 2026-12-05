"""RL smear navigation - live application (standalone inside ``RL model/``).

Nothing in the main project is modified: this app only imports COPIES of the
project modules from ``RL model/project_copy``.

Usage  (from the project root, with the cellpose_env environment active):

    python "RL model/live_app.py"                                # camera 0 + GUI
    python "RL model/live_app.py" --source camera:0?backend=msmf
    python "RL model/live_app.py" --source strip                 # virtual microscope - no hardware
    python "RL model/live_app.py" --source strip:reversed        # reversed slide (thin | mono | thick)
    python "RL model/live_app.py" --source "image:Dataset/xxx.jpg"
    python "RL model/live_app.py" --source video:Dataset/video_dataset.mp4
    python "RL model/live_app.py" --headless --seconds 90 --source strip     # automated test run

What you will see
  * a big instruction banner  (MOVE RIGHT -> / MONOLAYER - MOVE UP ...)
  * the reason for the instruction (thick / thin, getting closer or farther)
  * a warning when you move another way than asked ("you moved UP but I
    asked RIGHT"), also live while you are turning the wrong knob
  * the model's verdict + class probabilities, the project's hard-coded
    rule result when it runs (Cellpose RBC count 785..1015 = MONOLAYER)
  * the RL policy's state and action values
  * a scan map in which adjacent monolayer frames merge into ONE block

Keys:  R reset scan   D direction check   X / Y flip a direction
       P live read-out while moving   C hard-coded rule on every field
       SPACE pause   ESC quit
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

for _stream in (sys.stdout, sys.stderr):     # console arrows etc. must never crash a print
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

from rlnav import paths  # noqa: E402

paths.bootstrap()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=str, default=None,
                    help="camera:<idx|url>[?backend=msmf|dshow] | video:<path> | image:<path> | "
                         "strip[:normal|reversed][?obedience=0.8&seed=1]  (default: camera:0)")
    ap.add_argument("--backend", choices=["auto", "msmf", "dshow"], default=None)
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto", help="classifier device")
    ap.add_argument("--check", dest="check", action="store_true", default=None,
                    help="start with the direction check (default: ON for a camera)")
    ap.add_argument("--no-check", dest="check", action="store_false",
                    help="skip the direction check (standard optics assumed)")
    ap.add_argument("--cnn-only", action="store_true", help="ignore the geometric-feature model")
    ap.add_argument("--headless", action="store_true", help="no window - automated run")
    ap.add_argument("--seconds", type=float, default=60.0, help="headless: run time")
    ap.add_argument("--episodes", type=int, default=0,
                    help="headless + strip: stop after this many completed episodes")
    ap.add_argument("--session-name", type=str, default=None)
    return ap.parse_args()


def run_headless(app, seconds: float, episodes: int) -> int:
    from rlnav.simsources import StripSource

    src = app.source
    t0 = time.perf_counter()
    last_print = 0.0
    while time.perf_counter() - t0 < seconds:
        time.sleep(0.5)
        now = time.perf_counter() - t0
        if now - last_print >= 15.0:
            last_print = now
            g = app.state.guidance
            print(f"[{now:5.0f}s] fields {app.state.n_fields:3d} | mode {g.mode:7s} "
                  f"{(g.action or '-'):5s} | {g.headline[:52]}", flush=True)
        if app.state.source_error and not isinstance(src, StripSource):
            print("source error:", app.state.source_error, flush=True)
            break
        if episodes and isinstance(src, StripSource) and len(src.episodes) >= episodes:
            print(f"episodes completed: {len(src.episodes)}", flush=True)
            break
    app.stop()
    if isinstance(src, StripSource):
        src.finish()
        print("\n=== virtual-stage episodes ===")
        for i, ep in enumerate(src.episodes, 1):
            moves = " ".join((m["asked"][0] if m["obeyed"] else m["asked"][0].lower() + ">"
                              + m["did"][0]) for m in ep["moves"])
            print(f"  #{i} start {ep['start_zone']:5s} x={ep['start_x']:5d} | moves {len(ep['moves']):2d}: {moves} "
                  f"| confirmed in zone {ep.get('confirmed_zone', '-'):5s} "
                  f"after {ep.get('moves_to_confirm', '-')} moves | {ep.get('result', '-')}")
    print(f"fields analysed: {app.state.n_fields} | scan map: {app.scanmap.summary()}")
    print(f"session files  : {app.session_dir}")
    return 0


def main() -> int:
    sys.setswitchinterval(0.002)          # Python-heavy feature stage must not starve capture
    args = parse_args()
    from rlnav.pipeline import App

    spec = args.source or "camera:0"
    is_camera = spec.lower().startswith("camera")
    if args.backend and is_camera:
        spec = spec + ("&" if "?" in spec else "?") + f"backend={args.backend}"
    check = args.check if args.check is not None else is_camera

    session_dir = paths.OUTPUTS_DIR / "sessions" / (
        args.session_name or time.strftime("rl_session_%Y%m%d_%H%M%S"))
    app = App(spec, session_dir=session_dir, device=args.device, start_check=check,
              cnn_only=args.cnn_only)
    if args.headless:
        app.start()
        return run_headless(app, args.seconds, args.episodes)

    from PyQt6.QtWidgets import QApplication
    from rlnav.gui import MainWindow

    appqt = QApplication(sys.argv[:1])

    def _quit_on_crash(exc_type, exc, tb):
        sys.__excepthook__(exc_type, exc, tb)
        app.state.quit.set()
        appqt.quit()

    sys.excepthook = _quit_on_crash          # PyQt6 only prints exceptions: never stay headless
    win = MainWindow(app)
    app.start()
    win.show()
    rc = appqt.exec()
    return rc


if __name__ == "__main__":
    sys.exit(main())
