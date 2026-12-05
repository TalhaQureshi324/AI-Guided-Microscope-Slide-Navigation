"""Virtual microscope for testing / demonstrating WITHOUT hardware.

``strip`` source: a wide smear strip is assembled from labelled dataset frames
(THICK tiles | MONO tiles | THIN tiles, or the reverse for a "reversed
slide"), repeated vertically so the stage can also move up / down. A
scripted operator moves the virtual stage exactly like a human would: it
waits until the app has analysed the current field and published an
instruction, then turns the "knob" in the instructed direction (with a
configurable probability of doing a deliberately WRONG move) and stops.

The app cannot tell this source from a real camera: motion tracking,
registration, the classifier, the hard-coded rule, the RL policy and the scan
map all run their normal code paths.

Optics convention of the virtual rig = standard: moving the stage RIGHT makes
the image content slide LEFT (so the app's default direction signs hold).
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .paths import use_project_copy

use_project_copy()

from src.capture.sources import FrameSource  # noqa: E402

MONO_NAMES = ["BS_MONO_S001_I021.jpg", "BS_MONO_S001_I022.jpg", "BS_MONO_S001_I023.jpg",
              "BS_MONO_S001_I024.jpg", "BS_MONO_S001_I025.jpg"]
THICK_NAMES = ["BS_THICK_S001_I006.jpg", "BS_THICK_S001_I007.jpg", "BS_THICK_S001_I009.jpg"]
THIN_NAMES = ["BS_THIN_S001_I001.jpg", "BS_THIN_S001_I002.jpg", "BS_THIN_S001_I003.jpg"]

# step length the scripted operator takes for each step-size advice
STEP_FRACTIONS = (("1/4", 0.28), ("1/3", 0.36), ("1/2", 0.52), ("1 screen", 0.80))


def build_strip(data_dir: Path, layout: str = "normal", fov: Sequence[int] = (800, 448),
                rows: int = 3, blank_tiles: int = 2) -> Tuple[np.ndarray, List[Tuple[str, int]]]:
    """Smear canvas (thick tiles | monolayer tiles | thin tiles; reversed if
    asked) with ``blank_tiles`` of EMPTY GLASS at both ends - like a real
    smear, the strip ends and the stage then looks at plain background.
    Stacked ``rows`` times vertically. Also returns the zone layout
    [(class, n_tiles), ...] from left to right."""
    if layout == "reversed":
        plan = [("THIN", THIN_NAMES[:2]), ("MONO", MONO_NAMES[:4]), ("THICK", THICK_NAMES[:3])]
    else:
        plan = [("THICK", THICK_NAMES[:3]), ("MONO", MONO_NAMES[:4]), ("THIN", THIN_NAMES[:2])]
    tiles, zones, bg_samples = [], [], []
    size = (int(fov[0]), int(fov[1]))
    for cls, names in plan:
        for n in names:
            img = cv2.imread(str(Path(data_dir) / n), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"strip tile not found: {Path(data_dir) / n}")
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            tiles.append(img)
            if cls == "THIN":
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                bg_samples.append(np.median(img[gray > np.percentile(gray, 75)].reshape(-1, 3), axis=0))
        zones.append((cls, len(names)))
    # empty glass: the background colour of the same images + faint sensor noise
    rng = np.random.default_rng(3)
    bgr = np.median(np.array(bg_samples), axis=0)
    blank = [np.clip(bgr.reshape(1, 1, 3) + rng.normal(0.0, 0.8, (size[1], size[0], 3)) + 0.5, 0, 255)
             .astype(np.uint8) for _ in range(blank_tiles)]
    tiles = blank + tiles + blank
    zones = [("EMPTY", blank_tiles)] + zones + [("EMPTY", blank_tiles)]
    strip = np.hstack(tiles)
    canvas = np.vstack([strip] * rows)
    return canvas, zones


class StripSource(FrameSource):
    """Virtual stage on a smear strip with a scripted operator."""

    reconnect = False
    loop = False

    def __init__(self, app_ref, layout: str = "normal", fov: Sequence[int] = (800, 448),
                 dwell: float = 0.6, reaction: float = 0.5, move_time: float = 0.9,
                 obedience: float = 1.0, seed: int = 0, data_dir: Optional[Path] = None,
                 map_moves: int = 4) -> None:
        from .paths import DATA_DIR
        self.app = app_ref                      # pipeline.App (reads its SharedState)
        self.canvas, self.zones = build_strip(DATA_DIR if data_dir is None else data_dir,
                                              layout, fov)
        self.fov = (int(fov[0]), int(fov[1]))
        self.layout = layout
        self.dwell, self.reaction, self.move_time = dwell, reaction, move_time
        self.obedience = float(obedience)
        self.rng = random.Random(seed)
        self.map_moves_target = int(map_moves)
        self.pos = [0.0, 0.0]                   # top-left of the view in the canvas
        self.x_min, self.x_max = 0.0, float(self.canvas.shape[1] - self.fov[0])
        self.y_min, self.y_max = 0.0, float(self.canvas.shape[0] - self.fov[1])
        self.last_error = ""
        self.name = f"strip:{layout}"
        self.moves_done = 0
        self.episodes: List[Dict] = []
        self._move: Optional[Dict] = None
        self._wait_until = 0.0
        self._next_t = 0.0
        self._last_seq = None
        self._map_moves = 0
        self._episode: Dict = {}
        self._chk: Optional[Dict] = None       # state of the scripted direction check
        self._open = False
        self._teleport(initial=True)

    # ------------------------------------------------------------------
    def open(self) -> bool:
        self._open = True
        return True

    def close(self) -> None:
        self._open = False

    def actual_settings(self) -> dict:
        return {"mode": "virtual stage (scripted operator)", "layout": self.layout,
                "fov": list(self.fov), "obedience": self.obedience, "moves": self.moves_done,
                "canvas": [int(self.canvas.shape[1]), int(self.canvas.shape[0])]}

    def zone_at(self, x: float) -> str:
        """Class of the smear zone under the view's centre (ground truth)."""
        tile = int((x + self.fov[0] / 2) // self.fov[0])
        n = 0
        for cls, count in self.zones:
            if tile < n + count:
                return cls
            n += count
        return self.zones[-1][0]

    # ------------------------------------------------------------------
    def _teleport(self, initial: bool = False) -> None:
        if self._episode and self._episode.get("moves"):
            self.episodes.append(self._episode)
        start_thick = self.rng.random() < 0.6
        # episodes start ON the smear (never on the empty glass at its ends)
        n_left = self.zones[0][1] if self.zones[0][0] == "EMPTY" else 0
        n_right = self.zones[-1][1] if self.zones[-1][0] == "EMPTY" else 0
        sm_min = self.x_min + n_left * self.fov[0]
        sm_max = self.x_max - n_right * self.fov[0]
        if (self.layout == "reversed") == start_thick:
            x0, x1 = sm_max - 0.45 * (sm_max - sm_min), sm_max
        else:
            x0, x1 = sm_min, sm_min + 0.45 * (sm_max - sm_min)
        self.pos = [self.rng.uniform(x0, x1), self.y_min + 0.5 * (self.y_max - self.y_min)
                    + self.rng.uniform(-60, 60)]
        self._map_moves = 0
        self._move = None
        self._episode = {"start_x": round(self.pos[0]), "start_zone": self.zone_at(self.pos[0]),
                         "moves": [], "confirmed_x": None}
        if not initial:
            with self.app.state.lock:
                self.app.state.reset_request = True
        self._wait_until = time.perf_counter() + (0.8 if initial else 1.6)

    def _step_length(self, step_text: str, last_len: float) -> float:
        frac = 0.62
        for key, f in STEP_FRACTIONS:
            if key in step_text:
                frac = f
                break
        if "SAME DISTANCE" in step_text and last_len > 0:
            return last_len
        return frac * self.fov[0] * self.rng.uniform(0.88, 1.12)

    def _plan(self, g, now: float) -> None:
        action = g.action
        if action not in ("RIGHT", "LEFT", "UP", "DOWN"):
            self._teleport()                     # region fully mapped -> new episode
            return
        obey = self.rng.random() < self.obedience
        if not obey:
            action = self.rng.choice([a for a in ("RIGHT", "LEFT", "UP", "DOWN") if a != g.action])
        if g.mode == "MAPPING" and g.confirmed:
            self._map_moves += 1
            if self._map_moves >= self.map_moves_target:
                self._episode["confirmed_x"] = round(self.pos[0])
                self._episode["result"] = "mapped"
                self._teleport()
                return
        if g.confirmed and self._episode.get("confirmed_x") is None:
            self._episode["confirmed_x"] = round(self.pos[0])
            self._episode["confirmed_zone"] = self.zone_at(self.pos[0])
            self._episode["moves_to_confirm"] = len(self._episode["moves"])
        length = self._step_length(g.step or "", self._episode["moves"][-1]["len"]
                                   if self._episode["moves"] else 0.0)
        if action == "RIGHT":
            dx, dy = length, self.rng.uniform(-25, 25)
        elif action == "LEFT":
            dx, dy = -length, self.rng.uniform(-25, 25)
        elif action == "UP":
            dx, dy = self.rng.uniform(-25, 25), -length
        else:
            dx, dy = self.rng.uniform(-25, 25), length
        self._start_move(dx, dy, now)
        self._episode["moves"].append({"asked": g.action, "did": action, "len": round(length),
                                       "obeyed": obey})

    def _animate(self, now: float) -> bool:
        """Advance the eased stage move; True while a move is running."""
        m = self._move
        if m is None:
            return False
        p = (now - m["t0"]) / max(1e-3, m["dur"])
        if p > 0:
            ease = 0.5 - 0.5 * math.cos(math.pi * min(1.0, p))    # smooth knob turn
            self.pos[0] = m["x0"] + m["dx"] * ease
            self.pos[1] = m["y0"] + m["dy"] * ease
            if p >= 1.0:
                self._move = None
                self.moves_done += 1
                self._wait_until = now + self.dwell
                return False
        return True

    def _start_move(self, dx: float, dy: float, now: float) -> None:
        tx = min(self.x_max, max(self.x_min, self.pos[0] + dx))
        ty = min(self.y_max, max(self.y_min, self.pos[1] + dy))
        length = math.hypot(tx - self.pos[0], ty - self.pos[1])
        self._move = {"x0": self.pos[0], "y0": self.pos[1], "dx": tx - self.pos[0],
                      "dy": ty - self.pos[1], "t0": now + self.reaction,
                      "dur": self.move_time * (0.6 + 0.5 * length / self.fov[0])}

    def _direction_check(self, chk: dict, now: float) -> None:
        """Play the operator in the app's direction check: turn RIGHT half a
        screen, stop, turn UP half a screen, stop (as the overlay asks)."""
        if self._chk is None:
            self._chk = {"step": 0, "t": now + 1.0, "tries": 0}
        c = self._chk
        if self._animate(now):
            return
        if chk.get("done"):
            self.app.state.log_msg("virtual operator: direction check finished")
            self._chk = None
            self._wait_until = now + self.dwell
            return
        if now < c["t"]:
            return
        if c["step"] == 0:
            self._start_move(0.5 * self.fov[0], 0.0, now)          # knob RIGHT
            c["step"], c["t"] = 1, now + 9.0
        elif c["step"] == 1:
            self._start_move(0.0, -0.5 * self.fov[1] * 1.4, now)   # knob UP (view moves up)
            c["step"], c["t"] = 2, now + 9.0
        else:
            c["tries"] += 1
            c["step"], c["t"] = 0, now + 1.0
            if c["tries"] >= 3:
                # the app did not accept the moves (should not happen): give up
                chk["done"] = True
                self.app.state.log_msg("virtual operator: direction check not acknowledged - skipped")

    def _advance(self, now: float) -> None:
        st = self.app.state
        with st.lock:
            chk, res, paused = st.check, st.result, st.analysis_paused
        if chk is not None and not chk.get("done"):
            self._direction_check(chk, now)
            return
        if self._animate(now):
            return
        if now < self._wait_until:
            return
        if paused or res is None or res["seq"] == self._last_seq:
            return
        self._last_seq = res["seq"]
        self._plan(res["guidance"], now)

    # ------------------------------------------------------------------
    def read(self) -> Tuple[Optional[np.ndarray], float]:
        now = time.perf_counter()
        if self._next_t:
            wait = self._next_t - now
            if wait > 0:
                time.sleep(wait)
        self._next_t = time.perf_counter() + 1.0 / 30.0
        self._advance(time.perf_counter())
        x = int(round(min(self.x_max, max(self.x_min, self.pos[0]))))
        y = int(round(min(self.y_max, max(self.y_min, self.pos[1]))))
        frame = self.canvas[y:y + self.fov[1], x:x + self.fov[0]].copy()
        return frame, time.perf_counter()

    def finish(self) -> None:
        if self._episode and self._episode.get("moves"):
            self.episodes.append(self._episode)
            self._episode = {}
