"""The RL navigation policy: simulator + Q-learning agent + learned policy.

The search for the monolayer is cast as a Markov decision process:

  WORLD (``SmearBandEnv``) - a smear has the classical density profile
      THICK  ->  MONOLAYER  ->  THIN
  along one axis, with empty glass beyond both ends of the smear. Band width,
  start position, step length and - crucially - WHICH SIDE IS THICK (normal
  or reversed slide) are random per episode. The agent never sees the map: it
  only sees the classifier's noisy "level" of the current field
  (0 = thin ... 1 = monolayer ... 2 = thick) plus an EMPTY flag when the
  field contains no cells at all. The observation noise is calibrated from
  the classifier's measured leave-one-slide-out confusion.

  Realistic difficulty built into the simulator:
    * OBSERVATIONS are sampled from the classifier's measured output on unseen
      slides (``level_samples``: the leave-one-slide-out "level" of every
      dataset field per true class): a misread is a soft, realistic value,
      not a jump to a wrong class centre. Deep inside a zone the reading
      varies from field to field far more than it changes from one move to
      the next, so the density trend is only a weak, noisy signal;
    * without ``level_samples`` a class-confusion model is used instead;
    * the smear ends are empty glass. On a reversed slide the agent can walk
      away from the monolayer straight into the end of the smear - it has to
      understand "no cells = edge of the smear = turn around and keep going".

  STATE  = (level bin, last move, trend)      6 x 5 x 8 = 240 states
      level bin : EMPTY / THIN_FAR / THIN_NEAR / MONO / THICK_NEAR / THICK_FAR
      last move : the move that produced the current observation
      trend     : did that move bring us TOWARD / AWAY from the band, was it
                  FLAT, did we CROSS the band, did we reach the END of the
                  smear (first empty field) or are we STILL at its end
                  (consecutive empty fields), or did we just come back
                  FROM the end?  (an unconfirmed monolayer reading is never
                  used as the trend reference)
  ACTION = RIGHT / LEFT - a move along the smear (the operator performs it)
  REWARD = -1 per step, +R_GOAL when a monolayer field is CONFIRMED (the
      hard-coded rule is modelled as a confirmation probability)

What Q-learning has to discover:
  * in a thick zone, if moving right makes the field LESS thick -> keep
    right; if it makes it THICKER -> the slide is the other way round ->
    reverse (this is how reversed slides are handled);
  * crossing from thick straight into thin means we overshot -> reverse;
  * an empty field is the end of the smear: go back and keep going;
  * after the operator moved up / down instead (state "last move = UP"),
    the answer is still the horizontal direction the search needs;
  * how long to keep going through a zone whose reading does not change,
    and what to do after coming back from the end of the smear.

RULE SHIELD (constrained Q-learning). Three situations leave no choice, so
there the operator's gradient rule decides BEFORE the learned table is asked
(``shielded_action``):
  * AWAY    - the last move made the field less like a monolayer -> turn around;
  * CROSSED - the move jumped across the band -> go back;
  * EMPTY   - no cells at all = edge of the smear: turn around once (AT_END),
              then keep going (STILL_END).
Why: deep inside a zone the reading varies from field to field far more than
it changes from one move to the next, so one "it got thicker" reading is
weak evidence. Left to itself the agent learned to ignore it in the far thick
zone. That cost almost nothing in the simulator (6000 slides: 98.1 % with the
shield, 98.1 % without, hand-written rule alone 97.8 %) but it contradicts
the rule the operator asked for. 50 of the 190 table rows are decided by the
rule; in the rest the learned table decides.
The best snapshot of the run (measured on fresh slides) is kept, so a late
training collapse can never be what gets deployed.

The simulator is exactly mirror-symmetric (left <-> right, normal <-> reversed
slide), so the learned table is symmetrised after training. Ties (e.g. the
very first move, where both directions are equally good) are then broken
towards the operator's convention (thick -> RIGHT, thin -> LEFT) and towards
continuing the current direction. States the agent never saw during training
(cannot occur in the simulator) fall back to the hand-written gradient rule.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

ACTIONS = ("RIGHT", "LEFT", "UP", "DOWN")
# The RL agent's actions are the moves ALONG the smear. A move across the
# smear cannot change the density, so it is not an action of this problem
# (and a "do nothing" action is a known trap for Q-learning: once its value
# is inflated by noise it bootstraps off itself and the policy stalls). The
# operator's up / down moves still appear in the STATE as ``last_move``.
SEARCH_ACTIONS = ("RIGHT", "LEFT")
MOVES = ("NONE", "RIGHT", "LEFT", "UP", "DOWN")
TRENDS = ("UNKNOWN", "TOWARD", "AWAY", "FLAT", "CROSSED", "AT_END", "STILL_END", "FROM_END")
BINS = ("EMPTY", "THIN_FAR", "THIN_NEAR", "MONO", "THICK_NEAR", "THICK_FAR")
OPPOSITE = {"RIGHT": "LEFT", "LEFT": "RIGHT", "UP": "DOWN", "DOWN": "UP"}
INFORMATIVE = ("TOWARD", "AWAY", "CROSSED", "AT_END", "STILL_END", "FROM_END")
LEVEL_OF = {"EMPTY": 0.0, "THIN_FAR": 0.0, "THIN_NEAR": 0.7, "MONO": 1.0,
            "THICK_NEAR": 1.3, "THICK_FAR": 2.0}       # representative level of each bin

N_STATES = len(BINS) * len(MOVES) * len(TRENDS)
TREND_TAU = 0.80          # density change that counts as toward / away. The classes are one
                          # unit apart; with the classifier's field-to-field scatter a smaller
                          # change is more often a fluctuation than a real trend (0.4 and 0.6 were
                          # tried: same success rate, but the agent then ignored "got thicker")
CROSS_MIN = 0.2           # distance from the band centre needed to count as a side

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "models" / "nav_policy.npz"
LR_END = 0.02             # final learning rate (small: a late random walk must not
                          # overturn what the agent has learned)


# ------------------------------------------------------------------ state
def level_bin(level: float, empty: bool = False) -> str:
    if empty:
        return "EMPTY"
    if level < 0.50:
        return "THIN_FAR"
    if level < 0.85:
        return "THIN_NEAR"
    if level <= 1.15:
        return "MONO"
    if level <= 1.50:
        return "THICK_NEAR"
    return "THICK_FAR"


def classify_trend(prev_level: Optional[float], level: float) -> str:
    """Trend of the last move, from the two most recent level observations."""
    if prev_level is None:
        return "UNKNOWN"
    d_prev, d_cur = abs(prev_level - 1.0), abs(level - 1.0)
    side_prev = "band" if d_prev < CROSS_MIN else ("thick" if prev_level > 1.0 else "thin")
    side_cur = "band" if d_cur < CROSS_MIN else ("thick" if level > 1.0 else "thin")
    if (side_prev in ("thick", "thin") and side_cur in ("thick", "thin")
            and side_prev != side_cur):
        return "CROSSED"
    delta = d_prev - d_cur                      # > 0 : closer to the band
    if delta > TREND_TAU:
        return "TOWARD"
    if delta < -TREND_TAU:
        return "AWAY"
    return "FLAT"


class TrendTracker:
    """Glitch-robust trend reference.

    An UNCONFIRMED monolayer reading (the model says MONO, the hard-coded
    rule did not confirm) is never used as the reference for the next trend:
    clumps are often misread as monolayer for a single field, and comparing
    the next (correct) thick reading with that glitch would fake an "AWAY"
    trend and trigger a needless reversal.

    An EMPTY field is never compared with the previous level either: empty
    glass is not "thin", it is the edge of the smear. The first empty field
    is AT_END, following empty fields are STILL_END (keep going the way you
    are going - reversing on every empty field would ping-pong at the edge)
    and the first field back inside the smear is FROM_END, so it is not
    judged against the empty reading (which would read as a crossing)."""

    def __init__(self) -> None:
        self.ref: Optional[float] = None
        self.was_empty = False

    def reset(self) -> None:
        self.ref = None
        self.was_empty = False

    def update(self, level: float, confirmed: bool = False, empty: bool = False) -> str:
        if empty:
            trend = "STILL_END" if self.was_empty else "AT_END"
            self.ref = None
            self.was_empty = True
            return trend
        if self.ref is None:
            trend = "FROM_END" if self.was_empty else "UNKNOWN"
            self.ref = level
            self.was_empty = False
            return trend
        trend = classify_trend(self.ref, level)
        if confirmed or level_bin(level) != "MONO":
            self.ref = level
        return trend


def encode_state(level: float, last_move: str, trend: str,
                 empty: bool = False) -> Tuple[int, str, str, str]:
    b = level_bin(level, empty)
    m = last_move if last_move in MOVES else "NONE"
    t = trend if trend in TRENDS else "UNKNOWN"
    idx = (BINS.index(b) * len(MOVES) + MOVES.index(m)) * len(TRENDS) + TRENDS.index(t)
    return idx, b, m, t


def decode_state(idx: int) -> Tuple[str, str, str]:
    return (BINS[idx // (len(MOVES) * len(TRENDS))],
            MOVES[(idx // len(TRENDS)) % len(MOVES)],
            TRENDS[idx % len(TRENDS)])


def side_of(bin_name: str) -> str:
    if bin_name.startswith("THICK"):
        return "THICK"
    return "THIN" if bin_name.startswith("THIN") else bin_name


def state_mirror(idx: int) -> int:
    """Index of the mirror state (left <-> right)."""
    b, m, t = decode_state(idx)
    n_mt = len(MOVES) * len(TRENDS)
    return (idx // n_mt) * n_mt + MOVES.index(OPPOSITE.get(m, m)) * len(TRENDS) + TRENDS.index(t)


def symmetrize_q(q: np.ndarray) -> np.ndarray:
    """Average every entry with its mirror image (left <-> right).

    The simulator is exactly symmetric under RIGHT <-> LEFT with the slide
    orientation flipped, so the optimal Q-values are symmetric as well.
    A finite training run only satisfies this approximately; averaging makes
    it exact, so a tie really is a tie and the tie-break (operator
    convention) decides instead of training noise."""
    q = np.array(q, dtype=np.float64)
    out = np.empty_like(q)
    for idx in range(N_STATES):
        midx = state_mirror(idx)
        for k, a in enumerate(SEARCH_ACTIONS):
            out[idx, k] = 0.5 * (q[idx, k] + q[midx, SEARCH_ACTIONS.index(OPPOSITE[a])])
    return out


def reachable(bin_name: str, trend: str) -> bool:
    """Can this (bin, trend) combination occur at all?"""
    if bin_name == "EMPTY":
        return trend in ("UNKNOWN", "AT_END", "STILL_END")
    return trend not in ("AT_END", "STILL_END")


# --------------------------------------------------------------- simulator
@dataclass
class EnvConfig:
    # Geometry in "fields" (one field of view ~ 0.4 mm at 40x, one operator
    # move ~ one field).  A 25-30 mm blood film has a thick head of roughly
    # 2.5-8 mm, a monolayer band of a few mm and a short thin tail.
    band_width: Tuple[float, float] = (3.0, 12.0)      # monolayer width, in fields
    head_len: Tuple[float, float] = (6.0, 20.0)        # thick zone length (band edge -> smear head)
    tail_len: Tuple[float, float] = (2.5, 9.0)         # thin zone length (band edge -> smear tail)
    max_start_dist: float = 10.0                       # start at most this far from the band
    p_start_thick: float = 0.6
    step_len: Tuple[float, float] = (0.6, 1.4)         # operator move length, in fields
    p_reversed: float = 0.5                            # P(thick on the right)
    p_confirm: float = 0.9                             # hard-coded rule confirms a true monolayer
    p_false_confirm: float = 0.01                      # rule confirms a non-monolayer field
    p_empty_detect: float = 0.95                       # empty glass is recognised as "no cells"
    p_false_empty: float = 0.02                        # a field with cells is taken for empty
    sigma_soft: float = 0.15                           # soft level noise on a correct reading
    confusions: Tuple[Tuple[float, ...], ...] = (      # P(observed class | true class), CV-measured
        (0.80, 0.13, 0.07),
        (0.07, 0.84, 0.09),
        (0.07, 0.13, 0.80),
    )
    # the classifier's held-out "level" (expected class 0..2) per TRUE class - what
    # the simulator samples from when available (see ``SmearBandEnv.observe``)
    level_samples: Optional[Dict[str, Tuple[float, ...]]] = None
    level_noise: float = 0.20        # field-to-field scatter, in quantile units of that distribution
    level_gain: float = 1.0          # < 1: a less discriminative classifier (levels pulled to 1)
    # (thin, mono, thick) mean RAW level of the classifier: stretches the sampled
    # raw levels onto the 0 / 1 / 2 density scale, exactly as the live app does
    level_scale: Optional[Tuple[float, float, float]] = None
    max_steps: int = 60
    r_goal: float = 10.0
    step_cost: float = 1.0


class SmearBandEnv:
    """Simulated smear: thick -> monolayer -> thin along u, empty glass past both ends."""

    def __init__(self, cfg: Optional[EnvConfig] = None,
                 rng: Optional[np.random.Generator] = None) -> None:
        self.cfg = cfg or EnvConfig()
        self.rng = rng or np.random.default_rng()
        self._centres = np.array([0.0, 1.0, 2.0])
        self._M = np.asarray(self.cfg.confusions, dtype=float)
        self._M = self._M / self._M.sum(axis=1, keepdims=True)
        self.u = 0.0
        self.half = 1.0
        self.head = 1.0
        self.tail = 1.0
        self.reversed = False
        self.t = 0
        self.empty = False                            # classifier says "no cells" for this field
        self._L = None
        if self.cfg.level_samples:
            self._L = {k: np.sort(np.asarray(v, dtype=float)) for k, v in self.cfg.level_samples.items()}

    def _pick(self, cls: str, u: float) -> float:
        """Random held-out level of true class ``cls``: the quantile ``u`` of
        its distribution plus field-to-field scatter."""
        arr = self._L[cls]
        c = self.cfg
        uu = min(0.98, max(0.02, u + self.rng.normal(0.0, c.level_noise)))
        pos = uu * (len(arr) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(arr) - 1)
        return float(arr[lo] + (pos - lo) * (arr[hi] - arr[lo]))

    # -- geometry ---------------------------------------------------------
    def reset(self) -> float:
        """New random slide; returns the first (noisy) observation."""
        c, rng = self.cfg, self.rng
        self.half = 0.5 * rng.uniform(*c.band_width)
        self.head = rng.uniform(*c.head_len)           # thick zone length
        self.tail = rng.uniform(*c.tail_len)           # thin zone length
        self.reversed = bool(rng.random() < c.p_reversed)
        thick = bool(rng.random() < c.p_start_thick)
        zone = self.head if thick else self.tail
        d = rng.uniform(0.3, max(0.35, min(c.max_start_dist, zone - 0.5)))
        # u: coordinate along the axis; band = [-half, +half]; normal slide:
        # thick zone at u < -half (head at -half-head), thin at u > +half
        if self.reversed:
            self.u = (self.half + d) if thick else -(self.half + d)
        else:
            self.u = -(self.half + d) if thick else (self.half + d)
        self.t = 0
        return self.observe()

    def _signed_outside(self) -> Tuple[float, str]:
        """(distance outside the band, side) - side in thick / thin / band."""
        if abs(self.u) <= self.half:
            return 0.0, "band"
        right = self.u > 0
        side = "thick" if right == self.reversed else "thin"
        return abs(self.u) - self.half, side

    def _past_end(self) -> bool:
        d, side = self._signed_outside()
        return (side == "thick" and d > self.head) or (side == "thin" and d > self.tail)

    def true_level(self) -> float:
        """Ideal classifier reading: saturated inside the zones, a steep
        transition within ~1 field of the band edges, 0 on empty glass."""
        if self._past_end():
            return 0.0
        d, side = self._signed_outside()
        if side == "band":
            return 1.0
        ramp = 0.8 * min(1.0, d / 1.2) + 0.2 * min(1.0, d / 6.0)
        return 1.0 + ramp if side == "thick" else 1.0 - ramp

    def _true_class(self) -> int:
        if self._past_end():
            return 0
        d, side = self._signed_outside()
        if side == "band":
            return 1
        return 2 if side == "thick" else 0

    def observe(self) -> float:
        """What the classifier reports for the current field (noisy).
        Also sets ``self.empty`` (the "no cells" detector)."""
        c, rng = self.cfg, self.rng
        d, side = self._signed_outside()
        past = (side == "thick" and d > self.head) or (side == "thin" and d > self.tail)
        self.empty = bool(rng.random() < (c.p_empty_detect if past else c.p_false_empty))
        if self._L is not None:
            return self._observe_measured(past, side, d)
        if past:
            ideal, cls = 0.0, 0
        elif side == "band":
            ideal, cls = 1.0, 1
        else:
            ramp = 0.8 * min(1.0, d / 1.2) + 0.2 * min(1.0, d / 6.0)
            if side == "thick":
                ideal, cls = 1.0 + ramp, 2
            else:
                ideal, cls = 1.0 - ramp, 0
        row = self._M[cls]                      # P(observed class | true class)
        r = rng.random()
        obs = 0 if r < row[0] else (1 if r < row[0] + row[1] else 2)
        lvl = ideal if obs == cls else float(self._centres[obs])     # wrong class = gross error
        if c.sigma_soft:
            lvl += rng.normal(0.0, c.sigma_soft)
        return 0.0 if lvl < 0.0 else (2.0 if lvl > 2.0 else lvl)

    def _observe_measured(self, past: bool, side: str, d: float) -> float:
        """Observation drawn from the classifier's measured output on unseen
        slides. The density profile is monotone: at the edge of the band the
        fields of a zone look like the fields of that class that are closest
        to a monolayer (lowest quantiles of THICK / highest of THIN), and
        towards the smear end they look like the most extreme ones."""
        c = self.cfg
        if past:
            lvl = self._pick("THIN", 1.0)
        elif side == "band":
            lvl = self._pick("MONO", 0.5)
        else:
            zone_len = self.head if side == "thick" else self.tail
            frac = min(1.0, d / max(zone_len, 1e-6))
            u = frac if side == "thick" else 1.0 - frac
            w = min(1.0, d / 1.2)                      # blend from the band at its edge
            lvl = (1.0 - w) * self._pick("MONO", 0.5) + w * self._pick(side.upper(), u)
        sc = c.level_scale
        if sc:
            thin, mono, thick = sc
            span = (mono - thin) if lvl < mono else (thick - mono)
            lvl = 1.0 + (lvl - mono) / max(1e-6, span)
        lvl = 1.0 + c.level_gain * (lvl - 1.0)
        return 0.0 if lvl < 0.0 else (2.0 if lvl > 2.0 else lvl)

    # -- dynamics ---------------------------------------------------------
    def step(self, action: str) -> Tuple[float, float, bool, Optional[Dict]]:
        c, rng = self.cfg, self.rng
        if action == "RIGHT":
            self.u += rng.uniform(*c.step_len)
        elif action == "LEFT":
            self.u -= rng.uniform(*c.step_len)
        self.t += 1
        d, side = self._signed_outside()
        level = self.observe()
        r = rng.random()
        reward, done, false_confirm = -c.step_cost, False, False
        if not self.empty and 0.85 <= level <= 1.15:
            if side == "band":
                if r < c.p_confirm:
                    reward, done = c.r_goal, True
            elif r < c.p_false_confirm:
                reward, done, false_confirm = c.r_goal, True, True
        if not done and self.t >= c.max_steps:
            done = True
        info = {"true_side": side, "reversed": self.reversed, "false_confirm": false_confirm,
                "past_end": self._past_end()} if done else None
        return level, reward, done, info


# ----------------------------------------------------------------- policy
Policy = Callable[[float, str, str, bool], str]


def hand_rule_policy(level: float, last_move: str, trend: str, empty: bool = False) -> str:
    """Hand-written gradient rule (what we EXPECT RL to learn) - reference
    only, and the fallback for states the agent was never trained on."""
    b = level_bin(level, empty)
    if b == "EMPTY":
        if trend == "STILL_END" and last_move in ("RIGHT", "LEFT"):
            return last_move
        return OPPOSITE[last_move] if last_move in ACTIONS else "RIGHT"
    if b == "MONO":
        return last_move if last_move in ACTIONS else "RIGHT"
    default = "RIGHT" if side_of(b) == "THICK" else "LEFT"
    if last_move not in ACTIONS:
        return default
    if trend == "TOWARD":
        return last_move
    if trend in ("AWAY", "CROSSED"):
        return OPPOSITE[last_move]
    return last_move if last_move in ("RIGHT", "LEFT") else default


def naive_policy(level: float, last_move: str, trend: str, empty: bool = False) -> str:
    """Fixed rule without feedback: thick -> RIGHT, thin -> LEFT."""
    return "RIGHT" if level > 1.0 else "LEFT"


def random_policy_factory(rng: np.random.Generator) -> Policy:
    return lambda level, last_move, trend, empty=False: \
        SEARCH_ACTIONS[int(rng.integers(len(SEARCH_ACTIONS)))]


def along_the_smear(level: float, last_move: str, trend: str, empty: bool) -> str:
    """Horizontal answer of the hand-written gradient rule (a vertical answer
    cannot occur in a search along the smear)."""
    a = hand_rule_policy(level, last_move, trend, empty)
    if a in SEARCH_ACTIONS:
        return a
    if empty:
        return OPPOSITE[last_move] if last_move in SEARCH_ACTIONS else "RIGHT"
    return "LEFT" if side_of(level_bin(level, empty)) == "THIN" else "RIGHT"


# trends in which the operator's instruction leaves no choice: the last move
# made the field LESS like a monolayer (AWAY -> turn around), it jumped across
# the band (CROSSED -> go back), or there are no cells at all (the edge of the
# smear -> turn around once, then keep going)
SHIELDED_TRENDS = ("AWAY", "CROSSED")


def shielded_action(level: float, last_move: str, trend: str, empty: bool) -> Optional[str]:
    """Action the operator's gradient rule compels in this state, or None when
    the learned table is free to decide (the RULE SHIELD, see module docstring)."""
    if empty or trend in SHIELDED_TRENDS:
        return along_the_smear(level, last_move, trend, empty)
    return None


def _preference_order(bin_name: str, last_move: str, trend: str) -> List[str]:
    """Tie-break when the learned values are (nearly) equal: the hand-written
    gradient rule decides (continue towards the monolayer, reverse when the
    density moved the wrong way, go back at the end of the smear), then the
    operator convention (thick -> RIGHT, thin -> LEFT).
    """
    order: List[str] = [along_the_smear(LEVEL_OF[bin_name], last_move, trend, bin_name == "EMPTY")]
    order += ["RIGHT", "LEFT"] if side_of(bin_name) != "THIN" else ["LEFT", "RIGHT"]
    seen, out = set(), []
    for a in order:
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out


class QPolicy:
    def __init__(self, q: np.ndarray, tie_eps: float = 0.05,
                 meta: Optional[dict] = None, visits: Optional[np.ndarray] = None,
                 min_visits: int = 50, shield: bool = True) -> None:
        self.q = np.asarray(q, dtype=np.float64)
        if self.q.shape != (N_STATES, len(SEARCH_ACTIONS)):
            raise ValueError(
                f"navigation policy table has shape {self.q.shape}, expected "
                f"{(N_STATES, len(SEARCH_ACTIONS))} - it was trained by an older version of this "
                f"code. Retrain it:  python train_policy.py")
        self.tie_eps = float(tie_eps)
        self.meta = meta or {}
        self.visits = None if visits is None else np.asarray(visits, dtype=np.int64)
        self.min_visits = int(min_visits)
        # shield=False is only for measuring what the bare learned table does
        self.shield = bool(shield)

    def q_values(self, state_idx: int) -> Dict[str, float]:
        return {a: float(self.q[state_idx, k]) for k, a in enumerate(SEARCH_ACTIONS)}

    def trained(self, state_idx: int) -> bool:
        """False for states the agent saw too rarely to have learned anything
        (they cannot occur in the simulator): the hand-written gradient rule
        is used there instead of arbitrary numbers."""
        return self.visits is None or int(self.visits[state_idx]) >= self.min_visits

    def act(self, state_idx: int, rng: Optional[np.random.Generator] = None,
            eps: float = 0.0) -> str:
        if rng is not None and eps > 0 and rng.random() < eps:
            return SEARCH_ACTIONS[int(rng.integers(len(SEARCH_ACTIONS)))]
        b, m, t = decode_state(state_idx)
        if self.shield:
            forced = shielded_action(LEVEL_OF[b], m, t, b == "EMPTY")
            if forced is not None:               # the operator's rule decides here
                return forced
        if not self.trained(state_idx):
            return along_the_smear(LEVEL_OF[b], m, t, b == "EMPTY")
        q = self.q[state_idx]
        best = float(q.max())
        for a in _preference_order(b, m, t):
            if q[SEARCH_ACTIONS.index(a)] >= best - self.tie_eps:
                return a
        return SEARCH_ACTIONS[int(q.argmax())]

    def decide(self, level: float, last_move: str, trend: str,
               empty: bool = False) -> Dict:
        """Full decision record for the live app (state, action, Q-values)."""
        idx, b, m, t = encode_state(level, last_move, trend, empty)
        forced = self.shield and shielded_action(level, last_move, t, bool(empty)) is not None
        return {"state_idx": idx, "bin": b, "last_move": m, "trend": t, "empty": bool(empty),
                "action": self.act(idx), "q": self.q_values(idx), "trained": self.trained(idx),
                "shielded": bool(forced)}

    def save(self, path: Path, extra: Optional[dict] = None) -> None:
        meta = dict(self.meta)
        if extra:
            meta.update(extra)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays = {"visits": self.visits} if self.visits is not None else {}
        np.savez(str(path), q=self.q, tie_eps=self.tie_eps, meta=json.dumps(meta), **arrays)

    @classmethod
    def load(cls, path: Path = DEFAULT_POLICY_PATH) -> "QPolicy":
        z = np.load(str(path), allow_pickle=False)
        visits = z["visits"] if "visits" in z.files else None
        meta = json.loads(str(z["meta"]))
        if "trend_tau" in meta:
            # the live trend logic must use exactly the threshold the agent was trained with
            global TREND_TAU
            TREND_TAU = float(meta["trend_tau"])
        return cls(z["q"], float(z["tie_eps"]), meta, visits)


def rl_policy(q_policy: QPolicy) -> Policy:
    return lambda level, last_move, trend, empty=False: \
        q_policy.act(encode_state(level, last_move, trend, empty)[0])


# --------------------------------------------------------------- learning
def train_q_learning(cfg: Optional[EnvConfig] = None, episodes: int = 300_000,
                     seed: int = 0, alpha: float = 0.2, gamma: float = 0.95,
                     eps_start: float = 1.0, eps_end: float = 0.05,
                     log_every: int = 10_000, log=print,
                     ckpt: Optional[Path] = None, ckpt_every: int = 40_000,
                     patience: int = 6) -> Tuple[QPolicy, List[Dict]]:
    """Tabular DOUBLE Q-learning against the smear simulator (table symmetrised).

    Two independent estimators; each update of one uses the other's value of
    its own greedy next action. This removes the maximisation bias of plain
    Q-learning, which made a long run unstable here (rarely tried actions
    drifted upwards until the policy flipped and the success rate collapsed).

    Every ``log_every`` episodes the greedy policy is evaluated on fresh
    slides; the best snapshot is kept and training stops after ``patience``
    evaluations without improvement. ``ckpt``: file the run is saved to every
    ``ckpt_every`` episodes and resumed from if it exists."""
    cfg = cfg or EnvConfig()
    rng = np.random.default_rng(seed)
    env = SmearBandEnv(cfg, rng)
    n_acts = len(SEARCH_ACTIONS)
    q1 = np.zeros((N_STATES, n_acts))
    q2 = np.zeros((N_STATES, n_acts))
    visits = np.zeros(N_STATES, dtype=np.int64)
    best = {"score": -1.0, "q": None, "visits": None, "episode": 0}
    hist: List[Dict] = []
    start_ep = 0
    if ckpt is not None and Path(ckpt).exists():
        z = np.load(str(ckpt), allow_pickle=False)
        q1[:] = z["q1"]
        q2[:] = z["q2"]
        visits[:] = z["visits"]
        start_ep = int(z["episode"])
        rng.bit_generator.state = json.loads(str(z["rng"]))
        if "best_q" in z.files:
            best.update(score=float(z["best_score"]), q=np.array(z["best_q"]),
                        visits=np.array(z["best_visits"]), episode=int(z["best_episode"]))
        log(f"[policy] resumed from {ckpt} (episode {start_ep})")
    tracker = TrendTracker()
    s = env.reset()
    s_idx, *_ = encode_state(s, "NONE", "UNKNOWN", env.empty)
    decay_episodes = int(episodes * 0.6)
    stale = 0
    ep = start_ep
    for ep in range(start_ep + 1, episodes + 1):
        eps = eps_start + (eps_end - eps_start) * min(1.0, ep / decay_episodes)
        a_lr = alpha + (LR_END - alpha) * min(1.0, ep / decay_episodes)
        tracker.reset()
        while True:
            if rng.random() < eps:
                a = int(rng.integers(n_acts))
            else:
                a = int((q1[s_idx] + q2[s_idx]).argmax())
            s_next, r, done, _ = env.step(SEARCH_ACTIONS[a])
            ns_idx, *_ = encode_state(s_next, SEARCH_ACTIONS[a],
                                      tracker.update(s_next, empty=env.empty), env.empty)
            if rng.random() < 0.5:
                target = r if done else r + gamma * q2[ns_idx, int(q1[ns_idx].argmax())]
                q1[s_idx, a] += a_lr * (target - q1[s_idx, a])
            else:
                target = r if done else r + gamma * q1[ns_idx, int(q2[ns_idx].argmax())]
                q2[s_idx, a] += a_lr * (target - q2[s_idx, a])
            visits[s_idx] += 1
            s, s_idx = s_next, ns_idx
            if done:
                break
        s = env.reset()
        s_idx, *_ = encode_state(s, "NONE", "UNKNOWN", env.empty)
        if ep % log_every == 0 or ep == episodes:
            q = 0.5 * (q1 + q2)
            ev = evaluate(rl_policy(QPolicy(symmetrize_q(q), visits=visits)), n_episodes=3000,
                          seed=seed + 12345, cfg=cfg)
            rec = {"episode": ep, "epsilon": eps,
                   "success_rate": ev["all"]["success_rate"],
                   "mean_steps": ev["all"]["mean_steps"],
                   "reversed_success": ev["reversed"]["success_rate"],
                   "normal_success": ev["normal"]["success_rate"]}
            hist.append(rec)
            log(f"    episode {ep:7d}  eps {eps:.2f}  success {rec['success_rate'] * 100:5.1f}%  "
                f"mean steps {rec['mean_steps']:.2f}  normal {rec['normal_success'] * 100:5.1f}%  "
                f"reversed {rec['reversed_success'] * 100:5.1f}%")
            # snapshots are only candidates once exploration has annealed: a table from
            # the middle of the exploration phase is not a converged policy
            if eps <= eps_end + 1e-9:
                if rec["success_rate"] > best["score"] + 1e-9:
                    best.update(score=rec["success_rate"], q=np.array(q), visits=np.array(visits),
                                episode=ep)
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        log(f"[policy] early stop: no improvement for {patience} evaluations")
                        break
        if ckpt is not None and ep % ckpt_every == 0:
            Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
            np.savez(str(ckpt), q1=q1, q2=q2, visits=visits, episode=ep,
                     rng=json.dumps(rng.bit_generator.state),
                     best_q=best["q"] if best["q"] is not None else 0.5 * (q1 + q2),
                     best_visits=best["visits"] if best["visits"] is not None else visits,
                     best_score=best["score"], best_episode=best["episode"])
    if best["q"] is None:                      # run too short to pass the exploration phase
        best.update(q=0.5 * (q1 + q2), visits=np.array(visits), episode=ep)
    log(f"[policy] best snapshot: episode {best['episode']} "
        f"(validation success {best['score'] * 100:.1f}%)")
    q = symmetrize_q(best["q"])
    visits = np.maximum(best["visits"], best["visits"][[state_mirror(i) for i in range(N_STATES)]])
    return QPolicy(q, meta={"episodes": ep, "requested_episodes": episodes, "seed": seed,
                            "n_states": N_STATES, "symmetrized": True, "algorithm": "double Q-learning",
                            "best_episode": best["episode"], "validation_success": best["score"],
                            "env": asdict(cfg)},
                   visits=visits), hist


# ------------------------------------------------------------- evaluation
def run_episode(policy: Policy, env: SmearBandEnv) -> Dict:
    level = env.reset()
    tracker = TrendTracker()
    last_move = "NONE"
    info: Dict = {}
    start_side = env._signed_outside()[1]
    for t in range(1, env.cfg.max_steps + 1):
        trend = tracker.update(level, empty=env.empty)
        a = policy(level, last_move, trend, env.empty)
        nlevel, r, done, info = env.step(a)
        level, last_move = nlevel, a
        if done:
            false_confirm = bool(info.get("false_confirm", False))
            return {"success": bool(r > 0) and not false_confirm, "false_confirm": false_confirm,
                    "steps": t, "reversed": bool(info["reversed"]),
                    "start_thick": start_side == "thick"}
    return {"success": False, "false_confirm": False, "steps": env.cfg.max_steps,
            "reversed": bool(info.get("reversed", False)), "start_thick": start_side == "thick"}


def _stats(rows: List[Dict]) -> Dict:
    succ = [r for r in rows if r["success"]]
    steps = [r["steps"] for r in succ]
    return {
        "n": len(rows),
        "success_rate": len(succ) / max(1, len(rows)),
        "mean_steps": float(np.mean(steps)) if steps else float("nan"),
        "p95_steps": float(np.percentile(steps, 95)) if steps else float("nan"),
        "false_confirm_rate": float(np.mean([r["false_confirm"] for r in rows])),
    }


def evaluate(policy: Policy, n_episodes: int = 3000, seed: int = 1,
             cfg: Optional[EnvConfig] = None) -> Dict:
    """Success rate / steps of a policy on fresh simulated smears (held-out seed)."""
    env = SmearBandEnv(cfg, np.random.default_rng(seed))
    rows = [run_episode(policy, env) for _ in range(n_episodes)]
    return {"all": _stats(rows),
            "normal": _stats([r for r in rows if not r["reversed"]]),
            "reversed": _stats([r for r in rows if r["reversed"]]),
            "start_thick": _stats([r for r in rows if r["start_thick"]]),
            "start_thin": _stats([r for r in rows if not r["start_thick"]])}


def compare_policies(q_policy: QPolicy, n_episodes: int = 4000, seed: int = 777,
                     cfg: Optional[EnvConfig] = None) -> List[Dict]:
    """RL agent vs hand-written gradient rule vs naive fixed rule vs random."""
    rng = np.random.default_rng(seed)
    table = []
    for name, pol in (
        ("RL agent (Q-learning)", rl_policy(q_policy)),
        ("hand-written gradient rule", hand_rule_policy),
        ("naive fixed rule (thick->right, thin->left)", naive_policy),
        ("random policy", random_policy_factory(rng)),
    ):
        ev = evaluate(pol, n_episodes=n_episodes, seed=seed, cfg=cfg)
        table.append({"name": name, **ev})
    return table


def policy_table_markdown(table: List[Dict]) -> str:
    lines = ["| policy | success (all) | mean steps to success | success normal slide | "
             "success REVERSED slide | false monolayer confirmations |",
             "|---|---|---|---|---|---|"]
    for r in table:
        a, n, rv = r["all"], r["normal"], r["reversed"]
        lines.append(f"| {r['name']} | {a['success_rate'] * 100:.1f}% | {a['mean_steps']:.2f} | "
                     f"{n['success_rate'] * 100:.1f}% | {rv['success_rate'] * 100:.1f}% | "
                     f"{a['false_confirm_rate'] * 100:.1f}% |")
    return "\n".join(lines)
