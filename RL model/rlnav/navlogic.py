"""Live navigation controller: thick/thin verdicts -> one clear instruction.

Phases
  SEARCH      the RL policy chooses the next move along the smear (RIGHT /
              LEFT). Reversed slides (thin on the left, thick on the right)
              are handled through the density TREND between consecutive
              fields, and the ends of the smear through the policy's EMPTY
              state ("no cells = turn around and keep going").
  CONFIRMING  the model says MONO -> the project's hard-coded rule (Cellpose
              count gate) runs; the operator is told to hold still.
  MAPPING     monolayer confirmed: explore along the band to grow the merged
              monolayer block on the scan map (frontier logic, not RL).

Hand-written safety nets around the learned policy (each is one line of
reasoning, stated here so nobody mistakes them for learned behaviour):
  * the policy is only asked for moves ALONG the smear; a vertical answer is
    never shown in the search phase ("do not move up or down");
  * ``give_up_after``: after that many fields with no density change the
    operator is told to turn around once (a long unchanging plateau on a
    reversed slide), then the new direction is kept until the field changes;
  * the hard-coded rule is the authority on the monolayer only: it confirms
    or vetoes it, a high count is trusted as THICK, but a low count is NOT
    taken as THIN (clumped thick fields also give low counts).

The controller is pure logic (no I/O, no threads): the pipeline feeds it one
``FieldEvent`` per analysed field and shows the ``Guidance`` it returns.

Coordinate frame = the OPERATOR's frame: x to the right, y up, in pixels of
the capture resolution. Which physical knob direction is "right" is fixed by
the direction check (pipeline), never assumed here. If the smear runs
vertically on the screen (``band_axis="vertical"``) the policy's "right" is
the operator's "down".
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .policy import (ACTIONS, OPPOSITE, QPolicy, TREND_TAU, TrendTracker, hand_rule_policy, level_bin,
                     side_of)

ARROW = {"RIGHT": "→", "LEFT": "←", "UP": "↑", "DOWN": "↓"}
HORIZONTAL = ("RIGHT", "LEFT")
VERTICAL = ("UP", "DOWN")
# policy frame -> operator frame when the smear runs vertically
_TO_OPERATOR_V = {"RIGHT": "DOWN", "LEFT": "UP", "UP": "RIGHT", "DOWN": "LEFT"}
_TO_POLICY_V = {v: k for k, v in _TO_OPERATOR_V.items()}


@dataclass
class Move:
    """Displacement from the previous analysed field to this one (operator frame)."""
    dx: float = 0.0
    dy: float = 0.0
    min_px: float = 40.0

    @property
    def dist(self) -> float:
        return math.hypot(self.dx, self.dy)

    @property
    def dir(self) -> str:
        if self.dist < self.min_px:
            return "NONE"
        return self.dir_strict

    @property
    def dir_strict(self) -> str:
        if abs(self.dx) >= abs(self.dy):
            return "RIGHT" if self.dx > 0 else "LEFT"
        return "UP" if self.dy > 0 else "DOWN"


@dataclass
class FieldEvent:
    """Everything known about one analysed field (the operator has stopped)."""
    frame_id: int
    t: float
    rl: Dict                                  # classifier result
    move: Move = field(default_factory=Move)
    rule: Optional[Dict] = None               # hard-coded rule result (if it ran)
    pos: Tuple[float, float] = (0.0, 0.0)     # scan-map position (operator frame)
    mapped_fraction: float = 0.0              # how much of this field is already mapped monolayer
    neighbor_mapped: Dict[str, float] = field(default_factory=dict)   # dir -> mapped fraction of the target
    move_reliable: bool = True                 # False: the stage crossed featureless glass, the move
                                                # could not be measured (presumed = what was asked)


@dataclass
class Guidance:
    mode: str = "SEARCH"                      # SEARCH / MAPPING
    action: Optional[str] = None              # RIGHT / LEFT / UP / DOWN / HOLD / None
    step: str = ""                            # step-size advice
    headline: str = "STOP ON A FIELD TO START"
    detail: str = ""
    tone: str = "info"                        # info / ok / warn / error
    note: str = ""                            # what happened with the previous move
    compliance: str = ""                      # ok / no_move / opposite / wrong_axis / ""
    level: float = 1.0
    cls: str = ""
    trend: str = ""
    state: Tuple[str, str, str] = ("", "", "")
    q: Dict[str, float] = field(default_factory=dict)
    confirmed: bool = False
    rule_class: str = ""
    empty: bool = False
    policy_used: bool = True                  # False: hand-written fallback (state never trained)
    rule_forced: bool = False                 # True: the operator's gradient rule decided (rule shield)
    net: str = ""                             # controller safety net that overrode the policy ("" = none)


def fuse_level(rl_level: float, rule_cls: Optional[str]) -> float:
    """Level used by the policy when the hard-coded rule ran on this field."""
    if rule_cls is None:
        return rl_level
    if rule_cls == "MONOLAYER":
        return 1.0
    if rule_cls == "TOO_THICK":
        return max(rl_level, 1.5)             # a count above the gate is always dense
    if rule_cls == "TOO_THIN":
        return rl_level                       # low count: sparse OR clumped - the model decides
    return min(1.4, max(0.6, rl_level))       # UNCERTAIN: trust the model, not its extremes


def judge_move(suggested: Optional[str], actual: str, band_axis: str = "horizontal") -> str:
    if suggested not in ACTIONS:
        return ""
    if actual == "NONE":
        return "no_move"
    if actual == suggested:
        return "ok"
    if actual == OPPOSITE[suggested]:
        return "opposite"
    return "wrong_axis"


def step_advice(dist: float, trend: str = "") -> str:
    if trend == "CROSSED":
        return "SMALL STEP (about 1/4 screen)"
    if dist >= 0.75:
        return "about 1 screen"
    if dist >= 0.30:
        return "about 1/2 screen"
    return "about 1/3 screen"


def along_the_smear(level: float, last_move: str, trend: str, empty: bool) -> str:
    """Horizontal answer of the hand-written rule (used when the learned
    policy answers 'up' or 'down', which the search phase never shows)."""
    a = hand_rule_policy(level, last_move, trend, empty)
    if a in HORIZONTAL:
        return a
    if empty:
        return OPPOSITE[last_move] if last_move in HORIZONTAL else "RIGHT"
    return "LEFT" if side_of(level_bin(level, empty)) == "THIN" else "RIGHT"


class Navigator:
    """State machine behind the guidance shown in the GUI."""

    NEAR_BAND = 0.6           # a rule count of at least 60 % of the gate minimum = "monolayer nearby"
    COUNT_TOL = 0.03          # RBC count change (fraction) that counts as rising / falling

    def __init__(self, policy: QPolicy, band_axis: str = "horizontal",
                 frame_width: int = 800, give_up_after: int = 12, lost_after: int = 4,
                 break_after: int = 6, after_end: int = 3) -> None:
        self.policy = policy
        self.band_axis = band_axis               # horizontal | vertical
        self.frame_width = int(frame_width)
        self.give_up_after = int(give_up_after)  # 0 disables the turn-around on a plateau
        self.lost_after = int(lost_after)        # non-monolayer fields before "monolayer lost"
        self.break_after = int(break_after)      # fields the bounce breaker keeps a direction (0 = off)
        self.after_end_n = int(after_end)        # fields behind the end of the smear protected (0 = off)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.mode = "SEARCH"
        self.fields = 0
        self.tracker = TrendTracker()           # glitch-robust trend reference
        self.last_suggestion: Optional[str] = None
        self.last_rule_class = ""
        self.confirmed_count = 0
        self.out_streak = 0                      # non-monolayer fields in a row (mapping phase)
        # plateau safety net
        self.flat_streak = 0
        self.gave_up = False
        # mapping-phase bookkeeping
        self.map_dir: str = "RIGHT"              # direction the band is being followed
        self.map_bad: List[Tuple[float, float, str]] = []   # (from_x, from_y, direction)
        self.last_pos: Optional[Tuple[float, float]] = None
        self.first = True
        self._reset_nets()

    def _reset_nets(self) -> None:
        """State of the crossing safety nets (start of every search)."""
        # the last crossing thick <-> "thin": the side the operator came FROM, the move that led
        # into it (policy frame; None if that move broke the instruction), and whether it can
        # still be the first half of a bounce
        self.cross_from: Optional[str] = None
        self.cross_dir: Optional[str] = None
        self.cross_live = False
        self.band_run = 0                         # "monolayer nearby" fields in a row (rule not confirming)
        self.commit: Optional[Dict] = None       # bounce breaker: {"dir": policy frame, "left": fields}
        self.after_end = 0                       # protected fields behind the end of the smear
        self.end_dir: Optional[str] = None       # operator frame
        self.prev_count: Optional[int] = None    # RBC count of the previous field (rule ran)

    # ------------------------------------------------------------------
    def _to_policy(self, direction: str) -> str:
        return _TO_POLICY_V.get(direction, direction) if self.band_axis == "vertical" else direction

    def _to_operator(self, action: str) -> str:
        return _TO_OPERATOR_V.get(action, action) if self.band_axis == "vertical" else action

    # ------------------------------------------------------------------
    def wants_rule(self, rl: Dict, every_field: bool = False) -> bool:
        """Should the hard-coded rule run on this field?

        Whenever the model's density estimate lies in the monolayer range -
        not only when MONOLAYER is the most probable class. On some slides the
        model calls true monolayer fields "thick" while still scoring them in
        the monolayer range; the rule then confirms them (measured on the
        held-out slide S002: 8 of 8 such fields)."""
        if every_field:
            return True
        return level_bin(rl["level"], bool(rl.get("empty"))) == "MONO" or (
            self.mode == "MAPPING" and rl.get("density", rl["level"]) > 0.75)

    def _search(self, ev: FieldEvent) -> Guidance:
        g = Guidance(mode="SEARCH")
        rule_cls = ev.rule["raw_class"] if ev.rule is not None else None
        empty = bool(ev.rl.get("empty", False)) or (
            ev.rule is not None and ev.rule.get("raw_class") == "TOO_THIN"
            and ev.rule.get("rbc_count", 1) == 0)
        g.empty = empty
        level = 0.0 if empty else fuse_level(ev.rl.get("density", ev.rl["level"]), rule_cls)
        g.level, g.rule_class = level, (rule_cls or "")
        g.cls = "MONOLAYER" if (rule_cls == "MONOLAYER") else level_bin(level, empty)
        move_dir = self._move_dir(ev)
        last_move = self._to_policy(move_dir) if move_dir in ACTIONS else "NONE"

        # ---- 1. did the operator do what was asked? ------------------------
        comp = judge_move(self.last_suggestion, move_dir, self.band_axis)
        g.compliance = comp
        if comp == "no_move" and not self.first:
            c0 = ev.rule.get("rbc_count") if ev.rule is not None else None
            if c0 is not None and c0 > 0:
                self.prev_count = c0             # the field the operator is standing on
            g.action, g.tone = self.last_suggestion, "warn"
            g.headline = f"YOU HAVE NOT MOVED - {self._title(self.last_suggestion)}"
            g.detail = (f"Turn the stage knob {self.last_suggestion.lower()} "
                        f"{step_advice(abs(level - 1.0))} and stop.")
            g.state = ("", "", "")
            return g
        if self.first:
            g.note = "First field analysed."
        elif comp == "ok":
            g.note = f"Good - you moved {move_dir.lower()}."
        elif comp == "opposite":
            g.note = (f"You moved {move_dir.upper()} but I asked "
                      f"{self.last_suggestion.upper()}.")
        elif comp == "wrong_axis":
            g.note = (f"Do NOT move {'up or down' if move_dir in VERTICAL else 'left or right'} - "
                      f"I asked {self.last_suggestion.upper()}.")

        # ---- 2. monolayer confirmed? ---------------------------------------
        if rule_cls == "MONOLAYER":
            self.mode = "MAPPING"
            self.map_dir = move_dir if move_dir in ACTIONS else (
                self.last_suggestion or self._default_dir(level))
            self.tracker.update(level, confirmed=True)
            self.last_suggestion = None
            self.last_pos = ev.pos
            self.out_streak = 0
            self._reset_nets()
            return self._map(ev, arrived=True)

        # ---- 3. RL policy decision -----------------------------------------
        trend = self.tracker.update(level, empty=empty)
        b = level_bin(level, empty)
        dec = self.policy.decide(level, last_move, trend, empty)
        action = self._to_operator(dec["action"])
        # the operator's rule decided (rule shield) -> the Q-table was not asked
        g.rule_forced = bool(dec.get("shielded", False))
        g.policy_used = bool(dec.get("trained", True)) and not g.rule_forced
        if dec["action"] in VERTICAL:
            # never show a move across the smear in the search phase
            action = self._to_operator(along_the_smear(level, last_move, trend, empty))
            g.policy_used = False

        # ---- 3b. crossing safety nets ---------------------------------------
        # (a) BOUNCE BREAKER. Thick -> "thin" -> thick with no monolayer in between means
        #     one of the two readings was wrong (a misread field, or cells thinning out at the
        #     edge of the smear). Turning around on every crossing then bounces the operator
        #     between the same two fields forever. After the second crossing keep the direction
        #     that led into the first one until there is real evidence: a monolayer-range field,
        #     the end of the smear, or a density trend.
        came_from = None
        if trend == "CROSSED" and not empty and b != "MONO":
            came_from = "THIN" if side_of(b) == "THICK" else "THICK"
        # "Monolayer nearby" evidence: the model's density bin is MONO, or the rule counted at
        # least NEAR_BAND of the gate minimum (a view that is partly monolayer) without
        # confirming. ONE such field is just the transition between two readings (the edge of
        # the smear, a misread field); two in a row are a candidate band.
        near_band = b == "MONO"
        if ev.rule is not None and ev.rule.get("gate") and ev.rule.get("rbc_count", 0) > 0:
            gate_min = float(ev.rule["gate"][0]) - float(ev.rule["gate"][2])
            near_band = near_band or ev.rule["rbc_count"] >= self.NEAR_BAND * gate_min
        self.band_run = self.band_run + 1 if near_band else 0
        evidence = empty or trend in ("TOWARD", "AWAY") or self.band_run >= 2
        if self.commit is not None:
            if evidence or self.commit["left"] <= 0:
                self.commit, self.cross_live = None, False
            else:
                self.commit["left"] -= 1
        obeyed = comp in ("ok", "")              # the crossing followed the instruction
        if came_from is not None and self.commit is None:
            if (self.break_after and obeyed and not evidence and self.cross_live
                    and self.cross_dir in HORIZONTAL and self.cross_from == side_of(b)):
                self.commit = {"dir": self.cross_dir, "left": self.break_after - 1}
            self.cross_from, self.cross_dir, self.cross_live = (
                came_from, (last_move if obeyed else None), obeyed)
        elif evidence:
            self.cross_live = False
        if self.commit is not None:
            action = self._to_operator(self.commit["dir"])
            g.net = "bounce breaker"
        # (b) BEHIND THE END OF THE SMEAR. The smear was just left behind, so everything lies
        #     ahead; cells thinning out at its edge read as "thin" next to "thick", which is
        #     not an overshoot and must not turn the operator around again.
        if not empty and self.after_end > 0:
            self.after_end -= 1
            if trend == "CROSSED" and self.end_dir in ACTIONS and action != self.end_dir:
                action = self.end_dir
                g.net = "after the smear end"
        # (c) NEAR THE MONOLAYER: FOLLOW THE RULE'S RBC COUNT. In the last field or two before
        #     the band the model's density is unreliable (true monolayer fields score anywhere
        #     from "thin" to "thick"), so a band field can read as an overshoot. There the
        #     hard-coded rule's count is the trustworthy gradient: a monolayer is a COUNT RANGE,
        #     so move the way that brings the count closer to it, in small steps.
        cnt = ev.rule.get("rbc_count") if ev.rule is not None else None
        gate = ev.rule.get("gate") if ev.rule is not None else None
        prev, count_pair = self.prev_count, (0, 0)
        self.prev_count = cnt if (cnt is not None and cnt > 0) else None
        if (cnt is not None and cnt > 0 and gate and prev is not None and not empty
                and last_move in HORIZONTAL
                and self.NEAR_BAND * (gate[0] - gate[2]) <= cnt <= gate[1] + gate[2]):
            if cnt > prev * (1.0 + self.COUNT_TOL):
                action, g.net = self._to_operator(last_move), "RBC count rising"
            elif cnt < prev * (1.0 - self.COUNT_TOL):
                action, g.net = self._to_operator(OPPOSITE[last_move]), "RBC count falling"
            if g.net in ("RBC count rising", "RBC count falling"):
                g.step, count_pair = "SMALL STEP (about 1/4 screen)", (prev, cnt)
        if g.net:
            g.policy_used, g.rule_forced = False, False

        if trend == "FLAT" and comp in ("opposite", "wrong_axis") and self.last_suggestion in ACTIONS:
            # the density did not change, so there is no new evidence: the
            # plan stays what it was and the instruction is simply repeated
            action = self.last_suggestion

        # ---- 4. plateau safety net -------------------------------------------
        turned_around = False
        if trend == "FLAT":
            self.flat_streak += 1
        else:
            self.flat_streak, self.gave_up = 0, False
        if (self.give_up_after and not self.gave_up and not empty and b != "MONO" and not g.net
                and self.flat_streak >= self.give_up_after and action in HORIZONTAL):
            action = OPPOSITE[action]
            self.gave_up, self.flat_streak, turned_around = True, 0, True
            g.net = "plateau turn-around"
            g.policy_used, g.rule_forced = False, False

        g.action, g.trend = action, trend
        g.q, g.state = dec["q"], (dec["bin"], dec["last_move"], dec["trend"])
        g.step = step_advice(abs(level - 1.0), trend)
        g.headline = f"MOVE {action} {ARROW[action]}"
        g.tone = "info"
        # the model puts the field in the monolayer DENSITY range (its "level" is
        # that of a monolayer, whichever class happens to be the arg-max) -> the
        # hard-coded rule was asked and did not confirm
        cand = (not empty) and b == "MONO"

        if b == "EMPTY":
            g.tone = "warn"
            # the next fields lie behind the end of the smear (see "behind the end" below)
            self.after_end, self.end_dir = self.after_end_n, action
            if self.first or move_dir not in ACTIONS:
                g.headline = f"NO CELLS IN THIS FIELD - MOVE {action} {ARROW[action]}"
                g.detail = ("This field contains no cells at all (empty glass, or the image is out "
                            f"of focus). Move {action.lower()} about one screen to find the smear.")
            else:
                g.headline = f"END OF SMEAR - NO CELLS: TURN AROUND, MOVE {action} {ARROW[action]}"
                g.detail = (f"No cells here - you reached the edge of the smear moving "
                            f"{move_dir.lower()}. Go back {action.lower()} and keep going until "
                            f"the field changes.")
        elif cand:
            # model says monolayer density, the rule did not confirm it
            g.tone = "warn"
            g.headline = f"NOT CONFIRMED - SMALL STEP {action} {ARROW[action]}"
            g.detail = (f"The model puts this field in the monolayer range but the hard-coded rule "
                        f"said {rule_cls or 'nothing'} ({self._rule_note(ev)}). Try a small step "
                        f"{action.lower()} to find a field both agree on.")
            g.step = "SMALL STEP (about 1/4 screen)"
        elif side_of(b) == "THICK":
            g.detail = {
                "UNKNOWN": "Thick region. The monolayer lies towards the thin side - normally to the RIGHT.",
                "TOWARD": f"Still thick but getting thinner - keep going {action.lower()}.",
                "AWAY": f"It got THICKER moving {move_dir.lower()} - this slide is the other way round. "
                        f"Turn around and move {action.lower()}.",
                "FLAT": f"Still thick, no change - keep going {action.lower()}.",
                "CROSSED": f"You crossed from thin into thick - turn back and move {action.lower()}.",
                "FROM_END": f"Back inside the smear - the edge is behind us now. Keep going "
                            f"{action.lower()} until the density changes.",
            }[trend]
        else:
            g.detail = {
                "UNKNOWN": "Thin / sparse region. The monolayer lies towards the thick side - normally to the LEFT.",
                "TOWARD": f"Getting denser - keep going {action.lower()}.",
                "AWAY": f"It got SPARSER moving {move_dir.lower()} - this slide is the other way round. "
                        f"Turn around and move {action.lower()}.",
                "FLAT": f"Still thin, no change - keep going {action.lower()}.",
                "CROSSED": f"You overshot: from thick straight into thin. Turn back and move {action.lower()}.",
                "FROM_END": f"Back inside the smear - the edge is behind us now. Keep going "
                            f"{action.lower()} until the density changes.",
            }[trend]
        if g.net == "bounce breaker":
            g.tone = "warn"
            g.headline = f"NO MONOLAYER BETWEEN - KEEP MOVING {action} {ARROW[action]}"
            g.detail = (f"You went from thick to thin and straight back with no monolayer in between, so "
                        f"one of the two readings was wrong (a misread field, or cells thinning out at the "
                        f"edge of the smear). Keep moving {action.lower()} until the field changes.")
            g.step = "about 1 screen"
        elif g.net == "after the smear end":
            g.detail = (f"You turned around at the end of the smear a moment ago. The first fields behind "
                        f"the edge often read as 'thin' next to 'thick' - that is not an overshoot. Keep "
                        f"going {action.lower()} until the density really changes.")
            g.headline = f"PAST THE EDGE - KEEP MOVING {action} {ARROW[action]}"
        elif g.net in ("RBC count rising", "RBC count falling"):
            g.tone = "warn"
            g.headline = (f"NOT CONFIRMED - RBC COUNT {g.net.upper().replace('RBC COUNT ', '')} "
                          f"({count_pair[0]} → {count_pair[1]}) - SMALL STEP {action} {ARROW[action]}")
            g.detail = (f"The hard-coded rule counted {count_pair[1]} RBCs in this field ({count_pair[0]} in "
                        f"the previous one). A monolayer is a count of {int(gate[0] - gate[2])}.."
                        f"{int(gate[1] + gate[2])}, so move {action.lower()} in small steps until the "
                        f"count enters that range.")
        if turned_around:
            g.tone = "warn"
            g.headline = (f"NO CHANGE FOR {self.give_up_after} FIELDS - TURN AROUND: "
                          f"MOVE {action} {ARROW[action]}")
            g.detail = (f"{self.give_up_after} fields of {b.replace('_', ' ').lower()} with no change. "
                        f"On this slide the monolayer may lie the other way round: go {action.lower()} "
                        f"until the field changes.")
        if comp == "wrong_axis":
            g.tone = "error"
            g.detail = g.detail + (f" Do not move {'up or down' if move_dir in VERTICAL else 'left or right'}"
                                   f" - go {action.lower()}.")
        elif comp == "opposite" and action == move_dir:
            # the operator disobeyed and happened to go the right way
            g.note = (f"I asked {self.last_suggestion.upper()}, you moved {move_dir.upper()} - and that "
                      f"turns out to be the right way. Continue {move_dir.upper()}.")
            g.tone = "warn"
        elif comp == "opposite":
            g.tone = "error"
        self.last_suggestion = action
        self.first = False
        self.fields += 1
        return g

    # ------------------------------------------------------------------
    def _map(self, ev: FieldEvent, arrived: bool = False) -> Guidance:
        """Mapping phase: grow the merged monolayer block."""
        g = Guidance(mode="MAPPING")
        rule_cls = ev.rule["raw_class"] if ev.rule is not None else None
        empty = bool(ev.rl.get("empty", False))
        level = 0.0 if empty else ev.rl.get("density", ev.rl["level"])
        g.level, g.rule_class, g.empty = level, (rule_cls or ""), empty
        g.cls = "MONOLAYER" if rule_cls == "MONOLAYER" else level_bin(level, empty)
        move_dir = self._move_dir(ev)
        confirmed = rule_cls == "MONOLAYER"
        g.confirmed = confirmed

        if not confirmed:
            self.out_streak += 1
            if self.out_streak >= self.lost_after:
                # walked away from the monolayer: search again (the map keeps what was found)
                keep = self._compliance_note(move_dir)
                self.mode = "SEARCH"
                self.tracker.reset()
                self.last_suggestion = None
                self.out_streak = 0
                self._reset_nets()
                g = self._search(ev)
                g.note = ("Monolayer lost - searching again. The monolayer already found is still "
                          "shown on the scan map. " + keep).strip()
                g.tone = "warn"
                return g
        else:
            self.out_streak = 0

        if not arrived:
            comp = judge_move(self.last_suggestion, move_dir, self.band_axis)
            g.compliance = comp
            if comp == "no_move":
                g.action, g.tone = self.last_suggestion, "warn"
                g.headline = f"YOU HAVE NOT MOVED - {self._title(self.last_suggestion)}"
                g.detail = f"Turn the stage knob {self.last_suggestion.lower()} {step_advice(abs(level - 1.0))} and stop."
                self.out_streak = max(0, self.out_streak - 1)
                return g
            if comp == "wrong_axis":
                g.tone = "error"
                g.note = (f"Do NOT move {'up or down' if move_dir in VERTICAL else 'left or right'} - "
                          f"I asked {self.last_suggestion.upper()}.")
            elif comp == "opposite":
                g.tone = "error"
                g.note = f"You moved {move_dir.upper()} but I asked {self.last_suggestion.upper()}."

        if confirmed:
            self.confirmed_count += 1
            g.tone = "ok"
            if move_dir in ACTIONS and not arrived:
                self.map_dir = move_dir
            action = self._next_mapping_direction(ev, move_dir)
            g.action = action
            g.headline = f"MONOLAYER - MOVE {action} {ARROW[action]}" if action else \
                "MONOLAYER REGION MAPPED"
            g.detail = (f"Confirmed monolayer ({self._rule_note(ev)}). Continue along the band to "
                        f"grow the monolayer block.") if action else \
                "Every direction from here has been checked."
            g.step = "about 1/2 screen"
            g.note = (self._rule_note(ev) + " " + g.note).strip()
        else:
            # stepped out of the monolayer: go back the way we came
            back = OPPOSITE[move_dir] if move_dir in ACTIONS else OPPOSITE[self.map_dir]
            if self.last_pos is not None and move_dir in ACTIONS:
                self._mark_bad(self.last_pos, move_dir)
            g.action = back
            g.tone = "warn"
            g.headline = f"YOU LEFT THE MONOLAYER - GO BACK {back} {ARROW[back]}"
            g.detail = (f"This field is {g.cls.replace('_', ' ').lower()}"
                        f"{(' (' + self._rule_note(ev) + ')') if ev.rule is not None else ''}. "
                        f"Step back {back.lower()} and the region will be explored another way.")
            g.step = "SAME DISTANCE BACK"
        self.last_suggestion = g.action
        self.last_pos = ev.pos
        return g

    def _move_dir(self, ev: FieldEvent) -> str:
        """Direction of the operator's last move.

        Over featureless glass (beyond the end of the smear) the pose tracker
        has nothing to measure, so the net offset it reports afterwards is not
        the move the operator just made. In that case the move that was asked
        for is presumed - the only information there is."""
        if not getattr(ev, "move_reliable", True) and self.last_suggestion in ACTIONS:
            return self.last_suggestion
        return ev.move.dir

    def _compliance_note(self, move_dir: str) -> str:
        comp = judge_move(self.last_suggestion, move_dir, self.band_axis)
        if comp == "ok":
            return f"Good - you moved {move_dir.lower()}."
        if comp == "opposite":
            return f"You moved {move_dir.upper()} but I asked {self.last_suggestion.upper()}."
        if comp == "wrong_axis":
            return (f"Do NOT move {'up or down' if move_dir in VERTICAL else 'left or right'} - "
                    f"I asked {self.last_suggestion.upper()}.")
        return ""

    def _next_mapping_direction(self, ev: FieldEvent, arrived_from: str) -> Optional[str]:
        """Frontier logic: continue along the band, then try the perpendicular
        directions; skip moves already known to leave the monolayer or to lead
        into already-mapped monolayer."""
        here = ev.pos
        bad = {d for (x, y, d) in self.map_bad
               if math.hypot(x - here[0], y - here[1]) < 0.35 * self.frame_width}
        if self.band_axis == "vertical":
            order = [self.map_dir, OPPOSITE[self.map_dir], "LEFT", "RIGHT"]
        else:
            order = [self.map_dir, "UP", "DOWN", OPPOSITE[self.map_dir]]
        if self.confirmed_count % 2 == 0 and "UP" in order[1:3]:
            order[1], order[2] = order[2], order[1]      # alternate up / down
        for d in order:
            if d in bad:
                continue
            if ev.neighbor_mapped.get(d, 0.0) >= 0.7:
                continue
            return d
        return None                 # every direction is mapped or known to leave the monolayer

    def _mark_bad(self, pos: Tuple[float, float], direction: str) -> None:
        self.map_bad.append((pos[0], pos[1], direction))

    # ------------------------------------------------------------------
    def on_field(self, ev) -> Guidance:
        if isinstance(ev, dict):                          # convenience: dict -> event
            ev = FieldEvent(frame_id=ev.get("frame_id", 0), t=ev.get("t", 0.0), rl=ev["rl"],
                            move=ev.get("move", Move()), rule=ev.get("rule"),
                            pos=ev.get("pos", (0.0, 0.0)),
                            neighbor_mapped=ev.get("neighbor_mapped", {}),
                            move_reliable=ev.get("move_reliable", True))
        if self.mode == "SEARCH":
            return self._search(ev)
        return self._map(ev)

    def on_motion(self, dx: float, dy: float) -> Tuple[str, str]:
        """Live feedback while the stage is moving (called per frame).

        Returns (text, tone) - '' when there is nothing to say.
        """
        a = self.last_suggestion
        if a not in ACTIONS:
            return "", ""
        m = Move(dx, dy, min_px=6.0)
        d = m.dir
        if d == "NONE":
            return "", ""
        if d == a:
            return f"KEEP MOVING {a} {ARROW[a]} ...", "ok"
        if d == OPPOSITE[a]:
            return f"WRONG WAY - you are moving {d} {ARROW[d]}, I asked {a} {ARROW[a]}", "error"
        return f"DO NOT MOVE {d} {ARROW[d]} - go {a} {ARROW[a]}", "error"

    # ------------------------------------------------------------------
    @staticmethod
    def _title(action: Optional[str]) -> str:
        return f"{action} {ARROW[action]}" if action else ""

    @staticmethod
    def _default_dir(level: float) -> str:
        return "RIGHT" if level > 1.0 else "LEFT"

    @staticmethod
    def _rule_note(ev: FieldEvent) -> str:
        if ev.rule is None:
            return ""
        return f"rule: {ev.rule['raw_class'].replace('TOO_', '').replace('_', ' ').lower()}, " \
               f"{ev.rule['rbc_count']} RBCs"


__all__ = ["ACTIONS", "ARROW", "FieldEvent", "Guidance", "Move", "Navigator", "TREND_TAU",
           "fuse_level", "judge_move", "step_advice"]
