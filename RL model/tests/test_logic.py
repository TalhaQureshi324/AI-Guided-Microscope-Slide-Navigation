"""Logic tests (no camera, no GPU): policy state encoding, navigation controller,
scan-map block merging.  Run:  python -I tests/test_logic.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

import numpy as np  # noqa: E402

from rlnav.navlogic import ACTIONS, FieldEvent, Guidance, Move, Navigator, fuse_level, judge_move  # noqa: E402
from rlnav.policy import (  # noqa: E402
    BINS,
    MOVES,
    N_STATES,
    SEARCH_ACTIONS,
    TRENDS,
    QPolicy,
    TrendTracker,
    classify_trend,
    encode_state,
    hand_rule_policy,
    level_bin,
)
from rlnav.scanmap import ScanMapLite  # noqa: E402

FAILS = []
DIRV = {"RIGHT": (500, 0), "LEFT": (-500, 0), "UP": (0, 500), "DOWN": (0, -500)}
BACK = {"RIGHT": "LEFT", "LEFT": "RIGHT", "UP": "DOWN", "DOWN": "UP"}


def check(name, cond):
    print(("  PASS  " if cond else "  FAIL  ") + name)
    if not cond:
        FAILS.append(name)


def hand_policy() -> QPolicy:
    """Q-table that encodes the hand-written gradient rule (deterministic tests)."""
    q = np.zeros((N_STATES, len(SEARCH_ACTIONS)))
    level_of = {"EMPTY": 0.0, "THIN_FAR": 0.0, "THIN_NEAR": 0.7, "MONO": 1.0,
                "THICK_NEAR": 1.3, "THICK_FAR": 2.0}
    for b in BINS:
        for m in MOVES:
            for t in TRENDS:
                idx, *_ = encode_state(level_of[b], m, t, b == "EMPTY")
                a = hand_rule_policy(level_of[b], m, t, b == "EMPTY")
                if a in SEARCH_ACTIONS:            # (vertical answers never occur in search)
                    q[idx, SEARCH_ACTIONS.index(a)] = 1.0
    return QPolicy(q)


class VerticalPolicy:
    """A (bad) policy that always answers 'up' - the controller must never show it."""

    def decide(self, level, last_move, trend, empty=False):
        return {"action": "UP", "bin": level_bin(level, empty), "last_move": last_move,
                "trend": trend, "q": {}, "trained": True}


def mk(level, empty=False):
    cls = "EMPTY" if empty else {0: "THIN", 1: "MONO", 2: "THICK"}[0 if level < 0.85 else (1 if level <= 1.15 else 2)]
    probs = {"THIN": 0.0, "MONO": 0.0, "THICK": 0.0}
    probs["THIN" if empty else cls] = 1.0
    return {"cls": cls, "probs": probs, "level": float(level), "confidence": 1.0, "empty": empty}


_SEQ = [0]


def ev(level, dx=0.0, dy=0.0, rule=None, x=0.0, y=0.0, neighbor=None, empty=False):
    _SEQ[0] += 1
    return FieldEvent(frame_id=_SEQ[0], t=0.0, rl=mk(level, empty), move=Move(dx, dy), rule=rule,
                      pos=(x, y), neighbor_mapped=dict(neighbor or {}))


def rule(raw, n=900):
    return {"raw_class": raw, "rbc_count": n, "count_in_gate": raw == "MONOLAYER", "score": 0.7,
            "gate": (800, 1000, 15)}


def test_state():
    print("[policy state]")
    check("level bins", [level_bin(v) for v in (0.0, 0.7, 1.0, 1.3, 1.9)] ==
          ["THIN_FAR", "THIN_NEAR", "MONO", "THICK_NEAR", "THICK_FAR"])
    check("empty flag overrides the level", level_bin(1.9, empty=True) == "EMPTY")
    check("trend toward (a real jump)", classify_trend(1.9, 1.0) == "TOWARD")
    check("trend away (a real jump)", classify_trend(1.0, 1.9) == "AWAY")
    check("trend flat", classify_trend(1.95, 1.80) == "FLAT")
    check("a small change is not a trend (field-to-field scatter)", classify_trend(1.9, 1.4) == "FLAT")
    check("trend crossed thick->thin", classify_trend(1.6, 0.3) == "CROSSED")
    check("trend crossed thin->thick", classify_trend(0.3, 1.6) == "CROSSED")
    check("trend unknown", classify_trend(None, 1.5) == "UNKNOWN")
    check("arrival at band reads as toward", classify_trend(1.9, 1.0) == "TOWARD")
    idx, b, m, t = encode_state(1.3, "RIGHT", "AWAY")
    check("encode/decode round trip", (b, m, t) == ("THICK_NEAR", "RIGHT", "AWAY") and 0 <= idx < N_STATES)
    check("empty state", encode_state(0.0, "RIGHT", "AT_END", True)[1] == "EMPTY")
    tr = TrendTracker()
    check("first field: UNKNOWN", tr.update(1.9) == "UNKNOWN")
    check("empty glass is never 'thin': AT_END", tr.update(0.0, empty=True) == "AT_END")
    check("second empty field: STILL_END", tr.update(0.0, empty=True) == "STILL_END")
    check("back inside: FROM_END (not a crossing)", tr.update(1.9) == "FROM_END")
    check("then flat again", tr.update(1.85) == "FLAT")
    check("without the tracker the return would read as CROSSED", classify_trend(0.0, 1.9) == "CROSSED")
    check("fuse: rule MONOLAYER -> level 1", fuse_level(0.2, "MONOLAYER") == 1.0)
    check("fuse: rule TOO_THICK forces thick side", fuse_level(1.1, "TOO_THICK") >= 1.5)
    check("fuse: rule TOO_THIN does not overwrite a thick model verdict", fuse_level(2.0, "TOO_THIN") == 2.0)
    check("fuse: rule TOO_THIN keeps a model monolayer reading near the band", abs(fuse_level(1.0, "TOO_THIN") - 1.0) < 1e-9)
    check("fuse: rule UNCERTAIN clips the extremes", fuse_level(2.0, "UNCERTAIN") == 1.4)
    check("fuse: no rule -> model level", fuse_level(0.3, None) == 0.3)
    check("judge: no move", judge_move("RIGHT", "NONE") == "no_move")
    check("judge: ok", judge_move("RIGHT", "RIGHT") == "ok")
    check("judge: opposite", judge_move("RIGHT", "LEFT") == "opposite")
    check("judge: wrong axis", judge_move("RIGHT", "UP") == "wrong_axis")
    check("Move.dir", (Move(500, 40).dir, Move(20, 500).dir, Move(-500, 0).dir, Move(0, -400).dir,
                       Move(10, 5).dir) == ("RIGHT", "UP", "LEFT", "DOWN", "NONE"))


def test_search_normal():
    print("[search: normal slide, thick on the left]")
    nav = Navigator(hand_policy())
    g = nav.on_field(ev(2.0))
    check("first field thick -> MOVE RIGHT", g.action == "RIGHT" and g.tone == "info")
    g = nav.on_field(ev(1.17, dx=500))
    check("moved right, thinner -> keep RIGHT (TOWARD)", g.action == "RIGHT" and g.trend == "TOWARD")
    check("compliance acknowledged", g.compliance == "ok" and "Good" in g.note)
    g = nav.on_field(ev(1.38, dx=500))
    check("still thick, flat -> keep going RIGHT", g.action == "RIGHT" and g.trend == "FLAT")
    g = nav.on_field(ev(1.38, dx=0, dy=-450))
    check("operator moved DOWN -> told not to move up/down, go RIGHT",
          g.action == "RIGHT" and g.compliance == "wrong_axis" and "Do NOT move" in g.note
          and g.tone == "error")
    g = nav.on_field(ev(1.38, dx=-480))
    check("operator moved LEFT (opposite) -> instruction repeated: go RIGHT",
          g.action == "RIGHT" and g.compliance == "opposite" and "asked RIGHT" in g.note)
    g = nav.on_field(ev(1.38, dx=8))
    check("operator did not move -> 'YOU HAVE NOT MOVED'", g.compliance == "no_move" and "NOT MOVED" in g.headline)
    g = nav.on_field(ev(1.1, dx=520))
    check("model says MONO without rule -> NOT CONFIRMED small step",
          g.cls == "MONO" and "NOT CONFIRMED" in g.headline)
    g = nav.on_field(ev(1.05, dx=200, rule=rule("UNCERTAIN", 734)))
    check("rule UNCERTAIN does not confirm", nav.mode == "SEARCH" and "NOT CONFIRMED" in g.headline)
    g = nav.on_field(ev(1.05, dx=120, rule=rule("TOO_THIN", 640)))
    check("rule TOO_THIN does not confirm", nav.mode == "SEARCH" and "NOT CONFIRMED" in g.headline)
    g = nav.on_field(ev(1.3, dx=120, rule=rule("TOO_THICK", 1100)))
    check("rule TOO_THICK overrides a monolayer reading -> treated as thick",
          nav.mode == "SEARCH" and g.level >= 1.5 and g.action in ("RIGHT", "LEFT"))
    g = nav.on_field(ev(1.0, dx=120, rule=rule("MONOLAYER", 912)))
    check("rule MONOLAYER confirms -> MAPPING", nav.mode == "MAPPING" and g.confirmed and g.tone == "ok")
    check("mapping suggests a move", g.action in ACTIONS and "MONOLAYER" in g.headline)
    check("rule note shows the count", "912 RBCs" in g.detail)


def test_search_reversed():
    print("[search: reversed slide, thick on the right]")
    nav = Navigator(hand_policy())
    g = nav.on_field(ev(1.19))
    check("first field thick (near the band) -> MOVE RIGHT", g.action == "RIGHT")
    g = nav.on_field(ev(2.0, dx=500))
    check("moved RIGHT and got THICKER -> turn around, MOVE LEFT",
          g.action == "LEFT" and g.trend == "AWAY" and "other way round" in g.detail)
    g = nav.on_field(ev(0.2, dx=-520))
    check("overshot into thin -> turn back RIGHT", g.action == "RIGHT" and g.trend == "CROSSED")
    g = nav.on_field(ev(1.0, dx=150, rule=rule("MONOLAYER", 880)))
    check("monolayer found on a reversed slide", nav.mode == "MAPPING" and g.confirmed)
    nav = Navigator(hand_policy())
    nav.on_field(ev(2.0))
    g = nav.on_field(ev(1.17, dx=-520))
    check("moving LEFT gets thinner -> keep LEFT", g.action == "LEFT" and g.trend == "TOWARD")

    print("[search: starting on the thin side]")
    nav = Navigator(hand_policy())
    g = nav.on_field(ev(0.81))
    check("first field thin -> MOVE LEFT", g.action == "LEFT")
    g = nav.on_field(ev(0.0, dx=-500))
    check("moved LEFT, sparser -> reversed: go RIGHT", g.action == "RIGHT" and g.trend == "AWAY")


def test_end_of_smear():
    print("[end of the smear: empty glass is not 'thin']")
    nav = Navigator(hand_policy())
    # reversed slide: thin zone on the LEFT, the policy says "thin -> LEFT", the
    # operator obeys and walks off the tail of the smear ...
    check("thin start -> MOVE LEFT", nav.on_field(ev(0.2)).action == "LEFT")
    check("still thin -> keep LEFT", nav.on_field(ev(0.15, dx=-500)).action == "LEFT")
    g = nav.on_field(ev(0.0, dx=-500, empty=True))
    check("empty glass after moving LEFT -> END OF SMEAR, turn around MOVE RIGHT",
          g.action == "RIGHT" and "END OF SMEAR" in g.headline and "NO CELLS" in g.headline
          and g.cls == "EMPTY" and g.trend == "AT_END" and g.tone == "warn"
          and g.compliance == "ok")
    g = nav.on_field(ev(0.0, dx=300, empty=True))
    check("still empty after turning -> keep going RIGHT (no ping-pong)",
          g.action == "RIGHT" and g.trend == "STILL_END")
    g = nav.on_field(ev(0.15, dx=500))
    check("back inside the smear -> keep going RIGHT, not 'crossed'",
          g.action == "RIGHT" and g.trend == "FROM_END" and "Back inside" in g.detail)
    g = nav.on_field(ev(0.98, dx=500))
    check("then normally: getting denser -> keep RIGHT", g.action == "RIGHT" and g.trend == "TOWARD")
    # the same end reached by DISOBEYING ("I asked RIGHT") is an error, not a warning
    nav = Navigator(hand_policy())
    nav.on_field(ev(1.9))                                 # -> MOVE RIGHT
    nav.on_field(ev(1.95, dx=-500))                       # operator went LEFT (flat: plan repeated)
    g = nav.on_field(ev(0.0, dx=-500, empty=True))
    check("end of smear reached against the instruction -> turn around + error tone",
          g.action == "RIGHT" and "END OF SMEAR" in g.headline and g.tone == "error")
    nav = Navigator(hand_policy())
    g = nav.on_field(ev(0.0, empty=True))
    check("first field already empty -> move to find the smear",
          g.action == "RIGHT" and "NO CELLS" in g.headline and g.cls == "EMPTY")
    g = nav.on_field(ev(0.0, dx=100, empty=True, rule=rule("TOO_THIN", 0)))
    check("empty frame + rule with 0 RBCs -> still the empty state", g.cls == "EMPTY" and g.action == "RIGHT")


def test_glitch():
    print("[monolayer glitch does not fool the trend]")
    nav = Navigator(hand_policy())
    nav.on_field(ev(1.9))
    nav.on_field(ev(1.95, dx=500))                        # saturated plateau: flat
    g = nav.on_field(ev(1.02, dx=500))                    # false MONO reading (clump misread)
    check("glitch reading itself: not confirmed", g.mode == "SEARCH")
    g = nav.on_field(ev(1.6, dx=500))                     # truth: still thick
    check("trend after the glitch uses the last non-monolayer reference -> no fake AWAY, keep RIGHT",
          g.trend != "AWAY" and g.action == "RIGHT")
    check("without the glitch skip this would have read as AWAY (1.02 -> 1.9)",
          classify_trend(1.02, 1.9) == "AWAY")


def test_plateau_turn():
    print("[long unchanging plateau: turn around once (safety net)]")
    nav = Navigator(hand_policy(), give_up_after=3)
    nav.on_field(ev(1.95))
    nav.on_field(ev(1.9, dx=500))
    g = nav.on_field(ev(1.92, dx=500))
    check("2 flat fields: still going RIGHT", g.action == "RIGHT")
    g = nav.on_field(ev(1.9, dx=500))
    check("3rd flat field: NO CHANGE - TURN AROUND: MOVE LEFT",
          g.action == "LEFT" and "NO CHANGE FOR 3 FIELDS" in g.headline and g.tone == "warn")
    g = nav.on_field(ev(1.9, dx=-500))
    g = nav.on_field(ev(1.9, dx=-500))
    g = nav.on_field(ev(1.9, dx=-500))
    check("after the turn the new direction is kept (no ping-pong)", g.action == "LEFT")
    g = nav.on_field(ev(1.09, dx=-500))
    check("an informative trend resets the net: thinner -> keep LEFT", g.action == "LEFT" and g.trend == "TOWARD")
    nav = Navigator(hand_policy())                       # default 12
    nav.on_field(ev(1.95))
    for _ in range(5):
        g = nav.on_field(ev(1.9, dx=500))
    check("default threshold 12: 5 flat fields do not trigger a turn", g.action == "RIGHT")
    nav = Navigator(hand_policy(), give_up_after=0)
    nav.on_field(ev(1.95))
    for _ in range(20):
        g = nav.on_field(ev(1.9, dx=500))
    check("give_up_after=0 disables the net (pure policy)", g.action == "RIGHT")


def test_search_safety_nets():
    print("[search safety nets]")
    nav = Navigator(VerticalPolicy())
    g = nav.on_field(ev(2.0))
    check("a policy that answers UP is never shown up/down: -> RIGHT", g.action == "RIGHT" and not g.policy_used)
    g = nav.on_field(ev(1.17, dx=500))
    check("... thinning -> RIGHT", g.action == "RIGHT" and g.trend == "TOWARD")
    nav = Navigator(VerticalPolicy())
    g = nav.on_field(ev(0.2))
    check("... and for a thin field -> LEFT", g.action == "LEFT" and not g.policy_used)
    g = Navigator(VerticalPolicy()).on_field(ev(0.0, dx=-500, empty=True))
    check("... and at the end of the smear -> back (RIGHT)", g.action == "RIGHT")
    nav = Navigator(hand_policy())
    e = ev(1.9, dx=-500)
    e.move_reliable = False                 # stage crossed featureless glass: move not measurable
    nav.on_field(ev(1.9))
    g = nav.on_field(e)
    check("unmeasurable move: the instruction that was given is presumed (RIGHT -> 'not moved' is NOT shown)",
          g.compliance == "ok" and g.action == "RIGHT" and "NOT MOVED" not in g.headline)
    nav = Navigator(hand_policy(), band_axis="vertical")
    g = nav.on_field(ev(2.0))
    check("vertical smear: policy RIGHT is shown as DOWN", g.action == "DOWN")
    g = nav.on_field(ev(1.17, dy=-500))
    check("vertical smear: operator moving DOWN is 'toward' -> keep DOWN",
          g.action == "DOWN" and g.trend == "TOWARD" and g.compliance == "ok")
    g = nav.on_field(ev(1.99, dy=-500))
    check("vertical smear: getting thicker downwards -> turn around, MOVE UP",
          g.action == "UP" and g.trend == "AWAY")
    g = nav.on_field(ev(0.0, dy=-500, empty=True))
    check("vertical smear: end of smear -> UP", g.action == "UP" and "END OF SMEAR" in g.headline)


def test_mapping():
    print("[mapping phase]")
    nav = Navigator(hand_policy())
    nav.on_field(ev(1.9))
    nav.on_field(ev(1.5, dx=500))
    g = nav.on_field(ev(1.0, dx=500, rule=rule("MONOLAYER", 900), x=1000))
    d0 = g.action
    vec = DIRV[d0]
    pos = (1000 + vec[0], vec[1])
    g = nav.on_field(ev(1.0, dx=vec[0], dy=vec[1], rule=rule("MONOLAYER", 950), x=pos[0], y=pos[1]))
    check("second monolayer frame confirmed, keeps exploring", g.confirmed and g.action in ACTIONS)
    d1 = g.action
    vec2 = DIRV[d1]
    pos2 = (pos[0] + vec2[0], pos[1] + vec2[1])
    g = nav.on_field(ev(1.9, dx=vec2[0], dy=vec2[1], x=pos2[0], y=pos2[1]))     # stepped out
    check("stepped out of the monolayer -> told to go back the same way",
          not g.confirmed and g.action == BACK[d1] and "LEFT THE MONOLAYER" in g.headline
          and g.tone == "warn")
    g = nav.on_field(ev(1.0, dx=-vec2[0], dy=-vec2[1], rule=rule("MONOLAYER", 920), x=pos[0], y=pos[1]))
    check("back inside: the direction that led out is not suggested again", g.confirmed and g.action != d1)
    e = ev(1.0, dx=150, rule=rule("MONOLAYER", 930), x=pos[0], y=pos[1],
           neighbor={d: 1.0 for d in ACTIONS})
    g = nav.on_field(e)
    check("all neighbours already mapped -> 'MONOLAYER REGION MAPPED'", g.action is None and "MAPPED" in g.headline)
    nav2 = Navigator(hand_policy())
    nav2.on_field(ev(1.9))
    nav2.on_field(ev(1.0, rule=rule("MONOLAYER", 900)))
    g = nav2.on_field(ev(1.0, dx=500, rule=rule("MONOLAYER", 900), neighbor={"RIGHT": 1.0, "UP": 1.0}))
    check("already-mapped neighbour directions are skipped", g.action not in ("RIGHT", "UP"))
    asked = g.action
    perpendicular = {"RIGHT": "UP", "LEFT": "UP", "UP": "RIGHT", "DOWN": "RIGHT"}[asked]
    vecp = DIRV[perpendicular]
    g = nav2.on_field(ev(1.0, dx=vecp[0], dy=vecp[1], rule=rule("MONOLAYER", 900)))
    check("mapping also flags a wrong-axis move", g.compliance == "wrong_axis" and "Do NOT" in g.note)

    print("[mapping: walking away from the monolayer]")
    nav3 = Navigator(hand_policy())
    nav3.on_field(ev(1.9))
    nav3.on_field(ev(1.0, dx=500, rule=rule("MONOLAYER", 900)))
    check("in mapping mode", nav3.mode == "MAPPING")
    g = nav3.on_field(ev(1.6, dx=500))
    check("1st field outside: go back", nav3.mode == "MAPPING" and g.action == "LEFT")
    nav3.on_field(ev(1.9, dx=500))
    nav3.on_field(ev(1.9, dx=500))
    g = nav3.on_field(ev(1.9, dx=500))
    check("4th field outside: monolayer lost -> searching again",
          nav3.mode == "SEARCH" and "Monolayer lost" in g.note and g.action in ("RIGHT", "LEFT"))


def test_motion_feedback():
    print("[live feedback while moving]  (operator frame: x right, y up)")
    nav = Navigator(hand_policy())
    check("nothing to say before the first instruction", nav.on_motion(40, 0) == ("", ""))
    nav.on_field(ev(1.9))                                  # -> MOVE RIGHT
    check("moving right: keep going", nav.on_motion(40, 3)[0].startswith("KEEP MOVING RIGHT"))
    check("moving left: wrong way", nav.on_motion(-40, 2)[1] == "error"
          and "WRONG WAY" in nav.on_motion(-40, 2)[0])
    check("moving up: do not move up", nav.on_motion(2, 40)[1] == "error" and "UP" in nav.on_motion(2, 40)[0])
    check("standing still: silent", nav.on_motion(1, 0) == ("", ""))


def test_scanmap():
    print("[scan map: adjacent monolayer frames merge into ONE block]")
    sm = ScanMapLite()
    sm.add(0, 0, 800, 448, "MONO", "MONOLAYER", True)
    sm.add(500, 20, 800, 448, "MONO", "MONOLAYER", True)       # overlaps the first
    check("2 overlapping monolayer frames -> 1 merged block", len(sm.blocks()) == 1)
    b = sm.blocks()[0]
    check("the block spans both frames", b[2] - b[0] >= 1290 and b[3] - b[1] >= 460)
    sm.add(5000, 0, 800, 448, "MONO", "MONOLAYER", True)       # far away
    check("a distant monolayer frame is its own block", len(sm.blocks()) == 2)
    sm.add(900, 0, 800, 448, "THICK", "", False)
    check("non-monolayer frames never join a block", len(sm.blocks()) == 2)
    cov = sm.coverage_fraction((100, -100, 700, 200))
    check("coverage fraction of mapped monolayer ~1", cov > 0.98)
    check("partly covered rectangle < 1", 0.7 < sm.coverage_fraction((100, -100, 700, 340)) < 0.9)
    check("coverage far away = 0", sm.coverage_fraction((6000, 0, 6800, 448)) == 0.0)
    s = sm.summary()
    check("summary counts", s["fields"] == 4 and s["confirmed_monolayer"] == 3 and s["blocks"] == 2)
    sm.reset()
    check("reset empties the map", sm.count() == 0 and sm.blocks() == [])


def test_bounce_breaker():
    print("[thick <-> 'thin' bounce: no monolayer in between]")
    nav = Navigator(hand_policy())
    check("thick start -> MOVE RIGHT", nav.on_field(ev(1.6)).action == "RIGHT")
    g = nav.on_field(ev(0.3, dx=500))                 # obeyed; the field reads thin
    check("crossed thick -> thin: turn back with a small step (normal rule)",
          g.action == "LEFT" and g.trend == "CROSSED" and "SMALL STEP" in g.step and g.net == "")
    check("... still thin -> keep LEFT", nav.on_field(ev(0.25, dx=-200)).action == "LEFT")
    g = nav.on_field(ev(1.7, dx=-500))                # back on thick: there was no monolayer in between
    check("second crossing -> NO MONOLAYER BETWEEN: keep the FIRST direction (RIGHT)",
          g.action == "RIGHT" and g.trend == "CROSSED" and "NO MONOLAYER BETWEEN" in g.headline
          and g.net == "bounce breaker" and not g.policy_used)
    g = nav.on_field(ev(0.3, dx=600))                 # passes the field that read thin
    check("committed: the 'thin' field no longer turns the operator around",
          g.action == "RIGHT" and g.net == "bounce breaker")
    g = nav.on_field(ev(1.7, dx=600))
    check("... nor the thick field after it", g.action == "RIGHT" and g.net == "bounce breaker")
    g = nav.on_field(ev(2.6, dx=600))                 # clearly thicker: a real trend
    check("a real AWAY trend ends the commitment -> turn LEFT (normal rule)",
          g.action == "LEFT" and g.trend == "AWAY" and g.net == "")

    nav = Navigator(hand_policy(), break_after=3)
    nav.on_field(ev(1.6))
    nav.on_field(ev(0.3, dx=500))
    nav.on_field(ev(0.25, dx=-200))
    g = nav.on_field(ev(1.7, dx=-500))
    check("breaker armed (3 fields)", g.net == "bounce breaker")
    g = nav.on_field(ev(0.3, dx=600))
    g = nav.on_field(ev(1.7, dx=600))
    check("... fields 2 and 3 of the commitment", g.action == "RIGHT" and g.net == "bounce breaker")
    g = nav.on_field(ev(0.3, dx=600))                 # 4th field: the commitment has ended
    check("after the commitment the normal crossing rule applies again",
          g.action == "LEFT" and g.net == "")
    nav = Navigator(hand_policy(), break_after=0)
    nav.on_field(ev(1.6))
    nav.on_field(ev(0.3, dx=500))
    nav.on_field(ev(0.25, dx=-200))
    g = nav.on_field(ev(1.7, dx=-500))
    check("break_after=0 disables the breaker", g.net == "")

    print("[what the breaker must NOT do]")
    nav = Navigator(hand_policy())
    nav.on_field(ev(1.6))
    nav.on_field(ev(0.3, dx=500))                     # crossing ...
    g = nav.on_field(ev(0.98, dx=-200, rule=rule("UNCERTAIN", 700)))   # ... then ONE monolayer-range field
    check("one monolayer-range field the rule does not confirm: NOT CONFIRMED, small step",
          "NOT CONFIRMED" in g.headline and g.net == "")
    g = nav.on_field(ev(1.7, dx=-500))                # straight back on thick
    check("a single unconfirmed monolayer-range reading is not a monolayer: the breaker still fires",
          g.net == "bounce breaker" and "NO MONOLAYER BETWEEN" in g.headline)
    nav = Navigator(hand_policy())
    nav.on_field(ev(1.6))
    nav.on_field(ev(0.3, dx=500))
    nav.on_field(ev(0.98, dx=-200, rule=rule("UNCERTAIN", 700)))      # monolayer-range field 1 ...
    g = nav.on_field(ev(1.0, dx=-100, rule=rule("TOO_THIN", 640)))    # ... and field 2: a candidate band
    check("two monolayer-range fields in a row", g.cls == "MONO" and "NOT CONFIRMED" in g.headline)
    g = nav.on_field(ev(1.7, dx=-500))
    check("... are real evidence: no breaker, normal crossing rule", g.action == "RIGHT" and g.net == "")

    print("[start right at the edge of the band: RBC count just under the gate]")
    nav = Navigator(hand_policy())
    g = nav.on_field(ev(0.5, rule=rule("UNCERTAIN", 705)))            # 705 RBCs, gate is 785
    check("not confirmed -> search", g.mode == "SEARCH" and "NOT MOVED" not in g.headline)
    g = nav.on_field(ev(1.0, dx=-437, rule=rule("UNCERTAIN", 554)))   # a step away: fewer cells
    check("the RBC count decides here, not the crossing rule: back towards the band (RIGHT)",
          g.action == "RIGHT" and g.net == "RBC count falling")
    nav.on_field(ev(1.9, dx=-233, rule=rule("UNCERTAIN", 369)))       # the operator goes on anyway: thick tile
    g = nav.on_field(ev(0.64, dx=243, rule=rule("UNCERTAIN", 648)))   # back: a band field that reads as a crossing
    check("count rising -> keep going RIGHT (no 'you overshot', no bounce)",
          g.trend == "CROSSED" and g.action == "RIGHT" and g.net == "RBC count rising")
    nav = Navigator(hand_policy())
    nav.on_field(ev(1.6))
    nav.on_field(ev(0.3, dx=500))                                     # crossing ...
    nav.on_field(ev(0.5, dx=-200, rule=rule("UNCERTAIN", 600)))      # ... then a band-like field
    g = nav.on_field(ev(0.64, dx=-200, rule=rule("UNCERTAIN", 605))) # ... and a second one (same count)
    check("two fields with a count near the gate mean 'monolayer nearby': no bounce breaker", g.net == "")
    g = nav.on_field(ev(1.7, dx=-500))
    check("... and a crossing after them follows the normal rule",
          g.trend == "CROSSED" and g.net == "" and g.action == "RIGHT")
    nav = Navigator(hand_policy())
    nav.on_field(ev(0.3, rule=rule("TOO_THIN", 322)))                 # edge of the smear: few cells
    check("a low rule count is not 'monolayer nearby'", nav.band_run == 0)
    nav = Navigator(hand_policy())
    nav.on_field(ev(1.6))
    g = nav.on_field(ev(0.3, dx=-500))                # operator went LEFT against the instruction
    check("a crossing caused by a disobedient move: normal rule (go back RIGHT)",
          g.action == "RIGHT" and g.trend == "CROSSED" and g.compliance == "opposite")
    g = nav.on_field(ev(1.7, dx=500))                 # obeyed, back on thick
    check("it does not count as a bounce: normal rule, no safety net", g.action == "LEFT" and g.net == "")
    nav = Navigator(hand_policy())
    nav.on_field(ev(1.6))
    nav.on_field(ev(0.0, dx=500))                     # crossing ...
    g = nav.on_field(ev(0.84, dx=-200))               # ... then a real density trend (denser than before)
    check("a real TOWARD trend between the crossings", g.trend == "TOWARD" and g.action == "LEFT")
    g = nav.on_field(ev(2.4, dx=-500))
    check("... breaks the bounce sequence: no breaker when thick follows",
          g.trend == "AWAY" and g.action == "RIGHT" and g.net == "")


def test_after_end():
    print("[behind the end of the smear: the turn-around direction is kept]")
    nav = Navigator(hand_policy())
    nav.on_field(ev(1.6))                             # thick -> MOVE RIGHT
    g = nav.on_field(ev(0.0, dx=500, empty=True))     # walked off the end of the smear
    check("end of smear -> TURN AROUND, MOVE LEFT", g.action == "LEFT" and g.trend == "AT_END")
    g = nav.on_field(ev(0.3, dx=-500))                # first field back: cells again, reads thin
    check("first field back inside -> keep LEFT (FROM_END)",
          g.action == "LEFT" and g.trend == "FROM_END" and g.net == "")
    g = nav.on_field(ev(1.7, dx=-500))                # next field is thick: reads as a crossing
    check("a crossing right behind the end does NOT turn the operator around",
          g.action == "LEFT" and g.trend == "CROSSED" and "KEEP MOVING LEFT" in g.headline
          and g.net == "after the smear end" and not g.policy_used)
    g = nav.on_field(ev(1.7, dx=-500))
    check("then the normal logic again: flat -> keep LEFT, no net", g.action == "LEFT" and g.net == "")
    g = nav.on_field(ev(2.9, dx=-500))
    check("a real trend still wins: got thicker -> turn RIGHT", g.action == "RIGHT" and g.trend == "AWAY")

    nav = Navigator(hand_policy())
    nav.on_field(ev(0.2))                             # thin -> LEFT
    nav.on_field(ev(0.0, dx=-500, empty=True))        # end -> RIGHT
    g = nav.on_field(ev(0.3, dx=500))                 # FROM_END -> RIGHT
    check("(thin edge field behind the end: keep RIGHT)", g.action == "RIGHT")
    g = nav.on_field(ev(1.7, dx=500))                 # crossing tolerated -> RIGHT
    check("(crossing behind the end: still RIGHT)", g.action == "RIGHT" and g.net == "after the smear end")
    g = nav.on_field(ev(1.75, dx=500))                # flat -> RIGHT (3rd field behind the end)
    check("(3rd field behind the end)", g.action == "RIGHT" and g.net == "")
    g = nav.on_field(ev(1.1, dx=500))                 # monolayer range: a candidate band ...
    check("(a monolayer-range field)", g.cls == "MONO" and g.net == "")
    g = nav.on_field(ev(1.0, dx=100))                 # ... two in a row break the crossing chain
    check("(a second monolayer-range field)", g.cls == "MONO" and g.net == "")
    g = nav.on_field(ev(0.3, dx=500))                 # crossing after the protection has ended
    check("three fields behind the end are protected, then the normal crossing rule again",
          g.action == "LEFT" and g.net == "")
    nav = Navigator(hand_policy())
    nav.on_field(ev(0.2))
    nav.on_field(ev(0.0, dx=-500, empty=True))        # end -> RIGHT
    g = nav.on_field(ev(1.7, dx=500))                 # straight back into thick: FROM_END (no crossing)
    check("straight back into thick: FROM_END keeps RIGHT anyway", g.action == "RIGHT" and g.net == "")


def test_count_gradient():
    print("[near the monolayer: follow the rule's RBC count]")
    nav = Navigator(hand_policy())
    g = nav.on_field(ev(0.5, rule=rule("UNCERTAIN", 705)))              # first field: no earlier count
    check("first field: the policy decides (no count to compare)", g.net == "" and g.action == "LEFT")
    g = nav.on_field(ev(1.0, dx=-437, rule=rule("UNCERTAIN", 554)))     # fewer cells than before
    check("count falling (705 -> 554): turn around, SMALL STEP RIGHT",
          g.action == "RIGHT" and g.net == "RBC count falling" and "SMALL STEP" in g.step
          and "554" in g.headline and not g.policy_used)
    g = nav.on_field(ev(0.8, dx=224, rule=rule("UNCERTAIN", 700)))      # more cells again
    check("count rising (554 -> 700): keep going RIGHT",
          g.action == "RIGHT" and g.net == "RBC count rising")
    g = nav.on_field(ev(0.8, dx=224, rule=rule("UNCERTAIN", 712)))      # about the same (+2 %)
    check("count unchanged within 3 %: the policy decides again", g.net == "" and g.action == "RIGHT")
    g = nav.on_field(ev(0.9, dx=224, rule=rule("MONOLAYER", 905)))
    check("count inside the gate -> confirmed", nav.mode == "MAPPING" and g.confirmed)
    nav = Navigator(hand_policy())
    nav.on_field(ev(1.9, rule=rule("UNCERTAIN", 420)))                  # below the near-band threshold
    g = nav.on_field(ev(1.9, dx=500, rule=rule("TOO_THICK", 1200)))     # above the gate: dense, not monolayer
    check("a count above the gate is not 'near the monolayer'", g.net == "" and g.level >= 1.5)
    nav = Navigator(hand_policy())
    nav.on_field(ev(1.9))                                               # no rule result on the first field
    g = nav.on_field(ev(0.9, dx=500, rule=rule("UNCERTAIN", 600)))
    check("no earlier count to compare: the policy decides", g.net == "" and "NOT CONFIRMED" in g.headline)
    nav = Navigator(hand_policy())
    nav.on_field(ev(0.6, rule=rule("UNCERTAIN", 600)))
    g = nav.on_field(ev(0.6, dx=0, rule=rule("UNCERTAIN", 610)))        # operator did not move
    check("operator did not move: 'YOU HAVE NOT MOVED'", "NOT MOVED" in g.headline)
    g = nav.on_field(ev(0.6, dx=224, rule=rule("UNCERTAIN", 700)))      # then moves
    check("... compared with the count of the field they stood on (610)",
          g.net == "RBC count rising" and "610" in g.headline)


if __name__ == "__main__":
    test_state()
    test_search_normal()
    test_search_reversed()
    test_end_of_smear()
    test_glitch()
    test_plateau_turn()
    test_bounce_breaker()
    test_after_end()
    test_count_gradient()
    test_search_safety_nets()
    test_mapping()
    test_motion_feedback()
    test_scanmap()
    print("\n" + ("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
    sys.exit(1 if FAILS else 0)
