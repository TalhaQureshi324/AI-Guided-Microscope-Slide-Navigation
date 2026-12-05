# RL navigation policy - training report

Tabular Q-learning, 600000 episodes, 240 states (6 level bins x 5 last moves x 8 trends) x 2 actions (RIGHT / LEFT), gamma 0.95, trend threshold 0.80. Trained in 579 s. The table is left/right-symmetrised (the simulator is mirror-symmetric). Deployed under the rule shield: in AWAY / CROSSED / EMPTY states the operator's gradient rule decides (see rlnav/policy.py).

## Learned policy
```
level      last move trend      | RL action hand rule decided by |   RIGHT    LEFT
EMPTY      NONE      AT_END     | RIGHT     RIGHT     rule       |    0.00    0.00
EMPTY      NONE      STILL_END  | RIGHT     RIGHT     rule       |    0.00    0.00
EMPTY      RIGHT     AT_END     | LEFT      LEFT      rule       |   -8.05   -7.58
EMPTY      RIGHT     STILL_END  | RIGHT     RIGHT     rule       |   -8.56   -8.67
EMPTY      LEFT      AT_END     | RIGHT     RIGHT     rule       |   -7.58   -8.05
EMPTY      LEFT      STILL_END  | LEFT      LEFT      rule       |   -8.67   -8.56
EMPTY      UP        AT_END     | RIGHT     DOWN      rule       |    0.00    0.00
EMPTY      UP        STILL_END  | RIGHT     DOWN      rule       |    0.00    0.00
EMPTY      DOWN      AT_END     | RIGHT     UP        rule       |    0.00    0.00
EMPTY      DOWN      STILL_END  | RIGHT     UP        rule       |    0.00    0.00
THIN_FAR   NONE      UNKNOWN    | LEFT      LEFT      Q-table    |   -1.75   -1.75
THIN_FAR   NONE      TOWARD     | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   NONE      AWAY       | LEFT      LEFT      rule       |    0.00    0.00
THIN_FAR   NONE      FLAT       | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   NONE      CROSSED    | LEFT      LEFT      rule       |    0.00    0.00
THIN_FAR   NONE      AT_END     | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   NONE      STILL_END  | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   NONE      FROM_END   | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   RIGHT     UNKNOWN    | LEFT      RIGHT     Q-table    |   -3.13   -1.52
THIN_FAR   RIGHT     TOWARD     | RIGHT     RIGHT     fallback   |    0.00    0.00
THIN_FAR   RIGHT     AWAY       | LEFT      LEFT      rule       |   -5.21   -1.18
THIN_FAR   RIGHT     FLAT       | RIGHT     RIGHT     Q-table    |   -1.95   -2.39
THIN_FAR   RIGHT     CROSSED    | LEFT      LEFT      rule       |   -7.05    1.42
THIN_FAR   RIGHT     AT_END     | RIGHT     RIGHT     fallback   |    0.00    0.00
THIN_FAR   RIGHT     STILL_END  | RIGHT     RIGHT     fallback   |    0.00    0.00
THIN_FAR   RIGHT     FROM_END   | RIGHT     RIGHT     Q-table    |   -2.36   -5.63
THIN_FAR   LEFT      UNKNOWN    | RIGHT     LEFT      Q-table    |   -1.52   -3.13
THIN_FAR   LEFT      TOWARD     | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   LEFT      AWAY       | RIGHT     RIGHT     rule       |   -1.18   -5.21
THIN_FAR   LEFT      FLAT       | LEFT      LEFT      Q-table    |   -2.39   -1.95
THIN_FAR   LEFT      CROSSED    | RIGHT     RIGHT     rule       |    1.42   -7.05
THIN_FAR   LEFT      AT_END     | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   LEFT      STILL_END  | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   LEFT      FROM_END   | LEFT      LEFT      Q-table    |   -5.63   -2.36
THIN_FAR   UP        UNKNOWN    | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   UP        TOWARD     | LEFT      UP        fallback   |    0.00    0.00
THIN_FAR   UP        AWAY       | LEFT      DOWN      rule       |    0.00    0.00
THIN_FAR   UP        FLAT       | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   UP        CROSSED    | LEFT      DOWN      rule       |    0.00    0.00
THIN_FAR   UP        AT_END     | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   UP        STILL_END  | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   UP        FROM_END   | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   DOWN      UNKNOWN    | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   DOWN      TOWARD     | LEFT      DOWN      fallback   |    0.00    0.00
THIN_FAR   DOWN      AWAY       | LEFT      UP        rule       |    0.00    0.00
THIN_FAR   DOWN      FLAT       | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   DOWN      CROSSED    | LEFT      UP        rule       |    0.00    0.00
THIN_FAR   DOWN      AT_END     | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   DOWN      STILL_END  | LEFT      LEFT      fallback   |    0.00    0.00
THIN_FAR   DOWN      FROM_END   | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  NONE      UNKNOWN    | LEFT      LEFT      Q-table    |    0.66    0.66
THIN_NEAR  NONE      TOWARD     | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  NONE      AWAY       | LEFT      LEFT      rule       |    0.00    0.00
THIN_NEAR  NONE      FLAT       | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  NONE      CROSSED    | LEFT      LEFT      rule       |    0.00    0.00
THIN_NEAR  NONE      AT_END     | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  NONE      STILL_END  | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  NONE      FROM_END   | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  RIGHT     UNKNOWN    | RIGHT     RIGHT     Q-table    |    3.74   -1.25
THIN_NEAR  RIGHT     TOWARD     | RIGHT     RIGHT     Q-table    |    4.67   -2.82
THIN_NEAR  RIGHT     AWAY       | LEFT      LEFT      rule       |    0.00    0.00
THIN_NEAR  RIGHT     FLAT       | RIGHT     RIGHT     Q-table    |    3.88    0.40
THIN_NEAR  RIGHT     CROSSED    | LEFT      LEFT      rule       |    2.24    3.53
THIN_NEAR  RIGHT     AT_END     | RIGHT     RIGHT     fallback   |    0.00    0.00
THIN_NEAR  RIGHT     STILL_END  | RIGHT     RIGHT     fallback   |    0.00    0.00
THIN_NEAR  RIGHT     FROM_END   | RIGHT     RIGHT     Q-table    |   -3.52   -6.25
THIN_NEAR  LEFT      UNKNOWN    | LEFT      LEFT      Q-table    |   -1.25    3.74
THIN_NEAR  LEFT      TOWARD     | LEFT      LEFT      Q-table    |   -2.82    4.67
THIN_NEAR  LEFT      AWAY       | RIGHT     RIGHT     rule       |    0.00    0.00
THIN_NEAR  LEFT      FLAT       | LEFT      LEFT      Q-table    |    0.40    3.88
THIN_NEAR  LEFT      CROSSED    | RIGHT     RIGHT     rule       |    3.53    2.24
THIN_NEAR  LEFT      AT_END     | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  LEFT      STILL_END  | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  LEFT      FROM_END   | LEFT      LEFT      Q-table    |   -6.25   -3.52
THIN_NEAR  UP        UNKNOWN    | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  UP        TOWARD     | LEFT      UP        fallback   |    0.00    0.00
THIN_NEAR  UP        AWAY       | LEFT      DOWN      rule       |    0.00    0.00
THIN_NEAR  UP        FLAT       | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  UP        CROSSED    | LEFT      DOWN      rule       |    0.00    0.00
THIN_NEAR  UP        AT_END     | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  UP        STILL_END  | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  UP        FROM_END   | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  DOWN      UNKNOWN    | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  DOWN      TOWARD     | LEFT      DOWN      fallback   |    0.00    0.00
THIN_NEAR  DOWN      AWAY       | LEFT      UP        rule       |    0.00    0.00
THIN_NEAR  DOWN      FLAT       | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  DOWN      CROSSED    | LEFT      UP        rule       |    0.00    0.00
THIN_NEAR  DOWN      AT_END     | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  DOWN      STILL_END  | LEFT      LEFT      fallback   |    0.00    0.00
THIN_NEAR  DOWN      FROM_END   | LEFT      LEFT      fallback   |    0.00    0.00
MONO       NONE      UNKNOWN    | RIGHT     RIGHT     Q-table    |    1.65    1.65
MONO       NONE      TOWARD     | RIGHT     RIGHT     fallback   |    0.00    0.00
MONO       NONE      FLAT       | RIGHT     RIGHT     fallback   |    0.00    0.00
MONO       NONE      FROM_END   | RIGHT     RIGHT     fallback   |    0.00    0.00
MONO       RIGHT     UNKNOWN    | RIGHT     RIGHT     Q-table    |    5.43   -2.11
MONO       RIGHT     TOWARD     | RIGHT     RIGHT     Q-table    |    2.42   -2.61
MONO       RIGHT     FLAT       | RIGHT     RIGHT     Q-table    |    5.98   -0.34
MONO       RIGHT     FROM_END   | LEFT      RIGHT     Q-table    |   -5.95   -5.67
MONO       LEFT      UNKNOWN    | LEFT      LEFT      Q-table    |   -2.11    5.43
MONO       LEFT      TOWARD     | LEFT      LEFT      Q-table    |   -2.61    2.42
MONO       LEFT      FLAT       | LEFT      LEFT      Q-table    |   -0.34    5.98
MONO       LEFT      FROM_END   | RIGHT     LEFT      Q-table    |   -5.67   -5.95
MONO       UP        UNKNOWN    | RIGHT     UP        fallback   |    0.00    0.00
MONO       UP        TOWARD     | RIGHT     UP        fallback   |    0.00    0.00
MONO       UP        FLAT       | RIGHT     UP        fallback   |    0.00    0.00
MONO       UP        FROM_END   | RIGHT     UP        fallback   |    0.00    0.00
MONO       DOWN      UNKNOWN    | RIGHT     DOWN      fallback   |    0.00    0.00
MONO       DOWN      TOWARD     | RIGHT     DOWN      fallback   |    0.00    0.00
MONO       DOWN      FLAT       | RIGHT     DOWN      fallback   |    0.00    0.00
MONO       DOWN      FROM_END   | RIGHT     DOWN      fallback   |    0.00    0.00
THICK_NEAR NONE      UNKNOWN    | RIGHT     RIGHT     Q-table    |   -2.79   -2.79
THICK_NEAR NONE      TOWARD     | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR NONE      AWAY       | RIGHT     RIGHT     rule       |    0.00    0.00
THICK_NEAR NONE      FLAT       | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR NONE      CROSSED    | RIGHT     RIGHT     rule       |    0.00    0.00
THICK_NEAR NONE      AT_END     | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR NONE      STILL_END  | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR NONE      FROM_END   | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR RIGHT     UNKNOWN    | RIGHT     RIGHT     Q-table    |   -0.72   -4.50
THICK_NEAR RIGHT     TOWARD     | RIGHT     RIGHT     Q-table    |    6.69   -5.25
THICK_NEAR RIGHT     AWAY       | LEFT      LEFT      rule       |    0.00    0.00
THICK_NEAR RIGHT     FLAT       | RIGHT     RIGHT     Q-table    |   -0.48   -3.91
THICK_NEAR RIGHT     CROSSED    | LEFT      LEFT      rule       |    3.25    4.38
THICK_NEAR RIGHT     AT_END     | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR RIGHT     STILL_END  | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR RIGHT     FROM_END   | LEFT      RIGHT     Q-table    |   -4.61   -0.40
THICK_NEAR LEFT      UNKNOWN    | LEFT      LEFT      Q-table    |   -4.50   -0.72
THICK_NEAR LEFT      TOWARD     | LEFT      LEFT      Q-table    |   -5.25    6.69
THICK_NEAR LEFT      AWAY       | RIGHT     RIGHT     rule       |    0.00    0.00
THICK_NEAR LEFT      FLAT       | LEFT      LEFT      Q-table    |   -3.91   -0.48
THICK_NEAR LEFT      CROSSED    | RIGHT     RIGHT     rule       |    4.38    3.25
THICK_NEAR LEFT      AT_END     | LEFT      LEFT      fallback   |    0.00    0.00
THICK_NEAR LEFT      STILL_END  | LEFT      LEFT      fallback   |    0.00    0.00
THICK_NEAR LEFT      FROM_END   | RIGHT     LEFT      Q-table    |   -0.40   -4.61
THICK_NEAR UP        UNKNOWN    | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR UP        TOWARD     | RIGHT     UP        fallback   |    0.00    0.00
THICK_NEAR UP        AWAY       | RIGHT     DOWN      rule       |    0.00    0.00
THICK_NEAR UP        FLAT       | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR UP        CROSSED    | RIGHT     DOWN      rule       |    0.00    0.00
THICK_NEAR UP        AT_END     | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR UP        STILL_END  | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR UP        FROM_END   | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR DOWN      UNKNOWN    | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR DOWN      TOWARD     | RIGHT     DOWN      fallback   |    0.00    0.00
THICK_NEAR DOWN      AWAY       | RIGHT     UP        rule       |    0.00    0.00
THICK_NEAR DOWN      FLAT       | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR DOWN      CROSSED    | RIGHT     UP        rule       |    0.00    0.00
THICK_NEAR DOWN      AT_END     | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR DOWN      STILL_END  | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_NEAR DOWN      FROM_END   | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  NONE      UNKNOWN    | RIGHT     RIGHT     Q-table    |   -6.05   -6.05
THICK_FAR  NONE      TOWARD     | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  NONE      AWAY       | RIGHT     RIGHT     rule       |    0.00    0.00
THICK_FAR  NONE      FLAT       | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  NONE      CROSSED    | RIGHT     RIGHT     rule       |    0.00    0.00
THICK_FAR  NONE      AT_END     | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  NONE      STILL_END  | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  NONE      FROM_END   | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  RIGHT     UNKNOWN    | RIGHT     RIGHT     Q-table    |   -6.65   -6.62
THICK_FAR  RIGHT     TOWARD     | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  RIGHT     AWAY       | LEFT      LEFT      rule       |   -7.16   -9.28
THICK_FAR  RIGHT     FLAT       | RIGHT     RIGHT     Q-table    |   -7.66   -7.67
THICK_FAR  RIGHT     CROSSED    | LEFT      LEFT      rule       |   -3.13   -1.44
THICK_FAR  RIGHT     AT_END     | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  RIGHT     STILL_END  | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  RIGHT     FROM_END   | RIGHT     RIGHT     Q-table    |   -7.63   -7.61
THICK_FAR  LEFT      UNKNOWN    | LEFT      LEFT      Q-table    |   -6.62   -6.65
THICK_FAR  LEFT      TOWARD     | LEFT      LEFT      fallback   |    0.00    0.00
THICK_FAR  LEFT      AWAY       | RIGHT     RIGHT     rule       |   -9.28   -7.16
THICK_FAR  LEFT      FLAT       | LEFT      LEFT      Q-table    |   -7.67   -7.66
THICK_FAR  LEFT      CROSSED    | RIGHT     RIGHT     rule       |   -1.44   -3.13
THICK_FAR  LEFT      AT_END     | LEFT      LEFT      fallback   |    0.00    0.00
THICK_FAR  LEFT      STILL_END  | LEFT      LEFT      fallback   |    0.00    0.00
THICK_FAR  LEFT      FROM_END   | LEFT      LEFT      Q-table    |   -7.61   -7.63
THICK_FAR  UP        UNKNOWN    | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  UP        TOWARD     | RIGHT     UP        fallback   |    0.00    0.00
THICK_FAR  UP        AWAY       | RIGHT     DOWN      rule       |    0.00    0.00
THICK_FAR  UP        FLAT       | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  UP        CROSSED    | RIGHT     DOWN      rule       |    0.00    0.00
THICK_FAR  UP        AT_END     | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  UP        STILL_END  | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  UP        FROM_END   | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  DOWN      UNKNOWN    | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  DOWN      TOWARD     | RIGHT     DOWN      fallback   |    0.00    0.00
THICK_FAR  DOWN      AWAY       | RIGHT     UP        rule       |    0.00    0.00
THICK_FAR  DOWN      FLAT       | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  DOWN      CROSSED    | RIGHT     UP        rule       |    0.00    0.00
THICK_FAR  DOWN      AT_END     | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  DOWN      STILL_END  | RIGHT     RIGHT     fallback   |    0.00    0.00
THICK_FAR  DOWN      FROM_END   | RIGHT     RIGHT     fallback   |    0.00    0.00
decided by the operator's rule (shield): 50 rows; the learned table agrees with the hand-written gradient rule on 32/36 informative states it decides itself
```

## Sanity checks
- PASS: first field is THICK, no history -> MOVE RIGHT
- PASS: first field is THIN, no history -> MOVE LEFT
- PASS: THICK, moved RIGHT, getting thinner -> keep RIGHT
- PASS: THICK, moved RIGHT, getting THICKER (reversed slide) -> GO LEFT
- PASS: THIN, moved LEFT, getting sparser (reversed slide) -> GO RIGHT
- PASS: THICK, moved LEFT, getting thinner -> keep LEFT
- PASS: overshot: was THICK, now THIN after moving RIGHT -> GO LEFT
- PASS: THICK, still THICK (flat) after moving RIGHT -> keep RIGHT
- PASS: THICK, still THICK (flat) after moving LEFT (reversed slide) -> keep LEFT
- PASS: end of the smear: empty glass after moving RIGHT -> TURN AROUND, GO LEFT
- PASS: still empty after turning around -> keep going LEFT
- PASS: back inside the smear after the end -> keep going LEFT
- PASS: THICK but operator moved UP (wrong way) -> answer is horizontal, never UP
- PASS: THIN but operator moved UP (wrong way) -> answer is horizontal, never UP
- PASS: THICK but operator moved DOWN (wrong way) -> answer is horizontal, never DOWN
- PASS: THIN but operator moved DOWN (wrong way) -> answer is horizontal, never DOWN
- PASS: every state the agent answers with a move ALONG the smear

## Evaluation - 6000 fresh simulated slides per policy
| policy | success (all) | mean steps to success | success normal slide | success REVERSED slide | false monolayer confirmations |
|---|---|---|---|---|---|
| RL agent (Q-learning) | 98.1% | 12.98 | 99.0% | 97.2% | 0.7% |
| same Q-table WITHOUT the rule shield | 98.1% | 13.01 | 99.1% | 97.2% | 0.7% |
| hand-written gradient rule | 97.8% | 13.00 | 99.1% | 96.6% | 0.6% |
| naive fixed rule (thick->right, thin->left) | 50.2% | 5.37 | 99.5% | 0.5% | 1.0% |
| random policy | 57.8% | 17.93 | 57.8% | 57.8% | 0.9% |

## Stress tests (success rate)

| condition | RL agent | hand-written gradient rule | naive fixed rule |
|---|---|---|---|
| noisier level estimates | 97.1% (14.81 steps) | 96.5% | 50.0% |
| less discriminative classifier | 98.8% (12.41 steps) | 97.6% | 49.4% |
| narrow band + big steps (overshoot-prone) | 98.8% (9.83 steps) | 98.8% | 50.0% |
| rule confirms only 70% of true monolayers | 97.9% (13.29 steps) | 97.8% | 50.2% |
| empty glass often missed (70%) | 97.0% (13.29 steps) | 96.5% | 49.9% |
| long thick zone, far start | 95.7% (16.74 steps) | 94.9% | 49.6% |
