# RL model - real-time navigation to the monolayer (standalone folder)

A separate application that watches the **live camera**, classifies every field you stop on as
**THICK / MONOLAYER / THIN**, tells you clearly **which way to move the stage** until the monolayer is
reached, confirms the monolayer with the project's **own hard-coded rule**, and then grows a
**merged monolayer block** on a scan map.

**The existing project was not modified.** Everything lives in this folder. The pieces of the main
project that are needed (Cellpose segmenter, fast screen, field features, classification rule,
pose tracker, motion estimation, scan-map helper, overlays) were **copied byte for byte** into
`project_copy/` and are imported from there, so the rule that confirms a monolayer here is exactly
the rule of the main app (`configs/live.yaml`: Cellpose RBC count 785..1015 = 800..1000 +/- 15).

---

## 1. Run it

```
conda activate cellpose_env
cd "C:\AI-Guided Microscope Slide Navigation"

python "RL model/live_app.py"                                      # camera 0 + window
python "RL model/live_app.py" --source "camera:0?backend=msmf"     # if the camera does not open
python "RL model/live_app.py" --no-check                           # skip the direction check

python "RL model/live_app.py" --source strip                       # virtual microscope, no hardware
python "RL model/live_app.py" --source strip:reversed              # reversed slide (thin | mono | thick)
python "RL model/live_app.py" --headless --seconds 120 --source strip   # automated test run
```

The labelled dataset is **not in the repository**: extract `rl_dataset.zip` into
`RL model/data/rl_dataset/` (100 images) before using `--source strip` or retraining. The camera
mode works without it.

| key | action |
|---|---|
| **R** | reset the scan (new slide) |
| **D** | start / skip the **direction check** |
| **X**, **Y** | flip left/right, up/down if an instruction points the wrong way |
| **P** | show the model's read-out while you are moving |
| **C** | run the hard-coded rule on **every** field (slower) |
| **SPACE** | pause the analysis |
| **ESC** | quit |

The "simulate a capture problem" box lets you darken, blur, add noise, uneven light, etc. to the
live image to see that the verdict does not change.

### The direction check (do this once on the real microscope)
With a camera the app starts with a short check: turn the knob **RIGHT** half a screen, stop, then
**UP** half a screen, stop. The app measures how the image content moves and fixes which knob
direction is "right" and "up" for your stage. The defaults are the standard optics convention, but
**verify it**: if the first instruction points the wrong way, press X (or D to redo the check).

---

## 2. What you will see

A banner at the top always states **one instruction**, why, and how far to move:

| situation | banner |
|---|---|
| stopped on a thick field | `MOVE RIGHT ->`  "Thick region. The monolayer lies towards the thin side - normally to the RIGHT." |
| stopped on a thin field | `MOVE LEFT <-` |
| it got thicker moving right (slide is reversed) | `MOVE LEFT <-`  "It got THICKER moving right - this slide is the other way round." |
| you overshot into thin | `MOVE LEFT <-`  "You overshot: from thick straight into thin." |
| the model says monolayer | `HOLD STILL - CHECKING FOR MONOLAYER` while the hard-coded rule runs |
| rule confirms it | `MONOLAYER - MOVE UP ^` (green) and the frames merge into one block on the map |
| rule does not confirm | `NOT CONFIRMED - SMALL STEP RIGHT ->` (with the rule's answer and RBC count) |
| you reached the end of the smear | `END OF SMEAR - NO CELLS: TURN AROUND, MOVE LEFT <-` |
| first fields behind the end read as a crossing | `PAST THE EDGE - KEEP MOVING LEFT <-` |
| the rule's RBC count is just under the gate and rising / falling | `NOT CONFIRMED - RBC COUNT RISING (648 → 754) - SMALL STEP RIGHT ->` |
| thick and "thin" alternate with no monolayer between | `NO MONOLAYER BETWEEN - KEEP MOVING RIGHT ->` |
| long plateau with no change | `NO CHANGE FOR 12 FIELDS - TURN AROUND: MOVE LEFT <-` (once) |

**If you move another way than asked** you are told, both live while turning the knob
(`DO NOT MOVE UP ^ - go RIGHT ->`, `WRONG WAY - you are moving LEFT <-, I asked RIGHT ->`) and again
on the next field (`YOU HAVE NOT MOVED - MOVE RIGHT ->`, or "You moved UP but I asked RIGHT").

The sidebar shows the model's verdict with class probabilities, the hard-coded rule's answer
(RBC count and gate), the RL policy's **state and action values** for the current decision and
**where that decision came from** (`learned Q-table` / `your gradient rule (compulsory here)` /
`hand-written gradient rule (safety net)`), the scan map, and an event log. Every session is
written to `outputs/sessions/<name>/` (`fields.csv`, `scan_map.json`, `events.log`).

---

## 3. How it works

```
camera frame (stop on a field)
   |
   |-- 1. classifier (trained): THICK / MONOLAYER / THIN + "no cells" flag        ~23 ms
   |
   |-- 2. hard-coded rule (project code, unchanged): only when the model says MONOLAYER
   |        Cellpose RBC count 785..1015  ->  MONOLAYER confirmed                    ~2-5 s
   |
   |-- 3. RL policy (Q-learning): state -> move RIGHT / LEFT                          <1 ms
   |
   `-- 4. scan map: adjacent confirmed monolayer frames merge into ONE block
```

### 3.1 Field classifier - `models/smear_feature_lr.npz`
Logistic regression on **18 hand-designed features** that describe the *arrangement* of the cells,
not the stain or the brightness:

* 12 **geometry** features of the cell mask (occupancy, fraction of cells in clumps, background gap
  widths relative to the cell size, ...) and
* 6 **texture** features of the illumination-normalised image (fine edges of single cells vs the
  smooth blobs of clumps).

The image is normalised first: the illumination is flattened with a surface fitted to the bright
background (removes vignetting, uneven backlight, global brightness) and the contrast is stretched
robustly (median / MAD with a noise floor). A frame whose darkest pixels are not darker than the
background contains **no cells** (`empty` flag): that is the edge of the smear.

The model outputs a raw "level" (expected class: 0 thin, 1 monolayer, 2 thick). On unseen slides it
is compressed - thin fields score ~0.81, monolayer ~1.00, thick ~1.14 - so a second quantity, the
**density**, stretches it piecewise-linearly with the measured class means
(`models/level_scale.json`) until the three classes are one unit apart. The navigation logic uses
the density; the hard-coded rule is triggered on the raw level.

A CNN (1 M parameters, trained on the same data, `models/smear_cnn_ensemble.pt`) is kept for
reference but gets **weight 0**: on an unseen slide it reached only 60 % against 85 % for the
feature model, so the app does not load it.

### 3.2 Monolayer confirmation - the project's own rule, unchanged
When the model's raw level lies in the monolayer range (0.85..1.15) - not only when MONOLAYER is
the most probable class - the copied project pipeline runs (fast screen -> Cellpose -> instance
measurement -> field features -> `classify_field`). Only its **MONOLAYER** verdict is used as an
authority. A count above the gate is trusted as THICK. A count below the gate is **not** taken as
"thin", because clumped thick fields also give low counts (Cellpose merges touching cells); there
the model's own verdict stands.

Why the range and not the top class: on the held-out slide S002 the model calls 8 of 10 true
monolayer fields "thick", yet all 8 still score in the monolayer range and the rule confirms all
8 (862-1005 RBCs). Keying on the top class would have waved the operator through them.

### 3.3 RL navigation policy - `models/nav_policy.npz`
Tabular **Q-learning** trained in a simulator of a smear (`rlnav/policy.py`). The values are learned
from reward - nothing about directions is written into them - and the agent then works inside a
fixed **rule shield** (below).

* **Simulator**: a smear is THICK -> MONOLAYER -> THIN along one axis with empty glass past both
  ends. Band width, start position, step length and **which side is thick** (normal or reversed
  slide) are random. The observation of a field is drawn from the **classifier's measured output
  on unseen slides** (the leave-one-slide-out level of every dataset field, per class), with a
  monotone density profile from the smear end to the band. A few percent of fields are taken for
  empty and vice versa; the rule confirms a true monolayer 90 % of the time.
* **State (240)** = level bin (EMPTY / THIN_FAR / THIN_NEAR / MONO / THICK_NEAR / THICK_FAR) x last
  move x trend of the last move (towards / away / flat / crossed the band / at the end of the smear
  / still at its end / back from the end).
* **Action** = move RIGHT or LEFT along the smear (a move across the smear cannot change the
  density, so it is not an action; your up / down moves still appear in the state).
* **Reward** = -1 per move, +10 when the hard-coded rule confirms a monolayer.
* **Algorithm**: double Q-learning (two estimators - plain Q-learning collapsed late in long runs
  here), exploration annealed over the first 60 % of the run, validation on fresh slides every
  40 000 episodes; the best snapshot is kept and training stops when the score stops improving.

What it learned (see `outputs/policy_report.md` for the full table): follow the density towards the
monolayer; **at an empty field turn around and keep going** (the end of the smear is what saves a
reversed slide started deep inside the thick zone); near the band, where single readings are
noisiest, it weighs each trend for how reliable it is there.

**Rule shield.** The learned table works inside your rules. In three situations there is only one
sensible move, and there the **hand-written gradient rule** decides before the table is asked: the
last move made the field less like a monolayer (**turn around**), the move jumped across the band
(**go back**), the field is **empty** (edge of the smear: turn around once, then keep going).

Why it is needed: deep inside a zone the model's reading varies more from field to field than it
changes from one move to the next, so on its own the agent learned to shrug off a single "it got
thicker" reading in the far thick zone. In the simulator that cost nothing (98.1 % with or without
the shield), but it is exactly the rule you asked for. 50 of the 190 table rows are decided by the
rule; everywhere else the table decides, and it agrees with the hand-written rule in 32 of the 36
informative rows it owns.

Other hand-written parts, stated openly: when the two actions' values are (nearly) equal the
hand-written gradient rule decides (continue towards the monolayer, reverse when the density moved
the wrong way, go back at the end of the smear), then your convention (thick -> RIGHT, thin ->
LEFT); states the agent never saw fall back to that rule.

**Four controller safety nets** on top of the policy (each says so in the sidebar):

* **near the monolayer, follow the rule's RBC count**: when the rule counted at least 60 % of the
  gate minimum (the field is partly monolayer) and the count is not yet inside the gate, the
  model's density is unreliable - true monolayer fields score anywhere from "thin" to "thick", so
  a band field can look like an overshoot. There the count decides, in small steps: rising → keep
  the direction, falling → turn around (`NOT CONFIRMED - RBC COUNT RISING (648 → 754) - SMALL STEP
  RIGHT`). Without this, a start right at the edge of the monolayer oscillated in small steps;
* after **12 fields with no change** the controller asks for one turn-around (then keeps the new
  direction until the field changes);
* **bounce breaker**: thick -> "thin" -> thick with no monolayer in between means one of the two
  readings was wrong (a misread field, or cells thinning out at the edge of the smear). Turning
  around on every crossing bounced the operator between the same two fields forever (46 moves
  without end in a test before this net existed). After the second crossing the direction that led
  into the first one is kept until there is real evidence: the end of the smear, a density trend,
  or two fields in a row that show monolayer nearby (model density in the monolayer range, or a
  rule count of at least 60 % of the gate minimum);
* **behind the end of the smear**: for the first three fields after a turn-around at the end, a
  thick/"thin" crossing is not treated as an overshoot - the turn-around direction is kept.

### 3.4 Scan map
Every analysed field is placed on the map from the project's pose tracker. Confirmed monolayer
frames are merged (union of overlapping / near rectangles), so adjacent monolayer fields appear as
**one bigger block** with a single outline.

---

## 4. Results

### Classifier - leave-one-slide-out (train on two slides, test on the unseen third)
100 labelled images from 3 slides. Images of one slide are near-duplicates, so a random split
would leak; this protocol is the honest one.

| model | unseen-slide accuracy | THIN / MONOLAYER / THICK recall |
|---|---|---|
| **18 features + logistic regression (deployed)** | **85 %** | 82 / 78 / 97 % |
| 12 mask features only | 71 % | 67 / 73 / 73 % |
| CNN ensemble (2-channel input) | 60 % | 64 / 43 / 77 % |
| training the feature model on augmented crops instead | 72 % | - (worse, not used) |

Per held-out slide (deployed model): S001 88.9 %, S002 60.0 %, S003 100 %. The errors on S002 are
8 of its 10 monolayer fields, which the model calls "thick" while still scoring them in the
monolayer range (see 3.2: the hard-coded rule catches all 8).

Telling **thick from thin** (which decides the direction) is 97 % correct on unseen slides; the
errors are mostly monolayer <-> thick / monolayer <-> thin.

**Robustness to bad captures** (accuracy on the unseen slide, mean over the three folds):

| capture | accuracy | capture | accuracy |
|---|---|---|---|
| clean | 83.0 % | uneven light | 82.6 % |
| dark | 84.3 % | colour cast | 84.3 % |
| bright | 88.9 % | blurry | 80.3 % |
| low contrast | 83.0 % | noisy | 83.3 % |
| high contrast | 83.0 % | JPEG | 81.0 % |
| gamma dark | 81.6 % | gamma bright | 88.3 % |
| all problems at once | 81.0 % | | |

Brightness, contrast, gamma, colour and uneven light change the result by a few points at most;
**blur** is the one capture problem that costs accuracy - keep the image in focus.

The project's hard-coded rule alone on the same dataset: 35 of 37 monolayer images confirmed; on
most thick images it says "too thin" or "uncertain" because clumps defeat the cell count - which is
why it is used only to confirm a monolayer.

### RL policy - 6000 fresh simulated slides per policy (60-move limit)

| policy | success (all) | mean steps to success | success normal slide | success REVERSED slide | false monolayer confirmations |
|---|---|---|---|---|---|
| **RL agent (Q-learning, with rule shield)** | **98.1 %** | 12.98 | 99.0 % | 97.2 % | 0.7 % |
| same Q-table without the rule shield | 98.1 % | 13.01 | 99.1 % | 97.2 % | 0.7 % |
| hand-written gradient rule | 97.8 % | 13.00 | 99.1 % | 96.6 % | 0.6 % |
| naive fixed rule (thick -> RIGHT, thin -> LEFT) | 50.2 % | 5.37 | 99.5 % | 0.5 % | 1.0 % |
| random policy | 57.8 % | 17.93 | 57.8 % | 57.8 % | 0.9 % |

All 17 sanity checks pass (`outputs/policy_report.md`). What the learned table adds over the
hand-written rule is real but small (+0.3 points overall, +0.6 on reversed slides): when to keep
going through an unchanged zone and what to do after the smear's end. The direction logic itself is
the rule's.

Stress tests (success rate, 6000 slides each):

| condition | RL agent | hand-written rule |
|---|---|---|
| noisier level estimates | 97.1 % | 96.5 % |
| less discriminative classifier | 98.8 % | 97.6 % |
| narrow band + big steps (overshoot-prone) | 98.8 % | 98.8 % |
| the rule confirms only 70 % of true monolayers | 97.9 % | 97.8 % |
| empty glass often missed (70 %) | 97.0 % | 96.5 % |
| long thick zone, far start | 95.7 % | 94.9 % |

### Closed loop on a virtual microscope (no hardware)
`live_app.py --headless --source strip` and `tests/run_gui_smoke.py` run the real app - threads,
pose tracking, classifier, Cellpose rule, policy, map and every widget - on a strip built from
dataset frames (THICK | MONO | THIN tiles, or the reversed order), with empty glass at both ends
and a scripted operator who follows the banner. Results of the final code:

| slide | where the operator starts | what happened | moves until confirmed |
|---|---|---|---|
| normal | thin zone | `MOVE LEFT`, confirmed | 2 |
| normal | thick zone | `MOVE RIGHT` through four thick fields, confirmed | 5 |
| normal | right at the edge of the monolayer (705 RBCs, gate is 785) | the first step goes the wrong way: `RBC COUNT FALLING (705 → 554)` turns the operator around, `RBC COUNT RISING (554 → 620)`, confirmed at 879 RBCs | 3 |
| reversed | thick zone, one field from the smear's start | the edge field reads "thin": `NO MONOLAYER BETWEEN - KEEP MOVING RIGHT`, `END OF SMEAR - NO CELLS: TURN AROUND`, `PAST THE EDGE - KEEP MOVING LEFT`, confirmed | 12 |
| reversed | thick zone | the same route, confirmed | 16 |

Every run ended with the adjacent confirmed frames merged into **one** block (3-4 frames). With
the GUI (`run_gui_smoke.py`), the direction check and an operator who disobeys 15 % of the moves:
the reversed slide is confirmed after 16 moves and mapped, the normal slide after 2 moves; 0 thread
exceptions in every run. Before the crossing safety nets existed, a reversed slide started near the
smear's start looped for 46 moves without reaching the monolayer, and a start at the edge of the
monolayer oscillated in small steps.

Screenshots: three are in the repository (`outputs/evidence/`); `tests/run_gui_smoke.py` writes the
full sets to `outputs/gui_smoke_normal/` and `outputs/gui_smoke_reversed/`. Session logs of the
headless runs: `outputs/sessions/final_strip_normal/`, `outputs/sessions/final_strip_reversed/`.

---

## 5. Retrain

```
python "RL model/train_classifier.py" --no-cnn      # feature model, ~2 min (leave-one-slide-out report)
python "RL model/train_classifier.py"               # also the CNN, ~50 min
python "RL model/train_policy.py"                   # Q-learning, ~10 min (resumes after an interruption)
python "RL model/tests/test_logic.py"               # 146 logic checks of the controller (no hardware)
python "RL model/tests/run_gui_smoke.py"            # closed-loop test with screenshots
```

Reports: `outputs/classifier_report.json`, `outputs/policy_report.md`,
`outputs/policy_learning_curve.png`, `outputs/hardcoded_pass_live.csv` (the rule on every dataset
image).

---

## 6. Limitations - read before the demo

1. **Three slides of training data.** 85 % on an unseen slide is good, not perfect. On a slide that
   looks different from S001-S003 expect more "NOT CONFIRMED - SMALL STEP" messages; the trend
   logic and the smear-end turn-around recover from single wrong readings. More labelled slides
   (20-30 fields each, including thick and thin ones) are the single best improvement.
2. **The direction check has only been exercised on the virtual stage.** Run it on the real
   microscope and look at the first instruction before trusting it.
3. **A reversed slide started deep in the thick zone** costs a detour: near the smear's start the
   operator is first sent to the edge of the smear and back (12-16 moves in the test) - correct,
   but longer than a normal slide.
4. **The model judges a whole field.** A monolayer band narrower than about half a screen can hide
   inside a view that is mostly thick or mostly thin; real bands are several screens wide, so this
   needs a smear with an abrupt transition. The bounce breaker then keeps the direction of travel
   instead of turning around forever - correct for a misread field, wrong for such a narrow band.
5. **The simulator's geometry is an estimate** (thick head 6-20 fields, monolayer 3-12 fields, thin
   tail 2.5-9 fields at 40x). The policy's *logic* does not depend on it, the turn-around timing of
   the 12-field net does.
6. **Over featureless glass the stage position cannot be measured**; there the controller presumes
   the move it asked for.
7. **Speed**: the classifier takes 23 ms per field; the hard-coded rule (Cellpose + instance
   features, unchanged project code) takes 2-5 s whenever the model says MONOLAYER.
8. Labels: the classifier still disagrees with 9 of the 100 training labels (listed at the end of
   `outputs/train_features.log`); most are thick fields labelled on slide S002 that look like
   monolayer fields on the other slides. Worth reviewing with your instructor.

---

## 7. Files

```
RL model/
  live_app.py              entry point (camera / video / image / virtual stage, GUI or headless)
  train_classifier.py      trains the field classifier, leave-one-slide-out report
  train_policy.py          trains the RL policy in the simulator, evaluation + reports
  dataset_pass.py          runs the project's hard-coded rule over the dataset
  rlnav/
    preprocess.py          illumination / contrast normalisation, photometric perturbations
    geometry.py            cell mask, 12 geometry + 6 texture features, "no cells" detection
    feature_model.py       logistic regression on the 18 features
    model.py, dataset.py   CNN (reference) and data loading / augmentation
    classifier.py          inference wrapper (probabilities, level, empty flag)
    hardcoded.py           the project's rule, called exactly as the main app calls it
    policy.py              smear simulator, Q-learning, the learned policy
    navlogic.py            navigation controller: state machine, messages, compliance feedback
    scanmap.py             scan map with merged monolayer blocks
    pipeline.py            threads: capture -> tracking -> classifier -> rule -> policy -> map
    gui.py, gui_widgets.py the window
    simsources.py          virtual microscope with a scripted operator
  project_copy/            byte copies of the main project's modules (never modified there)
  data/rl_dataset/         the 100 labelled images (not in the repository: extract rl_dataset.zip here)
  models/                  level_scale.json, nav_policy.npz, smear_feature_lr.npz (in the repository);
                           smear_cnn_ensemble.pt is optional and rebuilt by train_classifier.py
  tests/                   test_logic.py (controller), run_gui_smoke.py (closed loop)
  outputs/                 reports, learning curve, session logs, screenshots
```
