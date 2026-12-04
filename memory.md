# memory.md — AI-Guided Microscope Slide Navigation: complete work log

> One-file record of everything done in this project, why each decision was made,
> what it measured, and what was learned the hard way. Last updated: 2026-10-01
> (commit `f901817`). Read top-to-bottom for the full story, or jump to a section.

---

## 1. Project objective

Automatically identify the **monolayer region of a peripheral blood smear** while a
microscope is being moved, and eventually guide the microscope/stage toward it.
Per-field decision: `TOO_THICK` / `MONOLAYER` / `TOO_THIN` / `UNCERTAIN`.

Progression of phases (each kept intact, never overwritten):

| Phase | Input | Status |
|---|---|---|
| 0. Environment & repo setup | — | done |
| 1. Static-image baseline (`cpsam_v2`) | 10 JPGs | done, frozen in `outputs/cpsam_v2_baseline/` |
| 2. Video prototype (V1–V9) | 1 MP4 sweep | done, `outputs/video_prototype_01/` |
| 3. Live camera perception GUI | USB microscope camera | done, validated; daily-use tool |
| 4. Calibration with human labels | M/T/N/U keys | **in progress — collect labels** |
| 5. Navigation control | motorized stage | not started (deliberately) |

---

## 2. Environment (why every pin exists)

- **Machine:** Windows 11 24H2, NVIDIA GTX 1080 Ti (11 GB, Pascal sm_61), USB microscope
  camera "MC910F USB2.0" (native 800×448 @ ~47 fps; 1280×720 works; 1920×1080 does NOT).
- **Conda:** Miniforge at `C:\Users\assad\Miniforge3n`; env **`cellpose_env`**,
  **Python 3.12.7** (deliberately NOT latest 3.12.14 — see SAC below).
- **Key packages (pinned for a reason):** torch 2.5.1+cu121 + torchvision 0.20.1+cu121
  (last cu121 line; supports the 1080 Ti; plain `pip install torch` on Windows is CPU-only!),
  cellpose 4.2.1.1 installed **editable** from the `external/cellpose` submodule,
  numpy 2.2.6, scipy 1.15.3, opencv-python-headless 4.11.0.86, pandas 2.2.3,
  scikit-image 0.25.2, PyYAML 6.0.2, imagecodecs 2025.3.30, tifffile 2025.3.30.
- **Smart App Control (SAC) is ON on this PC** (enforcing). It blocks binaries without
  Microsoft cloud reputation — brand-new package releases AND rare Python builds get
  `DLL load failed ... Application Control policy` errors. Lessons:
  - prefer widely-deployed (older) package versions over latest;
  - Python stdlib itself can be blocked: conda-forge 3.12.14's `_bz2.pyd` worked once,
    then got blocked hours later → swapped env to 3.12.7 (established build) → fixed;
  - verdicts can lapse; a retry after ~1 min sometimes suffices;
  - never disable SAC silently — it's an irreversible user decision.
- **PowerShell activation fix (2026-09-30):** `conda init` was done, but the execution
  policy was `Undefined` (= Restricted) so the conda profile hook never loaded and
  `conda activate` silently did nothing. Fix: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

---

## 3. Static-image baseline (Phase 1) — why and what

**Why:** prove Cellpose can segment RBCs in our microscope images before any
real-time ambitions. Uses `cpsam_v2` (Cellpose-SAM v2 checkpoint) with default
settings; results frozen in `outputs/cpsam_v2_baseline/` — never overwritten.

**Measured (10 images, 1920×1080):** RBC candidates 933–1118 (mean ≈ 1034),
coverage 0.34–0.39, normalized NN spacing 0.96–1.07, contact ratio 0.70–0.86,
merge suspects ≈ 0.25% of cells. This produced the **prototype count gate
950–1050** (explicitly NOT a validated threshold — FOV- and camera-specific).
Provisional update 2026-10-01: the operator’s real-camera fields judged monolayer
sit at ~940–1000 cells, so the live/video gate was moved to **920–1025** pending
calibration with M/T/N/U labels.

**Design rules established here (still in force):**
- Cellpose lives in `external/cellpose` as a git submodule — import only, never modify.
- Flags, not deletions: suspicious objects are flagged (`possible_small_artifact`,
  `possible_wbc`, `possible_merged_rbc`), never removed.
- All thresholds relative to a robust per-image median cell size — no absolute pixels.
- Watershed splitting of merged cells exists but is **disabled** (only flagged).

---

## 4. Video prototype (Phase 2, commits `13fdb70`, `08fe949`, `22f1a9b`)

**Why:** the final system receives a continuous stream, not 10 hand-picked JPGs.
Running full Cellpose on every frame of a 30 fps video is wasteful (consecutive
frames are nearly identical), so this phase built the **motion-aware,
coarse-to-fine architecture**: decode → quality check → motion estimation →
keyframe selection → fast screen → Cellpose → features → score → smoothing →
annotated video + CSVs.

**Input:** `Dataset/video_dataset.mp4` — 1920×1080, 35.77 fps, 7,036 frames, 196.7 s,
manual one-direction sweep (mostly fast movement, stationary periods up to 11.5 s,
brightness drift 120→151, defocused start, clumped networks mid-video, focused
separated fields only in the last third).

**What was built (`src/video/`, `scripts/process_video.py`, `configs/video.yaml`):**
- Phase-correlation motion estimation (480 px grayscale, sign-verified) — px-accurate dx/dy.
- Keyframe selection: accumulated displacement gate + gross blur guard +
  rate cap + stationary heartbeat. NEVER fixed-interval sampling.
- Fast screening (cheap occupancy/edge features) — recorded on every field but
  does not gate Cellpose yet (measure first, decide later).
- Valid central ROI (centroid rule), per-field features: density (FOV-normalised),
  coverage, normalized NN spacing, edge gap, contact ratio, close-neighbour
  distribution, graph clusters, 4×4 uniformity CV.
- Prototype Monolayer Score 0–1: weighted mix of 6 suitability components
  (density, coverage, spacing, low crowding, low clustering, uniformity) —
  all weights/ranges configurable, none medically authoritative.
- Multi-signal classification: TOO_THICK/TOO_THIN need ≥2 independent signals;
  count alone can never decide (proven: 3 fields with only ~679 cells were
  correctly TOO_THICK via cluster dominance + degree + non-uniformity).
- Temporal smoothing over ACCEPTED fields only (EMA α=0.4 + majority vote, window 5).

**Results (`outputs/video_prototype_01/`, GPU run):** 7,036 frames → **78 keyframes**
(2,184 stationary-skips, 4,195 rate-limit, 579 blur); classes raw 60 TOO_THIN /
13 UNCERTAIN / 3 TOO_THICK / 2 MONOLAYER (smoothed 62/12/4); counts 6→1003,
peak score 0.82 at t≈173 s; longest smoothed-MONOLAYER run 4 fields / 8.1 s.
The scan genuinely crossed regimes: sparse → clumped → monolayer-band → edge.
`results.csv` holds one row per RAW frame (the master stats table the project tracks).

**Benchmarks (`outputs/benchmarks/`):**
- Cellpose (cpsam_v2, float32 — the 1080 Ti has no native bfloat16): **10.9 s/field**
  at 1920×1080; 5.1 s @1280; 2.6 s @960. Counts within ±71 (~9%) and mean score
  within 0.025 across resolutions → reduced resolution is decision-equivalent.
- Feature extraction: 5.9 s mean detailed vs **0.57 s live** (the DT merge-suspect
  analysis costs 5.3 s and changes **zero** of 78 classifications) → merge
  diagnostics run offline-only; live path skips them.
- Architecture conclusion (measured, not assumed): full Cellpose can never run at
  30 fps → **fast screening + asynchronous Cellpose on accepted fields** now;
  lightweight student model later (this pipeline generates its training data).

---

## 5. Live camera perception GUI (Phase 3, commits `1af854a`, `5fe8ac2`)

**Why:** the supervisor pivot — from file processing to a **live perception system**:
`camera → latest-frame buffer → motion/quality gate → fast screen → async Cellpose
worker → features → score → smoothing → live GUI + session logs`. The GUI is our own
application (`src/ui/`, `src/capture/`, `src/live/`); the official Cellpose GUI is not
modified and the submodule stays untouched.

**What was built:**
- `src/capture/sources.py` — one `FrameSource` interface: `camera:<idx|url>`,
  `video:<path>` (regression replay), `image:<path>`; native-first connection,
  backend `auto|msmf|dshow`, frame-verified open, auto-reconnect, precise diagnostics.
- `src/live/controller.py` — motion states (MOVING/SETTLING/STATIONARY), settle
  frames, NEW_FIELD on ~8 RBC-diameters of accumulated displacement (auto-scaled
  to the actual camera width), heartbeat, MANUAL trigger; **stale-result rule**.
- `src/ui/workers.py` — Qt-free threads: capture worker (never blocks) + ONE
  Cellpose worker (model loaded once, latest-frame SLOT — no backlog by construction),
  live vs detailed feature modes.
- `src/ui/main_window.py` — PyQt6 GUI: microscope viewport with the project's
  overlay style (thin outlines, centroid dots, merge highlights, valid ROI),
  LIVE ANALYSIS panel (Cellpose ROIs kept separate from RBC candidates),
  **✓ MONOLAYER DETECTED** banner + green field highlight (only on smoothed,
  fresh, multi-feature MONOLAYER — never count alone), scan-history strip
  (position → score; the seed of the future slide map), hotkeys:
  SPACE pause · A analyze now · D ids · O outlines · L live/detailed ·
  S save frame · R reset · G record · **M/T/N/U human labels** · Q quit.
- Session logging: `outputs/live_session_*/` — accepted_fields.csv,
  raw_frames_light.csv, labels.csv (calibration dataset), runtime_summary.json,
  session_metadata.json, run.log.

**Validated end-to-end:** 35.8 fps capture sustained through continuous Cellpose
(7,037 frames — the feed never blocks); latest-frame policy supersedes stale
requests; parked-field test produced 3/3 fresh MONOLAYER fields → banner condition.
On the real microscope: 1021 RBCs classified fresh in ~5 s at 800×448.

---

## 6. Bugs found & fixed (the expensive lessons — do not re-learn these)

1. **Clock mismatch:** video sources emitted file-clock seconds while staleness
   compared `perf_counter` (hours since boot) → everything stale forever.
   Rule: ONE session clock everywhere; file time only inside replay pacing.
2. **Staleness metric:** use NET displacement (signed Σdx, Σdy), never path length
   (registration jitter accumulates as positive path and voids parked results).
3. **cv2.Laplacian** rejects float32 input with CV_64F output → cast to uint8.
4. **Worker exceptions** must be caught per field/unit — a live app must never die
   or hang silently (crash-resilient capture + analysis loops).
5. **Shutdown drain** must wait for pending fields AND model loading before quit
   (model load varies 3→30 s).
6. **PyQt6** ignores crashes in slots by default (prints and continues) → without an
   excepthook that quits, a crashed window leaves a HEADLESS process holding the
   camera. Fixed with `sys.excepthook` → clean quit. Also `QColor(hex, alpha=)` is
   invalid — build QColor then `.setAlpha()`.
7. **Camera exclusivity (the big one):** a UWP app holds the camera EXCLUSIVELY even
   after its window closes — `WindowsCamera.exe` lingered in Task Manager and blocked
   OpenCV on every backend. Fix ritual: end the holder process (python.exe zombies
   from crashed runs count too!), then the camera frees instantly. The app now also
   retries the initial open ~15 s (startup race between old/new instances).
8. **Never force unsupported camera modes:** this microscope grants native 800×448
   and 1280×720 but FAILS at 1920×1080 (→ 0×0 dead device). Open native-first;
   probe with `scripts/list_cameras.py --probe-resolutions 0:dshow`.
9. **Pixel thresholds don't survive resolution changes:** motion threshold and
   density are auto-scaled/normalised to a reference FOV (below).
10. **FOV density bug (2026-10-01):** the score's density range (450–560/Mpx) was
    calibrated on the 1080p camera; the 800×448 camera samples the same optical
    field with 5.8× fewer pixels, reading ~2710/Mpx → good fields scored ~0.53
    UNCERTAIN. Density is now reported per reference-FOV Mpx
    (`reference_frame: [1920, 1080]`): the user's real field went 0.527 → **0.774
    MONOLAYER**. 1080p pipelines unchanged.
11. **mp4v re-encoding destroys pale cells** (981→658 detected) — use lossless PNG
    stills for test fixtures.
12. **Piping python through grep hides tracebacks and buffers stdout** — debug with
    `python -u` writing to a log file.

---

## 7. Current state & how to run everything

```powershell
conda activate cellpose_env
python scripts\list_cameras.py                       # camera probe (both backends)
python scripts\live_app.py --source camera:0 --backend dshow   # the live GUI
python scripts\live_app.py --source video:Dataset\video_dataset.mp4 --cellpose-width 960
python scripts\process_video.py                      # offline video pipeline (V1-V9)
python scripts\segment_dataset.py --dataset <folder> --experiment-name <name>
python scripts\verify_environment.py                 # sanity check
```

Rules of daily use: close Windows Camera / other camera apps first (exclusive
access); only one FYP instance at a time; the app self-heals startup races
(~15 s retry) and releases the camera even on crashes.

**Repository layout:** `src/` (analysis, segmentation, postprocessing, evaluation,
visualization, utils, video, live, ui, capture), `scripts/`, `configs/`,
`Dataset/` (10 static JPGs + source video, mp4 gitignored), `annotations/`,
`outputs/` (experiments; mp4 recordings gitignored).

---

## 7.5 Manual capture workflow & concurrent job manager (Phase G, 2026-10-01)

**Why:** auto-analysis wastes GPU time on fields the operator doesn't care
about during manual calibration work. Manual capture became a first-class
workflow without removing auto mode (both feed the same job system).

**What was built:** CAPTURE & ANALYZE button (instant frame copy + enqueue;
the camera never freezes), Auto Analyze ON/OFF toggle, SAVE SNAPSHOT (no
Cellpose), an ANALYSIS JOBS panel (queued/processing/completed with class,
score, human label), a job viewer (click a completed job -> its own captured
snapshot with overlays; results NEVER drawn over the changed live view),
thicker ORANGE merge-suspect contours + orange centroid markers, and per-job
human labels (M/T/N/U on the selected job; `human_label` stored separately
from `predicted_class`).

**Architecture:** explicit `AnalysisJob`s in a `JobManager` (MANUAL > FORCED >
AUTO priority; manual jobs never superseded, auto keeps latest-frame policy;
queue bounded at 20 with loud refusal), processed by a two-stage pipeline:
N GPU Cellpose workers (one resident model each) -> bounded mask queue ->
M CPU feature workers (features/merge/score overlap inference). MANUAL/FORCED
jobs always get detailed analysis incl. DT merge suspects; AUTO stays on the
fast live path. Manual results never touch the temporal smoother or the
live-field state. CUDA OOM is caught per job (FAILED + message, session safe).

**Worker benchmark (4 fields @960px, GTX 1080 Ti):** 1 GPU worker: first
result 11.4 s, total 20.4 s, 3.1 GB; 2 workers: total 19.1 s (best), 6.3 GB;
3 workers: 23.3 s; 4 workers: 29.7 s, 12.0 GB (worse - compute contention).
**Recommendation: 1 GPU worker + 2 CPU feature workers** (shipped default);
more GPU workers cost VRAM and latency for no real throughput gain.

**Gross-occupancy thick signal (2026-10-01, evening):** a clumped-network
field (job #8) defeated segmentation - cpsam returned only 20 masks over a
visually massive region - so its count/coverage read as bogus thin signals
and it classified TOO_THIN. Fix: the cheap pre-Cellpose screen's dark-
foreground occupancy is now a classifier input - occupancy >= 0.55
(`thick_occupancy_min`, configurable) classifies the field TOO_THICK
outright (tagged "(screen)" in the job viewer), because a mostly-foreground
frame is thick regardless of what the failed count says (spec section 23:
extremely dense regions need "move away", not a count). Validated on six
field archetypes including the failing one; empty/sparse fields still thin,
monolayer unchanged. Occupancy is also stored per job (results CSV) for
calibration.

**Phase 0 - result synchronization (2026-10-01):** the sidebar could show a
stale live result while the viewport showed a selected job (two different
result objects - pure GUI state binding, no counting error). The panel now
has explicit contexts: **VIEWING: LIVE** vs **VIEWING: JOB #N** with a bold
label; selecting a completed job binds EVERY sidebar metric (counts, features,
score, class, timings) to that job's single result object; returning to LIVE
restores the live analysis. The live banner is hidden while a job is viewed.

**Phase 1 - persistent scan map (2026-10-07):** every analyzed field is now
stored as a spatial FOOTPRINT (x, y, w, h rectangle - not a dot) in the
cumulative-displacement coordinate system, via the new `src/live/scan_map.py`
(`ScanMap`, thread-safe, `scan_map.json` persisted per session after every
field; swappable later for real stage coordinates without touching the GUI).
The old scan strip was replaced by a real **SCAN MAP panel**: class-coloured
footprint rectangles (red/blue/amber, green for monolayer), human-label
ticks, and a cyan crosshair at the current live scan position; it remembers
all fields until Reset Scan (R). Regression: 2 video fields analyzed and
persisted with correct footprints; the occupancy fix proved itself live
(clumped intro fields now correctly TOO_THICK instead of TOO_THIN).

**Phase 2 - monolayer enter/exit state machine (2026-10-07):**
`src/live/nav_state.py` - four states (OUTSIDE/ENTERING/IN_MONOLAYER/
LEAVING) driven ONLY by the smoothed multi-feature Monolayer Score of fresh
AUTO fields, with HYSTERESIS: enter 0.65 > exit 0.45 plus 2-consecutive-
field confirmation on both sides (configs/live.yaml `navigation:`). Mid-band
scores hold the current state - no flicker. The GUI banner now permanently
shows the machine state (green ✓ CURRENTLY IN MONOLAYER / amber ENTERING /
orange ⚠ LEAVING / red OUTSIDE) and Reset Scan resets it. Every transition
is logged with timestamp + scan position (nav_transitions.csv) for Phase 4
boundary reconstruction. Bugs the tests caught: RLock needed (update() ->
view() self-deadlock), leaving-count was reset instead of incremented
(IN->LEAVING never fired), missing src/live/__init__.py, view-only
CaptureWorker arg order. Untracked user sessions
(live_session_20261001_*, live_p2_regression2) left for the user's commit.

**Phase 3 - persistent monolayer highlighting (2026-10-07):** the scan map
now carries a dedicated monolayer EVIDENCE layer on top of the intact
per-field footprints. Each MONOLAYER field joins the layer; overlapping
later fields either re-affirm (agreements) or contradict (disagreements)
existing footprints, weighted double for human labels. Demotion requires
>= 2 contradictions AND a majority - a single contradicting frame can never
erase territory, and restoration requires exceeding evidence (a human label
does it immediately). The panel draws the layer as a y-scanline RECTANGLE
UNION (`union_rects`): overlapping green fields merge into one region with
a single sampled outer boundary instead of dozens of rectangles. The live
viewport's current-field green border remains separate. Config:
`scan_map:` (contradictions_to_demote 2, overlap_min_fraction 0.25,
human_label_weight 2).

**Phase 4 - continuous monolayer boundary (2026-10-07):**
`ScanMap.monolayer_boundary()` builds a spatial confidence grid over the
active monolayer layer (cell = footprint width x 0.125; each cell
accumulates the evidence confidence of covering fields), thresholds it to a
binary mask, applies MODEST cleanup only (small-gap closing 2 cells,
tiny-island removal < 4 cells), and extracts cv2 outer contours converted
back to scan coordinates. The contour is drawn as a 3px green line on the
scan map (same transform as footprints), cached per survey version so it
expands incrementally as scanning continues. Validated: 4-field chain ->
one connected region spanning observed extents; incremental extension
(2450 -> 3150 px); isolated field = separate contour (no unjustified
bridging); L-shape reconstructed from data (no hard-coded U); contradicting
overlap creates no territory; 0.5-cell discretization documented.

**Phase 5 - zoom/scale independence (2026-10-07):** the scan map panel now
has ONE explicit view transform (widget = centre + (fit - centre)*zoom +
pan): all geometry lives in scan/world coordinates and never in UI pixels.
Wheel zooms, left-drag pans, [+]/[-] buttons, and a **Reset View** button
(restore fit - does NOT delete scan history; Reset Scan remains the only
survey wipe). Fit is centre-anchored so zoom-about-centre is a pure scale.
Verified: 50%/100%/200% views and 300/600/900 px widget sizes keep field,
monolayer layer, boundary and crosshair aligned within 1%; pan translates
the whole view consistently. Composition lesson: with pan applied after
zoom, zooming simply scales the existing pan (p' = p*ratio) - the
cursor-style formula double-counted.

**Phase 6 - multi-sweep reconstruction (2026-10-07):** START NEW SWEEP
button begins a new trajectory on the SAME map; if a completed job is
selected it ANCHORS the new sweep to that field's location (offset = anchor
map pos - current raw position), so sweep-2 fields land correctly in the
sweep-1 frame without rewriting the coordinate system. `ScanMap` stores
sweep records (id, direction auto-detected from dominant motion, start
position, anchor job, n_fields) plus per-field sweep_id; footprints carry
map_x/map_y; the panel draws per-sweep dashed trajectories + numbered start
markers under the territory layers. Monolayer layer/boundary are NEVER
reset between sweeps - they accumulate across sweeps. All of it persists
in scan_map.json and dies only with Reset Scan. Stage-coordinate
replacement later = swap the offset/position source in ScanMap only.

**Launch-freeze bug (2026-10-08, found via user session log):** the GUI
froze on the first AUTO/manual job because AnalysisJob never received the
map_x/map_y fields - the Phase 6 patch that added them silently no-opped
(non-consecutive anchor text, no assert) while the job-submission code DID
pass them -> TypeError -> capture thread died at frame 10 -> frozen feed,
dead buttons, 3 fps of a static frame. Fixes: fields added (with assert);
a dead capture thread now shows 'CAPTURE STOPPED: <reason>' in the viewport
instead of a silent freeze. Audit of all Phase 0-6 tick paths (profiled at
11.5 ms/render tick offscreen) confirmed no GUI-thread starvation - the
3 fps was the frozen-pipeline symptom. Also fixed in the same sweep:
missing nav_machine param on MainWindow (first real-launch crash) and the
mono_rects rename leftover in ScanMapPanel.set_data (NameError on empty
survey startup). Lesson: EVERY scripted patch gets an assert; tests must
use the exact production call signatures.

**Phase 7 - robust frame registration & global pose (2026-10-08):**
`src/live/registration.py` - GlobalPoseTracker: translation-only phase
correlation on prepped (gray/downscaled/normalized, Hanning-windowed)
frames with ORB+median-translation VERIFICATION on every field (phase corr
WRAPS beyond half-frame and aliases large moves to confident wrong small
offsets - ORB is wrap-free and wins when its evidence is strong: matches
>= 15, inlier >= 0.5, conf >= 0.3). Confidence states GOOD/WEAK/FAILED;
overlap-consistency NCC gate catches wrapped garbage and featureless
frames (raw std < 3). Reference selection: preferred anchor (START NEW
SWEEP) > last GOOD > recent; loop-closure snap against nearby map fields
corrects drift; disagreements > 300 px -> POSE_DRIFT_WARNING. FAILED
fields are analyzed+logged but never enter the trusted map; GUI shows
'REGISTRATION FAILED - return to previous known field'. Reg metadata
(state/method/conf/dx/dy/ref/drift) flows to job objects, accepted_fields
CSV and the live HUD. Stage coordinates later = swap register_field's
position source only. Real-video regression: field 1 FIRST_FIELD GOOD;
field 2 (large move) correctly FAILED out of the trusted map.

**Phase 8 - coverage/overlap controller (2026-10-08):** `src/live/coverage.py`
- `evaluate_coverage(candidate_rect, existing, ...)` - exact y-scanline union
  overlap vs the scanned territory, best-single-field overlap, order-
  independent, works horizontal/vertical/diagonal; states ALREADY_SCANNED
  (>= duplicate_overlap_threshold 0.90), TOO_MUCH_OVERLAP (> target_max
  0.30), GAP_RISK (< target_min 0.20), CAPTURE_READY (in band),
  FIRST_FIELD (empty map). Config: configs/live.yaml `coverage:`.
- GlobalPoseTracker.preview_coverage(): live read-only overlap preview
  (phase corr vs last GOOD field, no commitment) for operator guidance.
- CAPTURE button restyles by guidance state (green READY / amber TOO_MUCH /
  dark red GAP / grey ALREADY); CAPTURE is never blocked - captures against
  guidance are recorded capture_type=FORCED in the CSV.
- AUTO duplicate skip: >= 90% overlap with confidently-registered territory
  skips Cellpose (skipped_duplicates counter); manual always runs.
- Coverage metrics per accepted field in accepted_fields.csv: capture_type,
  coverage_state, overlap_prev/total, new_coverage, duplicate_pct.
- GUI: live guidance line (arrow + scanned-overlap %) under the fast-screen
  line.

**Phase 9 - incremental RGB mosaic (2026-10-08):** `src/live/mosaic.py`
- MosaicBuilder: world-coordinate RGB canvas, dynamically expanding in any
  direction (floor/ceil integer alignment so placements never drift);
  per-pixel weight = rectangular edge feather x registration confidence;
  blend = weighted running average (incremental - never rebuilt from
  scratch); coverage mask = accumulated weight > threshold
- semantic colors stay on the scan map; the mosaic is pure RGB; placements
  recorded per field (job id, pose, size, conf, timestamp); exports:
  mosaic.png + coverage_mask.png + placements.json per session
  (mosaic_exports/); npz save/load for reproducibility
- GUI: stitched mosaic is the mini-map BASE LAYER (under trails/footprints/
  boundary), placed through the Phase 5 view transform (zoom-independent);
  mini-map also shows the current FOV rectangle; Reset Scan clears it
- FeatureWorker blends each registered field (conf-weighted, FAILED reg
  excluded); grayscale frames auto-converted
- tests: placement bounds, negative expansion, blending, exports,
  persistence, overview scaling, GUI layer render - all passed

**Phase 10 - gap & duplicate-revisit detection (2026-10-08):**
`ScanMap.coverage_grid()/coverage_summary()` - rasterized observation grid
(SCANNED=2 / LOW_CONFIDENCE=1 / UNSCANNED=0, cell = footprint width x
0.125, best-reg-conf per cell) over the survey bbox; coverage pct excludes
the 1-cell padded ring; INTERIOR UNSCANNED HOLES = unscanned components
surrounded by scanned territory (border-touching = outside, filtered by
min_hole_cells). Mini-map draws holes as red translucent + dashed-outline
'UNSCANNED GAP' markers. Duplicate/revisit: capture-time coverage preview
tags jobs with duplicate_of (best-overlap job) and revisit=True when
captured over scanned territory; both observations preserved in
accepted_fields.csv (capture_type/revisit/duplicate_of columns) - evidence
fusion stays conservative (Phase 3 layer already never overwrites).
Semantic boundaries still never cross unscanned space (monolayer union has
no interpolation; boundary closing is only 2 cells).

**Phase 12 - raster/multi-sweep navigation assistant (2026-10-08):**
`src/live/raster.py` - RasterNavigator: boustrophedon row tracking
(LEFT_TO_RIGHT/RIGHT_TO_LEFT, alternating per row; row parity chosen for
the row ABOUT to start), two phases (ROW_SWEEP: horizontal overlap in the
20-30% band; STEP_DOWN: vertical overlap vs the previous row in the
15-30% band), operator hints (MOVE RIGHT/LEFT/DOWN FARTHER/BACK, CAPTURE
READY), and note_vertical_step() flipping direction when a new row lands
in the vertical band. START NEW SWEEP drives it (scan_map sweep records
gain row/row_direction); capture worker preview carries raster hints into
the HUD (RASTER: ... line); configs/live.yaml `raster:` section. Motors
never controlled - human assistant only.

**Phase 13 - high-magnification revisit / monolayer-only exploration
(2026-10-12):** `src/live/survey.py` - the low-mag survey becomes a FROZEN
reference for high-mag work. FINALIZE SURVEY MAP (GUI button) packages
mosaic + coverage + monolayer mask/conf + placements/transforms +
calibration + session metadata into `<session>/survey_final/`
(survey.json manifest embeds the limitations text); restart-safe via
load_survey(). Calibration: pixels_per_micron PER OBJECTIVE in
configs/live.yaml `survey:` (shipped as honest `estimated` values - the
objective RATIO drives the coordinate transform, so map math stays
self-consistent until a stage-micrometer calibration). Exploration:
ExplorationManager owns the frozen survey + active objective; when a
non-reference objective is active, feature workers route fields to the
exploration path - chain registration among SAME-mag frames (own
GlobalPoseTracker), then pose_survey = anchor + chain_delta x
(ppm_ref/ppm_high), containment vs the frozen green mask = INSIDE /
NEAR EDGE / OUTSIDE + unit guidance vector + distance in um to the
nearest monolayer cell. High-mag fields NEVER enter the live survey map
or mosaic (frozen reference untouched). Relocalization (RELOCATE HERE):
live frame rescaled by the calibration ratio, template-matched against
the frozen mosaic; success re-anchors the chain, failure reports
POSITION UNKNOWN (never guesses). Revisit points strictly inside the
frozen mask: grid / top_confidence / centroid, listed in um, drawn as
numbered magenta markers with an active target. GUI: HIGH-MAG
EXPLORATION section (objective combo + px/um + FOV readout, FINALIZE,
navigation state line, GENERATE/GO TO NEXT/RELOCATE). exploration_log.csv
per session. docs/phase13_limitations.md documents image-only-pose limits
(slide removal/rotation invalidates the map; stage encoders are the
long-term pose source). TWO LATENT GUI CRASH BUGS fixed on the way
(spotted by the new offscreen GUI smoke test): scan_map_panel
set_semantic used QImage with no import (first analyzed field would quit
the app via the excepthook), and _panel_tick called a nonexistent
set_boundary(); also _run_selftest referenced an undefined `mosaic` at
shutdown and --view-only referenced undefined tracker/raster. Tests:
scripts/test_phase13.py (finalize/load round-trip, containment
inside/near/outside + guidance direction, all revisit modes land on
green cells with separation, relocalizer sub-pixel hit + blank-frame
rejection, high-mag transform INSIDE/OUTSIDE + frozen-map invariance,
worker wiring) + 45s video selftest regression + full GUI smoke
(ticks -> finalize -> generate -> goto -> relocate).

**Spatial-layer repair (2026-10-14, after the first real multi-capture
session):** the user's careful live scan (7 manual captures, all MONOLAYER,
counts 927-1088) produced ONE registered field and six REGISTRATION_FAILED
conf 0.00, a one-tile mosaic, and two GUI crashes - the map/stitching layer,
not the movement, was broken. ROOT CAUSES (proven offline on the saved
keyframes with brute-force overlap-NCC ground truth, all six pairs had real
25-55% overlap): (1) **ORB was fed destroyed images** - `_orb_translation`
did `np.clip(ref,0,255)` on the NORMALIZED prep (values ~-3..+3 -> all-black
uint8) so ORB found ZERO keypoints on every pair and the fallback never
fired; fix = percentile-stretch `_to_u8()` before ORB -> 45-1264 matches,
inliers 0.80-1.00, ORB translation EXACTLY equals brute-force truth on all
6 real pairs. (2) **phase correlation wrapped circularly** - true -260
prep-px shifts aliased to +220 (=480-260, opposite direction) with low
response -> below the 0.12 floor -> conf 0.00 FAILED; fix = Hanning +
ZERO-PAD to 2x frame in `_phase_corr` (linear == circular for any
|shift| < frame) -> proposals now match truth. (3) mosaic broadcast crash
(448,801,3) vs (448,800,3): fractional poses made ceil-floor spans w+1;
fix = destination slice derived from SOURCE size + assert (R10). (4)
`drift_warning` AttributeError killed the render tick (and the session via
the excepthook): AnalysisJob is COMPLETE-marked BEFORE reg populates its
fields and the job list is clickable in that window; fix = explicit
dataclass defaults for ALL late fields (reg_*, drift_warning, coverage_*,
capture_type...) + renderer guards for rows/features/score being None
(R17) + offscreen smoke test that clicks a bare COMPLETE job. (5) capture
ORDER: job #1 (captured first) reached features LAST and registered against
job #2's state, stacking two fields at (0,0); fix = `src/live/
spatial_order.py` SpatialOrderGate - spatial commits (reg -> map -> mosaic)
wait for all lower job ids (terminal-failed ones skipped, 15 s timeout
fallback logged) while feature extraction stays parallel (R0/R18). (6)
jump gate compared full-res displacement vs PREP-scale frame_diag;
frame_diag now stored in full-res px so max_jump_frac and the snap search
radius scale with camera resolution. (7) map fit chased the live crosshair,
rescaling the whole map while walking ("slight movement moves me
drastically"); fit now anchors to COMMITTED content only, crosshair is a
clamped edge indicator with a direction tick when outside (R5-lite).
SIGN CONVENTION (R9, documented): registration reports CONTENT
displacement - stage right = content left = negative dx; poses chain in
content coordinates, which is exactly what makes mosaic tiles align; the
map is therefore antiparallel to hand motion by design (image-only pose;
encoders would fix this later). Evidence tooling: scripts/
diagnose_registration.py (per-pair phase/ORB/brute-force-truth table);
scripts/test_spatial_repair.py (R2 synthetic shift matrix incl. +-, y,
diagonal up to 300 px on a wrap-free canvas - 0.0 px error; REAL 2026-10-14
keyframes 7/7 GOOD x-spread 2503 px; mosaic fractional/negative/odd-size
placement; schema defaults; gate reorder/terminal/timeout; offscreen fit
stability). Video selftest + phase13 suite + GUI smoke all pass. NEXT
physical test = the R12 two-field check: capture A, move ~half a frame,
capture B -> expect GOOD + 50% overlap + both tiles in mosaic.png, THEN
the A+B+C+D acceptance walk.

## 8. What's next (in order)

1. **Collect human labels** with M/T/N/U during real sessions — the calibration
   dataset (frames + full feature vectors + human class). No banner depends on it;
   it's purely for Phase 4.
2. **Calibrate** the prototype count gate (950–1050) and score weights from those
   labels — replacing every "experimental prototype" value in the configs.
3. Calibrate `survey.objectives` pixels_per_micron with a stage micrometer
   (replaces the `estimated` flag per objective).
4. Test `--cellpose-mode hybrid` (screen-gated Cellpose) once labels exist.
5. High-mag classification thresholds are low-mag values - re-tune with
   high-mag labels before trusting exploration classes.
6. Motorized stage (out of scope): replace image-registration poses with
   encoder coordinates behind the same map/classification system.

## 9. Cross-magnification SIFT localization experiment (2026-10-14)

**STANDALONE offline proof-of-concept — zero existing code touched.** New module
lives entirely in `SIFT Approach/` (user instruction: never modify previous code;
duplicate-and-change instead). Answers the FYP question: *can cross-magnification
registration tell us where a higher-magnification view lies inside a lower-mag map?*
This is the scientific basis for Phase 13's fixed-ratio objective transform: it
measures the ratio from images instead of assuming the nominal objective ratio.

**Files:** `SIFT Approach/cross_magnification_register.py` (experiment; cv2-only
rendering — NO matplotlib on this machine), `test_composition.py` (15 unit tests,
ALL PASSED), inputs `10x/40x/100x image.jpg` (all 1920x1080 — same camera, three
objectives; equal pixels ≠ equal physical FOV), outputs
`SIFT Approach/outputs/cross_mag_registration/{10x_to_40x, 10x_to_100x_direct,
40x_to_100x, hierarchical_10x_to_100x, comparison}/` (keypoints/matches/inliers/
reference_location/crop/warp/side_by_side/cell_validation PNGs + result.json per
experiment; comparison/report.md + summary.json).

**Method:** per pair — SIFT (FLANN knn, Lowe 0.75) -> USAC_MAGSAC homography ->
geometric sanity (footprint area fraction vs parent, convexity, aspect, perspective
variation, mirror determinant, centroid in bounds) -> inlier spatial spread ->
GOOD/WEAK/FAILED. Controlled preprocessing ladder (gray, CLAHE, illumination-norm,
mild blur) recorded per result. Native-scale SIFT first, then scale-assisted
(child temporarily downscaled by candidate factors; H corrected back to original
child px via `H_full = H_small @ diag(1/s)`). Hierarchical:
`H_100_to_10 = H_40_to_10 @ H_100_to_40`, verified numerically (max corner error
2.5e-13 px). Optional independent Cellpose (cpsam) RBC-centroid validation.

**Measured results — every experiment GOOD (run took 98.6 s):**

| Experiment | Status | Good | Inliers | Ratio | Reproj | Cellpose RBC check |
|---|---|---:|---:|---:|---:|---|
| 10x->40x | GOOD | 660 | 579 | 0.88 | 0.66px | 96% matched, 0.7px |
| 10x->100x DIRECT | GOOD | 54 | 52 | 0.96 | 0.24px | 98% matched, 0.5px |
| 40x->100x | GOOD | 129 | 123 | 0.95 | 1.16px | 99% matched, 0.9px |
| 10x->40x->100x | GOOD | composed (2.5e-13px verify) | | | | n/a |

Direct vs hierarchical 100x footprints: **IoU 0.981**, centroid diff **0.45 px**,
orientation diff 0.09° — the two independent paths cross-validate almost exactly.
Measured effective magnifications vs nominal: 3.93x/4, 9.75x/10, 2.45x/2.5, 9.64x/10
(-1.7% to -3.6% — real camera/adapter optics, now MEASURED not assumed).
Footprints vs theory (sanity only): 6.45%/6.25%, 1.05%/1%, 16.65%/16%.

**Research conclusion (let the experiment decide — it did):** on THIS smear area
SIFT localizes even the direct 10x->100x step reliably, and direct + hierarchical
AGREE (IoU 0.98), so both architectures work here; the hierarchical chain is the
stronger evidence unit (123 inliers at 2.45x gap vs 52 at 9.75x gap) and remains
the recommended default for large gaps (direct failure was the expected outcome —
here CLAHE contrast on the 100x image rescued it: plain gray gave 1 SIFT keypoint).
Caveats for the write-up: one smear region, one slide, no slide removal between
captures; direct 10x->100x success is NOT guaranteed on other fields.

**Build lessons (bugs the tests caught):** (1) scale-assisted matches return H in
DOWNSCALED-view coordinates — must compose back `H_full = H_small @ S` or every
downstream footprint is silently wrong by exactly the resize factor (symptom:
recovered scale 0.75 instead of 0.25 with 0.2px reprojection — perfectly consistent
WRONG homography); (2) parent-side inlier spread must be measured against the
projected FOOTPRINT area, not the parent image area — a high-mag footprint is
legitimately ~1% of the parent, so the whole-parent denominator flags every
correct high-mag registration as weak; (3) `cv2.drawMatches` indexes queryIdx into
the FIRST image — child (query) must be passed left of parent (train);
(4) `cv2.DRAW_RICH_KEYPOINTS` doesn't exist in OpenCV 4.11 Python — use
`cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS`; (5) `register_pair` initially returned
a (strategy, scale) tuple in `summary["ctx"]` instead of the transform context —
unit test caught it as a TypeError.

**Not integrated anywhere** (per spec §35): live GUI, scan map, mosaic, Phase 13
exploration all untouched. Next step if adopted: feed the measured per-objective
scale into `survey.objectives` calibration instead of nominal ratios.

## 11. Live GUI fixes (2026-11-25)

Three operator-reported fixes (same session as the SAC/camera resolution):

1. **HUD text was double-struck/distorted** — root cause: OpenCV Hershey stroke
   fonts advance WIDER at higher thickness (`getTextSize`: one HUD line = 382 px
   at thickness 1 vs 408 px at thickness 3). `draw_live_hud`/`draw_stale_watermark`
   drew a black shadow at thickness 3 + coloured fill at thickness 1 on the same
   origin, so the two passes diverged into a ghosted second copy of every line.
   Fix: `_draw_text_shadow()` helper in `src/ui/rendering.py` — both passes at
   thickness 1 with a 1 px shadow offset (identical glyph advances). Reproduced
   offscreen before/after to verify.
2. **Cell-boundary overlay cleared when STALE** — the live viewport used to keep
   compositing the last analysis's contours/centroid dots even after the
   microscope moved (result stale). Now gated on `not stale` in
   `_render_tick` (`src/ui/main_window.py`): contours show only while the result
   corresponds to the current field; the "RESULT STALE" watermark remains. Job
   viewer snapshots keep their overlays (they inspect their own snapshot).
3. **Monolayer count gate moved to 850-1000** (operator decision 2026-11-25,
   replaces 920-1025) in BOTH `configs/live.yaml` and `configs/video.yaml`.
   Note: fields in-gate can still read TOO_THICK from the OTHER thick signals —
   the rule stays "any 2 of {count, coverage>0.45, degree>1.8, cluster>0.75}".

Camera note (same day): after the October Windows updates DSHOW cannot open by
index — **MSMF is the working backend**; launch with `--backend msmf`.

## 10. Worklog conventions note

Section 9 documents an experiment kept OUTSIDE the main pipeline by design
(`SIFT Approach/` — the user's dedicated folder for the SIFT registration
approach). Existing pipeline code was not modified.

## 12. Spatial direction fix + Phase 14A revert (2026-11-25, LOCAL/UNCOMMITTED)

Physical testing of the big Phase 14A continuous-tracking overhaul (attempted
2026-11-25, never committed) showed it BROKE what previously worked: the
tracker's LOST state and the orientation-signature gate REFUSED fields, so
captured monolayer frames disappeared from the scan map (red/uncertain
footprints showed, monolayer ones did not = "missing regions" regression).
Operator decision: REVERT the whole overhaul (git checkout of the 10 touched
files + deletion of the 5 new modules; never committed) and keep only a
minimal direction repair on the previously-working pipeline.

**Kept fix - map direction (one convention flip, two measurement points):**
operator measured knob-RIGHT moved the map frame LEFT: image CONTENT runs
opposite to the VIEW on this optics, and the pipeline had been accumulating
raw content displacement as FOV displacement. New flag
`registration.invert_map_directions: true` in configs/live.yaml; negation
applied (a) in CaptureWorker._process_frame right after per-frame
displacement (so cumulative displacement, sweep anchors, stale logic and map
poses ALL share the VIEW convention) and (b) in GlobalPoseTracker for the
field-to-field chain, the loop-closure snap and the coverage-preview hint
directions (movement_hint arrows now calibrated to operator view directions).
Synthetic ground-truth check: view right (content -40) -> map +40.0 EXACT,
view-down -> +30.0, return -> 0.0. Phase 13 regression ALL PASSED.

**Monolayer frames on the scan map:** restored by the revert itself - the
14A refusal paths were what deleted them; every registered field lands on
the map again (MONOLAYER = green footprint, TOO_THICK red, TOO_THIN blue,
UNCERTAIN amber, human-labeled = white corner tick).

Known behaviour of the reverted pipeline (accepted for now): no continuous
tracking between captures (positions update at capture points), registration
confidence still phases on self-similar monolayer content, and directions
are fixed by the single operator measurement rather than a calibration
wizard (re-run the wizard idea only if the setup changes; the flag in
configs flips it without code changes). LOCAL/UNCOMMITTED per operator
instruction - commit after physical re-test.

## 13. Count-priority monolayer classification (2026-11-25, LOCAL/UNCOMMITTED)

Operator decision after field job #8 (933 RBC candidates - visually a clean
monolayer - was classified TOO_THICK by the legacy 2-of-4 vote on crowding
degree 2.70 and largest cluster 95%): **RBC count is the dominant signal**.
New rule (config `classification_cfg.count_priority_mode: true` in BOTH
live.yaml and video.yaml, with the gate widened to **800-1000**):

- count inside 800..1000  -> MONOLAYER outright. NO other parameter (crowding
  degree, cluster fraction, coverage, score, or the gross-occupancy screen)
  may overrule an in-gate count.
- count > 1000            -> TOO_THICK only with ONE supporting non-count
  signal (coverage > 0.45 / degree > 1.8 / cluster > 0.75), else UNCERTAIN.
- count < 800             -> TOO_THIN only with ONE supporting thin signal
  (coverage < 0.25 / NN/diam > 1.35), else UNCERTAIN.
- segmentation-blind clumped networks keep their protection: count falls far
  OUT of the gate there, and the gross-occupancy override (>= 0.55) still
  returns TOO_THICK(screen).

Rationale = the operator's "50% to count, 50% to the rest": the in-gate
count wins its half outright and the other half can never out-vote it;
out-of-gate the count is one half and needs one agreeing signal. Legacy
2-of-4 evidence-vote mode is preserved behind `count_priority_mode: false`.
Verified on job #8's exact numbers (933/deg 2.70/cluster 0.95/cov 38.3% ->
MONOLAYER) + edge cases: 950-with-everything-thick -> MONOLAYER, 1100-clean
-> UNCERTAIN, 1100+dense -> TOO_THICK, 700-clean -> UNCERTAIN, 700+thin ->
TOO_THIN, clump+screen -> TOO_THICK(screen). LOCAL/UNCOMMITTED.

## 14. Registration-failure fallback: never drop a captured field (2026-12-02, LOCAL/UNCOMMITTED)

Root cause of "monolayer detected but its frame missing from the scan map"
(user session 121011: jobs 3/4/5 all MONOLAYER, all REGISTRATION_FAILED via
PHASE_CORR conf 0.00, none placed; jobs 1/2 placed fine). Mechanism: the
operator swept ~800 px between captures at 40x - MORE than the camera frame
width - so field-to-field phase/ORB had zero overlap to match and failed,
and the Phase-7 rule "failed fields never enter the trusted map" deleted
exactly the monolayer fields. Fix (registration.py): when field-to-field
registration FAILS on a non-featureless frame, the field is now PLACED by
chaining the per-frame cumulative displacement from the reference field's
capture-time cumulative (`pose = ref.pose + job.cum - ref.cum`, state
REGISTRATION_WEAK, method CUMULATIVE_FALLBACK, conf 0.2). Cumulative is
VIEW-convention (section 12 sign fix) and tracks between captures at any
distance, so the approximate position is always available; later successful
registrations / map snaps still correct drift. FieldReg now stores the
capture-time cumulative. Featureless frames (std < 3) still fail outright
(garbage camera output is never placed). Verified: unrelated-texture pair
registration fails -> field placed at -800,+15 exactly as the cumulative
says; featureless still refused; phase13 regression ALL PASSED.

Operator technique for reliable registration (told to user): move ~1/4-1/3
of the screen width between captures (overlap visible), stop 1-2 s to
settle, then CAPTURE; check the job's "registration: GOOD/WEAK via ..."
line. LOCAL/UNCOMMITTED.

## 15. Clean scan map: rings off, stable gate, confident-only boundary (2026-12-02, LOCAL/UNCOMMITTED)

Operator complaint: yellow circles + dangling green lines on the scan map.
Identified: (1) yellow circles = Phase 11 conflicting-evidence amber rings,
firing because overlapping captures of the SAME territory flip-flopped
MONOLAYER<->UNCERTAIN at the count-gate edge (job #38: 799 RBCs = 1 cell
under the 800 gate vs #37 in-gate); (2) green dangling lines = the Phase 4
boundary contour fragmented by that flip-flop plus weak cumulative-fallback
placements. Fixes: (a) conflict rings no longer drawn (data kept);
(b) `prototype_count_margin: 15` - count-priority in-gate check becomes
785..1015 so one-cell jitter cannot flip the class (strict gate still used
for out-of-gate THICK/THIN voting); (c) `green_min_reg_confidence: 0.5`
(configs/live.yaml scan_map block) - the boundary green is computed from
confidently-registered MONOLAYER fields only; cumulative-fallback fields
(conf 0.2) still show as green FOOTPRINTS but cannot fragment the boundary.
Verified: 799 RBCs (job #38 exact) -> MONOLAYER; 1016+dense -> TOO_THICK;
phase13 ALL PASSED. Result: scan map = clean class-colored footprints +
green boundary around confidently-mapped monolayer territory.
LOCAL/UNCOMMITTED.

## 16. Vertical direction + stationary drift + clean green boundary (2026-12-02, LOCAL/UNCOMMITTED)

Second operator feedback round: (1) vertical knob movement tracked poorly,
(2) extra green lines still on the map, (3) stationary captures placed
slightly away from the previous field.

Root causes + fixes:
- **Vertical**: the section-12 fix negated BOTH axes; empirically only X is
  inverted on this optics (original raw pipeline had Y correct), so negating
  Y broke it. Fix: per-axis flags `registration.invert_map_x: true`,
  `invert_map_y: false` applied at both measurement points (capture
  accumulation + registration chain/snap/preview). Synthetic check: view
  right -> map +40 (X), vertical passes through raw (= the original correct
  behaviour), return -> 0.
- **Stationary drift**: the per-frame accumulator had NO deadband - +/-1-2 px
  phase-correlation jitter per frame accumulated while parked, and
  failed-registration fallback placements inherited the whole drift integral
  (fields placed "a bit further" with no movement). Fix:
  `registration.motion_deadband_px: 2.0` - displacement below the deadband
  contributes zero to the cumulative position.
- **Green lines**: TWO drawing sources remained - (a) the monolayer-union
  "boundary" was hand-rolled as dozens of eps-offset short segments around
  each union rect (stray segments everywhere), (b) the Phase 4
  confidence-grid contour polylines still rendered, (c) the Phase 11
  semantic translucent underlay also rendered. Fixes: replaced (a) with ONE
  clean union outline via QPainterPath(WindingFill)+simplified() (adjacent
  rects inflated 0.7 widget px to merge); (b) and (c) are no longer drawn.
  The scan map now renders: mosaic base, sweep trails, translucent green
  monolayer union fill + ONE green outline, gap rectangles, class-colored
  footprints, crosshair. Rings/contours/semantic underlay/conflict markers
  are all gone.
Phase 13 regression ALL PASSED after each step. LOCAL/UNCOMMITTED.

## 17. Honest gap boxes + sliver-free monolayer outline (2026-12-02, LOCAL/UNCOMMITTED)

Third operator feedback round: (1) UNSCANNED GAP rectangles included areas
that WERE scanned, (2) short green "legs" hung under the monolayer footprints.

- (1) Gap boxes are the BOUNDING BOX of unscanned grid cells; for diagonal or
  jagged pockets the box covers mostly scanned cells. Fix:
  `coverage_summary` now reports only COMPACT holes (unscanned fill of the
  bounding box >= 0.5). Genuinely unscanned pockets still report (verified:
  staircase-sweep pockets with fill 0.60 still reported; boxes dominated by
  scanned cells suppressed).
- (2) The legs = outlines of sliver rectangles: the y-scanline union
  decomposes slightly-misaligned footprints into thin vertical slices, and
  the QPainterPath outline traced each slice. Fix:
  `merge_close_rects(rects, tol)` in scan_map_panel.py merges rects whose
  boxes touch within tol (tol = max(24 px, 6% of union bbox perimeter))
  before fill + outline; verified staircase+sliver input merges to ONE rect
  while distant patches stay separate.
LOCAL/UNCOMMITTED.

## 18. Monolayer stitch export + 100x objective enabled (2026-12-02, LOCAL/UNCOMMITTED)

Operator asked: (a) stitch all monolayer-detected images together, (b) 40x
survey -> 100x exploration with the scan-map frame size adjusted.

- (a) The live RGB mosaic (Phase 9) already stitches EVERY accepted field
  under the map footprints and exports to <session>/mosaic_exports/. NEW:
  `scripts/export_monolayer_stitch.py` - standalone exporter that reads a
  session's scan_map.json, takes MONOLAYER (not demoted) fields only, loads
  their saved keyframes and blends them at their registered positions with
  the same feathered MosaicBuilder -> <session>/monolayer_stitch/mosaic.png.
  Verified on session 144934: 7 monolayer fields -> one seamless ~2600 px
  monolayer strip.
- (b) Phase 13 HIGH-MAG EXPLORATION already implements the whole concept
  (FINALIZE SURVEY MAP freezes the 40x map + monolayer mask; objective combo;
  frame/pose scaled by pixels_per_micron ratio; INSIDE/NEAR/OUTSIDE
  containment guidance; revisit points; RELOCATE HERE). Config was still
  10x-referenced with no 100x entry -> changed to
  `reference_objective: "40x"` and added
  `"100x": pixels_per_micron 9.8` from the MEASURED SIFT ratio (2.45x vs 40x,
  nominal 2.5x - section 9 experiment). Physics: the 100x frame covers
  ~1/2.45 linearly = ~16.6% of a 40x frame's area. Workflow: finalize the
  40x survey BEFORE switching objectives; never remove/rotate the slide in
  between (image-only pose); use GENERATED revisit points at 100x.
Phase 13 regression ALL PASSED. LOCAL/UNCOMMITTED.

## 19. Stitch clarity + scrollable sidebar (2026-12-02, LOCAL/UNCOMMITTED)

Operator feedback: (1) the exported monolayer mosaic looked washed out with
ghosted "moved" cells, (2) the sidebar characteristics panel collapsed into
overlapping rows / got cut off on short windows.

- (1) Cause: MosaicBuilder's weighted AVERAGE blended overlapping captures
  with slightly different camera auto-exposure and a few px registration
  offset -> desaturated colours + ghost-double cells. Fix: the monolayer
  exporter now uses SEQUENTIAL COMPOSITING (painter's algorithm): frames in
  capture order, fully opaque interiors, narrow 12% feathered edges,
  confidence-weighted. Result: full-colour crisp cells, soft seams only.
- (2) Cause: the entire right sidebar was one fixed-width QWidget with no
  scroll - on short windows Qt squeezed the metrics QGridLayout into
  overlapping rows and cut the HIGH-MAG EXPLORATION section off. Fix: the
  sidebar panel now lives inside a QScrollArea (fixed width 404 incl.
  scrollbar, widgetResizable) - nothing overlaps, the exploration section is
  reachable by scrolling.
Phase 13 regression ALL PASSED. LOCAL/UNCOMMITTED.

## 20. Sidebar minimum height + objective-scaled map FOV (2026-12-02, LOCAL/UNCOMMITTED)

Fourth operator feedback round: (1) the sidebar metrics STILL collapsed into
overlapping rows on short windows despite the scroll area (Qt resized the
panel below its content minimum and squeezed the grid), (2) selecting 100x in
the objective combo did not change the frame box on the scan map.

- (1) Fix: `panel.setMinimumHeight(panel.sizeHint().height())` (+ minimum
  width) locked after construction - the scroll area now MUST scroll instead
  of compressing; metrics can never overlap at any window size.
- (2) Fix: the scan-map FOV box now scales by the objective ratio
  (ppm_reference / ppm_active from survey.objectives): selecting 100x
  shrinks the dashed current-view box to ~41% linear (~17% area) of the 40x
  frame - the operator SEES how little of the 40x field the 100x view
  covers. Ratio read from config each tick; falls back to 1.0 when the
  active objective equals the reference.
Note for the operator: for full 100x exploration (positions on the 40x map,
containment, revisits) the survey must be FINALIZED at 40x first - the
sidebar shows "survey: NOT FINALIZED" otherwise (by design, honesty).
Phase 13 regression ALL PASSED. LOCAL/UNCOMMITTED.

## 21. Two-column sidebar UI: 100x always visible (2026-12-02, LOCAL/UNCOMMITTED)

Operator: the HIGH-MAG EXPLORATION section (with the 100x selector) sat below
the visible area behind scrolling - "give me a button for 100x, everything
should be seen, change structure if required".

UI restructure (main_window.py): the right sidebar panel widened 380 -> 780 px
and split into TWO columns - LEFT: LIVE ANALYSIS header + all metric rows +
ANALYSIS JOBS + keys line; RIGHT: SCAN MAP (zoom buttons + panel) + a new
HIGH-MAG EXPLORATION block with BIG always-visible "40x" / "100x" toggle
buttons (44 px, green highlight on the active one) above the objective combo
(combo stays the single source of truth; buttons just set it), calibration
line, FINALIZE SURVEY MAP, survey status, navigation label, GENERATE /
GO TO NEXT, RELOCATE HERE, revisit list. QScrollArea safety net kept (width
808) for very short windows. Button highlight syncs in
_on_objective_changed. Everything fits ~950 px window height: no scrolling
needed for any control. Offscreen smoke: buttons render, 100x click switches
the exploration objective. Phase 13 regression ALL PASSED.
LOCAL/UNCOMMITTED.

## 22. 100x exploration FOV box lives on the 40x map (2026-12-02, LOCAL/UNCOMMITTED)

Operator request: at 100x the small view box (already scaled to ~41% linear
of the 40x frame) must sit INSIDE the detected monolayer block on the scan
map and MOVE as they navigate - "in 40x we detect this as monolayer, in 100x
we keep navigating inside that detected monolayer".

Fix: ScanMapPanel.set_current(pos) override + main_window._panel_tick feeds
state.exploration["pose_scan"] (the high-mag field's SURVEY pose from Phase
13 chain anchoring) into it every tick. The box position now follows the
100x navigation in survey coordinates; without a pose yet (before the first
successful 100x capture / RELOCATE) the normal crosshair stays. Operator
workflow: 40x sweep -> FINALIZE -> 100x button -> RELOCATE HERE once (finds
the current frame on the frozen mosaic) -> navigate: the small box moves
inside the green block, sidebar shows INSIDE/NEAR/OUTSIDE + um guidance.
Offscreen smoke (exploration pose -> render) + phase13 ALL PASSED.
LOCAL/UNCOMMITTED.

## 23. ONE map: 100x captures as scaled footprints inside the 40x block (2026-12-02, LOCAL/UNCOMMITTED)

Operator: "I do not need separate scan maps - we scan at 40x; at 100x the
same map tells the live frame, size reduced as we zoom in." Implemented:
- `should_handle` routes by OBJECTIVE only (no finalize requirement);
  `high_mag_active`/`map_scale` compare against the REFERENCE objective ppm
  from config (survey-independent; lazy high-mag chain creation in
  process_field; NOTE: active_cal/objectives acquire the manager lock - do
  NOT call them while holding it, threading.Lock is non-reentrant).
- AUTO-ANCHOR: the first 100x capture anchors at the last known 40x field
  position (anchor_provider = last scan-map field, wired in FeatureWorker);
  RELOCATE HERE still corrects. set_anchor called OUTSIDE the manager lock.
- FeatureWorker exploration branch: each 100x capture is added to the SAME
  scan map as a SCALED footprint (labels resized by ref/active ratio ~0.408
  -> ~327x183 px at 800-wide) at its survey pose; MONOLAYER small fields
  fold into the monolayer layer (green), UNCERTAIN ones never demote 40x
  territory.
Verified: anchor at switch point, second capture at anchor, 100x content
+100px -> map -40.8 px (scaled, view convention); phase13 ALL PASSED.
LOCAL/UNCOMMITTED.

## 24. One-map repair: reliable 40x tracking + 40x -> 100x navigation (2026-12-03, LOCAL/UNCOMMITTED)

Formal prompt "Critical Scan Map Restoration and 40x -> 100x Monolayer
Navigation Repair" applied after an independent audit (10 issues). Sections
22-23 above describe the REVERTED attempt; this section replaces their
mechanism. Nothing is committed.

ROOT CAUSES FOUND (measured, not guessed)
- "Knobs do not move the rectangle" was mostly NOT map logic: GPUWorker's
  idle loop (`job = take_next(); if job is None: continue`, introduced with
  `setswitchinterval` at commit 55f5288) spun on one core re-taking the GIL.
  On the 4-core i5-7400 that starved the camera thread to 3-7 fps headless
  (2-3 fps with 8-13 s freezes with the GUI up) and stretched feature
  extraction from 2 s to 15-20 s. Sessions before 55f5288 ran 46-49 fps.
  Fix: JobManager.take_next(timeout) blocks on a threading.Condition;
  GPUWorker waits 0.25 s per loop. Real camera probe after the fix (dark
  room, 800x448): 22-27 fps, worst inter-frame gap 113 ms, zero freezes.
- Frame-to-frame deadband: every frame was compared with the previous one, so
  slow drift (0.5 px/frame) was discarded 83% of the time. Now the frame is
  measured against a STABLE REFERENCE frame that is only replaced after the
  view moved >= 12 px (reference_min_px; replacing it every 2-3 px step
  amplified sub-pixel bias, 16% loss at 0.5 px/frame).
- READY pressed before the turret turned (found by a real-timer GUI smoke,
  ~50% of runs): old-objective frames look "stable", became the reference,
  and 100x tracking died (LOST) until reset. Fix: re-lock - untrusted
  tracking re-arms on a view that is still for 5 frames, whenever LOST or
  within 60 frames after READY. A verified anchor is downgraded to ESTIMATED
  after a loss (motion while untracked is unknowable).
- to_um MULTIPLIED by pixels_per_micron (400 px read as 1600 um, not 100).
  Now divides, everywhere (Calibration, SurveyReference, containment).
- Pre-existing: test_spatial_repair asserted the pre-November sign
  convention (-(dx,dy)); the job list was built oldest-first so the newest
  results were hidden at the bottom; 4 px hysteresis never engaged against
  20 px grid cells.

DESIGN (spec sections 3-37)
- TWO pipelines. Pipeline 1 (never waits for analysis): src/live/live_pose.py
  LivePoseTracker - phase correlation vs the stable reference, confidence
  gate (response >= 0.20; overlap NCC >= 0.88 falling to 0.70 with shift;
  unusable below 0.55), wrap-free padded rescue when plain fails, deadband on
  the REFERENCE-relative displacement, per-axis view convention
  (invert_map_x: true, invert_map_y: false), objective scale applied EXACTLY
  ONCE (map px = reference-objective camera px; 100x = camera x 0.408 =
  327x183 for an 800x448 frame). Pipeline 2 (Cellpose/feature workers) only
  hands over TRUSTED anchors.
- ONE origin: live = anchor_pose + (cum - anchor_cum). A 40x registration
  anchor is the job's CAPTURE-TIME cumulative; a 100x capture is placed at
  its capture-time live pose; anchors are only accepted from the current
  objective session + reset generation, so delayed or old-objective jobs can
  never move the live pose.
- Objective transition state machine: SURVEY_40X -> SWITCHING_TO_100X ->
  WAITING_FOR_STABLE_OPTICS -> LOCALIZING -> EXPLORING_100X (and back).
  Clicking an objective saves the trusted state (live pose, frame, FOV,
  cumulative, quality) and FREEZES translation; the old objective/scale stay
  active until the operator presses OBJECTIVE READY; clicking the active
  objective cancels. Captures (manual, A, AUTO) are refused mid-switch and
  the GUI says so.
- Position verification (src/live/survey.py verify_pose, shared by the
  READY thread and RELOCATE): to 100x, scale-assisted SIFT of the live view
  inside the 40x frame saved at the switch (src/live/cross_mag.py, 118
  inliers on the real pair, 150-230 ms, 5 negative controls refused), else
  the frozen mosaic; back to 40x, phase correlation against recent GOOD
  survey fields. Labels: TRACKING VERIFIED / ESTIMATED POSITION / POSITION
  UNKNOWN - dead reckoning is never shown as verified.
- ONE authoritative monolayer region (src/live/region.py RegionMask): built
  from confident, non-provisional 40x MONOLAYER footprints (or the frozen
  survey), no gap filling. The SAME mask draws the green layer and computes
  containment. Full-footprint containment states: FULLY INSIDE /
  APPROACHING EDGE (40 px = 10 um margin) / PARTIALLY OUTSIDE / OUTSIDE /
  ENTERING UNSCANNED / POSITION UNKNOWN, with direction + distance in um
  (px / px-per-um) toward the nearest place the whole FOV fits.
- Banner = three scoped lines that cannot contradict: FOV vs mapped
  monolayer (100x) or the REGION auto-confirmed machine (40x); FIELD result
  with age/STALE; POSE quality. A stale field never backs a green banner.
- Separate 100x layer: captured fields (purple) + observed trail, coverage
  as a spatial union (never double counted). 100x results are never
  classified ("n/a (100x field)") and never touch the 40x survey, mosaic,
  monolayer evidence or nav machine.
- Cumulative-fallback 40x fields are PROVISIONAL: dashed, out of the mosaic
  and the trusted mask until a later GOOD registration re-measures them.
- Map panel: explicit view transform (zoom about centre, drag pan), FOLLOW
  pans only and never rescales, CENTER ON FOV, off-screen edge marker,
  white 40x FOV / cyan 100x FOV / dashed grey when the position is unknown
  (always drawn, never hidden). Green monolayer drawn above the footprints.
  Panel widened (min 900 px; the analysis column collapses with the arrow
  button -> 888 px map). 10x has no button.

FILES (13 modified, 4 new; all local/uncommitted)
- NEW src/live/live_pose.py, src/live/region.py, src/live/cross_mag.py,
  scripts/test_one_map.py
- src/ui/workers.py (pipeline 1 per frame, job tagging, explore commit,
  provisional promotion, idle wait), src/ui/main_window.py (rewritten GUI
  logic), src/ui/scan_map_panel.py (rewritten), src/ui/state.py,
  src/live/{jobs,registration,scan_map,survey,session}.py,
  configs/live.yaml (tracking + explore blocks; fallback_into_mosaic false),
  scripts/live_app.py (ONE LivePoseTracker shared by capture, feature
  workers and the GUI), scripts/test_phase13.py, test_spatial_repair.py.

VALIDATION (automated; NO physical test was performed)
- scripts/test_one_map.py: 30 groups, ALL PASSED (~28 s). Slow drift 100.1
  px for 0.5 px/frame x 200; parked drift 0.00 px over 300 frames (0.00 on a
  real keyframe); real overlapping pair pose error (0.0, 0.0); four
  directions; blur hold + exact catch-up; switch isolation, cancel, return
  without reset; delayed/old-session jobs; provisional -> promoted (60 px
  error corrected); GPU idle 0.000 CPU-s; banner scopes; all containment
  states; panel follow/off-screen/colours; view-transform invariance;
  microns; SIFT on the real images; frozen map preserved; coverage union;
  full offscreen GUI window flow; re-lock; performance.
- scripts/test_phase13.py ALL PASSED, scripts/test_spatial_repair.py ALL
  PASSED (both in the repo).
- Performance (i5-7400, real 800x448 keyframe): tracking 4.6-5.8 ms/frame,
  capture pipeline 8.5-12.9 ms/frame, containment 0.33 ms/tick, banner 2 us,
  panel paint 3.6-3.9 ms with 60 fields + 24 explored fields, SIFT anchor
  ~160-230 ms.
- Real-timer offscreen GUI smoke (click -> READY -> SIFT VERIFIED -> 120 px
  jump at 100x caught at 119.8): 6/6 clean after the re-lock fix.
- Operator test (2026-12-04): ran this build on the real microscope
  (python scripts/live_app.py --source camera:0 --backend msmf, camera
  800x448 @ 30 fps) and reported it working to their satisfaction - "one of
  the major issues that was supposed to be resolved". No itemised A-H
  results were recorded. During the automated probe the camera had been in
  the dark (grey mean 5.8) and the tracker correctly reported POSITION
  UNKNOWN there.

KNOWN LIMITS
- Absolute um depend on configured px/um (4.0 estimated at 40x, 9.8 measured
  for 100x); ratios are exact.
- Motion while the tracker is LOST is not recovered; the anchor is marked
  ESTIMATED - press RELOCATE HERE or capture a field.
- The GUI still does not pass `tracker` to CaptureWorker, so Phase 8
  coverage/raster hints in the viewport stay off (pre-existing; one-line
  change in scripts/live_app.py if wanted).
- Phase 8 preview / raster hints unchanged; RL not touched.

RUN: python scripts/live_app.py  |  python scripts/test_one_map.py  |
     python scripts/test_phase13.py  |  python scripts/test_spatial_repair.py
Backup of the pre-change tree: %TEMP%\zcode_backup_2026-12-03_pre_onemap.
LOCAL/UNCOMMITTED.
