"""Live movement tracking -> trusted live pose, in ONE map coordinate system.

One-map repair (2026-12-03, spec sections 3-7 and 17-24).

PIPELINE 1 - this module; it NEVER waits for analysis:

    camera frame -> phase correlation vs a SHORT-TERM REFERENCE frame
                 -> confidence gate (response, overlap NCC, texture, wrap limit)
                 -> deadband on the REFERENCE-relative displacement
                 -> per-axis view convention (invert_map_x / invert_map_y)
                 -> objective map scale (reference px per camera px)
                 -> cumulative MAP displacement
                 -> live_map_pose = anchor_pose + (cum - anchor_cum)

PIPELINE 2 - Cellpose / feature workers only ever hand this module TRUSTED
anchors: a registered field (pose + its capture-time cumulative), a
relocalization hit, or an objective-switch record.

Why a reference frame instead of frame-to-frame (spec section 4/5):

  * parked: the measurement is always taken against the SAME frame, so
    sensor jitter never integrates - a sub-deadband offset simply stays
    uncommitted;
  * slow: a sub-deadband drift keeps growing against the reference until it
    crosses the deadband, then the WHOLE displacement is committed - nothing
    is thrown away;
  * blur / bad frames: nothing is committed while the match is untrusted, and
    the first clean frame commits the exact total from the reference, so a
    fast blurred sweep leaves no accumulated bias behind.

Conventions (operator-verified on this optics, 2026-11-25 / 2026-12-02):

  * the map tracks the VIEW: content displacement is converted per axis with
    ``registration.invert_map_x`` (true here: only X is mirrored) and
    ``registration.invert_map_y`` (false);
  * MAP PX = camera px of the REFERENCE objective (40x). Every displacement
    is scaled by ``reference_ppm / objective_ppm`` exactly once, here, before
    it reaches the cumulative - so the cumulative, job positions, staleness
    distances and the live FOV all share one unit at every objective.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from src.live.registration import _phase_corr, overlap_ncc

TRACK_OK = "OK"
TRACK_UNCERTAIN = "UNCERTAIN"
TRACK_LOST = "LOST"

# objective-transition states (spec section 17)
S_SURVEY = "SURVEY_40X"
S_SWITCH_100 = "SWITCHING_TO_100X"
S_SWITCH_40 = "SWITCHING_TO_40X"
S_WAIT = "WAITING_FOR_STABLE_OPTICS"
S_LOCALIZING = "LOCALIZING"
S_EXPLORE = "EXPLORING_100X"
SWITCHING_STATES = (S_SWITCH_100, S_SWITCH_40)
# consecutive-frame NCC above which the optics count as settled after a switch
OPTICS_STABLE_NCC = 0.85


@dataclass
class Step:
    """Per-frame outcome handed back to the capture loop (MAP px)."""

    dx: float = 0.0                 # committed map displacement (view convention)
    dy: float = 0.0
    disp: float = 0.0               # hypot(dx, dy)
    status: str = TRACK_OK          # OK / UNCERTAIN / LOST after this frame
    trusted: bool = False           # a trusted measurement was obtained
    note: str = ""


class LivePoseTracker:
    """Thread-safe owner of the live map pose.

    ``feed`` runs on the capture thread only; the GUI and the feature
    workers call the anchor / objective methods from their own threads.
    """

    def __init__(self, cfg: Dict, motion_width: int = 480) -> None:
        reg = cfg.get("registration", {}) or {}
        trk = cfg.get("tracking", {}) or {}
        self.invert_x = bool(reg.get("invert_map_x", True))
        self.invert_y = bool(reg.get("invert_map_y", False))
        self.deadband = float(reg.get("motion_deadband_px", 2.0))
        self.commit_px = self.deadband * float(trk.get("commit_factor", 1.5))
        self.min_response = float(trk.get("min_response", 0.20))
        self.trusted_ncc = float(trk.get("trusted_ncc", 0.88))
        self.ncc_shift_slope = float(trk.get("ncc_shift_slope", 0.36))
        self.min_ncc = float(trk.get("min_ncc", 0.55))
        self.wrap_frac = float(trk.get("wrap_frac", 0.45))
        self.texture_min = float(reg.get("texture_min_std", 3.0))
        self.hold_max_sec = float(trk.get("hold_max_sec", 1.5))
        self.uncertain_after = int(trk.get("uncertain_after_frames", 3))
        self.lost_after_sec = float(trk.get("lost_after_sec", 1.0))
        self.adopt_px = float(trk.get("adopt_px", 0.25))
        self.adopt_frames = int(trk.get("adopt_frames", 30))
        self.ref_min_px = float(trk.get("reference_min_px", 12.0))
        self.stable_frames = int(trk.get("stable_frames", 3))
        self.motion_width = int(motion_width)

        survey = cfg.get("survey", {}) or {}
        self.reference = str(survey.get("reference_objective", "40x"))
        # objective-switch prior: view-centre offset (fraction of the frame)
        # from the old objective's centre to the new one; 0 = parcentric
        self.switch_offset_frac = tuple(survey.get("switch_offset_frac", (0.0, 0.0))
                                        or (0.0, 0.0))[:2]
        ppms: Dict[str, float] = {}
        for name, spec in (survey.get("objectives") or {}).items():
            ppm = spec.get("pixels_per_micron", 1.0) if isinstance(spec, dict) else spec
            ppms[str(name)] = max(1e-9, float(ppm))
        ref_ppm = ppms.get(self.reference, 1.0)
        self.scales: Dict[str, float] = {n: ref_ppm / p for n, p in ppms.items()}
        self.scales[self.reference] = 1.0

        self._lock = threading.Lock()
        self._objective = self.reference
        self._target_objective: Optional[str] = None
        self._state = S_SURVEY
        self._cum = (0.0, 0.0)             # map px (written by set_cum)
        self._anchor_pose = (0.0, 0.0)
        self._anchor_cum = (0.0, 0.0)
        self._anchor_quality = "NONE"      # NONE / ESTIMATED / VERIFIED / REGISTERED
        self._anchor_source = "startup"
        self._staged: Optional[Tuple[Tuple[float, float], str, str]] = None
        self._session = 1                   # objective activation id (bumps at READY)
        self._generation = 1                # reset id (bumps on R)
        self._status = TRACK_OK
        self._frame_wh = (0.0, 0.0)         # camera px
        self._seq = -1
        self._t = 0.0
        self.last_correction = None         # (dx, dy, source, t) of the last anchor change

        # capture-thread-only measurement state
        self._ref: Optional[np.ndarray] = None
        self._committed = (0.0, 0.0)        # ref->cur displacement already committed
        self._marginal = False
        self._bad = 0
        self._untrusted_streak = 0
        self._hold_t0: Optional[float] = None
        self._adopt = 0
        self._stable = 0
        self._wait_prev: Optional[np.ndarray] = None   # last frame while waiting
        # re-lock after a lost lock (see _maybe_relock)
        self.relock_frames = int(trk.get("relock_frames", 5))
        self.relock_grace_frames = int(trk.get("relock_grace_frames", 60))
        self._cur_small: Optional[np.ndarray] = None
        self._lost_prev: Optional[np.ndarray] = None
        self._relock_streak = 0
        self._frames_since_ready: Optional[int] = None
        self._rescue_n = 0

    # ------------------------------------------------------------------
    # capture thread: one frame
    # ------------------------------------------------------------------
    def feed(self, seq: int, t: float, small: np.ndarray, full_w: int,
             texture_std: float) -> Step:
        """Measure one camera frame and return the committed map step."""
        with self._lock:
            state, scale = self._state, self.scales.get(self._objective, 1.0)
            self._seq, self._t = seq, t
        if self._frames_since_ready is not None:
            self._frames_since_ready += 1
        if state in SWITCHING_STATES:
            # spec §17 step 3-4: stop accumulating translation across the
            # objective transition and invalidate the previous reference
            self._ref = None
            self._committed = (0.0, 0.0)
            self._marginal = False
            self._stable = 0
            self._lost_prev, self._relock_streak = None, 0
            return self._publish(seq, t, Step(status=TRACK_UNCERTAIN,
                                              note="switching objective"))
        if state == S_WAIT:
            return self._wait_for_optics(seq, t, small, texture_std)
        if self._ref is None or self._ref.shape != small.shape:
            self._set_reference(small)
            self._cur_small = small
            return self._publish(seq, t, Step(note="reference set"))
        self._cur_small = small
        if texture_std < self.texture_min:
            return self._untrusted(seq, t, "featureless frame")

        est = self._measure(self._ref, small, full_w)
        if est is None:
            return self._untrusted(seq, t, "unreliable match")
        dx, dy, trusted = est                 # full-res CONTENT px, reference -> current
        D = (dx, dy)
        delta = (dx - self._committed[0], dy - self._committed[1])
        d = math.hypot(*delta)

        if d < self.deadband:
            # parked: nothing to commit. Keep the reference fresh (exposure /
            # focus drift must not strand us) but only while truly still.
            self._marginal = False
            if trusted and math.hypot(*D) < self.adopt_px:
                self._adopt += 1
                if self._adopt >= self.adopt_frames:
                    self._set_reference(small)
                    self._adopt = 0
            else:
                self._adopt = 0
            if trusted:
                return self._trusted(seq, t, Step(note="parked"))
            # weak match but no motion: consistent with "still here" - flag it,
            # but a parked view never escalates to TRACKING LOST
            return self._untrusted(seq, t, "parked (untrusted)", parked=True)

        # ---- movement is pending ----------------------------------------
        if not trusted:
            if self._hold_t0 is None:
                self._hold_t0 = t
            if state in SWITCHING_STATES or (t - self._hold_t0) < self.hold_max_sec:
                return self._untrusted(seq, t, "holding: untrusted motion")
            # held long enough: commit the best available estimate, flagged
            # UNCERTAIN - never freeze, never pretend it is accurate
            self._committed = D
            step = self._map_step(delta, scale)
            step.status, step.note = TRACK_UNCERTAIN, "moved (untrusted)"
            self._untrusted_streak += 1
            return self._publish(seq, t, step)

        if d < self.commit_px and not self._marginal:
            self._marginal = True            # need two consecutive frames
            return self._trusted(seq, t, Step(note="marginal"))
        self._marginal = False
        self._committed = D
        step = self._map_step(delta, scale)
        step.trusted, step.note = True, "moved"
        # Keep the SAME reference while the view is still close to it: the
        # sub-pixel estimate of a 2-3 px step is biased, but the TOTAL from a
        # frame 12+ px away is not, and committing that total supersedes the
        # small interim steps (measured: 16% loss at 0.5 px/frame otherwise).
        if math.hypot(*D) >= self.ref_min_px:
            self._set_reference(small)
        return self._trusted(seq, t, step)

    # ------------------------------------------------------------------
    def _measure(self, ref: np.ndarray, cur: np.ndarray, full_w: int):
        """(dx, dy, trusted) in full-res CONTENT px from ``ref`` to ``cur``,
        or None when the match is unusable at all."""
        s = full_w / float(ref.shape[1])
        (sx, sy), resp = cv2.phaseCorrelate(ref, cur)
        ncc = overlap_ncc(ref, cur, sx, sy)
        need_padded = (resp < self.min_response or ncc < self.min_ncc
                       or math.hypot(sx, sy) > self.wrap_frac * ref.shape[1])
        if need_padded:
            # plain phaseCorrelate aliases OR loses lock on big shifts (e.g.
            # catch-up after a blur hold or fast 100x knob sweep): rescue with
            # the zero-padded linear correlation only when plain fails. While
            # already LOST (dark / featureless view) it is tried every 3rd frame
            # only: it cannot match sensor noise and cost 31 ms/frame (22 fps)
            # on the real camera with the light off.
            self._rescue_n += 1
            if self._status != TRACK_LOST or self._rescue_n % 3 == 0:
                px, py, presp = _phase_corr(ref, cur, 1.0)
                pncc = overlap_ncc(ref, cur, px, py)
                if presp >= self.min_response and pncc >= self.min_ncc and pncc > ncc:
                    sx, sy, resp, ncc = px, py, presp, pncc
        if resp < self.min_response or ncc < self.min_ncc:
            return None
        shift = math.hypot(sx, sy) * s
        # NCC falls slowly with the shift itself (illumination gradients); a
        # blurred frame falls far below that curve (measured on real frames)
        req = self.trusted_ncc - self.ncc_shift_slope * min(shift / float(full_w), 0.5)
        return sx * s, sy * s, bool(ncc >= req)

    def _map_step(self, delta: Tuple[float, float], scale: float) -> Step:
        mx = (-delta[0] if self.invert_x else delta[0]) * scale
        my = (-delta[1] if self.invert_y else delta[1]) * scale
        return Step(dx=mx, dy=my, disp=math.hypot(mx, my))

    def _set_reference(self, small: np.ndarray) -> None:
        self._ref = small
        self._committed = (0.0, 0.0)
        self._marginal = False
        self._adopt = 0

    def _trusted(self, seq: int, t: float, step: Step) -> Step:
        self._bad = 0
        self._hold_t0 = None
        self._lost_prev, self._relock_streak = None, 0
        if self._untrusted_streak:
            self._untrusted_streak = 0
        step.status, step.trusted = TRACK_OK, True
        return self._publish(seq, t, step)

    def _still(self, prev: np.ndarray, cur: np.ndarray) -> bool:
        """True when ``cur`` shows the SAME, unmoved view as ``prev`` (high NCC
        and a sub-pixel phase shift) - a settled stage and settled optics. A
        motion-blurred sweep is smooth but NOT still: it moves every frame."""
        if prev is None or prev.shape != cur.shape:
            return False
        (sx, sy), resp = cv2.phaseCorrelate(prev, cur)
        if math.hypot(sx, sy) >= 1.0 or resp < 0.5:
            return False
        return float(overlap_ncc(prev, cur, 0.0, 0.0)) >= OPTICS_STABLE_NCC

    def _maybe_relock(self) -> bool:
        """Tracking is untrusted. Once the view has been genuinely STILL for
        ``relock_frames`` consecutive frames, re-arm the reference and resume:
        a lost lock must never be a dead end.

        Covers READY pressed before the turret had turned (the old objective's
        frames looked settled and became the reference), a long blur, or a
        blank field. Motion that happened while untracked is unknowable, so a
        previously verified anchor is honestly downgraded to ESTIMATED unless
        the post-switch verification is about to run anyway."""
        small = self._cur_small
        prev = self._lost_prev
        self._lost_prev = small
        if float(small.std()) < self.texture_min or not self._still(prev, small):
            self._relock_streak = 0
            return False
        self._relock_streak += 1
        grace = (self._state == S_LOCALIZING
                 or (self._frames_since_ready is not None
                     and self._frames_since_ready <= self.relock_grace_frames))
        if self._relock_streak < self.relock_frames or not (grace or self._status == TRACK_LOST):
            return False
        self._set_reference(small)
        self._bad, self._hold_t0, self._untrusted_streak = 0, None, 0
        self._lost_prev, self._relock_streak = None, 0
        self._frames_since_ready = None
        with self._lock:
            self._status = TRACK_OK
            if (self._state != S_LOCALIZING
                    and self._anchor_quality in ("VERIFIED", "REGISTERED")):
                self._anchor_quality = "ESTIMATED"
                self._anchor_source = ("re-locked after tracking loss - position "
                                       "approximate, RELOCATE to verify")
        return True

    def _untrusted(self, seq: int, t: float, note: str, parked: bool = False) -> Step:
        if not parked and self._maybe_relock():
            return self._publish(seq, t, Step(status=TRACK_OK, trusted=True,
                                              note="re-locked on a still view"))
        if self._hold_t0 is None:
            self._hold_t0 = t
        self._bad += 1
        held = t - self._hold_t0
        status = self._status
        if self._bad >= self.uncertain_after:
            status = TRACK_UNCERTAIN
        if not parked and held >= self.lost_after_sec:
            status = TRACK_LOST
        return self._publish(seq, t, Step(status=status, note=note))

    def _wait_for_optics(self, seq: int, t: float, small: np.ndarray,
                         texture_std: float) -> Step:
        """READY pressed: wait for a usable, SETTLED image, then start fresh."""
        ok = texture_std >= self.texture_min and self._still(self._wait_prev, small)
        self._wait_prev = small
        self._stable = self._stable + 1 if ok else 0
        if self._stable < self.stable_frames:
            return self._publish(seq, t, Step(status=TRACK_UNCERTAIN,
                                              note="waiting for stable optics"))
        self._stable = 0
        self._set_reference(small)
        self._bad, self._hold_t0, self._untrusted_streak = 0, None, 0
        with self._lock:
            if self._target_objective is not None:
                self._objective = self._target_objective
                self._target_objective = None
            if self._staged is not None:
                pose, quality, source = self._staged
            else:
                pose, quality, source = self._live_locked(), "ESTIMATED", "switch"
            self._anchor_pose = (float(pose[0]), float(pose[1]))
            self._anchor_cum = self._cum
            self._anchor_quality, self._anchor_source = quality, source
            self._staged = None
            self._state = S_LOCALIZING
            self._session += 1
        return self._publish(seq, t, Step(note="optics ready"))

    def _publish(self, seq: int, t: float, step: Step) -> Step:
        with self._lock:
            self._status = step.status
        return step

    # ------------------------------------------------------------------
    # capture thread: cumulative + frame size
    # ------------------------------------------------------------------
    def set_cum(self, cx: float, cy: float) -> None:
        with self._lock:
            self._cum = (float(cx), float(cy))

    def set_frame_size(self, w: int, h: int) -> None:
        with self._lock:
            self._frame_wh = (float(w), float(h))

    def note_scale_change(self) -> Optional[float]:
        """Map scale of the active objective (call each frame; the capture
        loop rescales its camera-px thresholds when this value changes)."""
        with self._lock:
            return self.scales.get(self._objective, 1.0)

    # ------------------------------------------------------------------
    # GUI / worker threads: anchors and objective transitions
    # ------------------------------------------------------------------
    def _live_locked(self) -> Tuple[float, float]:
        return (self._anchor_pose[0] + self._cum[0] - self._anchor_cum[0],
                self._anchor_pose[1] + self._cum[1] - self._anchor_cum[1])

    def live_pose(self) -> Tuple[float, float]:
        with self._lock:
            return self._live_locked()

    def pose_at(self, cum) -> Tuple[float, float]:
        """The unified pose formula (spec §7) for a PAST cumulative: where a
        capture taken at cumulative ``cum`` sits given the CURRENT anchor.
        Valid only within the anchor's session/generation (no reset between)."""
        with self._lock:
            return (self._anchor_pose[0] + float(cum[0]) - self._anchor_cum[0],
                    self._anchor_pose[1] + float(cum[1]) - self._anchor_cum[1])

    @property
    def anchor(self) -> Dict:
        with self._lock:
            return {"pose": self._anchor_pose, "cum": self._anchor_cum,
                    "quality": self._anchor_quality, "source": self._anchor_source,
                    "session": self._session, "generation": self._generation}

    def set_anchor(self, pose, cum=None, quality: str = "REGISTERED",
                   source: str = "") -> Tuple[float, float]:
        """Declare a TRUSTED pose. ``cum`` is the cumulative displacement at
        the moment that pose was observed (default: now), so the live pose
        keeps every movement measured since then. Returns the correction
        (dx, dy) applied to the live pose."""
        with self._lock:
            before = self._live_locked()
            self._anchor_pose = (float(pose[0]), float(pose[1]))
            self._anchor_cum = self._cum if cum is None else (float(cum[0]), float(cum[1]))
            self._anchor_quality, self._anchor_source = quality, source
            after = self._live_locked()
            corr = (after[0] - before[0], after[1] - before[1])
            self.last_correction = (corr[0], corr[1], source, time.perf_counter())
            if quality in ("VERIFIED", "REGISTERED"):
                self._status = TRACK_OK
            return corr

    def stage_anchor(self, pose, quality: str = "ESTIMATED",
                     source: str = "switch") -> None:
        """Pose to adopt when the operator confirms the new optics."""
        with self._lock:
            self._staged = ((float(pose[0]), float(pose[1])), quality, source)

    def request_objective(self, name: str) -> bool:
        """Objective button pressed (spec §17): save the trusted live pose,
        freeze translation accumulation until the operator confirms the new
        optics are in place, and keep the old objective's scale active until
        that confirmation."""
        with self._lock:
            name = str(name)
            if name not in self.scales:
                return False
            # clicking the already-active objective while waiting cancels
            # the pending switch and returns cleanly to the prior mode
            if name == self._objective and self._state in SWITCHING_STATES + (S_WAIT,):
                # cancel (also while waiting for the optics to settle)
                self._target_objective = None
                self._staged = None
                self._wait_prev = None
                self._state = (S_EXPLORE if self._objective != self.reference
                               else S_SURVEY)
                return True
            if name == self._objective and self._state in (S_SURVEY, S_EXPLORE):
                return False
            self._target_objective = name
            # parcentric prior (spec section 17): the new view centre sits
            # where the old one was, plus the configured offset (a fraction of
            # the frame, in the NEW objective's map scale and view convention)
            fx, fy = self.switch_offset_frac
            sc = self.scales.get(name, 1.0)
            ox = float(fx) * self._frame_wh[0] * sc * (-1.0 if self.invert_x else 1.0)
            oy = float(fy) * self._frame_wh[1] * sc * (-1.0 if self.invert_y else 1.0)
            x, y = self._live_locked()
            self._staged = ((x + ox, y + oy), "ESTIMATED",
                            f"switch {self._objective}->{name}")
            self._state = (S_SWITCH_100 if name != self.reference else S_SWITCH_40)
            return True

    def confirm_ready(self) -> bool:
        """OBJECTIVE READY pressed -> wait for a usable image."""
        with self._lock:
            if self._state not in SWITCHING_STATES:
                return False
            self._state = S_WAIT
        self._wait_prev = None
        self._frames_since_ready = 0
        return True

    def finish_localizing(self, verified: bool, detail: str = "") -> None:
        with self._lock:
            if self._state != S_LOCALIZING:
                return
            if verified:
                self._anchor_quality = "VERIFIED"
                self._status = TRACK_OK
            else:
                self._anchor_quality = "ESTIMATED"
            if detail:
                self._anchor_source = detail
            self._state = S_EXPLORE if self._objective != self.reference else S_SURVEY

    def reset(self) -> None:
        """Reset Scan (hotkey R): back to the reference objective."""
        with self._lock:
            self._objective = self.reference
            self._target_objective = None
            self._state = S_SURVEY
            self._cum = (0.0, 0.0)
            self._anchor_pose = (0.0, 0.0)
            self._anchor_cum = (0.0, 0.0)
            self._anchor_quality, self._anchor_source = "NONE", "reset"
            self._staged = None
            self._session += 1
            self._generation += 1
            self._status = TRACK_OK
        self._ref = None        # capture thread re-arms on its next frame

    # ------------------------------------------------------------------
    # reads
    # ------------------------------------------------------------------
    @property
    def objective(self) -> str:
        with self._lock:
            return self._objective

    @property
    def objective_state(self) -> str:
        with self._lock:
            return self._state

    @property
    def session(self) -> int:
        with self._lock:
            return self._session

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def is_switching(self) -> bool:
        with self._lock:
            return self._state in SWITCHING_STATES

    def accepts_auto(self) -> bool:
        """AUTO fields are only captured once the objective is settled."""
        with self._lock:
            return self._state in (S_SURVEY, S_EXPLORE, S_LOCALIZING)

    def snapshot(self) -> Dict:
        """Plain dict for the GUI / job metadata (thread-safe copy)."""
        with self._lock:
            scale = self.scales.get(self._objective, 1.0)
            x, y = self._live_locked()
            return {
                "x": x, "y": y,
                "w": self._frame_wh[0] * scale, "h": self._frame_wh[1] * scale,
                "cam_w": self._frame_wh[0], "cam_h": self._frame_wh[1],
                "valid": self._status != TRACK_LOST,
                "status": self._status,
                "objective": self._objective,
                "target_objective": self._target_objective,
                "objective_state": self._state,
                "anchor_quality": self._anchor_quality,
                "anchor_source": self._anchor_source,
                "session": self._session,
                "generation": self._generation,
                "scale": scale,
                "cum_x": self._cum[0], "cum_y": self._cum[1],
                "seq": self._seq, "t": self._t,
                "last_correction": self.last_correction,
            }
