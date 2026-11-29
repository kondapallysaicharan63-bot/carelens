"""Deterministic synthetic fixtures + Python reference outputs, shared with the TypeScript port.

``python -m carelens.fixtures``          regenerate ``shared/fixtures/*.json``
``python -m carelens.fixtures --check``  regenerate in memory; exit 1 on any difference (CI)

Synthetic data only (never footage). Every fixture is
``{"name","description","input_level","params_version","input","expected","tolerance"}``.
Inputs are rounded to 6 decimals *before* the reference runs, so the committed input
reproduces the committed output exactly. Not a medical device.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from . import pose as P
from dataclasses import replace
from datetime import datetime

from .events import FallDetector, InactivityDetector
from .features import FeatureExtractor
from .tracking import PresenceTracker
from .params import PARAMS
from .hrv import run_hrv, synth_rr, truth_hrv, with_ectopics, without_beats
from .ppg import run_contact_ppg, synth_trace
from .rppg import run_face_rppg, synth_face_trace
from .synth import ASPECT, Scenario, Segment
from . import synth as SY
from .mobility import MOBILITY_INDICES, run_mobility
from .tremor import run_tremor, synth_hand
from .blink import run_blink, synth_face
from .events import ActivitySummary, ActivityTimeline
from .vitals import BreathingRateEstimator, HeartRateEstimator
from . import audio as AU
from . import sleep_sounds as SL

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "shared" / "fixtures"
DP = 6
PENDING_FILE = "pending.json"   # hand-maintained list of fixtures with no TS port yet
# Landmarks the features/events code actually reads (core + face + legs), in MediaPipe order.
LM_INDICES = [P.NOSE, P.L_EYE, P.R_EYE, P.L_EAR, P.R_EAR, P.L_SHOULDER, P.R_SHOULDER,
              P.L_HIP, P.R_HIP, P.L_KNEE, P.R_KNEE, P.L_ANKLE, P.R_ANKLE]
LM_FILL_VISIBILITY = 0.2   # synth.py gives unmodelled landmarks this (sub-threshold) visibility


def _round(x):
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    if isinstance(x, np.ndarray):
        return _round(x.tolist())
    if isinstance(x, (float, np.floating)):
        return round(float(x), DP)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ------------------------------------------------------------------ runners (reference)

def run_hr_trace(inp: dict) -> dict:
    """Green-channel HR at ROI-trace level, via HeartRateEstimator.update_roi (the pipeline path)."""
    est = HeartRateEstimator(method="green")
    fps, n = inp["fps"], len(inp["green"])
    bright, motion = inp["brightness"], inp["motion"]
    for i in range(n):
        t = i / fps
        b = bright[i] if isinstance(bright, list) else bright
        m = motion[i] if isinstance(motion, list) else motion
        est.update_roi(t, inp["green"][i], b, m)
    return {"estimates": _round(est.estimates)}


def run_breathing_trace(inp: dict) -> dict:
    est = BreathingRateEstimator()
    fps = inp["fps"]
    for i, y in enumerate(inp["chest_y_px"]):
        t = i / fps
        est.update_displacement(t, y)
    return {"estimates": _round(est.estimates)}


def _landmarks(frame: list, indices: list) -> np.ndarray:
    lm = np.zeros((P.N_LANDMARKS, 3), np.float32)
    lm[:, 2] = LM_FILL_VISIBILITY
    for k, row in zip(indices, frame):
        lm[k] = row
    return lm


def run_landmarks(inp: dict) -> dict:
    """FeatureExtractor -> FallDetector + InactivityDetector over raw (untracked) landmarks."""
    fps, cfg = inp["fps"], inp.get("config", {})
    indices = inp["landmark_indices"]
    feats = FeatureExtractor(aspect=inp["aspect"])
    fall = FallDetector()
    inact = InactivityDetector(seconds=cfg.get("inactivity_seconds", PARAMS.events.inactivity.seconds))
    events, features, last_sec = [], [], None
    for i, frame in enumerate(inp["landmarks"]):
        t = i / fps
        s = feats.update(t, _landmarks(frame, indices) if frame is not None else None)
        if last_sec != math.floor(t):   # one sample per whole second
            last_sec = math.floor(t)
            features.append({"t": round(t, 3), "present": s.present, "posture": s.posture,
                             "torso_angle_deg": s.torso_angle, "motion": s.motion})
        for det in (fall, inact):
            ev = det.update(s)
            if ev:
                events.append({"kind": ev.kind, "t_onset": ev.t_onset, "t_confirmed": ev.t_confirmed,
                               "trigger": ev.details.get("trigger")})
    return _round({"events": events, "features_1hz": features})


def run_pose_chain(inp: dict) -> dict:
    """The whole browser pose chain: landmarks -> PresenceTracker -> FeatureExtractor -> FallDetector +
    InactivityDetector, wired exactly as in ``pipeline.run`` (camera gaps, held frames). Frame times are
    ``t[]`` (default ``i/fps``); ``gaps = [[frame_index, gap_s], ...]`` marks outages before a frame."""
    fps, cfg, aspect = inp["fps"], inp.get("config", {}), inp["aspect"]
    indices = inp["landmark_indices"]
    gaps = {int(i): g for i, g in inp.get("gaps", [])}
    feats = FeatureExtractor(aspect=aspect)
    tracker = PresenceTracker()
    fall = FallDetector()
    inact = InactivityDetector(seconds=cfg.get("inactivity_seconds", PARAMS.events.inactivity.seconds))
    events, features, postures, presence, framings = [], [], [], [], []
    last_sec, s = None, None
    for i, frame in enumerate(inp["landmarks"]):
        t = inp["t"][i] if "t" in inp else i / fps
        gap = gaps.get(i, 0.0)
        if gap > 0:
            tracker.skip_gap(gap)
            feats.reset()
            fall.pause(gap)
            inact.pause(gap)
        lm = _landmarks(frame, indices) if frame is not None else None
        lm, held = tracker.update(t, lm, aspect)
        s = replace(s, t=t) if (held and s is not None) else feats.update(t, lm)
        state = "held" if held else ("present" if s.present else "absent")
        if not presence or presence[-1]["state"] != state:
            presence.append({"t": round(t, 3), "state": state})
        if not postures or postures[-1]["posture"] != s.posture:
            postures.append({"t": round(t, 3), "posture": s.posture})
        if not framings or framings[-1]["framing"] != s.framing:
            framings.append({"t": round(t, 3), "framing": s.framing})
        if last_sec != math.floor(t):
            last_sec = math.floor(t)
            features.append({"t": round(t, 3), "present": s.present, "posture": s.posture,
                             "torso_angle_deg": s.torso_angle, "motion": s.motion})
        for det in (fall, inact):
            ev = det.update(s, held=True) if (held and det is fall) else det.update(s)
            if ev:
                events.append({"kind": ev.kind, "t_onset": ev.t_onset, "t_confirmed": ev.t_confirmed,
                               "trigger": ev.details.get("trigger")})
    out = {"events": events, "features_1hz": features, "posture_runs": postures, "presence_runs": presence}
    if inp.get("report_framing"):   # W12 desk-framing fixtures
        out["framing_runs"] = framings
    return _round(out)


def run_activity(inp: dict) -> dict:
    """The pose chain (as ``run_pose_chain``: tracker, held frames, camera gaps) feeding ``ActivityTimeline`` and
    ``ActivitySummary``. ``start`` is the naive wall-clock start of the clip (hour buckets). Frame times are ``t[]``."""
    fps, aspect, indices = inp["fps"], inp["aspect"], inp["landmark_indices"]
    gaps = {int(i): g for i, g in inp.get("gaps", [])}
    feats, tracker = FeatureExtractor(aspect=aspect), PresenceTracker()
    timeline = ActivityTimeline(datetime.strptime(inp["start"], "%Y-%m-%d %H:%M:%S"))
    summary = ActivitySummary()
    s = None
    for i, frame in enumerate(inp["landmarks"]):
        t = inp["t"][i] if "t" in inp else i / fps
        if gaps.get(i, 0.0) > 0:
            tracker.skip_gap(gaps[i])
            feats.reset()
        lm, held = tracker.update(t, _landmarks(frame, indices) if frame is not None else None, aspect)
        s = replace(s, t=t) if (held and s is not None) else feats.update(t, lm)
        timeline.update(s)
        summary.update(s)
    return _round({"timeline": {h: dict(v) for h, v in timeline.to_dict().items()}, "summary": summary.to_dict()})


RUNNERS: dict[str, Callable[[dict], dict]] = {
    "roi_trace_hr": run_hr_trace,
    "chest_trace_breathing": run_breathing_trace,
    "landmarks": run_landmarks,
    "pose_chain": run_pose_chain,
    "ppg_contact": run_contact_ppg,
    "ppg_hrv": run_hrv,
    "face_rppg": run_face_rppg,
    "audio_envelope": AU.run_audio_envelope,
    "audio_breath_env": AU.run_breath_env,
    "audio_label_events": AU.run_label_events,
    "sleep_bumps": SL.run_sleep_bumps,
    "sleep_env": SL.run_sleep_env,
    "sound_cue": SL.run_sound_cue,
    "mobility": run_mobility,
    "tremor": run_tremor,
    "blink": run_blink,
    "activity": run_activity,
}

TOL_VITALS = {"value_bpm": 0.5, "quality": 0.05, "t_s": 0.05, "reported": "exact",
              "estimate_count": "exact"}
TOL_PPG = {"bpm": 0.3, "quality": 0.03, "t_s": 0.05, "ibi_ms": 5.0, "snr": 0.05, "pi": 0.01,
           "reported": "exact", "reason": "exact", "update_count": "exact"}
TOL_HRV = {"hrv_ms": 0.5, "bpm": 0.3, "reported": "exact", "reason": "exact"}
TOL_RPPG = {"bpm": 0.3, "quality": 0.03, "t_s": 0.05, "snr": 0.05,
            "reported": "exact", "reason": "exact", "update_count": "exact"}
TOL_AUDIO_ENV = {"env_log10": 1e-4, "reported": "exact"}
TOL_BREATH_SOUND = {"bpm": 0.3, "quality": 0.03, "t_s": 0.05, "snr": 0.05,
                    "reported": "exact", "reason": "exact", "update_count": "exact"}
TOL_AUDIO_EVENTS = {"event_count": "exact", "t_start": "exact", "t_end": "exact", "peak_score": "exact", "t_s": 0.05}
TOL_SLEEP = {"sleep_time_s": 0.05, "sleep_rate": 0.05, "count": "exact", "no_sound_gaps": "exact", "cues": "exact"}
TOL_MOBILITY = {"mob_time_s": 0.1, "speed_m_s": 0.02, "distance_m": 0.1, "cadence_spm": 1.0, "quality": 0.05,
                "reported": "exact", "reason": "exact", "reps": "exact", "partial_rises": "exact", "stands": "exact",
                "n_segments": "exact", "n_not_side_on": "exact", "rep_in_progress": "exact"}
TOL_TREMOR = {"freq_hz": 0.05, "amp_rel": 0.01, "prominence": 0.01, "reported": "exact", "reason": "exact", "n_frames": "exact"}
TOL_BLINK = {"blink_t_s": 0.05, "blink_rate": 0.05, "perclos": 0.005, "ear": 0.005, "quality": 0.01, "reported": "exact",
             "reason": "exact", "long_closures": "exact", "n_blinks": "exact", "window_s": 0.1}
TOL_ACTIVITY = {"act_time_s": 0.1, "reported": "exact", "reason": "exact"}
TOL_EVENTS = {"event_time_s": 0.1, "kind": "exact", "event_count": "exact",
              "torso_angle_deg": 0.05, "motion": 0.01, "posture": "exact"}


def _fixture(name, description, level, inp, tolerance) -> dict:
    inp = _round(inp)
    return {"name": name, "description": description, "input_level": level,
            "params_version": PARAMS.version, "input": inp,
            "expected": _round(RUNNERS[level](inp)), "tolerance": tolerance}


# ------------------------------------------------------------------ generators

def _hr(name, bpm, seed, desc, dur=60.0, fps=30.0, motion_burst=None, light_step=None):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * fps)) / fps
    green = (110 + 0.35 * np.sin(2 * np.pi * bpm / 60 * t + rng.uniform(0, 6.28))
             + 0.2 * np.sin(2 * np.pi * 0.05 * t) + rng.normal(0, 0.12, t.size))
    motion = np.full(t.size, 0.02)
    bright = np.full(t.size, 120.0)
    if motion_burst:
        motion[(t >= motion_burst[0]) & (t < motion_burst[1])] = 0.4
    if light_step:
        bright[t >= light_step] = 25.0
    inp = {"fps": fps, "green": green,
           "brightness": bright.tolist() if light_step else 120.0,
           "motion": motion.tolist() if motion_burst else 0.02,
           "truth_bpm": bpm}
    return _fixture(name, desc, "roi_trace_hr", inp, TOL_VITALS)


def _br(name, bpm, seed, dur=75.0, fps=15.0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * fps)) / fps
    y = (1.5 * np.sin(2 * np.pi * bpm / 60 * t + rng.uniform(0, 6.28))
         + 0.15 * np.sin(2 * np.pi * 0.02 * t) + rng.normal(0, 0.1, t.size))
    return _fixture(
        name, f"Chest vertical displacement (px) at {bpm} breaths/min with noise.",
        "chest_trace_breathing", {"fps": fps, "chest_y_px": y, "truth_breaths_per_min": bpm},
        TOL_VITALS)


def _lm(name, desc, segs, seed, config=None, fps=15.0):
    scn = Scenario(segs, jitter=0.0008, seed=seed)
    frames = []
    for i in range(int(scn.duration * fps)):
        lm = scn.pose_landmarks(i / fps)
        frames.append(None if lm is None else lm[LM_INDICES].tolist())
    inp = {"fps": fps, "aspect": ASPECT, "landmark_indices": LM_INDICES, "landmarks": frames}
    if config:
        inp["config"] = config
    return _fixture(name, desc, "landmarks", inp, TOL_EVENTS)


def _chain(name, desc, segs, seed, fps=15.0, dropouts=(), gaps=(), config=None, level="pose_chain", tol=None, extra=None):
    """pose_chain fixture: scenario landmarks with ``dropouts`` [(t0, t1)) set to no-person and camera ``gaps``
    [(t_observed, gap_s)] (timestamps after a gap jump by gap_s; the pipeline is told via ``gaps``)."""
    scn = Scenario(segs, jitter=0.0008, seed=seed)
    frames, times, gap_list, jump = [], [], [], 0.0
    pending = sorted(gaps)
    for i in range(int(scn.duration * fps)):
        t_obs = i / fps
        while pending and t_obs >= pending[0][0] - 1e-9:
            g = pending.pop(0)[1]
            jump += g
            gap_list.append([i, g])
        lm = scn.pose_landmarks(t_obs)
        if any(a <= t_obs < b for a, b in dropouts):
            lm = None
        frames.append(None if lm is None else lm[LM_INDICES].tolist())
        times.append(t_obs + jump)
    inp = {"fps": fps, "aspect": ASPECT, "landmark_indices": LM_INDICES, "landmarks": frames, "t": times}
    if gap_list:
        inp["gaps"] = gap_list
    if config:
        inp["config"] = config
    inp.update(extra or {})
    return _fixture(name, desc, level, inp, tol or TOL_EVENTS)


def _ppg(name, desc, dur=40.0, bpm=72.0, seed=0, **kw):
    tr = synth_trace(dur, bpm, seed=seed, **kw)
    inp = {k: [round(v, 4) for v in tr[k]] for k in ("t", "r", "g", "b", "clip_frac")}
    inp["truth_bpm"] = bpm
    return _fixture(name, desc, "ppg_contact", inp, TOL_PPG)


def _hrv(name, desc, dur, rmssd, seed, ectopic=(), missed=(), noise=0.05):
    """Fingertip trace whose beats follow a known RR series (true RMSSD ``rmssd`` ms); ``ectopic`` / ``missed`` are beat indices."""
    bt = synth_rr(dur + 10, rmssd, seed=seed)
    t_rmssd, t_sdnn = truth_hrv(np.diff(bt) * 1000.0)
    if ectopic:
        bt = with_ectopics(bt, ectopic)
    if missed:
        bt = without_beats(bt, missed)
    tr = synth_trace(dur, beat_times=bt, seed=seed, noise=noise)
    inp = {k: [round(v, 4) for v in tr[k]] for k in ("t", "r", "g", "b", "clip_frac")}
    inp["truth_rmssd_ms"], inp["truth_sdnn_ms"] = round(t_rmssd, 3), round(t_sdnn, 3)
    return _fixture(name, desc, "ppg_hrv", inp, TOL_HRV)


def _rppg(name, desc, dur=32.0, bpm=72.0, seed=0, skin="medium", **kw):
    kw.setdefault("noise", 0.03)
    tr = synth_face_trace(dur, bpm, skin=skin, seed=seed, **kw)
    inp = {"t": [round(v, 4) for v in tr["t"]],
           "roi_rgb": [None if r is None else [round(c, 3) for c in r] for r in tr["roi_rgb"]],
           "roi_px": tr["roi_px"], "face_motion": [round(v, 3) for v in tr["face_motion"]],
           "brightness": [round(v, 2) for v in tr["brightness"]], "truth_bpm": bpm, "skin": skin}
    if min(tr["skin_frac"]) < 1.0:
        inp["skin_frac"] = [round(v, 3) for v in tr["skin_frac"]]
    return _fixture(name, desc, "face_rppg", inp, TOL_RPPG)


def _audio_env(name, desc, x):
    return _fixture(name, desc, "audio_envelope", {"fs": PARAMS.audio.fs_hz, "pcm_b64": AU.encode_pcm(x)}, TOL_AUDIO_ENV)


def _breath(name, desc, dur=50.0, bpm=15.0, seed=0, speech=None, clip=None, speech_mod=None, **kw):
    """Envelope-level breath-sound fixture. ``speech`` = (t0, t1): YAMNet Speech scores high in that span, and the
    envelope gets a syllabic (4 Hz) modulation; ``clip`` = (t0, t1, frac): per-frame clip fraction in that span."""
    fs = PARAMS.audio.fs_hz / PARAMS.audio.envelope.hop
    env = AU.synth_breath_envelope(dur, bpm, seed=seed, **kw)
    t = np.arange(env.size) / fs
    inp: dict = {"fs_env": fs, "truth_bpm": bpm}
    if speech is not None:
        m = (t >= speech[0]) & (t < speech[1])
        env = env + m * 0.5 * np.sin(2 * np.pi * 4.0 * t)
        rng = np.random.default_rng(seed + 1000)
        hop = PARAMS.audio.yamnet.hop_samples / PARAMS.audio.fs_hz
        frames = np.arange(AU.YAMNET_WINDOW_S, dur, hop)
        inp["speech"] = [[float(tt), float(np.clip((0.8 if speech[0] <= tt < speech[1] else 0.02) + abs(rng.normal(0, 0.05)), 0, 1))]
                         for tt in frames]
    if clip is not None:
        inp["clip"] = [clip[2] if clip[0] <= tt < clip[1] else 0.0 for tt in t]
    inp["env"] = [round(float(v), 3) for v in env]
    return _fixture(name, desc, "audio_breath_env", inp, TOL_BREATH_SOUND)


def _scores(name, desc, n, hits, seed=0, floor=0.03, noise=0.02, hop=0.48, label="Cough"):
    """Cough-score fixture: ``hits`` = {frame_index: score} over a noisy floor."""
    rng = np.random.default_rng(seed)
    s = floor + np.abs(rng.normal(0.0, noise, n))
    for i, v in hits.items():
        s[i] = v
    frames = [[round(AU.YAMNET_WINDOW_S + i * hop, 6), round(float(v), 6)] for i, v in enumerate(s)]
    return _fixture(name, desc, "audio_label_events", {"label": label, "frames": frames}, TOL_AUDIO_EVENTS)


def _audio_fixtures() -> list:
    x = AU.synth_shaped_noise(3.0, seed=401)
    x[24000:24300] = np.clip(x[24000:24300] * 40.0, -1.0, 1.0)   # an overdriven burst: clip_frac > 0 in a few frames
    return [
        _audio_env("audio_envelope_shaped_noise",
                   "3 s of synthetic coloured noise at 16 kHz (slow modulation, a click, a clipped burst): the 50 Hz log "
                   "band-power envelope and per-frame clip fraction.", x),
        _breath("audio_breath_8bpm", "Synthetic breath-sound envelope (50 Hz), 8 breaths/min, one bump per breath.", 50, 8, 301),
        _breath("audio_breath_12bpm", "12 breaths/min.", 50, 12, 302),
        _breath("audio_breath_18bpm", "18 breaths/min.", 50, 18, 303),
        _breath("audio_breath_30bpm",
                "30 breaths/min, one broad bump per breath: the single-bump evidence (bump spans most of the interval, no "
                "alternation, no line at 15/min) is clear, so 30 is reported.", 50, 30, 304),
        _breath("audio_breath_double_peaks_15bpm",
                "15 breaths/min with inhale AND exhale audible (two bumps per breath, exhale half as loud): the bumps "
                "alternate, so the true 15/min is reported, not the 30/min bump rate.", 50, 15, 305, double=True, exhale=0.5),
        _breath("audio_breath_double_equal_15bpm",
                "Inhale and exhale equally loud and short (two equal bumps per breath, 15/min): fundamentally ambiguous with "
                "30/min single bumps of a narrower shape, so withheld (reason ambiguous), never a 2x or 1/2x number.",
                50, 15, 309, double=True, exhale=1.0),
        _breath("audio_breath_talking", "15 breaths/min; the person talks 22-32 s (YAMNet Speech high, syllabic envelope): "
                "withheld as talking until the speech leaves the 30 s window, then ok again.", 70, 15, 306, speech=(22.0, 32.0)),
        _breath("audio_breath_too_quiet", "Almost no envelope variation (muted or distant microphone): too_quiet.",
                50, 15, 307, amp=0.03, jitter=0.03, drift=0.02),
        _breath("audio_breath_clipping", "15 breaths/min; 8 % of samples clip 15-25 s (gain too high): clipping until it leaves the 30 s window, then ok.",
                65, 15, 308, clip=(15.0, 25.0, 0.08)),
        _scores("audio_cough_single", "One cough (a short burst of high Cough scores): one event.", 62,
                {19: 0.38, 20: 0.85, 21: 0.68, 22: 0.43, 23: 0.21}, 501),
        _scores("audio_cough_bout_merge",
                "Bout 1: two bursts 0.96 s apart (merged); a single cough; one more cough; two single frames 1.44 s apart "
                "(inside the refractory time: absorbed). Four events.", 62,
                {20: 0.8, 21: 0.6, 22: 0.1, 23: 0.7, 32: 0.9, 33: 0.4, 38: 0.6, 48: 0.7, 51: 0.7}, 502),
        _scores("audio_cough_borderline_hysteresis",
                "Scores that hover: 0.499/0.45 plateaus never start an event; 0.55 then 0.42, 0.33 stays on until 0.29; a "
                "later 0.52 stays on through exactly 0.30 and ends at 0.299. Two events.", 62,
                {5: 0.45, 6: 0.45, 7: 0.499, 8: 0.45, 15: 0.55, 16: 0.42, 17: 0.33, 18: 0.29, 19: 0.4,
                 30: 0.52, 31: 0.31, 32: 0.30, 33: 0.299, 34: 0.45,
                 45: 0.4, 46: 0.35}, 503),
        _scores("audio_cough_sustained_noise",
                "A minute of loud non-cough noise: Cough scores wander 0.1-0.45, never reaching the start threshold. No events.", 125,
                {i: 0.1 + 0.35 * abs(np.sin(i * 0.37)) * abs(np.cos(i * 0.11)) for i in range(125)}, 504),
        _scores("audio_cough_speech_only", "Someone talking: Cough scores stay low with a few 0.25-0.35 blips. No events.", 62,
                {10: 0.25, 11: 0.35, 25: 0.3, 40: 0.28, 41: 0.33}, 505),
    ]


def _label_frames(name, desc, label, frames):
    """Label-event fixture from explicit (possibly sparse) ``[t, score]`` frames."""
    return _fixture(name, desc, "audio_label_events", {"label": label, "frames": [[round(t, 6), round(v, 6)] for t, v in frames]}, TOL_AUDIO_EVENTS)


def _sleep_bumps(name, desc, bumps, spikes=None, speech=None):
    inp: dict = {"bumps": [round(b, 3) for b in bumps]}
    if spikes:
        inp["spikes"] = [[round(a, 3), round(b, 3)] for a, b in spikes]
    if speech:
        inp["speech"] = [[round(t, 3), round(v, 3)] for t, v in speech]
    return _fixture(name, desc, "sleep_bumps", inp, TOL_SLEEP)


def _regular_bumps(t0, t1, bpm=14.0, seed=0, jit=0.1, irregular=0.0):
    """Breath-bump times at ``bpm`` in [t0, t1) with small timing jitter (sd ``jit`` s); ``irregular`` shifts each by +-that x period.
    The first bump is exactly at ``t0`` (so a gap before it is exact)."""
    rng = np.random.default_rng(seed)
    per = 60.0 / bpm
    n = int(math.floor((t1 - t0) / per))
    out = [t0 + k * per + float(rng.normal(0.0, jit)) + float(rng.uniform(-irregular, irregular)) * per for k in range(n)]
    out[0] = t0
    return out


def _with_gaps(spans, gaps, bpm=14.0, seed=0, irregular=0.0):
    """Consecutive regular stretches of the given lengths (s) separated by exact peak-to-peak gaps (s)."""
    out: list = []
    t = 0.0
    for i, ln in enumerate(spans):
        seg = _regular_bumps(t, t + ln, bpm, seed + i, irregular=irregular if i == 0 else 0.0)
        out += seg
        t = seg[-1] + (gaps[i] if i < len(gaps) else 0.0)
    return out


def _speech_frames(dur, t_a, t_b, seed=0):
    rng = np.random.default_rng(seed)
    hop = PARAMS.audio.yamnet.hop_samples / PARAMS.audio.fs_hz
    return [[AU.YAMNET_WINDOW_S + i * hop,
             float(np.clip((0.8 if t_a <= AU.YAMNET_WINDOW_S + i * hop < t_b else 0.02) + abs(rng.normal(0, 0.05)), 0, 1))]
            for i in range(int((dur - AU.YAMNET_WINDOW_S) / hop))]


def _sleep_env(name, desc, dur, gaps=(), seed=0, speech=None, bursts=(), irregular=(), pair=None, width=0.5, head_silence=0.0):
    fs = PARAMS.audio.fs_hz / PARAMS.audio.envelope.hop
    starts = SL.synth_breath_starts(dur, 14.0, gaps, seed=seed, irregular=irregular)
    env = SL.synth_envelope_from_starts(starts, dur, seed=seed, bursts=bursts, pair=pair, width=width)
    if head_silence:
        env[:int(head_silence * fs)] = -12.0   # digital silence before the input starts delivering sound (log10 of the eps floor)
    inp: dict = {"fs_env": fs, "env": [round(float(v), 3) for v in env]}
    if speech is not None:
        inp["speech"] = [[round(t, 3), round(v, 3)] for t, v in _speech_frames(dur, speech[0], speech[1], seed + 1000)]
    return _fixture(name, desc, "sleep_env", inp, TOL_SLEEP)


def _cue_fixture():
    thud = lambda a: {"label": "Thump, thud", "t_start": a, "t_end": a + 1.0}
    falls = [{"t_onset": 100.0 + 200.0 * i, "t_confirmed": 120.0 + 200.0 * i} for i in range(7)]
    sounds = [thud(124.0),                                                       # 4 s after the check-in: cue
              thud(340.0),                                                       # 20 s after: no cue
              {"label": "Screaming", "t_start": 492.0, "t_end": 494.0},          # 8 s before the onset: cue
              {"label": "Crying, sobbing", "t_start": 705.0, "t_end": 712.0},    # not a cue label: no cue
              {"label": "Glass", "t_start": 930.0, "t_end": 931.0},              # exactly corroborate_s after: cue
              {"label": "Cough", "t_start": 1105.0, "t_end": 1106.0},            # not a cue label: no cue
              thud(1330.5)]                                                      # 0.5 s outside the window: no cue
    return _fixture("sound_cue_corroboration",
                    "Seven possible falls and sounds: a thud 4 s after a fall check-in, a scream 8 s before another and a glass sound exactly "
                    "10 s after one corroborate them; a thud 20 s after, crying, a cough and a thud 10.5 s after do not.",
                    "sound_cue", {"falls": falls, "sounds": sounds}, TOL_SLEEP)


def _sleep_fixtures() -> list:
    one = _with_gaps([80, 65], [15.0], seed=1)                       # one exact 15 s gap after ~80 s
    long_ = _with_gaps([300, 285, 385, 485, 885], [15.0, 16.0, 15.0, 17.0], seed=40)   # 40 min, four 15-17 s pauses
    short = _with_gaps([150, 164, 174, 65], [16.0, 16.0, 15.0], seed=20)                # 10 min, three pauses
    bound = _with_gaps([90, 90, 90, 90, 90], [9.5, 10.5, 59.5, 60.5], seed=60)          # only 10.5 and 59.5 count
    fs = PARAMS.audio.fs_hz / PARAMS.audio.envelope.hop
    return [
        _sleep_bumps("sleep_pause_single", "Regular breathing sounds at 14/min with one 15 s gap after 80 s, then breathing resumes: one possible pause. "
                     "The per-hour figure is withheld (under 30 min of regular breathing).", one),
        _sleep_bumps("sleep_silence_90s", "Regular breathing, then 90 s without any breathing sounds (moved or left), then breathing: not a pause, "
                     "counted as no breathing sounds.", _with_gaps([80, 70], [90.0], seed=3)),
        _sleep_bumps("sleep_gap_during_speech", "The 15 s gap is filled by talking (YAMNet Speech high): not counted.", one,
                     speech=_speech_frames(160, 81.0, 94.0, 5)),
        _sleep_bumps("sleep_gap_with_spike", "The 15 s gap contains a loud non-breath burst (a cough or a bump of the bed): not counted.", one,
                     spikes=[(84.0, 86.0)]),
        _sleep_bumps("sleep_irregular_before", "Irregular breathing (timing off by up to 45 %) before a 15 s gap: the gap does not count.",
                     _with_gaps([80, 65], [15.0], seed=6, irregular=0.45)),
        _sleep_bumps("sleep_short_regular_before", "Only 35 s of breathing before a 15 s gap (fewer than 60 s of regular breathing): not counted.",
                     _with_gaps([35, 70], [15.0], seed=8)),
        _sleep_bumps("sleep_multiple_pauses_short", "10 min with three 15-16 s gaps: count 3, but the per-hour rate is withheld (under 30 min of regular breathing).", short),
        _sleep_bumps("sleep_multiple_pauses_30min", "40 min with four 15-17 s gaps: count 4 and, with over 30 min of regular breathing, a per-hour rate.", long_),
        _sleep_bumps("sleep_gap_boundaries", "Gaps of 9.5 s (too short), 10.5 s and 59.5 s (counted) and 60.5 s (no breathing sounds, not counted).", bound),
        _sleep_env("sleep_env_pause", "Envelope level: 14/min breath bumps with one ~20 s gap (four breaths missing) after 80 s: one possible pause.",
                   160, gaps=[(80.0, 95.0)], seed=11),
        _sleep_env("sleep_env_inhale_exhale", "Envelope level: every breath is an inhale bump and a louder exhale bump 1.7 s later (two bumps per breath, "
                   "sometimes merged): the pair counts as one breath, so a gap after 80 s is one possible pause.",
                   160, gaps=[(80.0, 95.0)], seed=16, pair=(1.7, 0.9, 1.8), width=0.28),
        _sleep_env("sleep_env_startup_silence", "Envelope level: 6 s of digital silence (an input that has just started), then breathing with one gap after 80 s: "
                   "the silence must not set the floor, so the pause is still found.", 160, gaps=[(80.0, 95.0)], seed=17, head_silence=6.0),
        _sleep_env("sleep_env_silence_90s", "Envelope level: 90 s with no breath bumps: no pause, one no-breathing-sounds gap.",
                   230, gaps=[(80.0, 170.0)], seed=12),
        _sleep_env("sleep_env_gap_speech", "Envelope level: the gap is filled with talking (YAMNet Speech high): not counted.",
                   160, gaps=[(80.0, 95.0)], seed=13, speech=(81.0, 94.0)),
        _sleep_env("sleep_env_gap_burst", "Envelope level: a loud burst (cough-like, +2.5 log10) inside the gap: not counted.",
                   160, gaps=[(80.0, 95.0)], seed=14, bursts=[(84.0, 86.0, 2.5)]),
        _sleep_env("sleep_env_irregular", "Envelope level: irregular breathing before a gap: not counted.",
                   160, gaps=[(80.0, 95.0)], seed=15, irregular=[(0.0, 80.0)]),
        _cue_fixture(),
    ]


def _w10_label_fixtures() -> list:
    hop = 0.48
    t = lambda i: AU.YAMNET_WINDOW_S + i * hop
    snore = {i: 0.55 + 0.2 * abs(math.sin(i * 0.7)) for i in range(10, 30)}
    snore.update({18: 0.12, 19: 0.1, 20: 0.15, 21: 0.1})          # a 1.9 s dip: closes the segment, merged back (merge gap 3 s)
    snore.update({50: 0.6, 51: 0.5, 52: 0.4, 53: 0.25})            # a second episode
    snore.update({70: 0.9})                                         # a single frame: shorter than min_frames
    scream = {20: 0.3, 21: 0.8, 22: 0.9, 23: 0.5, 24: 0.2, 28: 0.7, 40: 0.95, 41: 0.6}   # frames 21-23, 28 (merged, 2 s), and 40-41
    crying = {i: 0.45 + 0.25 * abs(math.sin(i)) for i in range(15, 35)}
    crying.update({5: 0.7, 45: 0.8})                                # single frames: shorter than min_frames
    speech = {i: 0.7 for i in range(6, 20)}
    speech.update({10: 0.1, 11: 0.1, 12: 0.4})                      # 0.96 s dip: one segment, one talking spell
    speech.update({i: 0.65 for i in range(40, 60)})
    speech.update({30: 0.8})                                        # a single frame: ignored
    mid = 3600.0
    return [
        _scores("audio_snoring_episodes", "Snoring scores: one long episode with a 1.9 s dip (merged), a short second one, and a single "
                "high frame (ignored). Two events, total time from the frames.", 90, snore, 701, label="Snoring"),
        _scores("audio_snoring_none", "Quiet room with a few low Snoring scores: no events.", 62, {10: 0.22, 11: 0.3, 40: 0.25}, 702, label="Snoring"),
        _scores("audio_distress_screaming", "Screaming scores: a burst, a second burst 2.4 s later (inside the 5 s refractory time: merged), and a "
                "later burst. Two events.", 62, scream, 703, label="Screaming"),
        _scores("audio_distress_crying", "Crying, sobbing scores that wobble 0.45-0.7 for ~10 s (hysteresis keeps it one event) and two single frames "
                "(ignored). One event.", 62, crying, 704, label="Crying, sobbing"),
        _scores("audio_distress_glass", "One short burst of Glass scores: one event.", 40, {10: 0.4, 11: 0.8, 12: 0.5}, 705, label="Glass"),
        _scores("audio_distress_thump", "One thump (a short burst) and one more 7 s later: two events.", 40, {10: 0.7, 11: 0.4, 25: 0.9}, 706, label="Thump, thud"),
        _scores("audio_speech_spells", "Speech scores: one spell with a 0.96 s dip (one talking spell), a single frame (ignored) and a long second spell. "
                "Two events; total talking time from the frames.", 70, speech, 707, label="Speech"),
        _label_frames("audio_snoring_per_hour", "Snoring episodes in the first, second and third session hour (sparse score frames): per-hour counts [1, 2, 1].",
                      "Snoring", [(100.0 + 0.48 * i, 0.7) for i in range(6)] + [(103.0, 0.05)]
                      + [(mid + 100.0 + 0.48 * i, 0.7) for i in range(4)] + [(mid + 103.0, 0.05)]
                      + [(mid + 200.0 + 0.48 * i, 0.7) for i in range(4)] + [(mid + 203.0, 0.05)]
                      + [(2 * mid + 50.0 + 0.48 * i, 0.7) for i in range(5)] + [(2 * mid + 53.0, 0.05)]),
    ]


def _mob(name, desc, test, script, go_t=None, fps=15.0, dropouts=(), height_m=None):
    """mobility fixture: a side-on synthetic script rendered to landmarks (3 decimals) -> tracker -> the named test."""
    ts, frames = script.frames(fps, dropouts)
    rows = [None if lm is None else np.round(lm[MOBILITY_INDICES], 3).tolist() for lm in frames]
    inp = {"test": test, "fps": fps, "aspect": ASPECT, "landmark_indices": MOBILITY_INDICES, "landmarks": rows}
    if go_t is not None:
        inp["go_t"] = go_t
    if height_m is not None:
        inp["height_m"] = height_m
    return _fixture(name, desc, "mobility", inp, TOL_MOBILITY)


def _mobility_fixtures() -> list:
    out = []
    for n, cycle, jit, seed in ((8, 2.9, 0.0008, 701), (12, 2.1, 0.002, 702), (15, 1.7, 0.002, 703)):
        scr, _ = SY.chair_stand_script(n, partial_after=(2, 5), cycle=cycle, t0=1.0, duration=32.0, jitter=jit, seed=seed)
        out.append(_mob(f"mobility_chair_stand_{n}",
                        f"30 s chair stand, side-on synthetic figure: {n} full reps plus 2 partial rises (to a 142 deg knee) that "
                        "must not count; Go at 1 s.", "chair_stand_30s", scr, go_t=1.0))
    scr, _ = SY.chair_stand_script(12, partial_after=(3, 7), cycle=2.1, t0=1.0, duration=32.0, jitter=0.004, seed=704)
    out.append(_mob("mobility_chair_stand_dropouts",
                    "12 reps + 2 partial rises with 4 px-class landmark noise and three 0.3 s pose dropouts bridged by the tracker: "
                    "still 12 reps, quality below 1.", "chair_stand_30s", scr, go_t=1.0,
                    dropouts=[(5.0, 5.3), (13.1, 13.4), (20.5, 20.8)]))
    scr, _ = SY.chair_stand_script(8, partial_after=(2, 5), cycle=2.9, t0=1.0, duration=32.0, jitter=0.002, seed=706)
    ts, frames = scr.frames(8.0, ())
    rng = np.random.default_rng(706)
    keep = [i for i in range(len(ts)) if i == 0 or rng.random() < 0.85]   # a busy phone: 8 Hz pose with ~15 % of the frames missing
    inp = {"test": "chair_stand_30s", "fps": 8.0, "aspect": ASPECT, "landmark_indices": MOBILITY_INDICES, "go_t": 1.0,
           "t": [ts[i] for i in keep], "landmarks": [np.round(frames[i][MOBILITY_INDICES], 3).tolist() for i in keep]}
    out.append(_fixture("mobility_chair_stand_low_rate", "30 s chair stand sampled at 8 Hz with ~15 % of the frames missing (irregular timing): "
                        "all 8 full reps still counted, 2 partial rises not.", "mobility", inp, TOL_MOBILITY))
    scr, _ = SY.chair_stand_script(5, cycle=2.4, t0=1.5, duration=16.0, jitter=0.002, seed=705)
    out.append(_mob("mobility_sts_5x", "Five sit-to-stands, rising 0.5 s before Go (Go at 2 s): the clock starts at the rise onset.",
                    "sit_to_stand_5x", scr, go_t=2.0))
    scr, ev, _ = SY.tug_script(jitter=0.002, seed=706)
    out.append(_mob("mobility_tug", "Timed Up and Go, 3 m each way, side-on: rise, walk, turn, walk back, turn, sit; reported with phases.",
                    "tug", scr, go_t=ev["go"]))
    scr, ev, _ = SY.tug_script(return_trip=False, jitter=0.002, seed=707)
    out.append(_mob("mobility_tug_no_turn", "Walks 3 m away and sits down at the far end: no turn, withheld (no_turn).", "tug", scr, go_t=ev["go"]))
    for tag, v, secs in (("0p6", 0.6, 6.0), ("1p0", 1.0, 4.0), ("1p4", 1.4, 3.2)):
        out.append(_mob(f"mobility_walk_{tag}", f"Side-on walk at {v} m/s (1.65 m person), 108 steps/min: speed within 10 %.",
                        "walking_speed", SY.walk_script(v, secs, lead=1.0, jitter=0.002, seed=710 + int(v * 10)), height_m=1.65))
    out.append(_mob("mobility_walk_crossing_3s", "Out of view for 2 s, a single 3 s side-on crossing at 1.0 m/s, out of view again: quality is measured over "
                    "the in-view span only, so the walk is reported.", "walking_speed",
                    SY.walk_script(1.0, 3.0, lead=2.0, tail=2.0, x0=0.1, jitter=0.002, seed=730), height_m=1.65, dropouts=[(0.0, 2.0), (5.0, 7.0)]))
    out.append(_mob("mobility_walk_toward_camera", "Walks diagonally towards the camera (apparent height grows 2x): not_side_on, no speed.",
                    "walking_speed", SY.approach_script(drift_u=0.6, jitter=0.002, seed=720), height_m=1.65))
    return out


def _tremor_fixtures() -> list:
    def tr(name, desc, **kw):
        return _fixture(name, desc, "tremor", synth_hand(**kw), TOL_TREMOR)
    return [
        tr("tremor_4hz", "Hand held out 15 s at 30 fps: 4 Hz rhythmic movement, 2.5 % of hand size (RMS), landmark jitter 0.4 % of frame, "
           "slow voluntary drift: ok.", hz=4.0, amp_rms_pct=2.5, jitter=0.004, drift_pct=2.0, seed=801),
        tr("tremor_9hz", "Same hand with 9 Hz rhythmic movement, 2 % of hand size (RMS): ok.",
           hz=9.0, amp_rms_pct=2.0, jitter=0.004, drift_pct=2.0, seed=802, angle_deg=75.0),
        tr("tremor_null", "A steady hand: landmark jitter and slow drift only, no rhythm: no_rhythm (the expected result).",
           jitter=0.004, drift_pct=2.0, seed=803),
        tr("tremor_low_fps", "11 Hz rhythmic movement but only 20 frames per s: low_fps, never an aliased frequency.",
           fps=20.0, hz=11.0, amp_rms_pct=3.0, jitter=0.004, drift_pct=2.0, seed=804),
        tr("tremor_moving", "Large slow arm movement while 6 Hz rhythm is present: moving, withheld.",
           hz=6.0, amp_rms_pct=2.5, jitter=0.004, drift_pct=2.0, arm_pct=20.0, seed=805),
    ]


def _blink_fixtures() -> list:
    def bl(name, desc, **kw):
        inp, _ = synth_face(**kw)
        return _fixture(name, desc, "blink", inp, TOL_BLINK)
    return [
        bl("blink_8pm", "60 s synthetic face at 25 Hz, open EAR 0.27, about 8 blinks/min of 80-400 ms, landmark jitter 0.4 px: reported from about "
           "40 s (20 s calibration + 20 s window).", duration=60.0, blinks_per_min=8, blink_ms_range=(80, 400), jitter_px=0.4, seed=901, open_ear=0.27),
        bl("blink_15pm", "About 15 blinks/min of 80-400 ms, open EAR 0.32, jitter 0.4 px.",
           duration=60.0, blinks_per_min=15, blink_ms_range=(80, 400), jitter_px=0.4, seed=902, open_ear=0.32),
        bl("blink_25pm", "About 25 blinks/min of 80-300 ms, open EAR 0.25, jitter 0.4 px.",
           duration=60.0, blinks_per_min=25, blink_ms_range=(80, 300), jitter_px=0.4, seed=903, open_ear=0.25),
        bl("blink_long_closures", "Four 1.2-1.6 s eye closures (long closures, not blinks) and blinks at 10/min: long closures counted, "
           "eyes-closed time well above the blink-only level.", duration=60.0, blinks_per_min=10, blink_ms=150, jitter_px=0.4, seed=904,
           closures=[(28.0, 29.4), (36.0, 37.6), (44.0, 45.2), (52.0, 53.5)]),
        bl("blink_head_turned", "15 blinks/min with the head turned (nose shifted 0.5 eye distances) from 40 s to 50 s: head_turned, "
           "no counting there.", duration=60.0, blinks_per_min=15, blink_ms=150, jitter_px=0.4, seed=905,
           yaw_segments=[(40.0, 50.0, 0.5)]),
        bl("blink_low_fps", "15 distinct frames per second: low_fps, withheld, never a guess.",
           duration=45.0, fps=15.0, blinks_per_min=15, blink_ms=200, jitter_px=0.4, seed=906),
    ]


# ------------------------------------------------------------------ desk framing (W12)
# What MediaPipe Pose reports for a person at a desk (head, shoulders, upper chest; ~60 cm from a laptop or phone camera): the
# shoulders low in the frame (~0.8 of the height), and the hips, knees and ankles OUTSIDE the frame, with normalised coordinates
# beyond 1.0, jittery positions and low visibility (0.05-0.3 for the hips). Synthetic numbers modelled on that behaviour.

def _desk_frame(rng, t: float, lean: float = 0.0, br_bpm: float = 15.0) -> np.ndarray:
    """33x3 normalised landmarks (x / width, y / height, visibility) at time t; ``lean`` (0..1) moves the head and shoulders down
    and forward (towards the desk)."""
    lm = np.zeros((P.N_LANDMARKS, 3), np.float32)
    lm[:, 2] = rng.uniform(0.01, 0.06, P.N_LANDMARKS)            # unmodelled / hidden points
    breath = 0.002 * math.sin(2 * math.pi * br_bpm / 60.0 * t)
    dy = 0.15 * lean
    pts = {P.NOSE: (0.50, 0.42 + dy, 0.999), P.L_EYE: (0.53, 0.37 + dy, 0.995), P.R_EYE: (0.47, 0.37 + dy, 0.995),
           P.L_EAR: (0.57, 0.39 + dy, 0.93), P.R_EAR: (0.43, 0.39 + dy, 0.93),
           P.L_SHOULDER: (0.67, 0.80 + dy + breath, 0.985), P.R_SHOULDER: (0.33, 0.80 + dy + breath, 0.985)}
    for k, (x, y, v) in pts.items():
        lm[k] = (x + rng.normal(0, 0.0008), y + rng.normal(0, 0.0008), v)
    hidden = {P.L_HIP: (0.60, 1.45), P.R_HIP: (0.40, 1.45), P.L_KNEE: (0.62, 2.05), P.R_KNEE: (0.38, 2.05),
              P.L_ANKLE: (0.62, 2.6), P.R_ANKLE: (0.38, 2.6)}
    for k, (x, y) in hidden.items():
        v = rng.uniform(0.05, 0.3) if k in (P.L_HIP, P.R_HIP) else rng.uniform(0.005, 0.04)
        lm[k] = (x + rng.normal(0, 0.02), y + rng.normal(0, 0.03), v)
    return lm


def _desk(name, desc, dur, seed, fps=8.0, lean=None, then_full=None, config=None, level="pose_chain", tol=None, extra=None):
    """Desk-framing pose_chain fixture. ``lean`` = (t0, ramp_s): lean towards the desk from t0 over ramp_s and stay;
    ``then_full`` = (t0, posture): from t0 the person has stepped back and the whole body is in view (synth skeleton)."""
    rng = np.random.default_rng(seed)
    scn = Scenario([Segment("still", dur, posture=then_full[1], x0=0.5)], jitter=0.0008, seed=seed) if then_full else None
    frames = []
    for i in range(int(dur * fps)):
        t = i / fps
        if then_full and t >= then_full[0]:
            lm = scn.pose_landmarks(t)
        else:
            k = 0.0 if lean is None else min(1.0, max(0.0, (t - lean[0]) / lean[1]))
            lm = _desk_frame(rng, t, lean=k)
        frames.append(np.round(lm[LM_INDICES].astype(float), 4).tolist())   # 4 decimals: keeps the committed files small
    inp = {"fps": fps, "aspect": ASPECT, "landmark_indices": LM_INDICES, "landmarks": frames, "report_framing": True}
    if config:
        inp["config"] = config
    inp.update(extra or {})
    if level == "activity":
        del inp["report_framing"]
    return _fixture(name, desc, level, inp, tol or TOL_EVENTS)


def _desk_fixtures() -> list:
    return [
        _desk("desk_upper_body_still",
              "Desk framing (head, shoulders, upper chest; hips/knees outside the frame with low visibility): present with framing "
              "upper_body, posture withheld ('unknown'), no fall check; sitting still 20 s with inactivity_seconds=12: one inactivity "
              "event from upper-body motion.", 20, 961, config={"inactivity_seconds": 12.0}),
        _desk("desk_lean_forward",
              "Desk framing; a quick lean towards the desk at 6 s (head and shoulders drop 0.15 frame heights in 0.4 s), then still: "
              "the fall check is paused in upper-body framing, so no fall event.", 20, 962, lean=(6.0, 0.4)),
        _desk("desk_then_step_back",
              "Desk framing 6 s, then the person steps back and the whole body is in view standing: framing upper_body -> full_body, "
              "posture unknown -> standing.", 12, 963, then_full=(6.0, "stand")),
        _desk("activity_desk",
              "Desk framing 16 s (from 08:59:52): present and still, time goes to the optional 'unknown' (upper body only) posture "
              "bucket, never to sitting or standing.", 16, 964, level="activity", tol=TOL_ACTIVITY,
              extra={"start": "2026-01-05 08:59:52"}),
    ]


def _activity_fixtures() -> list:
    start = "2026-01-05 08:55:00"
    return [
        _chain("activity_session", "Walk 10 s, sit still 40 s, leave the view 8 s, come back and stand still 20 s, walk 6 s: active, still and "
               "absent time, longest still stretch, posture-by-hour buckets across the 09:00 boundary.",
               [Segment("walk", 10, x0=0.2, x1=0.6), Segment("still", 40, posture="sit", x0=0.6), Segment("absent", 8),
                Segment("still", 20, posture="stand", x0=0.5), Segment("walk", 6, x0=0.5, x1=0.2)], 951,
               level="activity", tol=TOL_ACTIVITY, extra={"start": start}, fps=8.0),
        _chain("activity_gap_dropout", "Sit still 30 s with a 0.4 s dropout (held) and a 20 s camera outage in the middle: the outage is not "
               "credited and ends the still stretch.",
               [Segment("still", 60, posture="sit", x0=0.5)], 952, dropouts=[(10.0, 10.4)], gaps=[(30.0, 20.0)],
               level="activity", tol=TOL_ACTIVITY, extra={"start": "2026-01-05 23:59:30"}, fps=8.0),
    ]


def generate_all() -> dict[str, str]:
    fx = [
        _hr("hr_green_60bpm", 60, 11, "Green-channel ROI mean, 60 bpm, noise."),
        _hr("hr_green_72bpm", 72, 12, "Green-channel ROI mean, 72 bpm, noise."),
        _hr("hr_green_90bpm", 90, 13, "Green-channel ROI mean, 90 bpm, noise."),
        _hr("hr_green_110bpm", 110, 14, "Green-channel ROI mean, 110 bpm, noise."),
        _hr("hr_green_motion_burst", 72, 15,
            "72 bpm with a motion burst 20-28 s: window resets, estimates resume after refill.",
            motion_burst=(20.0, 28.0)),
        _hr("hr_green_low_light", 90, 16,
            "90 bpm; brightness drops below the gate at 30 s: no estimates afterwards.",
            light_step=30.0),
        _br("breathing_10bpm", 10, 21),
        _br("breathing_15bpm", 15, 22),
        _br("breathing_20bpm", 20, 23),
        _lm("fall_sudden", "Walk, stand, sudden drop to lying (0.6 s), stay down: one fall event.",
            [Segment("walk", 3, x0=0.15, x1=0.4), Segment("still", 2, posture="stand", x0=0.4),
             Segment("transition", 0.6, posture="stand", to="lie", x0=0.4),
             Segment("still", 25, posture="lie", x0=0.4)], 31),
        _lm("fall_slow_lie_down", "Slow 6 s lie-down then stay lying: no fall event.",
            [Segment("still", 2, posture="stand", x0=0.4),
             Segment("transition", 6, posture="stand", to="lie", x0=0.4),
             Segment("still", 25, posture="lie", x0=0.4)], 32),
        _lm("inactivity_sit_still", "Walk then sit still 40 s with inactivity_seconds=30: one inactivity event.",
            [Segment("walk", 2, x0=0.2, x1=0.5), Segment("still", 40, posture="sit", x0=0.5)], 33,
            config={"inactivity_seconds": 30.0}),
        _chain("track_dropout_fill",
               "Standing 8 s; a 0.4 s dropout is bridged (held), a 1.0 s dropout drops presence (hold_s = 0.5 s) and "
               "re-entry needs the enter span.",
               [Segment("still", 8, posture="stand", x0=0.5)], 41, dropouts=[(3.0, 3.4), (5.0, 6.0)]),
        _chain("track_enter_hysteresis",
               "A lone detection after 1 s of nothing never creates presence; sustained detection from 2 s does, after "
               "the enter span.",
               [Segment("still", 6, posture="stand", x0=0.5)], 42, dropouts=[(0.0, 1.0), (1.0 + 1e-3, 2.0)]),
        _chain("track_fast_fall_5fps",
               "5 fps (the validated floor is 3): walk, stand, 0.6 s drop to lying, stay down. The big frame-to-frame jump "
               "passes through the tracker raw: one fall event.",
               [Segment("walk", 3, x0=0.15, x1=0.4), Segment("still", 2, posture="stand", x0=0.4),
                Segment("transition", 0.6, posture="stand", to="lie", x0=0.4),
                Segment("still", 25, posture="lie", x0=0.4)], 43, fps=5.0),
        _chain("posture_sequence",
               "Stand 4 s, sit down (1.5 s), sit 4 s, slow lie-down (6 s), lie 4 s: posture labels standing -> sitting -> "
               "lying, no fall.",
               [Segment("still", 4, posture="stand", x0=0.5),
                Segment("transition", 1.5, posture="stand", to="sit", x0=0.5),
                Segment("still", 4, posture="sit", x0=0.5),
                Segment("transition", 6, posture="sit", to="lie", x0=0.5),
                Segment("still", 4, posture="lie", x0=0.5)], 44),
        _chain("fall_camera_gap",
               "Sudden fall at 2 s, lie still; the camera is unobserved for 40 s from 6 s. The pending fall survives the gap "
               "and the gap does not count as stillness: confirmed ~20 s of OBSERVED stillness after onset.",
               [Segment("still", 2, posture="stand", x0=0.4),
                Segment("transition", 0.6, posture="stand", to="lie", x0=0.4),
                Segment("still", 30, posture="lie", x0=0.4)], 45, gaps=[(6.0, 40.0)]),
        _ppg("ppg_clean_60bpm", "Fingertip PPG (mean R/G/B per frame, 30 fps), 60 bpm, clean.", 40, 60, 101),
        _ppg("ppg_clean_90bpm", "Fingertip PPG, 90 bpm, clean.", 40, 90, 102),
        _ppg("ppg_clean_150bpm", "Fingertip PPG, 150 bpm, clean.", 40, 150, 103),
        _ppg("ppg_jitter_drops", "72 bpm; +-8 ms frame jitter, 5% dropped frames, a 0.3 s hiccup at 25 s.",
             45, 72, 104, jitter_s=0.008, drop_frac=0.05, hiccup=(25.0, 0.3)),
        _ppg("ppg_motion_burst", "72 bpm; motion burst 25-31 s: no_finger/settling, then ok again after settle.",
             60, 72, 105, events=[(25.0, 31.0, "burst")]),
        _ppg("ppg_saturation", "72 bpm; torch saturates the sensor 20-32 s: saturated, then recovers.",
             55, 72, 106, events=[(20.0, 32.0, "saturate")]),
        _ppg("ppg_finger_lift", "72 bpm; finger lifted 20-28 s: no_finger, then settling and ok.",
             55, 72, 107, events=[(20.0, 28.0, "lift")]),
        _ppg("ppg_harmonic_trap", "52 bpm with a 2nd harmonic nearly as strong as the fundamental: fundamental wins.",
             40, 52, 52, harmonic=0.5, amp=2.0),
        _hrv("hrv_clean_30ms", "Fingertip trace, 70 s, beats follow an RR series with true RMSSD 30 ms: reported.", 70, 30, 301),
        _hrv("hrv_clean_80ms", "70 s, true RMSSD 80 ms (high RSA): reported.", 70, 80, 302),
        _hrv("hrv_ectopics", "70 s, true RMSSD 30 ms, 2 premature beats and 2 missed beats: rejected, still reported.",
             70, 30, 303, ectopic=(12, 45), missed=(25, 62)),
        _hrv("hrv_too_many_artifacts", "70 s, 9 premature beats: fewer than 90 % of IBIs kept, withheld.",
             70, 30, 304, ectopic=(8, 17, 26, 35, 44, 53, 62, 71, 78)),
        _hrv("hrv_too_short", "50 s of contact: withheld as too_short.", 50, 30, 305),
        _rppg("rppg_clean_light_72bpm", "Face-ROI mean RGB (30 fps), synthetic light-skin profile, 72 bpm, clean.",
              32, 72, 201, "light"),
        _rppg("rppg_clean_medium_90bpm", "Synthetic medium-skin profile, 90 bpm, clean.", 32, 90, 202, "medium"),
        _rppg("rppg_clean_dark_60bpm",
              "Synthetic dark-skin profile (weaker pulse, darker DC), 60 bpm: lower SNR, some windows withheld.",
              32, 60, 203, "dark"),
        _rppg("rppg_motion_burst",
              "78 bpm; face motion + strong intensity noise 20-23 s: motion gate, then ok again once the window clears.",
              50, 78, 204, "medium", events=[(20.0, 23.0, "motion", 0.02)]),
        _rppg("rppg_lighting_step",
              "84 bpm; the light halves at 20 s: lighting, then settling and ok at the new level.",
              45, 84, 205, "light", events=[(20.0, 99.0, "lightstep", 0.5)]),
        _rppg("rppg_face_lost", "72 bpm; face out of view 18-24 s: no_face, then settling and ok.",
              45, 72, 206, "medium", events=[(18.0, 24.0, "noface")]),
        _rppg("rppg_small_face", "72 bpm; face too far away (tiny ROI) 15-20 s: too_small, then settling and ok.",
              38, 72, 207, "light", events=[(15.0, 20.0, "small")]),
        _rppg("rppg_skin_filter",
              "72 bpm; the skin filter rejects ~95 % of the ROI 15-20 s (e.g. strongly coloured light): skin_filter, then settling and ok.",
              38, 72, 209, "light", events=[(15.0, 20.0, "skinless")]),
        _rppg("rppg_disagree_flicker",
              "70 bpm plus a blue-ish colour flicker at 100 bpm: POS and CHROM disagree, so the reading is withheld.",
              32, 70, 208, "light", noise=0.02, interference=(100.0, 0.006, (0.2, 0.2, 1.0))),
    ] + _audio_fixtures() + _w10_label_fixtures() + _sleep_fixtures() + _mobility_fixtures() + _tremor_fixtures() + _blink_fixtures() + _activity_fixtures() + _desk_fixtures()
    return {f["name"] + ".json": json.dumps(f, separators=(",", ":"), allow_nan=False) + "\n"
            for f in fx}


# ------------------------------------------------------------------ comparison (shared semantics)

_TOL_KEYS = {"value": "value_bpm", "quality": "quality", "t": "t_s", "t_onset": "event_time_s",
             "t_confirmed": "event_time_s", "torso_angle_deg": "torso_angle_deg", "motion": "motion",
             "bpm": "bpm", "bpm_ibi": "bpm", "bpm_chrom": "bpm", "rmssd_ms": "hrv_ms", "sdnn_ms": "hrv_ms", "mean_hr_bpm": "bpm", "final_ibis_ms": "ibi_ms", "snr": "snr", "pi": "pi",
             "envelope": "env_log10", "total_s": "t_s", "per_hour_s": "t_s"}
# mobility fixtures only (scoped by input_level so cough onsets, HRV durations etc. keep their exact comparison)
_MOB_TOL_KEYS = {"time_s": "mob_time_s", "rep_times_s": "mob_time_s", "rise": "mob_time_s", "walk_out": "mob_time_s", "turn_1": "mob_time_s",
                 "walk_back": "mob_time_s", "turn_2": "mob_time_s", "sit": "mob_time_s", "t_start": "mob_time_s", "duration_s": "mob_time_s",
                 "speed_m_s": "speed_m_s", "distance_m": "distance_m", "cadence_spm": "cadence_spm", "quality": "quality"}
# tremor fixtures only: amplitudes compare RELATIVELY (tolerance = amp_rel * |expected|), frequency in Hz
_TREMOR_TOL_KEYS = {"freq_hz": "freq_hz", "amp_pct": "amp_rel", "p2p_pct": "amp_rel", "rms_pct": "amp_rel", "motion_pct": "amp_rel",
                    "prominence": "prominence"}
_BLINK_TOL_KEYS = {"t_start": "blink_t_s", "t_end": "blink_t_s", "t": "blink_t_s", "blinks_per_min": "blink_rate", "perclos": "perclos",
                   "ear": "ear", "baseline": "ear", "coverage": "quality", "window_s": "window_s", "fps": "blink_rate"}
# activity fixtures: every seconds figure (posture buckets, active / still / absent / longest still)
_ACTIVITY_TOL_KEYS = {k: "act_time_s" for k in ("sitting", "standing", "walking", "lying", "absent", "active_s", "still_s", "absent_s",
                                                 "total_s", "longest_still_s", "active_min")}
# sleep-sound fixtures: counts / flags exact (no entry), times within 0.05 s
_SLEEP_TOL_KEYS = {"t_start": "sleep_time_s", "t_end": "sleep_time_s", "duration_s": "sleep_time_s", "regular_s": "sleep_time_s",
                   "rate_per_h": "sleep_rate"}
_TOL_RELATIVE = {"amp_rel"}
_TOL_DEFAULTS = {"blink_t_s": 0.05, "blink_rate": 0.05, "perclos": 0.005, "ear": 0.005, "window_s": 0.1, "act_time_s": 0.1, "freq_hz": 0.05, "amp_rel": 0.01, "prominence": 0.01, "hrv_ms": 0.5, "bpm": 0.3, "ibi_ms": 5.0, "snr": 0.05, "pi": 0.01, "value_bpm": 0.5, "quality": 0.05, "t_s": 0.05, "event_time_s": 0.1,
                 "torso_angle_deg": 0.05, "motion": 0.01, "env_log10": 1e-4, "sleep_time_s": 0.05, "sleep_rate": 0.05, "mob_time_s": 0.1, "speed_m_s": 0.02, "distance_m": 0.1, "cadence_spm": 1.0}
_TOL_OTHER = 1e-4   # numeric fields with no named tolerance (e.g. brightness)


def compare_outputs(fx: dict, actual, expected=None) -> list[str]:
    """Structural + numeric comparison within the fixture's own tolerance; returns mismatches.

    Numbers compare within tolerance (by field name); everything else (``reported``, ``kind``,
    ``posture``, ...) and every array length compares EXACTLY. Same semantics as the TS
    ``compareOutputs`` in web/src/core/parity.ts."""
    tol = fx["tolerance"]
    errs: list[str] = []

    keys = {"mobility": _MOB_TOL_KEYS, "tremor": _TREMOR_TOL_KEYS, "blink": _BLINK_TOL_KEYS, "activity": _ACTIVITY_TOL_KEYS,
            "sleep_bumps": _SLEEP_TOL_KEYS, "sleep_env": _SLEEP_TOL_KEYS, "sound_cue": _SLEEP_TOL_KEYS}.get(fx.get("input_level"), _TOL_KEYS)

    def tol_for(field, e=0.0):
        key = keys.get(field)
        if key is None:
            return _TOL_OTHER
        v = tol.get(key, _TOL_DEFAULTS[key])
        if not isinstance(v, (int, float)):
            return _TOL_OTHER
        return v * abs(e) if key in _TOL_RELATIVE else v

    def walk(e, a, path, field):
        if isinstance(e, bool) or isinstance(a, bool) or e is None or isinstance(e, str):
            if e != a or type(e) is not type(a):
                errs.append(f"{path}: expected {e!r} got {a!r}")
        elif isinstance(e, (int, float)):
            if not isinstance(a, (int, float)) or not abs(e - a) <= tol_for(field, e) + 1e-9:
                errs.append(f"{path}: expected {e} got {a} (tol {tol_for(field, e)})")
        elif isinstance(e, list):
            if not isinstance(a, list) or len(a) != len(e):
                errs.append(f"{path}: length {len(a) if isinstance(a, list) else a!r} != {len(e)}")
            else:
                for i, (x, y) in enumerate(zip(e, a)):
                    walk(x, y, f"{path}[{i}]", field)
        elif isinstance(e, dict):
            if not isinstance(a, dict) or set(a) != set(e):
                errs.append(f"{path}: keys differ")
            else:
                for k in e:
                    walk(e[k], a[k], f"{path}.{k}", k)
        else:
            errs.append(f"{path}: unsupported type")

    walk(fx["expected"] if expected is None else expected, actual, "expected", "")
    return errs


def compare_fixture_files(old: dict, new: dict) -> list[str]:
    """Committed vs regenerated: metadata exact; input and expected within tolerance."""
    errs = [f"{k} differs" for k in ("name", "description", "input_level", "params_version", "tolerance")
            if old.get(k) != new.get(k)]
    probe = {"tolerance": {}}   # inputs: tight numeric tolerance, exact structure
    errs += ["input: " + e for e in compare_outputs(probe, new["input"], old["input"])]
    errs += compare_outputs(old, new["expected"])
    return errs


def run_fixture(fx: dict) -> dict:
    """Run the Python reference on a fixture's input (self-consistency)."""
    return RUNNERS[fx["input_level"]](fx["input"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if committed fixtures differ")
    ap.add_argument("--dir", default=str(FIXTURE_DIR))
    a = ap.parse_args(argv)
    out, new = Path(a.dir), generate_all()
    if a.check:
        old = {p.name: p.read_text() for p in out.glob("*.json") if p.name != PENDING_FILE} \
            if out.is_dir() else {}
        bad = sorted(set(old) ^ set(new))
        for k in sorted(set(old) & set(new)):
            errs = compare_fixture_files(json.loads(old[k]), json.loads(new[k]))
            if errs:
                bad.append(f"{k} ({errs[0]})")
        if bad:
            print("fixtures out of date: " + ", ".join(bad)
                  + "\nrun: python -m carelens.fixtures", file=sys.stderr)
            return 1
        print(f"fixtures up to date ({len(new)} files)")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    for p in out.glob("*.json"):
        if p.name not in new and p.name != PENDING_FILE:
            p.unlink()
    for k, v in new.items():
        (out / k).write_text(v)
    print(f"wrote {len(new)} fixtures, {sum(len(v) for v in new.values()) / 1e3:.0f} kB -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
