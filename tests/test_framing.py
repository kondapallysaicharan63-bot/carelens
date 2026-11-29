"""W12: upper-body (desk) presence and framing; posture and falls keep the full-body requirement. Synthetic landmarks only."""
import numpy as np

from carelens import pose as P
from carelens.events import FallDetector, InactivityDetector
from carelens.params import PARAMS
from carelens.features import FeatureExtractor, framing_of
from carelens.fixtures import _desk_frame
from carelens.synth import ASPECT, Scenario, Segment
from carelens.vitals import chest_roi


def _desk(seed=0, t=0.0, **kw):
    return _desk_frame(np.random.default_rng(seed), t, **kw)


def test_desk_frame_looks_like_mediapipe_desk_output():
    lm = _desk()
    assert 0.7 <= lm[P.L_SHOULDER, 1] <= 0.85
    assert lm[P.L_HIP, 1] > 1.0 and 0.05 <= lm[P.L_HIP, 2] <= 0.3   # out of frame, low visibility
    assert lm[P.L_KNEE, 2] < 0.1


def test_desk_framing_is_present_upper_body_with_posture_withheld():
    fx = FeatureExtractor(aspect=ASPECT)
    s = None
    for i in range(20):
        s = fx.update(i / 8, _desk(i, i / 8))
    assert framing_of(_desk()) == "upper_body"
    assert s.present and s.framing == "upper_body" and s.posture == "unknown"
    assert s.motion < 0.08   # sitting still reads as still (inactivity works at a desk)


def test_nose_alone_or_both_shoulders_alone_count_as_present():
    lm = _desk()
    only_nose = lm.copy()
    only_nose[[P.L_SHOULDER, P.R_SHOULDER], 2] = 0.1
    assert framing_of(only_nose) == "upper_body"
    only_shoulders = lm.copy()
    only_shoulders[P.NOSE, 2] = 0.1
    assert framing_of(only_shoulders) == "upper_body"
    one_shoulder = only_shoulders.copy()
    one_shoulder[P.R_SHOULDER, 2] = 0.2
    assert framing_of(one_shoulder) == "none"
    assert framing_of(None) == "none"


def test_full_body_postures_unchanged():
    scn = Scenario([Segment("still", 2, posture="stand"), Segment("still", 2, posture="sit"),
                    Segment("still", 2, posture="lie")], seed=3)
    fx = FeatureExtractor(aspect=ASPECT)
    got = {}
    for i in range(int(scn.duration * 15)):
        t = i / 15
        s = fx.update(t, scn.pose_landmarks(t))
        got[int(t // 2)] = (s.framing, s.posture)
    assert got == {0: ("full_body", "standing"), 1: ("full_body", "sitting"), 2: ("full_body", "lying")}


def _hide_knees(lm):
    lm = lm.copy()
    for k in (P.L_KNEE, P.R_KNEE, P.L_ANKLE, P.R_ANKLE):
        lm[k, 2] = 0.05     # behind a sofa / table / duvet
    return lm


def test_hips_visible_knees_hidden_is_full_body_and_posture_is_classified():
    for seg, want in (("stand", "standing"), ("sit", "standing"), ("lie", "lying")):
        lm = _hide_knees(Scenario([Segment("still", 1, posture=seg)], jitter=0.0).pose_landmarks(0.0))
        s = FeatureExtractor(aspect=ASPECT).update(0.0, lm)
        assert s.framing == "full_body" and s.posture == want   # hidden ankles -> default leg ratio, as before W12


def test_fall_with_hidden_knees_is_detected_exactly_as_before():
    scn = Scenario([Segment("still", 2, posture="stand", x0=0.4), Segment("transition", 0.6, posture="stand", to="lie", x0=0.4),
                    Segment("still", 25, posture="lie", x0=0.4)], seed=31)
    frames = [scn.pose_landmarks(i / 15) for i in range(int(scn.duration * 15))]

    def run(hide):
        fx, fall, out = FeatureExtractor(aspect=ASPECT), FallDetector(), []
        for i, lm in enumerate(frames):
            ev = fall.update(fx.update(i / 15, _hide_knees(lm) if hide else lm))
            out += [(ev.t_onset, ev.t_confirmed, ev.details["trigger"])] if ev else []
        return out

    assert run(False) == [(2.4, 23.6, "torso_angle")]
    # pre-W12 code (git HEAD 8332f0e features/events) on the same knee-hidden frames gave exactly this
    assert run(True) == [(2.27, 23.6, "hip_drop")]


def test_desk_hips_low_visibility_do_not_count_as_full_body():
    lm = _desk()   # shoulders 0.985 lift the 4-point mean above 0.5, hips 0.05-0.3
    assert lm[[P.L_SHOULDER, P.R_SHOULDER, P.L_HIP, P.R_HIP], 2].mean() >= 0.5
    assert framing_of(lm) == "upper_body"


def _still_motion_and_inactivity(make):
    fx, inact = FeatureExtractor(aspect=ASPECT), InactivityDetector(seconds=10.0)
    motions, events = [], []
    for i in range(8 * 15):
        s = fx.update(i / 8, make(i, i / 8))
        motions.append(s.motion)
        ev = inact.update(s)
        events += [ev] if ev else []
    return max(motions[8:]), events


def test_upper_body_motion_is_normalised_by_a_stable_size_head_and_shoulders():
    m, ev = _still_motion_and_inactivity(lambda i, t: _desk(i, t))
    assert m < PARAMS.common.still_motion_bodysizes_s
    assert len(ev) == 1 and "while in view" in ev[0].message and "unknown" not in ev[0].message


def test_upper_body_motion_nose_only_uses_eye_span_with_a_floor():
    def nose_only(i, t):
        lm = _desk(i, t)
        lm[[P.L_SHOULDER, P.R_SHOULDER, P.L_EAR, P.R_EAR], 2] = 0.1   # only nose + eyes visible: their bbox is tiny
        return lm
    s = FeatureExtractor(aspect=ASPECT).update(0.0, nose_only(0, 0.0))
    assert s.framing == "upper_body" and s.extent >= PARAMS.features.min_body_size
    m, ev = _still_motion_and_inactivity(nose_only)
    assert m < PARAMS.common.still_motion_bodysizes_s and len(ev) == 1
    no_eyes = nose_only(0, 0.0)
    no_eyes[[P.L_EYE, P.R_EYE], 2] = 0.1
    assert FeatureExtractor(aspect=ASPECT).update(0.0, no_eyes).extent == PARAMS.features.min_body_size


def test_inactivity_message_keeps_the_posture_for_full_body():
    lm = Scenario([Segment("still", 1, posture="sit")], jitter=0.0).pose_landmarks(0.0)
    fx, inact = FeatureExtractor(aspect=ASPECT), InactivityDetector(seconds=1.0)
    evs = [e for e in (inact.update(fx.update(i / 8, lm)) for i in range(20)) if e]
    assert "while present (sitting)" in evs[0].message


def test_fall_detector_ignores_upper_body_frames():
    fx, fall = FeatureExtractor(aspect=ASPECT), FallDetector()
    events = []
    for i in range(240):          # quick lean towards the desk at 3 s, then still for 27 s
        t = i / 8
        lean = min(1.0, max(0.0, (t - 3.0) / 0.4))
        ev = fall.update(fx.update(t, _desk(i, t, lean=lean)))
        events += [ev] if ev else []
    assert events == []


def test_chest_roi_at_a_desk_uses_the_shoulders():
    lm = _desk().copy()
    lm[:, 0] *= ASPECT              # frame-height units, as in BodyState.landmarks
    h, w = 240, 320
    box = chest_roi(lm, h, w)
    assert box is not None
    x0, y0, x1, y1 = box
    sh_y = lm[P.L_SHOULDER, 1] * h
    assert y0 < sh_y < y1 - 20      # spans the shoulder line and the upper chest below it (clipped to the frame)
    assert y1 <= h and x1 - x0 > 50
    hidden = lm.copy()
    hidden[[P.L_SHOULDER, P.R_SHOULDER], 2] = 0.1
    assert chest_roi(hidden, h, w) is None


def test_chest_roi_full_body_unchanged():
    lm = Scenario([Segment("still", 1, posture="sit")], jitter=0.0).pose_landmarks(0.0).copy()
    lm[:, 0] *= ASPECT
    h = 480
    px = lm[:, :2] * h
    sh = (px[P.L_SHOULDER] + px[P.R_SHOULDER]) / 2
    hip = (px[P.L_HIP] + px[P.R_HIP]) / 2
    torso = np.linalg.norm(hip - sh)
    x0, y0, x1, y1 = chest_roi(lm, h, 640)
    cy = sh[1] + 0.35 * (hip[1] - sh[1])
    assert abs((y0 + y1) / 2 - cy) <= 1 and abs((y1 - y0) - 0.6 * torso) <= 2
