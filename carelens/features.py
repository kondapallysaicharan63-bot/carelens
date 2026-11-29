"""Per-frame body features from pose landmarks: height, torso angle, posture, motion.

Framing (W12). Presence means the UPPER BODY is detected: the nose, or both shoulders, at or above
``min_visibility``. ``framing`` then says how much of the body is in view:

* ``full_body``  - shoulders + hips visible (the original core rule: mean of the four, plus the hips' own mean, since
  at a desk two confident shoulders lift the four-point mean over the threshold with the hips unseen). Knees are optional: they only
  feed the leg ratio, which has a fallback. Posture (standing / sitting / lying / walking) and the fall detector
  need this.
* ``upper_body`` - present, but the hips are out of view (typical desk or laptop framing: head, shoulders, upper
  chest). Posture is withheld (``posture = "unknown"``); motion (inactivity, breathing) still works, normalised by
  a stable size: the shoulder width, else the eye span x ``upper_body_eye_span_to_size``, never below
  ``min_body_size`` (a bounding box of a few head points can be near zero).
* ``none``       - nobody detected.

MediaPipe reports landmarks outside the frame with coordinates beyond [0, 1] and low visibility, so hips and
knees at a desk are simply "not visible" here, never a reason to declare the person absent. The Jetson
pipeline keeps the full-body requirement for falls through the same rule.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import pose as P
from .params import PARAMS

_F = PARAMS.features

CORE = [P.L_SHOULDER, P.R_SHOULDER, P.L_HIP, P.R_HIP]
SHOULDERS = [P.L_SHOULDER, P.R_SHOULDER]
HIPS = [P.L_HIP, P.R_HIP]


def framing_of(lm: Optional[np.ndarray], min_vis: float = _F.min_visibility) -> str:
    """"full_body" | "upper_body" | "none" for one landmark frame (see the module docstring)."""
    if lm is None:
        return "none"
    # the 4-point mean alone is not enough: at a desk two confident shoulders lift it over the threshold with the hips unseen
    if lm[CORE, 2].mean() >= min_vis and lm[HIPS, 2].mean() >= min_vis:
        return "full_body"
    if lm[P.NOSE, 2] >= min_vis or lm[SHOULDERS, 2].min() >= min_vis:
        return "upper_body"
    return "none"


@dataclass
class BodyState:
    t: float
    present: bool
    height: float = 0.0          # bbox height of visible landmarks (fraction of frame)
    extent: float = 0.0          # max(bbox w, h): body size that survives lying down
    torso_angle: float = 0.0     # degrees from vertical (0 upright, 90 horizontal)
    hip_y: float = 0.0           # hip midpoint y (0 top .. 1 bottom)
    center: tuple = (0.0, 0.0)   # hip midpoint (x, y)
    motion: float = 0.0          # landmark speed, body-sizes per second (smoothed)
    speed_x: float = 0.0         # horizontal hip speed, body-sizes per second
    posture: str = "absent"      # standing | sitting | lying | walking | unknown (upper body only) | absent
    landmarks: Optional[np.ndarray] = None
    framing: str = "none"        # full_body | upper_body | none


def _mid(lm, a, b):
    return (lm[a, :2] + lm[b, :2]) / 2.0


class FeatureExtractor:
    def __init__(self, min_visibility: float = _F.min_visibility,
                 walk_speed: float = _F.walk_speed_bodysizes_s,
                 smooth_s: float = _F.smooth_s, aspect: float = _F.aspect_w_over_h):
        # aspect = frame width / height. x is rescaled so both axes are in
        # "frame-height units"; pixel coords are then coord * frame_height.
        self.aspect = aspect
        self.min_vis = min_visibility
        self.walk_speed = walk_speed
        self.smooth_s = smooth_s
        self._prev: Optional[tuple[float, np.ndarray]] = None
        self._motion_hist: deque = deque()
        self._x_hist: deque = deque()
        self._framing = "none"

    def reset(self):
        """Forget motion history (camera outage): the next frame has no previous pose."""
        self._prev = None
        self._x_hist.clear()
        self._motion_hist.clear()

    def _upper_size(self, lm: np.ndarray) -> float:
        """Stable body size for upper-body framing (aspect-corrected landmarks, frame-height units)."""
        if lm[SHOULDERS, 2].min() >= self.min_vis:
            size = float(np.linalg.norm(lm[P.L_SHOULDER, :2] - lm[P.R_SHOULDER, :2]))
        elif lm[[P.L_EYE, P.R_EYE], 2].min() >= self.min_vis:
            size = float(np.linalg.norm(lm[P.L_EYE, :2] - lm[P.R_EYE, :2])) * _F.upper_body_eye_span_to_size
        else:
            size = 0.0
        return max(size, _F.min_body_size)

    def update(self, t: float, lm: Optional[np.ndarray]) -> BodyState:
        framing = framing_of(lm, self.min_vis)
        if framing == "none":
            self._prev = None
            self._x_hist.clear()
            self._framing = "none"
            return BodyState(t=t, present=False)
        if framing != self._framing:
            self._x_hist.clear()   # the reference point (hip vs shoulder midpoint) changes
        self._framing = framing
        lm = lm.copy()
        lm[:, 0] *= self.aspect

        vis = lm[:, 2] >= self.min_vis
        pts = lm[vis, :2]
        w = float(pts[:, 0].max() - pts[:, 0].min())
        h = float(pts[:, 1].max() - pts[:, 1].min())
        extent = max(w, h, 1e-3)
        if framing == "upper_body":
            extent = self._upper_size(lm)

        full = framing == "full_body"
        if full:
            sh = _mid(lm, P.L_SHOULDER, P.R_SHOULDER)
            hip = _mid(lm, P.L_HIP, P.R_HIP)
            v = sh - hip
            torso_len = float(np.linalg.norm(v)) + 1e-6
            angle = float(np.degrees(np.arctan2(abs(v[0]), abs(v[1]))))
        else:
            # Upper body only: no torso angle; the reference point is the shoulder midpoint (or the nose).
            ref = _mid(lm, P.L_SHOULDER, P.R_SHOULDER) if lm[SHOULDERS, 2].min() >= self.min_vis else lm[P.NOSE, :2]
            hip, torso_len, angle = np.asarray(ref, dtype=float), 0.0, 0.0

        # Motion: mean landmark displacement per second, normalised by body size
        inst = 0.0
        if self._prev is not None:
            pt, plm = self._prev
            dt = max(t - pt, 1e-3)
            both = vis & (plm[:, 2] >= self.min_vis)
            if both.any():
                d = np.linalg.norm(lm[both, :2] - plm[both, :2], axis=1).mean()
                inst = float(d / extent / dt)
        self._prev = (t, lm.copy())
        self._motion_hist.append((t, inst))
        while self._motion_hist and self._motion_hist[0][0] < t - self.smooth_s:
            self._motion_hist.popleft()
        motion = float(np.mean([m for _, m in self._motion_hist]))

        self._x_hist.append((t, float(hip[0])))
        while self._x_hist and self._x_hist[0][0] < t - self.smooth_s:
            self._x_hist.popleft()
        speed_x = 0.0
        if len(self._x_hist) >= 2 and self._x_hist[-1][0] > self._x_hist[0][0]:
            (t0, x0), (t1, x1) = self._x_hist[0], self._x_hist[-1]
            speed_x = abs(x1 - x0) / (t1 - t0) / extent

        # Posture (full body only)
        if not full:
            posture = "unknown"
        elif angle > _F.lying_torso_angle_deg:
            posture = "lying"
        else:
            ank = _mid(lm, P.L_ANKLE, P.R_ANKLE)
            ank_ok = lm[[P.L_ANKLE, P.R_ANKLE], 2].mean() >= self.min_vis
            leg_ratio = (ank[1] - hip[1]) / torso_len if ank_ok else _F.default_leg_ratio
            posture = "standing" if leg_ratio > _F.standing_leg_ratio else "sitting"
            if posture == "standing" and speed_x > self.walk_speed:
                posture = "walking"

        return BodyState(t=t, present=True, height=h, extent=extent, torso_angle=angle,
                         hip_y=float(hip[1]), center=(float(hip[0]), float(hip[1])),
                         motion=motion, speed_x=speed_x, posture=posture, landmarks=lm,
                         framing=framing)
