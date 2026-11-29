"""Fall detection, inactivity alerts, activity timeline and gait metrics.

Wellness wording only: these produce trends and "check-in suggested" events,
never a diagnosis.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

from .features import BodyState
from .params import PARAMS

_FALL = PARAMS.events.fall
_GAIT = PARAMS.events.gait
_STILL = PARAMS.common.still_motion_bodysizes_s


@dataclass
class Event:
    kind: str            # "fall" | "inactivity"
    t_onset: float       # seconds into the clip
    t_confirmed: float
    message: str
    details: dict = field(default_factory=dict)
    clip: Optional[str] = None

    def to_dict(self):
        return asdict(self)


class FallDetector:
    """Sudden drop in torso angle or hip height, then little movement for
    `still_seconds`. Standing back up cancels a pending fall."""

    def __init__(self, drop_window_s=_FALL.drop_window_s, upright_deg=_FALL.upright_deg,
                 lying_deg=_FALL.lying_deg, drop_frac=_FALL.drop_frac,
                 min_angle_rate=_FALL.min_angle_rate_deg_s, still_seconds=_FALL.still_seconds,
                 still_motion=_STILL, pending_timeout_s=_FALL.pending_timeout_s):
        self.drop_window_s = drop_window_s
        self.upright_deg = upright_deg
        self.lying_deg = lying_deg
        self.drop_frac = drop_frac
        self.min_angle_rate = min_angle_rate   # deg/s: separates a fall from a slow lie-down
        self.still_seconds = still_seconds
        self.still_motion = still_motion
        self.pending_timeout_s = pending_timeout_s
        self._hist: deque = deque()
        self._pending: Optional[dict] = None
        self._armed = True   # re-armed once the person is upright again

    def _sudden_drop(self, s: BodyState) -> Optional[dict]:
        for (t0, ang0, hip0, size0) in self._hist:
            if ang0 > self.upright_deg:
                continue
            dt = max(s.t - t0, 1e-3)
            if s.torso_angle > self.lying_deg and (s.torso_angle - ang0) / dt >= self.min_angle_rate:
                return {"trigger": "torso_angle", "from_deg": round(ang0, 1),
                        "to_deg": round(s.torso_angle, 1), "drop_time_s": round(dt, 2),
                        "angle_rate_deg_s": round((s.torso_angle - ang0) / dt, 1)}
            if (s.hip_y - hip0) > self.drop_frac * size0 and (s.hip_y - hip0) / size0 / dt >= _FALL.hip_drop_min_rate_frac_s:
                return {"trigger": "hip_drop", "drop_body_frac": round((s.hip_y - hip0) / size0, 2),
                        "drop_time_s": round(dt, 2)}
        return None

    def pause(self, gap_s: float):
        """The camera was unobserved for `gap_s` seconds (timestamps jumped by that much).
        Unobserved time must neither count as stillness nor erase a pending fall: the pending
        state is kept, and the gap is excluded from the stillness and timeout clocks."""
        self._hist.clear()           # pre-gap samples must not pair with post-gap ones
        if self._pending is not None:
            self._pending["gap"] += gap_s
            self._pending["gap_total"] += gap_s
            self._pending["last_t"] += gap_s    # the jump is not "absent time"
            self._pending["post_gap"] = True    # from now on only PRESENT frames count as still

    def update(self, s: BodyState, held: bool = False) -> Optional[Event]:
        """held=True: `s` is a carried-forward state (pose dropout bridged by the tracker).
        It is not a measurement, so it never enters the drop history or triggers a drop;
        its carried motion still feeds the stillness timer."""
        # Upper-body framing (desk): torso angle and hip height are unknown, so the frame is not a measurement for the
        # drop test (like a held frame); the fall check is paused until the whole body is in view again.
        measured = s.present and not held and s.framing != "upper_body"
        if measured:
            self._hist.append((s.t, s.torso_angle, s.hip_y, s.extent))
        while self._hist and self._hist[0][0] < s.t - self.drop_window_s:
            self._hist.popleft()

        if (measured and s.torso_angle < self.upright_deg
                and s.posture in ("standing", "walking")):
            if self._pending is not None:
                self._pending = None   # recovered
            self._armed = True

        if self._pending is None:
            if self._armed and measured:
                info = self._sudden_drop(s)
                if info:
                    self._pending = {"t_onset": s.t, "still_start": s.t, "info": info,
                                     "gap": 0.0, "gap_total": 0.0,
                                     "last_t": s.t, "post_gap": False}
                    self._armed = False
            return None

        p = self._pending
        if s.t - p["t_onset"] - p["gap_total"] > self.pending_timeout_s:
            self._pending = None
            return None
        dt, p["last_t"] = s.t - p["last_t"], s.t
        if p["post_gap"] and not s.present:
            # After an outage, an empty room neither confirms nor counts toward a fall: whether
            # the person is still on the floor is unknown until they are seen again.
            p["gap"] += dt
        if s.present and s.motion > self.still_motion:
            p["still_start"], p["gap"] = s.t, 0.0   # moving: restart stillness timer
        still = s.t - p["still_start"] - p["gap"]   # observed stillness only
        if still >= self.still_seconds:
            self._pending = None
            return Event(kind="fall", t_onset=round(p["t_onset"], 2), t_confirmed=round(s.t, 2),
                         message="Possible fall: sudden drop followed by little movement. "
                                 "Check-in suggested.",
                         details={**p["info"], "still_for_s": round(still, 1)})
        return None


def _where(s: BodyState) -> str:
    """'present (sitting)', or 'in view' when only the upper body is seen (posture unknown)."""
    return "in view" if s.posture == "unknown" else f"present ({s.posture})"


class InactivityDetector:
    """No meaningful movement for `seconds` while the person is present."""

    def __init__(self, seconds=PARAMS.events.inactivity.seconds, still_motion=_STILL):
        self.seconds = seconds
        self.still_motion = still_motion
        self._start: Optional[float] = None
        self._gap = 0.0      # unobserved seconds since _start (excluded from the timer)
        self._fired = False

    def pause(self, gap_s: float):
        """Camera unobserved for `gap_s`: that time does not count toward inactivity."""
        if self._start is not None:
            self._gap += gap_s

    def update(self, s: BodyState) -> Optional[Event]:
        if not s.present or s.motion > self.still_motion:
            self._start, self._gap, self._fired = None, 0.0, False
            return None
        if self._start is None:
            self._start = s.t
        if not self._fired and s.t - self._start - self._gap >= self.seconds:
            self._fired = True
            return Event(kind="inactivity", t_onset=round(self._start, 2), t_confirmed=round(s.t, 2),
                         message=f"No meaningful movement for {self.seconds/60:.1f} min while "
                                 f"{_where(s)}. Check-in suggested.",
                         details={"posture": s.posture})
        return None


class ActivityTimeline:
    """Seconds spent in each posture, bucketed by wall-clock hour."""

    POSTURES = ("sitting", "standing", "walking", "lying", "absent")
    # "unknown" = present with only the upper body in view (posture not seen); listed only for hours that have some
    OPTIONAL = ("unknown",)

    def __init__(self, start_time: datetime):
        self.start_time = start_time
        self.buckets: dict = defaultdict(lambda: defaultdict(float))
        self._last_t: Optional[float] = None

    def update(self, s: BodyState):
        if self._last_t is not None:
            dt = min(s.t - self._last_t, PARAMS.events.timeline.max_step_s)
            hour = (self.start_time + timedelta(seconds=s.t)).strftime("%Y-%m-%d %H:00")
            self.buckets[hour][s.posture] += dt
        self._last_t = s.t

    def to_dict(self):
        return {h: {**{p: round(v.get(p, 0.0), 1) for p in self.POSTURES},
                    **{p: round(v[p], 1) for p in self.OPTIONAL if v.get(p, 0.0) > 0}}
                for h, v in sorted(self.buckets.items())}


class ActivitySummary:
    """Time active vs still vs away over a session (W9, Experimental), from the same per-frame motion signal the
    inactivity detector uses.

    Each step ``dt = t - previous t`` goes to exactly one of (a step above ``timeline.max_step_s`` is an outage: it credits 0 s and
    the frame starts a new still stretch at 0; ``ActivityTimeline`` instead caps such a step) goes to exactly one of: ``absent`` (nobody in view), ``still`` (present, ``motion`` <= the still-motion threshold)
    or ``active`` (present, moving). The longest still stretch is the longest run of consecutive still steps; a movement,
    an absence or an outage (raw step above the cap) ends a stretch. A wellbeing trend, not an assessment."""

    def __init__(self, still_motion: float = _STILL, max_step_s: float = PARAMS.events.timeline.max_step_s,
                 min_report_s: float = PARAMS.activity.min_report_s):
        self.still_motion = still_motion
        self.max_step_s = max_step_s
        self.min_report_s = min_report_s
        self.active_s = self.still_s = self.absent_s = 0.0
        self.longest_still_s = 0.0
        self._run = 0.0
        self._last_t: Optional[float] = None

    def update(self, s: BodyState):
        if self._last_t is not None:
            raw = s.t - self._last_t
            outage = raw > self.max_step_s
            if outage:
                self._run = 0.0            # unobserved time breaks a still stretch and is credited to nothing
            dt = 0.0 if outage else raw
            if not s.present:
                self.absent_s += dt
                self._run = 0.0
            elif s.motion > self.still_motion:
                self.active_s += dt
                self._run = 0.0
            else:
                self.still_s += dt
                self._run += dt
                self.longest_still_s = max(self.longest_still_s, self._run)
        self._last_t = s.t

    @property
    def total_s(self) -> float:
        return self.active_s + self.still_s + self.absent_s

    def to_dict(self):
        ok = self.total_s >= self.min_report_s
        return {"reported": ok, "reason": "ok" if ok else "too_short", "active_s": self.active_s, "still_s": self.still_s,
                "absent_s": self.absent_s, "total_s": self.total_s, "longest_still_s": self.longest_still_s,
                "active_min": self.active_s / 60.0}


class GaitAnalyzer:
    """Walking speed and steadiness for each crossing of the room.

    Speed is converted to m/s using the person's height, so it is approximate and
    assumes a roughly side-on view. Use it as a trend over days, not an absolute.
    """

    def __init__(self, person_height_m=_GAIT.person_height_m, min_walk_s=_GAIT.min_walk_s,
                 gap_s=_GAIT.gap_s):
        self.height_m = person_height_m
        self.min_walk_s = min_walk_s
        self.gap_s = gap_s
        self.segments: list = []
        self._cur: list = []
        self._last_walk_t: Optional[float] = None

    def update(self, s: BodyState):
        if s.present and s.posture == "walking":
            self._cur.append(s)
            self._last_walk_t = s.t
        elif self._cur and (self._last_walk_t is None or s.t - self._last_walk_t > self.gap_s):
            self._close()

    def _close(self):
        seg, self._cur = self._cur, []
        if len(seg) < 3 or seg[-1].t - seg[0].t < self.min_walk_s:
            return
        dur = seg[-1].t - seg[0].t
        size = float(np.median([b.extent for b in seg]))
        dist = abs(seg[-1].center[0] - seg[0].center[0]) / size        # body heights
        speeds = np.array([b.speed_x for b in seg])
        angles = np.array([b.torso_angle for b in seg])
        self.segments.append({
            "t_start": round(seg[0].t, 2), "duration_s": round(dur, 2),
            "speed_m_s_approx": round(dist / dur * self.height_m, 2),
            "speed_cv": round(float(speeds.std() / (speeds.mean() + 1e-6)), 3),
            "trunk_sway_deg": round(float(angles.std()), 2),
        })

    def break_segment(self):
        """Close the open walking segment (e.g. across a camera outage)."""
        if self._cur:
            self._close()

    def finish(self):
        if self._cur:
            self._close()
        return self.segments
