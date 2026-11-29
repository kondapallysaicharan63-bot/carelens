// Per-frame body features from pose landmarks: DOM-free TypeScript port of carelens/features.py
// (height, torso angle, posture, motion). Operation for operation; thresholds from shared/params.json -> features.
// Landmarks are rows [x, y, visibility] in MediaPipe Pose order (33), x and y normalised by frame width / height.
// Framing (W12, mirrors carelens/features.py): presence = the UPPER BODY is detected (nose, or both shoulders, visible);
// `framing` says whether the body is in view ('full_body': shoulders + hips visible, the original core rule; knees optional) or
// only the upper body ('upper_body': desk / laptop framing, hips out of frame). Posture and the fall check need 'full_body';
// motion (inactivity, breathing) works with either, normalised in upper-body framing by the shoulder width (else eye span x
// upper_body_eye_span_to_size), never below min_body_size. MediaPipe reports out-of-frame landmarks with coordinates beyond [0, 1] and low visibility.
// Not a medical device.

export type Landmarks = number[][];

export interface FeatureParams {
  min_visibility: number; walk_speed_bodysizes_s: number; smooth_s: number; aspect_w_over_h: number;
  lying_torso_angle_deg: number; standing_leg_ratio: number; default_leg_ratio: number;
  upper_body_eye_span_to_size: number; min_body_size: number;
}

/** 'unknown' = present with only the upper body in view: posture is withheld, never guessed */
export type Posture = 'standing' | 'sitting' | 'lying' | 'walking' | 'unknown' | 'absent';
export type Framing = 'full_body' | 'upper_body' | 'none';

export interface BodyState {
  t: number;
  present: boolean;
  height: number;
  extent: number;
  torsoAngle: number; // degrees from vertical (0 upright, 90 horizontal)
  hipY: number; // hip midpoint y (0 top .. 1 bottom), frame-height units
  center: [number, number];
  motion: number; // landmark speed, body sizes per second (smoothed)
  speedX: number;
  posture: Posture;
  /** aspect-corrected landmarks (x multiplied by the frame aspect); null when absent */
  landmarks: Landmarks | null;
  framing: Framing;
}

// MediaPipe Pose indices (carelens/pose.py)
export const L_SHOULDER = 11, R_SHOULDER = 12, L_HIP = 23, R_HIP = 24, L_ANKLE = 27, R_ANKLE = 28;
export const NOSE = 0, L_EYE = 2, R_EYE = 5, L_KNEE = 25, R_KNEE = 26;
const CORE = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP];

/** 'full_body' | 'upper_body' | 'none' for one landmark frame (carelens.features.framing_of). */
export function framingOf(lm: Landmarks | null, minVis: number): Framing {
  if (lm === null) return 'none';
  let core = 0;
  for (const k of CORE) core += lm[k]![2]!;
  // the 4-point mean alone is not enough: at a desk two confident shoulders lift it over the threshold with the hips unseen
  if (core / CORE.length >= minVis && (lm[L_HIP]![2]! + lm[R_HIP]![2]!) / 2 >= minVis) return 'full_body';
  if (lm[NOSE]![2]! >= minVis || Math.min(lm[L_SHOULDER]![2]!, lm[R_SHOULDER]![2]!) >= minVis) return 'upper_body';
  return 'none';
}

const mid = (lm: Landmarks, a: number, b: number): [number, number] => [(lm[a]![0]! + lm[b]![0]!) / 2, (lm[a]![1]! + lm[b]![1]!) / 2];

export function absentState(t: number): BodyState {
  return { t, present: false, height: 0, extent: 0, torsoAngle: 0, hipY: 0, center: [0, 0], motion: 0, speedX: 0, posture: 'absent', landmarks: null, framing: 'none' };
}

export class FeatureExtractor {
  private prev: [number, Landmarks] | null = null;
  private motionHist: [number, number][] = [];
  private xHist: [number, number][] = [];
  private framing: Framing = 'none';

  /** aspect = frame width / height. x is rescaled so both axes are in "frame-height units". */
  constructor(private readonly p: FeatureParams, private readonly aspect: number = p.aspect_w_over_h) {}

  /** Forget motion history (camera outage): the next frame has no previous pose. */
  reset(): void {
    this.prev = null;
    this.xHist = [];
    this.motionHist = [];
  }

  /** Stable body size for upper-body framing (aspect-corrected landmarks, frame-height units): carelens FeatureExtractor._upper_size. */
  private upperSize(lm: Landmarks): number {
    const p = this.p, v = (k: number) => lm[k]![2]!;
    const dist = (a: number, b: number) => Math.hypot(lm[a]![0]! - lm[b]![0]!, lm[a]![1]! - lm[b]![1]!);
    let size = 0;
    if (Math.min(v(L_SHOULDER), v(R_SHOULDER)) >= p.min_visibility) size = dist(L_SHOULDER, R_SHOULDER);
    else if (Math.min(v(L_EYE), v(R_EYE)) >= p.min_visibility) size = dist(L_EYE, R_EYE) * p.upper_body_eye_span_to_size;
    return Math.max(size, p.min_body_size);
  }

  update(t: number, lmIn: Landmarks | null): BodyState {
    const p = this.p;
    const framing = framingOf(lmIn, p.min_visibility);
    if (lmIn === null || framing === 'none') { this.prev = null; this.xHist = []; this.framing = 'none'; return absentState(t); }
    if (framing !== this.framing) this.xHist = []; // the reference point (hip vs shoulder midpoint) changes
    this.framing = framing;
    const lm: Landmarks = lmIn.map((r) => [r[0]! * this.aspect, r[1]!, r[2]!]);

    const vis = lm.map((r) => r[2]! >= p.min_visibility);
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < lm.length; i++) {
      if (!vis[i]) continue;
      x0 = Math.min(x0, lm[i]![0]!); x1 = Math.max(x1, lm[i]![0]!);
      y0 = Math.min(y0, lm[i]![1]!); y1 = Math.max(y1, lm[i]![1]!);
    }
    const w = x1 - x0, h = y1 - y0;
    let extent = Math.max(w, h, 1e-3);
    if (framing === 'upper_body') extent = this.upperSize(lm);

    const full = framing === 'full_body';
    let hip: [number, number], torsoLen = 0, angle = 0;
    if (full) {
      const sh = mid(lm, L_SHOULDER, R_SHOULDER);
      hip = mid(lm, L_HIP, R_HIP);
      const vx = sh[0] - hip[0], vy = sh[1] - hip[1];
      torsoLen = Math.hypot(vx, vy) + 1e-6;
      angle = (Math.atan2(Math.abs(vx), Math.abs(vy)) * 180) / Math.PI;
    } else {
      // upper body only: no torso angle; the reference point is the shoulder midpoint (or the nose)
      hip = Math.min(lm[L_SHOULDER]![2]!, lm[R_SHOULDER]![2]!) >= p.min_visibility ? mid(lm, L_SHOULDER, R_SHOULDER) : [lm[NOSE]![0]!, lm[NOSE]![1]!];
    }

    let inst = 0;
    if (this.prev !== null) {
      const [pt, plm] = this.prev;
      const dt = Math.max(t - pt, 1e-3);
      let sum = 0, cnt = 0;
      for (let i = 0; i < lm.length; i++) {
        if (vis[i] && plm[i]![2]! >= p.min_visibility) { sum += Math.hypot(lm[i]![0]! - plm[i]![0]!, lm[i]![1]! - plm[i]![1]!); cnt++; }
      }
      if (cnt > 0) inst = sum / cnt / extent / dt;
    }
    this.prev = [t, lm.map((r) => r.slice())];
    this.motionHist.push([t, inst]);
    while (this.motionHist.length && this.motionHist[0]![0] < t - p.smooth_s) this.motionHist.shift();
    let ms = 0;
    for (const [, m] of this.motionHist) ms += m;
    const motion = ms / this.motionHist.length;

    this.xHist.push([t, hip[0]]);
    while (this.xHist.length && this.xHist[0]![0] < t - p.smooth_s) this.xHist.shift();
    let speedX = 0;
    if (this.xHist.length >= 2 && this.xHist[this.xHist.length - 1]![0] > this.xHist[0]![0]) {
      const [ta, xa] = this.xHist[0]!, [tb, xb] = this.xHist[this.xHist.length - 1]!;
      speedX = Math.abs(xb - xa) / (tb - ta) / extent;
    }

    let posture: Posture;
    if (!full) {
      posture = 'unknown';
    } else if (angle > p.lying_torso_angle_deg) {
      posture = 'lying';
    } else {
      const ank = mid(lm, L_ANKLE, R_ANKLE);
      const ankOk = (lm[L_ANKLE]![2]! + lm[R_ANKLE]![2]!) / 2 >= p.min_visibility;
      const legRatio = ankOk ? (ank[1] - hip[1]) / torsoLen : p.default_leg_ratio;
      posture = legRatio > p.standing_leg_ratio ? 'standing' : 'sitting';
      if (posture === 'standing' && speedX > p.walk_speed_bodysizes_s) posture = 'walking';
    }
    return { t, present: true, height: h, extent, torsoAngle: angle, hipY: hip[1], center: [hip[0], hip[1]], motion, speedX, posture, landmarks: lm, framing };
  }
}
