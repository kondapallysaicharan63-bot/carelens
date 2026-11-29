// W12 regression: at a desk (head, shoulders, upper chest) the site said "In view: no". Realistic desk-framing landmark sets as
// MediaPipe Pose reports them (shoulders at 70-85 % of the frame height; hips, knees and ankles OUTSIDE the frame with coordinates
// > 1.0 and low visibility) through the real pose chain, breathing channel, cards and Details panel. Synthetic numbers only.
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { BreathingChannel, chestRoi, type ChestImageSource } from '../src/core/breathing';
import { FeatureExtractor, framingOf, L_HIP, L_KNEE, L_SHOULDER, NOSE, R_HIP, R_KNEE, R_SHOULDER, type Landmarks } from '../src/core/features';
import { PosePipeline, type PoseChainParams } from '../src/core/pipeline';
import { Diagnostics, FpsMeter } from '../src/ui/diagnostics';
import { buildPoseCards, FALL_PAUSED, POSTURE_STEP_BACK, UPPER_BODY_NOTE } from '../src/ui/poseCards';

const params = JSON.parse(readFileSync(join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'shared', 'params.json'), 'utf8'));
const FP = params.features;

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 2 ** 32; };
}

/** One desk frame, normalised (x / width, y / height, visibility). `shoulderY` 0.7-0.85; `lean` moves head + shoulders down. */
function desk(r: () => number, o: { shoulderY?: number; shoulderHalfW?: number; lean?: number; t?: number } = {}): Landmarks {
  const n = (sd: number) => (r() + r() + r() - 1.5) * sd * 2;
  const sy = (o.shoulderY ?? 0.8) + 0.15 * (o.lean ?? 0) + 0.002 * Math.sin(2 * Math.PI * 0.25 * (o.t ?? 0));
  const hw = o.shoulderHalfW ?? 0.17;
  const lm: Landmarks = Array.from({ length: 33 }, () => [0.5 + n(0.2), 1.6 + n(0.3), 0.01 + 0.05 * r()]);
  const put = (k: number, x: number, y: number, v: number) => { lm[k] = [x + n(0.0008), y + n(0.0008), v]; };
  const headY = sy - 0.38;
  put(NOSE, 0.5, headY, 0.999);
  put(2, 0.53, headY - 0.05, 0.995); put(5, 0.47, headY - 0.05, 0.995);
  put(7, 0.57, headY - 0.03, 0.93); put(8, 0.43, headY - 0.03, 0.93);
  put(L_SHOULDER, 0.5 + hw, sy, 0.985); put(R_SHOULDER, 0.5 - hw, sy, 0.985);
  for (const [k, x, y, vmin, vmax] of [[L_HIP, 0.6, sy + 0.65, 0.05, 0.3], [R_HIP, 0.4, sy + 0.65, 0.05, 0.3], [L_KNEE, 0.62, sy + 1.25, 0.005, 0.04],
    [R_KNEE, 0.38, sy + 1.25, 0.005, 0.04], [27, 0.62, sy + 1.8, 0.005, 0.03], [28, 0.38, sy + 1.8, 0.005, 0.03]] as const) {
    lm[k] = [x + n(0.02), y + n(0.03), vmin + (vmax - vmin) * r()];
  }
  return lm;
}

/** Full-body synthetic skeletons (carelens/synth.py _skeleton, frame-height units -> normalised by the aspect). */
function body(posture: 'stand' | 'sit' | 'lie', aspect = 4 / 3, x = 0.6): Landmarks {
  const lm: Landmarks = Array.from({ length: 33 }, () => [0, 0, 0.2]);
  const P: Record<string, Record<number, [number, number]>> = {
    stand: { 0: [x, 0.25], 2: [x + 0.02, 0.235], 5: [x - 0.02, 0.235], 7: [x + 0.04, 0.24], 8: [x - 0.04, 0.24], 11: [x + 0.07, 0.33], 12: [x - 0.07, 0.33],
      23: [x + 0.05, 0.55], 24: [x - 0.05, 0.55], 25: [x + 0.05, 0.72], 26: [x - 0.05, 0.72], 27: [x + 0.05, 0.9], 28: [x - 0.05, 0.9] },
    sit: { 0: [x, 0.32], 2: [x + 0.02, 0.305], 5: [x - 0.02, 0.305], 7: [x + 0.04, 0.31], 8: [x - 0.04, 0.31], 11: [x + 0.07, 0.4], 12: [x - 0.07, 0.4],
      23: [x + 0.05, 0.62], 24: [x - 0.05, 0.62], 25: [x + 0.07, 0.64], 26: [x - 0.07, 0.64], 27: [x + 0.07, 0.86], 28: [x - 0.07, 0.86] },
    lie: { 0: [x + 0.3, 0.82], 2: [x + 0.29, 0.805], 5: [x + 0.31, 0.805], 7: [x + 0.28, 0.83], 8: [x + 0.32, 0.83], 11: [x + 0.22, 0.81], 12: [x + 0.22, 0.87],
      23: [x, 0.81], 24: [x, 0.87], 25: [x - 0.17, 0.81], 26: [x - 0.17, 0.87], 27: [x - 0.34, 0.81], 28: [x - 0.34, 0.87] },
  };
  for (const [k, [px, py]] of Object.entries(P[posture]!)) lm[+k] = [px / aspect, py, 0.95];
  return lm;
}

describe('desk framing (upper body)', () => {
  it('a desk frame is present, framing upper_body, posture withheld, chest ROI valid', () => {
    const r = rng(1);
    expect(framingOf(desk(r), FP.min_visibility)).toBe('upper_body');
    const fx = new FeatureExtractor(FP, 16 / 9);
    let s = fx.update(0, desk(r));
    for (let i = 1; i < 16; i++) s = fx.update(i / 8, desk(r, { t: i / 8 }));
    expect(s.present).toBe(true);
    expect(s.framing).toBe('upper_body');
    expect(s.posture).toBe('unknown');
    expect(s.motion).toBeLessThan(params.common.still_motion_bodysizes_s); // sitting still reads as still
    for (const [w, h] of [[320, 180], [320, 569], [320, 240]] as const) {
      // landscape 16:9, portrait 9:16 (phone as webcam held upright) and 4:3; the landmarks are aspect-corrected per frame shape
      const sp = new FeatureExtractor(FP, w / h).update(0, desk(rng(11), { shoulderHalfW: h > w ? 0.3 : 0.17 }));
      expect(sp.framing).toBe('upper_body');
      const box = chestRoi(sp.landmarks!, h, w, params.vitals.roi)!;
      expect(box).not.toBeNull();
      expect(box.y1 - box.y0).toBeGreaterThan(2 * params.chest_shift.max_shift_px + 4); // tall enough to correlate
      const shY = sp.landmarks![L_SHOULDER]![1]! * h;
      expect(box.y0).toBeLessThan(shY); // spans the shoulder line
      expect(box.y1).toBeLessThanOrEqual(h);
    }
  });

  it('shoulders anywhere from 70 % to 85 % of the height, narrow or wide framing: always present and upper_body', () => {
    const r = rng(2);
    for (const shoulderY of [0.7, 0.75, 0.8, 0.85]) {
      for (const shoulderHalfW of [0.12, 0.17, 0.25]) {
        const lm = desk(r, { shoulderY, shoulderHalfW });
        expect(framingOf(lm, FP.min_visibility)).toBe('upper_body');
        expect(lm[L_HIP]![1]).toBeGreaterThan(1); // the hips really are outside the frame
      }
    }
  });

  it('the pose chain (tracker + features + fall + inactivity): present, inactivity works, a lean to the desk is not a fall', () => {
    const r = rng(3);
    const pipe = new PosePipeline(params as PoseChainParams, { inactivitySeconds: 15 });
    const events: string[] = [];
    let last = null as null | ReturnType<PosePipeline['step']>;
    for (let i = 0; i < 8 * 30; i++) {
      const t = i / 8;
      const lean = Math.min(1, Math.max(0, (t - 5) / 0.4));
      last = pipe.step(t, desk(r, { t, lean }), 16 / 9);
      events.push(...last.events.map((e) => e.kind));
    }
    expect(last!.state.present).toBe(true);
    expect(last!.state.framing).toBe('upper_body');
    expect(events).toEqual(['inactivity']); // no 'fall'
  });

  it('breathing channel at a desk gets a chest ROI (status ok, not no_chest)', () => {
    const r = rng(4);
    const pipe = new PosePipeline(params as PoseChainParams);
    const ch = new BreathingChannel(params.vitals, params.common);
    const src: ChestImageSource = { size: () => ({ w: 320, h: 180 }), shiftAndAdvance: () => 0.1, reset: () => undefined };
    for (let i = 0; i < 16; i++) { const st = pipe.step(i / 8, desk(r, { t: i / 8 }), 16 / 9); ch.update(i / 8, st.state, st.held, src); }
    expect(ch.status).toBe('ok');
  });

  it('full-body standing / sitting / lying sets are still classified as before (framing full_body)', () => {
    for (const [p, want] of [['stand', 'standing'], ['sit', 'sitting'], ['lie', 'lying']] as const) {
      const s = new FeatureExtractor(FP, 4 / 3).update(0, body(p));
      expect(s.framing).toBe('full_body');
      expect(s.posture).toBe(want);
    }
  });

  it('hips visible + knees hidden (sofa, table, duvet) is full_body and the posture is classified; a fall is detected as before W12', () => {
    const hide = (lm: Landmarks): Landmarks => lm.map((r, k) => (k >= 25 && k <= 28 ? [r[0]!, r[1]!, 0.05] : r.slice()));
    for (const [p, want] of [['stand', 'standing'], ['sit', 'standing'], ['lie', 'lying']] as const) {
      const s = new FeatureExtractor(FP, 4 / 3).update(0, hide(body(p)));
      expect(s.framing).toBe('full_body');
      expect(s.posture).toBe(want); // hidden ankles -> default leg ratio, unchanged
    }
    const lm = desk(rng(5));
    lm[L_HIP] = [0.6, 0.98, 0.7]; lm[R_HIP] = [0.4, 0.98, 0.7];
    expect(framingOf(lm, FP.min_visibility)).toBe('full_body');
    expect(lm[L_KNEE]![2]! + lm[R_KNEE]![2]!).toBeLessThan(0.2);
    // fall: stand 2 s, 0.6 s drop to lying, lie still; knees and ankles hidden throughout
    const pipe = new PosePipeline(params as PoseChainParams, { tracker: false });
    const evs: [number, number, string | undefined][] = [];
    for (let i = 0; i < 15 * 27; i++) {
      const t = i / 15, u = Math.min(1, Math.max(0, (t - 2) / 0.6));
      const a = body('stand', 4 / 3, 0.4), b = body('lie', 4 / 3, 0.4);
      const f = hide(a.map((r, k) => [r[0]! + (b[k]![0]! - r[0]!) * u, r[1]! + (b[k]![1]! - r[1]!) * u, r[2]!]));
      for (const e of pipe.step(t, f, 4 / 3).events) if (e.kind === 'fall') evs.push([e.tOnset, e.tConfirmed, e.details.trigger]);
    }
    expect(evs).toHaveLength(1);
  });

  it('desk hips at low visibility do not count as full body, although the shoulders lift the 4-point mean over 0.5', () => {
    const lm = desk(rng(8));
    expect((lm[L_SHOULDER]![2]! + lm[R_SHOULDER]![2]! + lm[L_HIP]![2]! + lm[R_HIP]![2]!) / 4).toBeGreaterThanOrEqual(0.5);
    expect(framingOf(lm, FP.min_visibility)).toBe('upper_body');
  });

  for (const [name, mod] of [
    ['head and shoulders', (lm: Landmarks) => lm],
    ['nose and eyes only', (lm: Landmarks) => { for (const k of [L_SHOULDER, R_SHOULDER, 7, 8]) lm[k]![2] = 0.1; return lm; }],
  ] as const) {
    it(`upper-body motion (${name}) uses a stable size with a floor: a still person is still and inactivity fires "while in view"`, () => {
      const r = rng(9);
      const pipe = new PosePipeline(params as PoseChainParams, { inactivitySeconds: 10 });
      let maxM = 0;
      const msgs: string[] = [];
      for (let i = 0; i < 8 * 15; i++) {
        const st = pipe.step(i / 8, mod(desk(r, { t: i / 8 })), 16 / 9);
        if (i > 8) maxM = Math.max(maxM, st.state.motion);
        if (st.state.present) expect(st.state.extent).toBeGreaterThanOrEqual(FP.min_body_size);
        msgs.push(...st.events.map((e) => e.message));
      }
      expect(maxM).toBeLessThan(params.common.still_motion_bodysizes_s);
      expect(msgs).toHaveLength(1);
      expect(msgs[0]).toMatch(/while in view\. Check-in suggested\.$/);
      expect(msgs[0]).not.toMatch(/unknown/);
    });
  }
  void R_HIP; void R_KNEE;
});

// ---- cards + Details panel (a minimal fake DOM: the project has no jsdom)
class FakeEl {
  attrs: Record<string, string> = {}; kids: (FakeEl | string)[] = []; listeners: Record<string, (() => void)[]> = {};
  hidden = false; disabled = false; className = ''; value = ''; checked = false; dataset: Record<string, string> = {}; private text = '';
  constructor(readonly tag: string, private readonly reg: Map<string, FakeEl>) {}
  setAttribute(k: string, v: string): void { this.attrs[k] = v; if (k === 'id') this.reg.set(v, this); }
  getAttribute(k: string): string | null { return this.attrs[k] ?? null; }
  removeAttribute(k: string): void { delete this.attrs[k]; }
  append(...c: (FakeEl | string)[]): void { this.kids.push(...c); }
  prepend(...c: (FakeEl | string)[]): void { this.kids.unshift(...c); }
  replaceChildren(...c: (FakeEl | string)[]): void { this.kids = c; this.text = ''; }
  addEventListener(ev: string, fn: () => void): void { (this.listeners[ev] ??= []).push(fn); }
  click(): void { if (!this.disabled) (this.listeners.click ?? []).forEach((f) => f()); }
  get classList() { return { toggle: () => undefined, remove: () => undefined, add: () => undefined, contains: () => false }; }
  get textContent(): string { return this.text + this.kids.map((k) => (typeof k === 'string' ? k : k.textContent)).join(''); }
  set textContent(v: string) { this.text = v; this.kids = []; }
}
const reg = new Map<string, FakeEl>();
const $ = (id: string): FakeEl => reg.get(id)!;

describe('pose cards and Details at a desk', () => {
  beforeEach(() => { reg.clear(); (globalThis as any).document = { createElement: (t: string) => new FakeEl(t, reg) }; });
  afterEach(() => { delete (globalThis as any).document; });

  it('in view yes, posture withheld with step-back guidance, fall check says paused; full body turns it back on', () => {
    const cards = buildPoseCards(() => new FakeEl('div', reg) as any);
    const fx = new FeatureExtractor(FP, 16 / 9);
    const st = fx.update(0, desk(rng(6)));
    cards.hooks.onView({ t: 0, state: st, held: false, breathing: { status: 'ok', estimate: null } });
    expect($('inview-value').textContent).toBe('In view: yes');
    expect($('inview-note').textContent).toBe(UPPER_BODY_NOTE);
    expect($('posture-value').textContent).toBe('Posture: —');
    expect($('posture-guidance').hidden).toBe(false);
    expect($('posture-guidance').textContent).toBe(POSTURE_STEP_BACK);
    expect($('fall-status').textContent).toBe(FALL_PAUSED);
    const full = new FeatureExtractor(FP, 4 / 3).update(0, body('sit'));
    cards.hooks.onView({ t: 1, state: full, held: false, breathing: { status: 'ok', estimate: null } });
    expect($('posture-value').textContent).toBe('Posture: sitting');
    expect($('posture-guidance').hidden).toBe(true);
    expect($('fall-status').textContent).not.toBe(FALL_PAUSED);
    for (const t of [POSTURE_STEP_BACK, FALL_PAUSED, UPPER_BODY_NOTE]) expect(t).not.toMatch(/diagnos|emergenc|medical/i);
  });

  it('a pose model load failure is shown on the cards, never a silent "no person"', () => {
    const cards = buildPoseCards(() => new FakeEl('div', reg) as any);
    cards.setModelFailed('network error');
    expect($('inview-note').textContent).toMatch(/Pose model failed to load: network error/);
    expect($('inview-value').textContent).not.toMatch(/no$/);
    expect($('br-guidance').textContent).toMatch(/failed to load/);
    expect($('fall-status').textContent).toMatch(/cannot run/);
  });

  it('Details report: models, delegate, inference time, fps, pose and face summaries, reasons; no landmarks or IDs', () => {
    let now = 10_000;
    const d = new Diagnostics(() => now);
    d.setVideo(1280, 720, 29.7);
    d.setModel('pose', 'loading'); d.setModel('pose', 'ready', { delegate: 'CPU', gpuError: 'WebGL unavailable' });
    d.inference('pose', 22); d.inference('pose', 24);
    d.setModel('face', 'failed', { error: 'fetch failed' });
    d.setPose(desk(rng(7)), 'upper_body');
    d.setFace({ detected: true, widthPct: 24.5, roiPx: 1460, maskPx: 2300, skinFrac: 0.81 });
    d.setReason('heart rate (face)', 'settling');
    now += 1500;
    const txt = d.report('TestBrowser/1.0');
    expect(txt).toMatch(/Video: 1280x720, distinct frames 29\.7 fps/);
    expect(txt).toMatch(/Model pose: ready, delegate CPU, 2\d\.\d ms\/inference, GPU failed: WebGL unavailable/);
    expect(txt).toMatch(/Model face: failed, error: fetch failed/);
    expect(txt).toMatch(/Model hand: not started/);
    expect(txt).toMatch(/Pose: 33 landmarks, framing upper_body, visibility nose 1\.00, shoulder L 0\.98/);
    expect(txt).toMatch(/hip L 0\.\d\d/);
    expect(txt).toMatch(/Face: detected, width 24\.5 % of frame, ROI 1460 px/);
    expect(txt).toMatch(/Reason heart rate \(face\): settling/);
    expect(txt).toMatch(/1\.5 s ago/);
    expect(txt).not.toMatch(/deviceId|data:image/);
    d.setModel('pose', 'loading'); // a reload forgets the old delegate and GPU error
    expect(d.models.pose).toEqual({ state: 'loading' });
  });

  it('FpsMeter counts distinct frames (repeated mediaTime is not a frame)', () => {
    const m = new FpsMeter();
    let t = 0;
    for (let i = 0; i < 130; i++) { m.frame(t, Math.floor(i / 4) / 15); t += 1000 / 60; } // 60 Hz callbacks, 15 fps camera
    expect(m.fps).toBeGreaterThan(13);
    expect(m.fps).toBeLessThan(17);
  });
});
