// "Details" (W12): a collapsible diagnostics panel, off by default, toggled from the header. Shows what the device is really
// doing (video size and distinct frame rate, each model's load state / delegate / inference time, the last pose and face
// detections, every card's current reason code) and copies it as plain text so the owner can paste it to us. Numbers and
// states only: no images, no landmarks lists, no camera names or device IDs. Nothing leaves the device unless the user pastes it.
import { L_HIP, L_KNEE, L_SHOULDER, NOSE, R_HIP, R_KNEE, R_SHOULDER, type Framing, type Landmarks } from '../core/features';
import { el } from './dom';

export type ModelName = 'pose' | 'face' | 'hand' | 'yamnet';
export type ModelState = 'not started' | 'loading' | 'ready' | 'failed';

export interface ModelInfo { state: ModelState; error?: string; delegate?: string; gpuError?: string; ms?: number }
export interface PoseDiag { landmarks: number; keyVis: Record<string, number>; framing: Framing; at: number }
export interface FaceDiag { detected: boolean; widthPct: number; roiPx: number | null; maskPx: number | null; skinFrac: number | null; at: number }

const KEYS: [string, number][] = [['nose', NOSE], ['shoulder L', L_SHOULDER], ['shoulder R', R_SHOULDER], ['hip L', L_HIP], ['hip R', R_HIP],
  ['knee L', L_KNEE], ['knee R', R_KNEE]];

const ema = (old: number | undefined, x: number): number => (old === undefined ? x : 0.8 * old + 0.2 * x);
const f1 = (x: number): string => x.toFixed(1);

/** DOM-free store: sessions write into it, the panel renders it, report() is the copyable text. */
export class Diagnostics {
  video: { w: number; h: number; fps: number | null } | null = null;
  readonly models: Record<ModelName, ModelInfo> = {
    pose: { state: 'not started' }, face: { state: 'not started' }, hand: { state: 'not started' }, yamnet: { state: 'not started' },
  };
  pose: PoseDiag | null = null;
  face: FaceDiag | null = null;
  readonly reasons = new Map<string, string>();

  constructor(private readonly now: () => number = () => Date.now()) {}

  setModel(name: ModelName, state: ModelState, extra: Partial<Omit<ModelInfo, 'state'>> = {}): void {
    const m = this.models[name];
    m.state = state;
    if (state === 'loading') { delete m.error; delete m.ms; delete m.delegate; delete m.gpuError; }
    Object.assign(m, extra);
  }

  inference(name: ModelName, ms: number): void { this.models[name].ms = ema(this.models[name].ms, ms); }

  setVideo(w: number, h: number, fps: number | null): void { this.video = { w, h, fps }; }

  setPose(lm: Landmarks | null, framing: Framing): void {
    const keyVis: Record<string, number> = {};
    if (lm) for (const [k, i] of KEYS) keyVis[k] = lm[i]?.[2] ?? 0;
    this.pose = { landmarks: lm ? lm.length : 0, keyVis, framing, at: this.now() };
  }

  setFace(d: Omit<FaceDiag, 'at'>): void { this.face = { ...d, at: this.now() }; }

  setReason(card: string, reason: string): void { this.reasons.set(card, reason); }

  /** Plain-text report (what "Copy details" puts on the clipboard). */
  report(userAgent = ''): string {
    const L: string[] = ['CareLens details (wellbeing demo, not a medical device). No images or device IDs.'];
    if (userAgent) L.push(`Browser: ${userAgent}`);
    L.push(this.video ? `Video: ${this.video.w}x${this.video.h}, distinct frames ${this.video.fps === null ? '—' : f1(this.video.fps) + ' fps'}` : 'Video: not started');
    for (const n of ['pose', 'face', 'hand', 'yamnet'] as ModelName[]) {
      const m = this.models[n];
      const bits: string[] = [m.state];
      if (m.delegate) bits.push(`delegate ${m.delegate}`);
      if (m.ms !== undefined) bits.push(`${f1(m.ms)} ms/inference`);
      if (m.gpuError) bits.push(`GPU failed: ${m.gpuError}`);
      if (m.error) bits.push(`error: ${m.error}`);
      L.push(`Model ${n}: ${bits.join(', ')}`);
    }
    const ago = (at: number) => `${f1((this.now() - at) / 1000)} s ago`;
    if (this.pose) {
      const v = Object.entries(this.pose.keyVis).map(([k, x]) => `${k} ${x.toFixed(2)}`).join(', ');
      L.push(`Pose: ${this.pose.landmarks ? `${this.pose.landmarks} landmarks` : 'no person'}, framing ${this.pose.framing}${v ? `, visibility ${v}` : ''} (${ago(this.pose.at)})`);
    } else L.push('Pose: no detection yet');
    if (this.face) {
      const f = this.face;
      L.push(`Face: ${f.detected ? `detected, width ${f1(f.widthPct)} % of frame` : 'not detected'}` +
        (f.roiPx !== null ? `, ROI ${Math.round(f.roiPx)} px (gate units), ${f.maskPx ?? 0} px sampled, skin ${((f.skinFrac ?? 0) * 100).toFixed(0)} %` : '') + ` (${ago(f.at)})`);
    } else L.push('Face: no detection yet');
    for (const [card, r] of this.reasons) L.push(`Reason ${card}: ${r}`);
    return L.join('\n');
  }
}

/** Distinct camera frames per second, from the rVFC mediaTime (or the playback-quality frame counter) over ~1 s windows. */
export class FpsMeter {
  private n = 0;
  private t0: number | null = null;
  private lastMedia: number | null = null;
  private lastCount: number | null = null;
  fps: number | null = null;

  frame(nowMs: number, mediaTime?: number, frameCount?: number): void {
    let fresh = true;
    if (typeof mediaTime === 'number') { fresh = mediaTime !== this.lastMedia; this.lastMedia = mediaTime; }
    else if (typeof frameCount === 'number') { fresh = frameCount !== this.lastCount; this.lastCount = frameCount; }
    if (this.t0 === null) { this.t0 = nowMs; this.n = 0; return; }
    if (fresh) this.n++;
    if (nowMs - this.t0 >= 1000) { this.fps = (this.n * 1000) / (nowMs - this.t0); this.t0 = nowMs; this.n = 0; }
  }
}

export interface DetailsPanel { root: HTMLElement; toggle: HTMLButtonElement; render(): void }

/** The header toggle + collapsible panel; renders twice a second while open. */
export function buildDetailsPanel(diag: Diagnostics, ua: () => string = () => (typeof navigator !== 'undefined' ? navigator.userAgent : '')): DetailsPanel {
  const toggle = el('button', { type: 'button', class: 'btn ghost', id: 'details-toggle', 'aria-expanded': 'false', 'aria-controls': 'details' }, 'Details');
  const pre = el('pre', { class: 'details-text', id: 'details-text' });
  const copy = el('button', { type: 'button', class: 'btn', id: 'details-copy' }, 'Copy details');
  const copied = el('span', { class: 'note', role: 'status', id: 'details-copied' });
  const root = el('section', { class: 'panel details', id: 'details', 'aria-labelledby': 'h-details' },
    el('h2', { id: 'h-details' }, 'Details'),
    el('p', { class: 'note' }, 'What this device is doing right now, for troubleshooting. Numbers only: no images, no device IDs. Copy it and paste it to us if something does not work.'),
    pre, el('div', { class: 'btnrow' }, copy, copied));
  root.hidden = true;
  let timer: ReturnType<typeof setInterval> | null = null;
  const render = () => { pre.textContent = diag.report(ua()); };
  toggle.addEventListener('click', () => {
    root.hidden = !root.hidden;
    toggle.setAttribute('aria-expanded', String(!root.hidden));
    if (timer) { clearInterval(timer); timer = null; }
    if (!root.hidden) { render(); timer = setInterval(render, 500); }
  });
  copy.addEventListener('click', async () => {
    const text = diag.report(ua());
    try {
      await navigator.clipboard.writeText(text);
      copied.textContent = 'Copied.';
    } catch {
      // clipboard blocked: select the text so the user can copy it by hand
      const sel = window.getSelection?.();
      if (sel) { const r = document.createRange(); r.selectNodeContents(pre); sel.removeAllRanges(); sel.addRange(r); }
      copied.textContent = 'Copy was blocked: the text is selected, press Ctrl+C (or long-press) to copy.';
    }
  });
  return { root, toggle, render };
}
