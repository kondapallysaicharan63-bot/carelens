// The "hero" of a measure screen: ONE big number inside a circular quality ring (arc length = signal quality; the level is also
// written as text with a shape icon, so it never relies on colour alone), one guidance line, and a progress bar toward a result.
// Presentation only: every number is passed in by the caller (rounding happens in the card/hook code, not here).
import { el } from './dom';
import { icon } from './icons';
import { qualityLevel, qualityText, type QualityLevel } from './quality';

const NS = 'http://www.w3.org/2000/svg';
const R = 54;
const CIRC = 2 * Math.PI * R;

export interface HeroIds { value?: string; guidance?: string; progressText?: string; quality?: string }
export interface Hero {
  root: HTMLElement;
  /** `number` big, `unit` small beside it; null shows an em dash */
  setValue(num: string | null, unit?: string): void;
  setQuality(q: number | null): void;
  setGuidance(text: string): void;
  /** fraction 0..1 toward the result and the text under the bar */
  setProgress(frac: number, text: string): void;
  /** small readings under the hero (e.g. breathing next to heart rate) */
  secondary: HTMLElement;
  /** value paragraph (for aria / tests) */
  valueEl: HTMLElement;
  progressTextEl: HTMLElement;
}

const LEVEL_ICON = { none: 'dot', weak: 'alert', ok: 'dot', good: 'check' } as const;

export function buildHero(opts: { label: string; unit: string; ids?: HeroIds; progressMax?: number }): Hero {
  const ids = opts.ids ?? {};
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 120 120');
  svg.setAttribute('class', 'ring');
  svg.setAttribute('aria-hidden', 'true');
  const track = document.createElementNS(NS, 'circle');
  const arc = document.createElementNS(NS, 'circle');
  for (const c of [track, arc]) {
    c.setAttribute('cx', '60'); c.setAttribute('cy', '60'); c.setAttribute('r', String(R)); c.setAttribute('fill', 'none'); c.setAttribute('stroke-width', '8');
  }
  track.setAttribute('class', 'ring-track');
  arc.setAttribute('class', 'ring-arc');
  arc.setAttribute('stroke-linecap', 'round');
  arc.setAttribute('stroke-dasharray', `0 ${CIRC.toFixed(2)}`);
  arc.setAttribute('transform', 'rotate(-90 60 60)');
  svg.append(track, arc);

  const valueEl = el('p', { class: 'hero-value muted', ...(ids.value ? { id: ids.value } : {}) }, '—');
  const label = el('p', { class: 'hero-label' }, opts.label);
  const center = el('div', { class: 'ring-center' }, valueEl, label);
  const quality = el('p', { class: 'hero-quality q-none', role: 'meter', 'aria-label': 'Signal quality', 'aria-valuemin': '0', 'aria-valuemax': '1', ...(ids.quality ? { id: ids.quality } : {}) });
  const guide = el('p', { class: 'hero-guidance', role: 'status', ...(ids.guidance ? { id: ids.guidance } : {}) });
  const prog = el('progress', { class: 'hero-progress', max: String(opts.progressMax ?? 1), value: '0', 'aria-label': 'Measurement progress' });
  const progText = el('p', { class: 'hero-progress-text', ...(ids.progressText ? { id: ids.progressText } : {}) });
  const secondary = el('div', { class: 'hero-secondary' });
  const root = el('section', { class: 'hero', 'aria-label': opts.label }, el('div', { class: 'ring-wrap' }, svg, center), quality, guide, prog, progText, secondary);

  const setQuality = (q: number | null): void => {
    const lv: QualityLevel = qualityLevel(q);
    quality.className = `hero-quality q-${lv}`;
    quality.setAttribute('aria-valuetext', lv === 'none' ? 'no signal yet' : lv);
    if (lv === 'none') quality.removeAttribute('aria-valuenow'); else quality.setAttribute('aria-valuenow', String(Math.min(1, Math.max(0, q as number))));
    quality.replaceChildren(icon(LEVEL_ICON[lv], 'icon sm'), el('span', {}, qualityText(q)));
    const frac = lv === 'none' ? 0 : Math.min(1, Math.max(0.06, q as number));
    arc.setAttribute('stroke-dasharray', `${(frac * CIRC).toFixed(2)} ${CIRC.toFixed(2)}`);
    arc.setAttribute('class', `ring-arc q-${lv}`);
  };
  setQuality(null);
  return {
    root, secondary, valueEl, progressTextEl: progText,
    setValue(num, unit = opts.unit) {
      valueEl.replaceChildren();
      if (num === null) { valueEl.textContent = '—'; valueEl.classList.add('muted'); return; }
      valueEl.classList.remove('muted');
      valueEl.append(el('span', { class: 'num' }, num), ' ', el('span', { class: 'unit' }, unit));
    },
    setQuality,
    setGuidance(t) { guide.textContent = t; },
    setProgress(frac, text) {
      prog.max = opts.progressMax ?? 1;
      prog.value = (opts.progressMax ?? 1) * Math.min(1, Math.max(0, frac));
      progText.textContent = text;
    },
  };
}

/** Counts seconds toward a result: only tracked time counts, and the count starts over once tracking has been lost for more than `resetAfterS`. */
export class ProgressClock {
  private acc = 0;
  private last: number | null = null;
  private lost = 0;
  private finished = false;
  constructor(private readonly targetS: number, private readonly resetAfterS = 10) {}
  push(t: number, tracking: boolean): number {
    const raw = this.last === null ? 0 : Math.max(0, t - this.last);
    this.last = t;
    if (tracking) {
      this.lost = 0;
      this.acc = Math.min(this.targetS, this.acc + Math.min(1, raw));
      if (this.acc >= this.targetS) this.finished = true;
    } else {
      this.lost += raw;
      if (this.lost > this.resetAfterS && !this.finished) this.acc = 0;
    }
    return this.acc;
  }
  get seconds(): number { return this.acc; }
  get done(): boolean { return this.finished; }
  reset(): void { this.acc = 0; this.last = null; this.lost = 0; this.finished = false; }
}

/** Quality shown in the breathing-by-sound ring: none ("no signal yet") when there is no usable signal or no number. */
export function soundHeroQuality(u: { bpm: number | null; quality: number; reason: string }): number | null {
  if (u.bpm === null || u.reason === 'no_mic' || u.reason === 'too_quiet' || u.reason === 'clipping') return null;
  return u.quality;
}
