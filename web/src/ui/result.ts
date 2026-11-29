// Result screen after a hero measurement (quick check, fingertip, breathing by sound): value, range over the measurement, quality,
// duration, the wellbeing note, and the actions. Numbers come from the session recorder (reported readings only).
import type { SessionRecorder } from '../export/recorder';
import type { EstimateRow, SummaryRow } from '../export/schema';
import { el } from './dom';
import { icon } from './icons';
import { qualityLevel, qualityText } from './quality';

export interface MetricSummary { n: number; median: number | null; min: number | null; max: number | null; quality: number | null }

/** Summary of the REPORTED readings of one metric (withheld readings are never shown as a value). */
export function summarizeMetric(estimates: readonly EstimateRow[], metric: EstimateRow['metric']): MetricSummary {
  const rows = estimates.filter((e) => e.metric === metric && e.reported && e.value !== null);
  if (!rows.length) return { n: 0, median: null, min: null, max: null, quality: null };
  const v = rows.map((e) => e.value as number).sort((a, b) => a - b);
  const m = Math.floor(v.length / 2);
  const median = v.length % 2 ? v[m]! : 0.5 * (v[m - 1]! + v[m]!);
  const quality = rows.reduce((s, e) => s + e.quality, 0) / rows.length;
  return { n: rows.length, median, min: v[0]!, max: v[v.length - 1]!, quality };
}

export function formatDuration(s: number): string {
  const t = Math.max(0, Math.round(s));
  return t < 60 ? `${t} s` : `${Math.floor(t / 60)} min ${String(t % 60).padStart(2, '0')} s`;
}

export interface ResultSpec {
  title: string;
  metric: EstimateRow['metric'];
  label: string;
  unit: string;
  /** shown under the value */
  note: string;
  /** extra metrics in small rows */
  also?: { metric: EstimateRow['metric']; label: string; unit: string }[];
  /** show the fingertip HRV summary when there is one */
  hrv?: boolean;
}

export const WELLBEING_NOTE = 'A wellbeing trend from a camera or microphone, not a medical measurement. Talk to a clinician about any health concern.';

function hrvLine(rows: readonly SummaryRow[] | undefined): string | null {
  const h = (rows ?? []).filter((r) => r.kind === 'hrv' && r.reported && r.rmssd_ms !== undefined && r.sdnn_ms !== undefined).pop();
  return h ? `RMSSD ${Math.round(h.rmssd_ms!)} ms · SDNN ${Math.round(h.sdnn_ms!)} ms (experimental, a trend only)` : null;
}

export interface ResultOpts {
  spec: ResultSpec;
  rec: SessionRecorder;
  durationS: number;
  dataRoot: HTMLElement;
  onAgain(): void;
  onDone(): void;
}

export function buildResult(o: ResultOpts): HTMLElement {
  const { spec, rec } = o;
  const s = summarizeMetric(rec.estimates, spec.metric);
  const lv = qualityLevel(s.quality);
  const has = s.median !== null;
  const value = el('p', { class: has ? 'result-value' : 'result-value muted', id: 'result-value' });
  if (has) value.append(el('span', { class: 'num' }, s.median!.toFixed(0)), ' ', el('span', { class: 'unit' }, spec.unit));
  else value.textContent = 'No reliable reading';
  const rows = el('dl', { class: 'facts' });
  const fact = (k: string, v: string, id?: string): void => { rows.append(el('div', { class: 'fact' }, el('dt', {}, k), el('dd', id ? { id } : {}, v))); };
  fact('Range during the check', has ? `${s.min!.toFixed(0)}–${s.max!.toFixed(0)} ${spec.unit}` : '—', 'result-range');
  fact('Signal quality', has ? qualityText(s.quality).replace('Signal quality: ', '') : '—', 'result-quality');
  fact('Duration', formatDuration(o.durationS), 'result-duration');
  fact('Readings kept', String(s.n));
  for (const a of spec.also ?? []) {
    const x = summarizeMetric(rec.estimates, a.metric);
    if (x.median !== null) fact(a.label, `${x.median.toFixed(0)} ${a.unit}`);
  }
  const hrv = spec.hrv ? hrvLine(rec.summaries) : null;
  if (hrv) fact('Heart-rate variability', hrv, 'result-hrv');
  const again = el('button', { type: 'button', class: 'btn primary', id: 'measure-again' }, 'Measure again');
  const done = el('button', { type: 'button', class: 'btn', id: 'result-done' }, 'Done');
  again.addEventListener('click', o.onAgain);
  done.addEventListener('click', o.onDone);
  const tips = has ? null : el('p', { class: 'note' }, 'Try again with steadier light, keep still, and follow the guidance line during the check.');
  return el('section', { class: 'result', 'aria-labelledby': 'h-result' },
    el('div', { class: 'result-card' },
      el('p', { class: `result-badge q-${lv}` }, icon(has ? 'check' : 'alert', 'icon sm'), has ? 'Check finished' : 'Check finished, no reading'),
      el('h2', { id: 'h-result' }, spec.title),
      el('p', { class: 'result-label' }, spec.label),
      value,
      rows,
      tips,
      el('p', { class: 'note wellbeing' }, spec.note + ' ' + WELLBEING_NOTE)),
    el('div', { class: 'btnrow actions' }, again, done),
    o.dataRoot);
}

/** Counts shown on the summary that ends the non-hero modes. */
export function sessionFacts(rec: SessionRecorder): { events: number; results: number; estimates: number } {
  return { events: rec.events.length, results: rec.summaries.length, estimates: rec.estimates.length };
}

export interface SummaryOpts { title: string; rec: SessionRecorder; durationS: number; soundSummary: string | null; dataRoot: HTMLElement; onDone(): void }

/** End screen for room, movement, hand, night and all-readings: what was recorded, and the data panel (download, save, delete). */
export function buildSessionSummary(o: SummaryOpts): HTMLElement {
  const f = sessionFacts(o.rec);
  const rows = el('dl', { class: 'facts' });
  const fact = (k: string, v: string, id?: string): void => { rows.append(el('div', { class: 'fact' }, el('dt', {}, k), el('dd', id ? { id } : {}, v))); };
  fact('Duration', formatDuration(o.durationS), 'result-duration');
  fact('Check-in suggestions', String(f.events), 'summary-events');
  fact('Result summaries', String(f.results));
  fact('Readings recorded', String(f.estimates));
  const done = el('button', { type: 'button', class: 'btn primary', id: 'result-done' }, 'Done');
  done.addEventListener('click', o.onDone);
  return el('section', { class: 'result', 'aria-labelledby': 'h-result' },
    el('div', { class: 'result-card' },
      el('p', { class: 'result-badge q-good' }, icon('check', 'icon sm'), 'Session finished'),
      el('h2', { id: 'h-result' }, o.title),
      rows,
      ...(o.soundSummary ? [el('p', { class: 'note', id: 'last-sound-summary' }, 'Sounds — ' + o.soundSummary)] : []),
      el('p', { class: 'note wellbeing' }, WELLBEING_NOTE)),
    el('div', { class: 'btnrow actions' }, done),
    o.dataRoot);
}
