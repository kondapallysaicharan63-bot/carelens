import { describe, expect, it } from 'vitest';
import type { EstimateRow } from '../src/export/schema';
import { formatDuration, summarizeMetric } from '../src/ui/result';

const row = (value: number | null, reported: boolean, quality = 0.8, metric: EstimateRow['metric'] = 'hr_face'): EstimateRow =>
  ({ t: 0, wall: '2026-01-01T00:00:00+00:00', metric, value, quality, reported, reason: 'ok' });

describe('result summary', () => {
  it('uses reported readings only: median, range, mean quality', () => {
    const s = summarizeMetric([row(70, true, 0.9), row(74, true, 0.5), row(80, true, 0.7), row(200, false), row(null, false)], 'hr_face');
    expect(s).toMatchObject({ n: 3, median: 74, min: 70, max: 80 });
    expect(s.quality).toBeCloseTo(0.7, 5);
  });
  it('has no value when nothing was reported, and ignores other metrics', () => {
    expect(summarizeMetric([row(70, false), row(60, true, 1, 'br_sound')], 'hr_face')).toEqual({ n: 0, median: null, min: null, max: null, quality: null });
  });
  it('formats durations', () => {
    expect(formatDuration(38.4)).toBe('38 s');
    expect(formatDuration(64)).toBe('1 min 04 s');
  });
});

describe('session facts', () => {
  it('counts what the session recorded', async () => {
    const { SessionRecorder } = await import('../src/export/recorder');
    const { sessionFacts } = await import('../src/ui/result');
    const rec = new SessionRecorder(['camera'], () => 1_000_000);
    rec.addEvent({ kind: 'inactivity' });
    rec.addEstimate({ metric: 'hr_face', value: 70, quality: 0.8, reported: true, reason: 'ok' });
    expect(sessionFacts(rec)).toEqual({ events: 1, results: 0, estimates: 1 });
  });
});
