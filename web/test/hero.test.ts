import { describe, expect, it } from 'vitest';
import { buildConstraints } from '../src/capture/session';
import { consentFor } from '../src/ui/consent';
import { ProgressClock, soundHeroQuality } from '../src/ui/hero';

describe('ProgressClock', () => {
  it('counts tracked seconds up to the target and then stays done', () => {
    const c = new ProgressClock(5);
    for (let t = 0; t <= 8; t++) c.push(t, true);
    expect(c.seconds).toBe(5);
    expect(c.done).toBe(true);
    for (let t = 9; t <= 40; t++) c.push(t, false); // a finished measurement is not undone
    expect(c.done).toBe(true);
  });
  it('keeps progress through a short loss but starts over after tracking was lost for more than resetAfterS', () => {
    const c = new ProgressClock(60, 10);
    for (let t = 0; t <= 20; t++) c.push(t, true);
    expect(c.seconds).toBe(20);
    for (let t = 21; t <= 28; t++) c.push(t, false); // 8 s lost
    expect(c.seconds).toBe(20);
    c.push(29, true);
    expect(c.seconds).toBe(21);
    for (let t = 30; t <= 41; t++) c.push(t, false); // 12 s lost
    expect(c.seconds).toBe(0);
    c.push(42, true);
    c.push(43, true);
    expect(c.seconds).toBe(2);
  });
  it('a long gap between updates counts as lost time, never as tracked time', () => {
    const c = new ProgressClock(60, 10);
    c.push(0, true); c.push(1, true);
    c.push(30, true); // one tracked update after a 29 s gap adds at most 1 s
    expect(c.seconds).toBe(2);
    c.push(31, false); c.push(45, false);
    expect(c.seconds).toBe(0);
  });
});

describe('soundHeroQuality', () => {
  it('is withheld without a usable signal or number', () => {
    expect(soundHeroQuality({ bpm: 15, quality: 0.9, reason: 'no_mic' })).toBeNull();
    expect(soundHeroQuality({ bpm: 15, quality: 0.9, reason: 'too_quiet' })).toBeNull();
    expect(soundHeroQuality({ bpm: 15, quality: 0.9, reason: 'clipping' })).toBeNull();
    expect(soundHeroQuality({ bpm: null, quality: 0.5, reason: 'settling' })).toBeNull();
    expect(soundHeroQuality({ bpm: 15, quality: 0.8, reason: 'ok' })).toBe(0.8);
  });
});

describe('fingertip devices', () => {
  it('consentFor(camera only) never asks for the microphone, whatever was allowed on the first screen', () => {
    const c = consentFor(true, false);
    expect(c.state).toMatchObject({ camera: true, mic: false, started: true });
    expect(buildConstraints(c.state)!.audio).toBeFalsy();
    expect(buildConstraints(c.state, { facing: 'environment' })!.video).toBeTruthy();
  });
});
