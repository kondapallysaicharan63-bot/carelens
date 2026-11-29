// Home screen: "What would you like to check?" with one large tile per mode. Presentation only; app.ts starts the chosen mode.
import { el } from './dom';
import { icon, type IconName } from './icons';

export type ViewId = 'quick' | 'fingertip' | 'sound' | 'movement' | 'hand' | 'room' | 'night';

export interface Tile {
  id: ViewId;
  title: string;
  desc: string;
  time: string;
  icon: IconName;
  /** Tier 2: early, less reliable */
  experimental: boolean;
  needs: { camera?: boolean; mic?: boolean };
}

export const TILES: Tile[] = [
  { id: 'quick', title: 'Quick check', desc: 'Face heart rate and camera breathing. Sit at your desk, face the camera.', time: '~1 min', icon: 'face', experimental: false, needs: { camera: true } },
  { id: 'fingertip', title: 'Fingertip heart rate', desc: 'The most accurate option. Phone back camera and torch under your fingertip.', time: '30–70 s, HRV after 60 s', icon: 'finger', experimental: false, needs: { camera: true } },
  { id: 'sound', title: 'Breathing by sound', desc: 'Hold the phone near your face and breathe normally.', time: '~1 min', icon: 'sound', experimental: false, needs: { mic: true } },
  { id: 'movement', title: 'Movement tests', desc: 'Chair stand, 5× sit-to-stand, Timed Up and Go, walking speed.', time: 'A few minutes', icon: 'walk', experimental: true, needs: { camera: true } },
  { id: 'hand', title: 'Hand steadiness', desc: 'Hold your hand up to the camera and keep it steady.', time: '15 s', icon: 'hand', experimental: true, needs: { camera: true } },
  { id: 'room', title: 'Room check-ins', desc: 'Presence, posture, fall and inactivity check-ins, plus distress sounds if the microphone is on.', time: 'Runs until you stop', icon: 'room', experimental: false, needs: { camera: true } },
  { id: 'night', title: 'Night mode', desc: 'Snoring, possible pauses in breathing sounds and talking time, with a dimmed screen.', time: 'Overnight', icon: 'moon', experimental: true, needs: { mic: true } },
];

export interface HomeOpts {
  camera: boolean;
  mic: boolean;
  error?: string;
  lastSoundSummary?: string | null;
  onPick(id: ViewId): void;
  onAll(): void;
  onPermissions(): void;
}

function missing(t: Tile, o: HomeOpts): string | null {
  if (t.needs.camera && !o.camera) return 'Needs the camera. Turn it on in permissions.';
  if (t.needs.mic && !o.mic) return 'Needs the microphone. Turn it on in permissions.';
  return null;
}

export function buildHome(o: HomeOpts): HTMLElement {
  const grid = el('div', { class: 'tiles' });
  for (const t of TILES) {
    const why = missing(t, o);
    const hint = el('span', { class: 'tile-hint' }, why ?? t.time);
    const btn = el('button', { type: 'button', class: 'tile', id: `tile-${t.id}`, ...(why ? { 'aria-describedby': `tile-${t.id}-why` } : {}) },
      el('span', { class: 'tile-icon' }, icon(t.icon)),
      el('span', { class: 'tile-body' },
        el('span', { class: 'tile-title' }, t.title, t.experimental ? el('span', { class: 'tag exp' }, 'Experimental') : null),
        el('span', { class: 'tile-desc' }, t.desc),
        why ? el('span', { class: 'tile-hint need', id: `tile-${t.id}-why` }, why) : hint),
      el('span', { class: 'tile-go' }, icon('chevron')));
    if (why) btn.disabled = true;
    else btn.addEventListener('click', () => o.onPick(t.id));
    grid.append(btn);
  }
  const err = el('p', { class: 'error', role: 'alert' }, o.error ?? '');
  err.hidden = !o.error;
  const perms = el('button', { type: 'button', class: 'btn ghost', id: 'change-permissions' }, 'Change permissions');
  perms.addEventListener('click', o.onPermissions);
  const all = el('button', { type: 'button', class: 'btn', id: 'open-all' }, icon('grid', 'icon sm'), 'All readings');
  all.addEventListener('click', o.onAll);
  return el('section', { class: 'home', 'aria-labelledby': 'h-home' },
    el('div', { class: 'home-head' },
      el('h2', { id: 'h-home' }, 'What would you like to check?'),
      el('p', { class: 'lead' }, 'Pick one. Everything is worked out on this device and nothing is uploaded.')),
    err,
    ...(o.lastSoundSummary ? [el('p', { class: 'note callout', id: 'last-sound-summary' }, 'Last session — ' + o.lastSoundSummary)] : []),
    grid,
    el('div', { class: 'home-foot' },
      el('p', { class: 'perm-line' }, `Camera: ${o.camera ? 'on' : 'off'} · Microphone: ${o.mic ? 'on' : 'off'}`),
      el('div', { class: 'btnrow' }, all, perms)));
}
