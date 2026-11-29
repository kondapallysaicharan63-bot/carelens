// Tier 1 pose cards: "In view", "Posture", "Breathing (camera)", "Fall and inactivity check-in" (+ banner).
// The DOM-free core does the work (src/core/*); this file only shows it. Wellbeing wording only. Not a medical device.
import params from '../../../shared/params.json';
import type { PoseHooks, PoseView } from '../capture/poseSession';
import type { PoseEvent } from '../core/events';
import type { Posture } from '../core/features';
import { el } from './dom';
import { seedAndSubscribe } from './controls';
import type { EventLog } from './eventLog';
import { buildCheckinSurface, formatClock, type CheckinSurface } from './checkinSurface';

export { formatClock };

export const BREATHING_HINT = 'Sit still facing the camera with your chest visible';
export const BREATHING_NOTE = 'Camera breathing estimates are a wellbeing trend only. Clothing, movement and low light make them less reliable.';
export const ERROR_TEXT = 'Camera processing error — restarting detector';
export const CHECKIN_NOTE = 'Suggests a check-in; it does not call anyone, send anything or make a sound.';
export const POSTURE_STEP_BACK = 'To see posture and fall check-ins, step back so your whole body is in view';
export const FALL_PAUSED = 'Fall check-in paused until your whole body is in view. Inactivity check-ins still work.';
export const FALL_ON = 'Fall check-in on: your whole body is in view.';
export const UPPER_BODY_NOTE = 'Upper body in view (desk framing). Detected on this device.';

export function postureLabel(p: Posture): string {
  switch (p) {
    case 'standing': return 'standing';
    case 'walking': return 'standing (walking)';
    case 'sitting': return 'sitting';
    case 'lying': return 'lying';
    default: return '—';
  }
}

export function breathingGuidance(status: PoseView['breathing']['status'], reported: boolean, haveEstimate: boolean): string {
  if (reported) return 'Good signal. Keep still.';
  switch (status) {
    case 'absent': return BREATHING_HINT;
    case 'moving': return 'Hold still';
    case 'no_chest': return 'Show your shoulders and chest to the camera';
    case 'too_small': return 'Move closer so your chest is visible';
    case 'held': return 'Looking for you again…';
    default: return haveEstimate ? `Signal is weak. ${BREATHING_HINT}` : 'Collecting a steady signal (about 30 seconds)…';
  }
}

export interface PoseCards {
  inView: HTMLElement;
  posture: HTMLElement;
  breathing: HTMLElement;
  checkins: HTMLElement;
  /** place above the video preview */
  banner: HTMLElement;
  hooks: { onView(v: PoseView): void; onEvent(e: PoseEvent): void; onError(failing: boolean): void; onDetect?: PoseHooks['onDetect'] };
  setStatus(text: string): void;
  /** the pose model did not load: say so on every pose card (never a silent "no person") */
  setModelFailed(message: string): void;
  /** registers the handler and seeds it with the current selection (seconds) */
  onInactivityChange(cb: (seconds: number) => void): void;
  log: EventLog;
}

function head(title: string, id: string): HTMLElement {
  return el('div', { class: 'card-head' }, el('h3', { id }, title), el('span', { class: 'tag' }, 'Tier 1'));
}

export function buildPoseCards(meter: (q: number | null) => HTMLElement, now: () => number = () => Date.now(), surface: CheckinSurface = buildCheckinSurface()): PoseCards {
  const log = surface.log;

  // ---- In view
  const inViewValue = el('p', { class: 'value muted', id: 'inview-value' }, 'In view: —');
  const inViewNote = el('p', { class: 'note', id: 'inview-note' }, 'Loading the pose model…');
  const inView = el('article', { class: 'card', 'aria-labelledby': 'h-inview' }, head('In view', 'h-inview'), inViewValue, inViewNote);

  // ---- Posture
  const postureValue = el('p', { class: 'value muted', id: 'posture-value' }, 'Posture: —');
  const postureGuide = el('p', { class: 'guidance', id: 'posture-guidance', role: 'status' }, '');
  postureGuide.hidden = true;
  const posture = el('article', { class: 'card', 'aria-labelledby': 'h-posture' }, head('Posture', 'h-posture'), postureValue, postureGuide,
    el('p', { class: 'note' }, 'Standing, sitting or lying, from body landmarks on this device. Nothing is recorded.'));

  // ---- Breathing (camera)
  const brValue = el('p', { class: 'value muted', id: 'br-value' }, 'No reading yet');
  const brMeter = el('div', { class: 'meter-slot' }, meter(null));
  const brGuide = el('p', { class: 'guidance', id: 'br-guidance', role: 'status' }, BREATHING_HINT);
  const breathing = el('article', { class: 'card', 'aria-labelledby': 'h-br' }, head('Breathing (camera)', 'h-br'), brValue, brMeter, brGuide,
    el('p', { class: 'note' }, BREATHING_NOTE));

  // ---- Check-ins
  const sel = el('select', { id: 'inactivity-select', 'aria-label': 'Check-in after no movement for' });
  for (const s of params.scheduling.inactivity_demo_options_s) {
    const o = el('option', { value: String(s) }, `${s / 60} min`);
    o.selected = s === params.scheduling.inactivity_demo_default_s;
    sel.append(o);
  }
  const fallStatus = el('p', { class: 'guidance', id: 'fall-status', role: 'status' }, '');
  fallStatus.hidden = true;
  const checkins = el('article', { class: 'card', 'aria-labelledby': 'h-checkin' }, head('Fall and inactivity check-in', 'h-checkin'), fallStatus,
    el('label', { class: 'field' }, el('span', {}, 'Suggest a check-in after no movement for'), sel),
    el('p', { class: 'note' }, `Demo setting: the same inactivity detector as the full system (default ${params.events.inactivity.seconds / 60} min) with a shorter time so you can try it.`),
    surface.empty, surface.list, el('p', { class: 'note' }, CHECKIN_NOTE));

  const banner = surface.banner;
  const render = surface.refresh;

  let lastPosture: Posture = 'absent';
  const hooks: PoseCards['hooks'] = {
    onView(v) {
      const present = v.state.present;
      const upper = present && v.state.framing === 'upper_body';
      inViewValue.textContent = `In view: ${present ? 'yes' : 'no'}`;
      inViewValue.classList.remove('muted');
      inViewNote.textContent = present ? (v.held ? 'Briefly lost, still counting you as in view.' : upper ? UPPER_BODY_NOTE : 'Detected on this device.') : 'No person detected.';
      inView.dataset.framing = v.state.framing;
      if (present) lastPosture = v.state.posture;
      postureValue.textContent = `Posture: ${present ? postureLabel(lastPosture) : '—'}`;
      postureValue.classList.toggle('muted', !present || lastPosture === 'unknown');
      postureGuide.hidden = !(present && lastPosture === 'unknown');
      postureGuide.textContent = postureGuide.hidden ? '' : POSTURE_STEP_BACK;
      posture.dataset.state = present ? lastPosture : 'absent';
      // the fall check needs the whole body; say plainly when it is paused rather than silently not running
      fallStatus.hidden = !present;
      fallStatus.textContent = !present ? '' : lastPosture === 'unknown' ? FALL_PAUSED : FALL_ON;
      checkins.dataset.fall = !present ? 'absent' : lastPosture === 'unknown' ? 'paused' : 'on';
      const est = v.breathing.estimate;
      const reported = !!est && est.reported;
      if (reported) { brValue.textContent = `${est!.value.toFixed(0)} breaths/min`; brValue.classList.remove('muted'); }
      else { brValue.textContent = 'No reading yet'; brValue.classList.add('muted'); }
      brMeter.replaceChildren(meter(est ? est.quality : null));
      brGuide.textContent = breathingGuidance(v.breathing.status, reported, !!est);
      breathing.dataset.state = v.breathing.status;
    },
    onEvent(e) {
      log.add(e, now());
      render();
    },
    onError(failing) {
      if (!failing) return; // the next view overwrites the messages
      inViewNote.textContent = ERROR_TEXT;
      brGuide.textContent = ERROR_TEXT;
    },
  };
  render();
  return {
    inView, posture, breathing, checkins, banner, hooks, log,
    setStatus: (t) => { inViewNote.textContent = t; },
    setModelFailed: (m) => {
      const text = 'Pose model failed to load' + (m ? ': ' + m : '');
      inViewValue.textContent = 'In view: —';
      inViewNote.textContent = text;
      postureGuide.hidden = false; postureGuide.textContent = text;
      brGuide.textContent = text;
      fallStatus.hidden = false; fallStatus.textContent = text + '. Fall and inactivity check-ins cannot run.';
      inView.dataset.framing = 'failed'; posture.dataset.state = 'failed'; breathing.dataset.state = 'failed'; checkins.dataset.fall = 'failed';
    },
    onInactivityChange: (cb) => seedAndSubscribe(() => Number(sel.value), (h) => sel.addEventListener('change', h), cb),
  };
}
