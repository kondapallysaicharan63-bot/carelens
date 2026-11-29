import { detectBlackVideo } from '../capture/blackframe';
import { describeMediaError, listDevices, nextDeviceId, setTorch, supportsTorch, type CaptureChoice, type Facing } from '../capture/devices';
import { onVideoFrame } from '../capture/frames';
import { PoseSession } from '../capture/poseSession';
import { createPoseLandmarker } from '../capture/pose';
import { createHandLandmarker } from '../capture/hand';
import { PauseGroup } from '../capture/pauseGroup';
import { VideoChestSource } from '../capture/chestSampler';
import params from '../../../shared/params.json';
import { createFaceLandmarker } from '../capture/face';
import { openStreamWithFallback, stopStream } from '../capture/session';
import { safeGet, safeRemove, safeSet } from '../storage';
import { BLINK_TITLE, makeCard, TIER1, TIER2, type Card } from './cards';
import { buildFingertipView, FingertipSession, HRV_PARAMS } from './fingertip';
import { HRV_NOTE, HRV_OFF_TEXT } from './hrvCard';
import { HrvRecorder } from '../export/hrv';
import { buildFaceCard, FaceHrSession, faceGuidanceText, LIMITS_NOTE, type FaceCard, type FaceLoadState } from './faceHr';
import { qualityMeter } from './quality';
import { buildPoseCards, type PoseCards } from './poseCards';
import { buildCheckinSurface } from './checkinSurface';
import { buildSleepCards, PAUSES_NOTE, PAUSES_TITLE, SNORING_NOTE, SNORING_TITLE, TALKING_NOTE, TALKING_TITLE, type SleepCards } from './sleepCards';
import { SoundCheckins } from './soundCheckins';
import { buildNightPanel, setNightClass, NIGHT_LISTENING, NIGHT_NO_MIC, type NightPanel } from './nightMode';
import { WakeLockKeeper } from '../capture/wakeLock';
import { BREATH_SOUND_NOTE, breathSoundGuidance, buildAudioCards, buildAudioOffCards, type AudioCards } from './audioCards';
import { buildHero, ProgressClock, soundHeroQuality, type Hero } from './hero';
import { icon } from './icons';
import { buildHome, type ViewId } from './home';
import { buildResult, buildSessionSummary, type ResultSpec } from './result';
import { AudioSession, EVENT_PARAMS } from '../capture/audioSession';
import { createYamnet } from '../capture/yamnet';
import { Consent, consentFor, DISCLAIMER } from './consent';
import { el } from './dom';
import { NOT_OFFERED } from './notOffered';
import { buildExportPanel } from './exportPanel';
import { SessionRecorder } from '../export/recorder';
import type { Mode as RecMode } from '../export/schema';
import { BreathCameraLogger } from '../export/breathCamera';
import { CoughRecorder } from '../export/cough';
import { BLINK_NOTE, buildBlinkCard, type BlinkCard } from './blinkCard';
import { ACTIVITY_NOTE, buildActivityCard, type ActivityCard } from './activityCard';
import { buildTremorTest, TREMOR_NOTE, TREMOR_PARAMS, type TremorTest } from './tremorTest';
import { buildMovementTests, MOVEMENT_PARAMS, MOVEMENT_NOTE, type MovementTests } from './movementTests';
import { buildDetailsPanel, Diagnostics, FpsMeter, type ModelName } from './diagnostics';
import { framingOf } from '../core/features';

type Theme = 'auto' | 'light' | 'dark';
type CaptureView = Exclude<ViewId, 'fingertip'> | 'all';
type AnyView = ViewId | 'all';

/** Which devices each mode opens (further limited by what the person allowed on the first screen). */
const WANTS: Record<CaptureView, { cam: boolean; mic: boolean }> = {
  quick: { cam: true, mic: false }, sound: { cam: false, mic: true }, movement: { cam: true, mic: false }, hand: { cam: true, mic: false },
  room: { cam: true, mic: true }, night: { cam: false, mic: true }, all: { cam: true, mic: true },
};
const HERO_SECONDS = 60;
const SUMMARY_TITLE: Record<AnyView, string> = { quick: 'Quick check', fingertip: 'Fingertip heart rate', sound: 'Breathing by sound', movement: 'Movement tests', hand: 'Hand steadiness', room: 'Room check-ins', night: 'Night mode', all: 'All readings' };
const RESULTS: Partial<Record<AnyView, ResultSpec>> = {
  quick: { title: 'Quick check', metric: 'hr_face', label: 'Heart rate (face)', unit: 'bpm', also: [{ metric: 'br_camera', label: 'Breathing (camera)', unit: 'breaths/min' }], note: LIMITS_NOTE },
  fingertip: { title: 'Fingertip heart rate', metric: 'hr_fingertip', label: 'Heart rate (fingertip)', unit: 'bpm', hrv: true, note: 'Fingertip readings are the steadiest option here.' },
  sound: { title: 'Breathing by sound', metric: 'br_sound', label: 'Breathing rate (sound)', unit: 'breaths/min', note: BREATH_SOUND_NOTE },
};

export function mountApp(root: HTMLElement): void {
  const consent = new Consent();
  let stream: MediaStream | null = null;
  let choice: CaptureChoice = {};
  let poseSession: PoseSession | null = null;
  let faceSession: FaceHrSession | null = null;
  /** pose and face sessions (the blink card shares the face one) are held while the hand test runs, also ones created after it started */
  const handTestHold = new PauseGroup();
  let fingertipSession: FingertipSession | null = null;
  let audioSession: AudioSession | null = null;
  let audioCards: AudioCards | null = null;
  let movementTests: MovementTests | null = null;
  let tremorTest: TremorTest | null = null;
  // Night mode (phone near the bed): microphone first, dimmed page, screen kept awake where the browser allows it.
  let wake: WakeLockKeeper | null = null;
  let soundCheckins: SoundCheckins | null = null;
  let lastSoundSummary: string | null = null;
  const dataPanel = buildExportPanel();
  let recorder: SessionRecorder | null = null;
  const startRecorder = (modes: RecMode[]): SessionRecorder => {
    const r = new SessionRecorder(modes);
    recorder = r;
    dataPanel.setRecorder(r);
    return r;
  };
  let gen = 0; // capture generation: bumped on every Stop/Start so stale async work can bail out
  // Details panel (W12): live diagnostics, off by default, toggled from the header
  const diag = new Diagnostics();
  const details = buildDetailsPanel(diag);
  let stopFps: (() => void) | null = null;
  /** wrap a model loader so the Details panel shows loading / ready (+ delegate, GPU fallback reason) / failed (+ error) */
  const tracked = <H extends { delegate?: string; gpuError?: string }>(name: ModelName, load: () => Promise<H>) => async (): Promise<H> => {
    diag.setModel(name, 'loading');
    try {
      const h = await load();
      diag.setModel(name, 'ready', { delegate: h.delegate, gpuError: h.gpuError });
      return h;
    } catch (err) {
      diag.setModel(name, 'failed', { error: err instanceof Error ? err.message : String(err) });
      throw err;
    }
  };

  const savedCam = safeGet('videoDeviceId');
  if (savedCam) choice.videoDeviceId = savedCam;
  const savedMic = safeGet('audioDeviceId');
  if (savedMic) choice.audioDeviceId = savedMic;

  // ---- theme ----
  const applyTheme = (t: Theme) => {
    if (t === 'auto') document.documentElement.removeAttribute('data-theme');
    else document.documentElement.setAttribute('data-theme', t);
  };
  let theme = (safeGet('theme') as Theme | null) ?? 'auto';
  applyTheme(theme);
  const themeBtn = el('button', { type: 'button', class: 'btn ghost', 'aria-label': 'Change colour theme' });
  const themeLabel = () => themeBtn.replaceChildren(icon('theme', 'icon sm'), el('span', {}, `Theme: ${theme}`));
  themeLabel();
  themeBtn.addEventListener('click', () => {
    theme = theme === 'auto' ? 'light' : theme === 'light' ? 'dark' : 'auto';
    safeSet('theme', theme);
    applyTheme(theme);
    themeLabel();
  });

  const header = el(
    'header',
    { class: 'site-header' },
    el('div', { class: 'wrap bar' }, el('div', { class: 'brand' }, icon('logo', 'icon logo'), el('h1', {}, 'CareLens')), el('nav', {}, details.toggle, themeBtn)),
  );
  const main = el('main', { class: 'wrap', id: 'main', tabindex: '-1' });
  const notOffered = el('section', { id: 'not-offered', class: 'wrap panel not-offered', 'aria-labelledby': 'h-no' }, el('h2', { id: 'h-no' }, 'Why some measurements aren’t offered'));
  const dl = el('dl', { class: 'no-list' });
  for (const n of NOT_OFFERED) dl.append(el('dt', {}, n.name), el('dd', {}, n.reason));
  const noClose = el('button', { type: 'button', class: 'btn ghost', id: 'not-offered-close' }, 'Close');
  notOffered.append(dl, noClose);
  notOffered.hidden = true;
  noClose.addEventListener('click', () => { notOffered.hidden = true; });
  const noLink = el('a', { href: '#not-offered', class: 'foot-link' }, 'Why some measurements aren’t offered');
  noLink.addEventListener('click', (e) => { e.preventDefault(); notOffered.hidden = false; notOffered.scrollIntoView?.({ block: 'start' }); });
  const footer = el('footer', { class: 'wrap foot' }, el('p', { class: 'foot-line' }, icon('lock', 'icon sm'), 'Not a medical device · Nothing leaves your device'), noLink);
  root.replaceChildren(header, el('div', { class: 'wrap' }, details.root), main, notOffered, footer);

  /** swap the whole screen; scrolls to the top so the new screen starts at its heading */
  function setScreen(...nodes: (Node | null)[]): void {
    main.replaceChildren(...nodes.filter((n): n is Node => n !== null));
    if (typeof window.scrollTo === 'function') window.scrollTo(0, 0);
  }

  // ---- consent screen ----
  function showConsent(error?: string): void {
    stopAll();
    consent.stop();
    const cam = el('input', { type: 'checkbox', id: 'consent-camera', class: 'switch' });
    const mic = el('input', { type: 'checkbox', id: 'consent-mic', class: 'switch' });
    cam.checked = consent.state.camera;
    mic.checked = consent.state.mic;
    const start = el('button', { type: 'button', class: 'btn primary wide', id: 'start' }, 'Continue');
    const sync = () => {
      consent.setCamera(cam.checked);
      consent.setMic(mic.checked);
      start.disabled = !consent.canStart();
      hint.hidden = consent.canStart();
    };
    const hint = el('p', { class: 'note' }, 'Turn on at least one to continue.');
    cam.addEventListener('change', sync);
    mic.addEventListener('change', sync);
    start.addEventListener('click', () => {
      sync();
      if (consent.start()) showHome();
    });
    const errBox = el('p', { class: 'error', role: 'alert' }, error ?? '');
    errBox.hidden = !error;
    const row = (input: HTMLInputElement, title: string, desc: string, ic: 'camera' | 'sound') =>
      el('label', { class: 'perm' }, el('span', { class: 'perm-icon' }, icon(ic)), el('span', { class: 'perm-text' }, el('span', { class: 'perm-title' }, title), el('span', { class: 'perm-desc' }, desc)), input);
    setScreen(
      el(
        'section',
        { class: 'consent', 'aria-labelledby': 'h-consent' },
        el('h2', { id: 'h-consent' }, 'Welcome to CareLens'),
        el('p', { class: 'lead' }, 'Simple wellbeing checks from your camera and microphone, worked out on this device.'),
        el('p', { class: 'disclaimer', id: 'disclaimer' }, icon('alert', 'icon sm'), el('span', {}, DISCLAIMER)),
        el('p', {}, 'Video and sound are never uploaded or saved. Choose what to allow; you can change this each time.'),
        el('div', { class: 'perms' },
          row(cam, 'Use camera', 'For heart rate, breathing, movement and room check-ins.', 'camera'),
          row(mic, 'Use microphone', 'For breathing by sound, distress sounds and night mode.', 'sound')),
        hint,
        errBox,
        start,
      ),
    );
    sync();
  }

  // ---- home ----
  function showHome(error?: string): void {
    stopAll();
    setScreen(buildHome({
      camera: consent.state.camera, mic: consent.state.mic, error, lastSoundSummary,
      onPick: (id) => start(id),
      onAll: () => start('all'),
      onPermissions: () => showConsent(),
    }));
  }
  function start(v: AnyView): void {
    if (!consent.state.started) return;
    void (v === 'fingertip' ? beginFingertip() : beginCapture(v));
  }

  /** Stop on a hero measurement: end the capture, then show its result; other modes go back home. */
  function finish(v: AnyView): void {
    const rec = recorder;
    const dur = rec ? rec.now() : 0;
    stopAll();
    const spec = RESULTS[v];
    if (!rec) { showHome(); return; }
    if (!spec) {
      // every other mode ends on a summary with the data panel, so the session can still be downloaded or saved
      setScreen(buildSessionSummary({ title: SUMMARY_TITLE[v], rec, durationS: dur, soundSummary: lastSoundSummary, dataRoot: dataPanel.root, onDone: () => showHome() }));
      return;
    }
    setScreen(buildResult({ spec, rec, durationS: dur, dataRoot: dataPanel.root, onAgain: () => start(v), onDone: () => showHome() }));
  }

  function resultsSections(pose?: PoseCards, face?: FaceCard, audio?: AudioCards | null, movement?: MovementTests, tremor?: TremorTest, blink?: BlinkCard, activity?: ActivityCard, sleep?: SleepCards): HTMLElement {
    const wrap = el('div', {});
    const r = el('section', { class: 'results', 'aria-labelledby': 'h-results' }, el('h2', { id: 'h-results' }, 'Core readings'), el('p', { class: 'sub' }, 'Wellbeing trends with a signal-quality meter.'));
    const grid = el('div', { class: 'grid' });
    grid.append(pose ? pose.inView : makeCard('In view', 1, 'Starts when the camera is on.').root);
    grid.append(pose ? pose.posture : makeCard('Posture', 1, 'Standing, sitting or lying. Starts when the camera is on.').root);
    for (const [t, n] of TIER1) {
      if (t === 'Heart rate (face)' && face) grid.append(face.root);
      else if (t === 'Breathing rate' && pose) grid.append(pose.breathing);
      else if (t === 'Fall and inactivity check-in' && pose) grid.append(pose.checkins);
      else if (t === 'Breathing (sound)') grid.append((audio ?? buildAudioOffCards()).breathing);
      else if (t === 'Cough sounds') grid.append((audio ?? buildAudioOffCards()).cough);
      else grid.append(makeCard(t, 1, n).root);
    }
    r.append(grid);
    const e = el('section', { class: 'results experimental', 'aria-labelledby': 'h-exp' }, el('h2', { id: 'h-exp' }, 'Experimental'), el('p', { class: 'sub' }, 'Early, less reliable features. Treat as curiosity, not information.'));
    const g2 = el('div', { class: 'grid' });
    for (const [t, n] of TIER2) {
      if (t === 'Heart-rate variability') g2.append(makeCard(t, 2, HRV_NOTE, HRV_OFF_TEXT).root);
      else if (t === 'Sit-to-stand and walking speed') g2.append(movement ? movement.root : makeCard('Movement tests', 2, MOVEMENT_NOTE, 'Starts when the camera is on.').root);
      else if (t === 'Hand movement') g2.append(tremor ? tremor.root : makeCard('Hand movement', 2, TREMOR_NOTE, 'Starts when the camera is on.').root);
      else if (t === BLINK_TITLE) g2.append(blink ? blink.root : makeCard(BLINK_TITLE, 2, BLINK_NOTE, 'Starts when the camera is on.').root);
      else if (t === 'Activity') g2.append(activity ? activity.root : makeCard('Activity', 2, ACTIVITY_NOTE, 'Starts when the camera is on.').root);
      else if (t === SNORING_TITLE) g2.append(sleep ? sleep.snoring : makeCard(t, 2, SNORING_NOTE, 'Microphone is off').root);
      else if (t === PAUSES_TITLE) g2.append(sleep ? sleep.pauses : makeCard(t, 2, PAUSES_NOTE, 'Microphone is off').root);
      else if (t === TALKING_TITLE) g2.append(sleep ? sleep.talking : makeCard(t, 2, TALKING_NOTE, 'Microphone is off').root);
      else g2.append(makeCard(t, 2, n).root);
    }
    e.append(g2);
    wrap.append(r, e);
    return wrap;
  }

  // ---- live ----
  function stopAll(): void {
    gen++;
    stopFps?.();
    stopFps = null;
    if (poseSession) handTestHold.remove(poseSession);
    poseSession?.end();
    poseSession = null;
    if (faceSession) handTestHold.remove(faceSession);
    faceSession?.end();
    faceSession = null;
    fingertipSession?.end();
    fingertipSession = null;
    audioSession?.end();
    audioSession = null;
    audioCards = null;
    movementTests?.disable('The camera is off, so movement tests cannot run. Start the camera to try one.');
    movementTests = null;
    tremorTest?.disable('The camera is off, so the hand test cannot run. Start the camera to try it.');
    tremorTest = null;
    soundCheckins?.finish();
    lastSoundSummary = soundCheckins?.summaryText() ?? lastSoundSummary;
    soundCheckins = null;
    wake?.stop();
    wake = null;
    setNightClass(document.documentElement, false);
    if (recorder) { void dataPanel.sessionEnded(recorder); recorder = null; }
    stopStream(stream);
    stream = null;
  }

  async function beginCapture(view: CaptureView): Promise<void> {
    // devices this mode opens: what the mode wants AND what was allowed on the first screen
    const cam = WANTS[view].cam && consent.state.camera;
    const mic = WANTS[view].mic && consent.state.mic;
    if (!cam && !mic) { showHome("This check needs a device that is turned off. Change permissions to use it."); return; }
    const devices = consentFor(cam, mic);
    const night = view === 'night';
    const g = ++gen;
    const rec = startRecorder([...(cam ? ['camera' as const] : []), ...(mic ? ['microphone' as const] : [])]);
    lastSoundSummary = null;
    const surface = buildCheckinSurface();
    const pose = cam ? buildPoseCards(qualityMeter, () => Date.now(), surface) : undefined;
    const sound = mic ? new SoundCheckins({ log: surface.log, refresh: surface.refresh, rec, ev: EVENT_PARAMS }) : null;
    soundCheckins = sound;
    const activity = pose ? buildActivityCard({ record: (row) => void rec.upsertSummary(row) }) : undefined;
    const movement = pose ? buildMovementTests({ mp: MOVEMENT_PARAMS, record: (row) => void rec.addMobilitySummary(row), heightSaving: () => dataPanel.savingEnabled() }) : undefined;
    movementTests = movement ?? null;
    const brLine = view === 'quick' ? el('p', { class: 'secondary-line', id: 'quick-br' }, 'Breathing (camera): not yet') : null;
    if (pose) {
      const h = pose.hooks;
      const brLog = new BreathCameraLogger(rec, params.vitals.breathing.step_s);
      pose.hooks = {
        ...h,
        onDetect(d) {
          diag.inference('pose', d.ms);
          diag.setPose(d.lm, framingOf(d.lm, params.features.min_visibility));
        },
        onView(v) {
          h.onView(v);
          const st = v.state;
          diag.setReason('in view', v.held ? 'held' : st.present ? `present (${st.framing})` : 'absent');
          diag.setReason('posture', st.present ? st.posture : 'absent');
          diag.setReason('breathing (camera)', v.breathing.estimate?.reported ? 'reported' : v.breathing.status);
          diag.setReason('fall check', !st.present ? 'absent' : st.framing === 'upper_body' ? 'paused (upper body only)' : 'on');
          brLog.onView(v);
          if (brLine) { const e = v.breathing.estimate; brLine.textContent = `Breathing (camera): ${e && e.reported ? `${e.value.toFixed(0)} breaths/min` : 'not yet'}`; }
          movement?.onView(v);
          activity?.onView(v);
        },
        onEvent(e) {
          h.onEvent(e);
          const row = rec.addEvent({ kind: e.kind === 'fall' ? 'possible_fall' : 'inactivity', agoS: e.tConfirmed - e.tOnset, trigger: e.details.trigger });
          const entry = surface.log.entries[surface.log.entries.length - 1];
          if (e.kind === 'fall' && entry) sound?.registerFall(e, entry.id, row); // a thump / scream / glass sound near the fall adds "with a sound cue"
        },
      };
    }
    const video = el('video', { playsinline: '', muted: '', autoplay: '', 'aria-label': 'Camera preview' });
    video.muted = true;
    video.playsInline = true;
    // Hand test (W8): the hand model loads only when the test starts and is closed afterwards. End-to-end builds (vite --mode e2e)
    // replay scripted hand landmarks instead; the condition is a build-time constant, so that provider is removed from production builds.
    const tremor = cam
      ? buildTremorTest({
        onActive: (active) => { handTestHold.hold(active); if (active) movement?.reset(); },
        getDeclaredFps: () => stream?.getVideoTracks()[0]?.getSettings?.().frameRate ?? null,
        tp: TREMOR_PARAMS, record: (row) => void rec.addMobilitySummary(row), subscribe: onVideoFrame, getVideo: () => video,
        loadHand: tracked('hand', async () => (import.meta.env.VITE_E2E === '1' ? (await import('../e2e/scriptedHand')).createScriptedHand : createHandLandmarker)()),
      })
      : undefined;
    tremorTest = tremor ?? null;
    const status = el('p', { class: 'status', role: 'status' }, 'Opening devices…');
    const warn = el('p', { class: 'error', role: 'alert' });
    warn.hidden = true;
    const camSel = el('select', { 'aria-label': 'Camera' });
    const micSel = el('select', { 'aria-label': 'Microphone' });
    const facingSel = el('select', { 'aria-label': 'Camera facing' }, el('option', { value: 'user' }, 'Front camera'), el('option', { value: 'environment' }, 'Back camera'));
    const torchBtn = el('button', { type: 'button', class: 'btn', 'aria-pressed': 'false' }, 'Torch off');
    torchBtn.hidden = true;
    const nextBtn = el('button', { type: 'button', class: 'btn' }, 'Try next camera');
    nextBtn.hidden = true;
    const stopBtn = el('button', { type: 'button', class: 'btn stop', id: 'stop-btn' }, 'Stop');
    const hasHero = view === 'quick' || view === 'sound';
    stopBtn.addEventListener('click', () => finish(view));
    // the one big number of the hero modes, with a progress bar toward a ~1 minute result
    const hero: Hero | null = hasHero
      ? buildHero({ label: view === 'quick' ? 'Heart rate (face)' : 'Breathing (sound)', unit: view === 'quick' ? 'bpm' : 'breaths/min', progressMax: 1, ids: { value: 'hero-value', guidance: 'hero-guidance', progressText: 'hero-progress' } })
      : null;
    const clock = new ProgressClock(HERO_SECONDS);
    let ready = false;
    const markProgress = (t: number, tracking: boolean): void => {
      if (!hero) return;
      const sec = clock.push(t, tracking);
      hero.setProgress(sec / HERO_SECONDS, clock.done ? 'Result ready. Stop to see it, or keep going.' : `Measuring: ${Math.floor(sec)} / ${HERO_SECONDS} s`);
      if (clock.done && !ready) { ready = true; stopBtn.textContent = 'See result'; stopBtn.classList.add('primary'); }
    };
    hero?.setProgress(0, `Measuring: 0 / ${HERO_SECONDS} s`);
    hero?.setGuidance(view === 'quick' ? faceGuidanceText('loading', true, null) : breathSoundGuidance('idle'));
    let faceLoadState: FaceLoadState = 'loading';
    const coarse = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;

    const controls = el('div', { class: 'controls' });
    if (cam) controls.append(el('label', {}, 'Camera', camSel));
    if (cam && coarse) controls.append(el('label', {}, 'Facing', facingSel));
    if (mic) controls.append(el('label', {}, 'Microphone', micSel));
    controls.append(el('div', { class: 'btnrow' }, torchBtn, nextBtn));
    const faceHeroOn = view === 'quick';

    const live = el('section', { class: 'panel live' }, el('h2', {}, view === 'night' ? 'Listening' : 'Live'));
    const face = cam ? buildFaceCard(qualityMeter) : undefined;
    if (face) {
      const h = face.hooks;
      face.hooks = {
        ...h,
        onDetect(d) {
          diag.inference('face', d.ms);
          diag.setFace({ detected: d.detected, widthPct: 100 * d.widthFrac, roiPx: d.sample?.px ?? null, maskPx: d.sample?.maskPx ?? null, skinFrac: d.sample?.skinFrac ?? null });
        },
        onUpdate(u) {
          h.onUpdate(u);
          if (hero && faceHeroOn) {
            hero.setValue(u.reported && u.bpm !== null ? u.bpm.toFixed(0) : null); // rounding happens here, not in the core
            hero.setQuality(u.snr !== null ? u.quality : null);
            hero.setGuidance(faceGuidanceText(faceLoadState, true, u.reason));
            markProgress(u.t, u.reason !== 'no_face' && u.reason !== 'too_small');
          }
          diag.setReason('heart rate (face)', u.reason);
          rec.addEstimate({ metric: 'hr_face', value: u.bpm, quality: u.quality, reported: u.reported && u.bpm !== null, reason: u.reason, span_s: u.span_s });
        },
      };
    }
    const blink = cam
      ? buildBlinkCard({ meter: qualityMeter, record: (row) => void rec.upsertSummary(row), getDeclaredFps: () => stream?.getVideoTracks()[0]?.getSettings?.().frameRate ?? null })
      : undefined;
    if (face && blink) {
      const h = face.hooks;
      face.hooks = { ...h, onLandmarks: (f) => blink.onFrame(f) };
    }
    const audio = mic ? buildAudioCards(qualityMeter) : null;
    const sleep = audio ? buildSleepCards() : undefined;
    const nightPanel: NightPanel | null = night && mic ? buildNightPanel(document.documentElement) : null; // never without a microphone
    if (audio && sleep) {
      const baseReset = audio.reset;
      audio.reset = () => { baseReset(); sleep.reset(); };
      const h = audio.hooks;
      const coughs = new CoughRecorder(rec);
      audio.hooks = {
        ...h,
        onBreath(u) {
          h.onBreath(u);
          if (hero && view === 'sound') {
            hero.setValue(u.reported && u.bpm !== null ? u.bpm.toFixed(0) : null);
            hero.setQuality(soundHeroQuality(u));
            hero.setGuidance(breathSoundGuidance(u.reason));
            markProgress(u.t, u.reason === 'ok' || u.reason === 'settling' || u.reason === 'low_signal');
          }
          rec.addEstimate({ metric: 'br_sound', value: u.bpm, quality: u.quality, reported: u.reported && u.bpm !== null, reason: u.reason, span_s: u.span_s });
        },
        onCough(r) {
          h.onCough(r);
          coughs.update(r); // stored when first seen, updated while the tracker extends or merges it
        },
        onSounds(v) {
          const m = sound ? sound.onSounds(v) : v; // distress-sound check-ins, possible-pause events, session summary rows; m adds earlier audio sessions' totals
          sleep.onSounds(m);
          nightPanel?.setSummary(sound?.summaryText() ?? null);
        },
        onYamnet(ys, msg) {
          h.onYamnet(ys, msg);
          sleep.setModel(ys);
          if (ys === 'ready') nightPanel?.setSummary(NIGHT_LISTENING);
          if (ys === 'failed') nightPanel?.setSummary('The sound model did not load, so nothing can be counted. ' + (msg ?? ''));
        },
      };
    }
    if (audio) {
      const h = audio.hooks;
      audio.hooks = {
        ...h,
        onYamnet(ys, msg) {
          h.onYamnet(ys, msg);
          diag.setModel('yamnet', ys, ys === 'failed' ? { error: msg ?? 'unknown error' } : {});
        },
        onBreath(u) {
          h.onBreath(u);
          diag.setReason('breathing (sound)', u.reason);
        },
      };
    }
    audioCards = audio;
    if (nightPanel) setNightClass(document.documentElement, true);
    if (hero && view === 'sound') hero.setQuality(null);
    // quiet face-area outline on the preview in the quick check (the checkbox lives in the face card's details)
    if (face && view === 'quick') {
      const o = face.root.querySelector<HTMLInputElement>('#face-outline-toggle');
      if (o) { o.checked = true; o.dispatchEvent(new Event('change')); }
    }
    // face heart rate only runs where it is wanted: the quick check and the full list
    if (face && view !== 'quick' && view !== 'all') {
      const o = face.root.querySelector<HTMLInputElement>('#face-active-toggle');
      if (o) { o.checked = false; o.dispatchEvent(new Event('change')); }
    }

    const preview = cam ? el('div', { class: 'preview roi-host' }, video, face!.overlay) : null;
    const warnBox = el('div', { class: 'warnbox' }, warn, nextBtn);
    const sheet = el('details', { class: 'sheet', id: 'cam-sheet' }, el('summary', { class: 'btn ghost' }, icon('camera', 'icon sm'), cam && mic ? 'Camera & mic' : cam ? 'Camera' : 'Microphone'), el('div', { class: 'sheet-body' }, status, controls));
    const actions = el('div', { class: 'btnrow actions' }, stopBtn, sheet);
    const heading = (title: string, exp = false): HTMLElement => el('div', { class: 'measure-head' }, el('h2', {}, title), exp ? el('span', { class: 'tag exp' }, 'Experimental') : null);
    const more = (title: string, ...nodes: HTMLElement[]): HTMLElement => el('details', { class: 'more' }, el('summary', {}, title), el('div', { class: 'grid' }, ...nodes));
    const stage = (...readout: HTMLElement[]): HTMLElement => el('div', { class: 'measure-grid' }, el('div', { class: 'stage' }, ...(preview ? [preview] : []), warnBox), el('div', { class: 'readout' }, ...readout));
    const banner = pose || audio ? surface.banner : null;
    const soundCard = !pose && audio ? el('article', { class: 'card', id: 'sound-checkins', 'aria-labelledby': 'h-sound-checkins' }, el('div', { class: 'card-head' }, el('h3', { id: 'h-sound-checkins' }, 'Check-in suggestions'), el('span', { class: 'tag exp' }, 'Experimental')), surface.empty, surface.list, el('p', { class: 'note' }, 'Suggests a check-in; it does not call anyone, send anything or make a sound.')) : null;
    const hint = (t: string): HTMLElement => el('p', { class: 'instructions' }, t);
    const cards = () => resultsSections(pose, face, audio, movement, tremor, blink, activity, sleep);
    const wrapSection = (...n: (Node | null)[]): HTMLElement => el('section', { class: 'measure', 'aria-label': 'Measurement' }, ...n);
    switch (view) {
      case 'quick':
        setScreen(...[banner, wrapSection(heading('Quick check'), hint('Sit at your desk, face the camera in even light and hold still for about a minute.'),
          stage(hero!.root), actions, more('More about this reading', face!.root, pose!.breathing))]);
        hero!.secondary.append(brLine!);
        break;
      case 'sound':
        setScreen(...[banner, wrapSection(heading('Breathing by sound'), hint('Hold the phone 10–20 cm from your nose and mouth, breathe normally and stay quiet.'),
          stage(hero!.root), actions, more('Sound level and cough sounds', audio!.breathing, audio!.cough), soundCard)]);
        break;
      case 'movement':
        setScreen(...[banner, wrapSection(heading('Movement tests', true), stage(movement!.root), actions, more('In view and posture', pose!.inView, pose!.posture)), dataPanel.root]);
        break;
      case 'hand':
        setScreen(...[banner, wrapSection(heading('Hand steadiness', true), stage(tremor!.root), actions), dataPanel.root]);
        break;
      case 'room': {
        const grid2 = el('div', { class: 'grid' }, pose!.inView, pose!.posture, pose!.checkins, activity!.root, ...(audio ? [audio.cough] : []));
        setScreen(...[banner, wrapSection(heading('Room check-ins'), hint('Place the camera so your whole body can be seen. It suggests a check-in; it does not call anyone.'), stage(), actions, grid2), dataPanel.root]);
        break;
      }
      case 'night':
        setScreen(...[banner, el('section', { class: 'measure night-live' }, live, actions), cards(), dataPanel.root]);
        if (nightPanel) live.append(nightPanel.root);
        break;
      default:
        setScreen(...[banner, wrapSection(heading('All readings'), stage(), actions), soundCard, cards(), dataPanel.root]);
    }

    let torchOn = false;
    const openWith = async (c: CaptureChoice): Promise<boolean> => {
      audioSession?.end(); // release the old microphone graph before its stream stops
      audioSession = null;
      stopStream(stream);
      stream = null;
      warn.hidden = true;
      nextBtn.hidden = true;
      torchOn = false;
      torchBtn.textContent = 'Torch off';
      torchBtn.setAttribute('aria-pressed', 'false');
      let opened: MediaStream;
      try {
        const r = await openStreamWithFallback(devices, navigator.mediaDevices, c, (keys) => keys.forEach((k) => safeRemove(k)));
        opened = r.stream;
        c = r.choice;
      } catch (err) {
        if (g === gen) showHome(describeMediaError(err));
        return false;
      }
      if (g !== gen) {
        stopStream(opened); // Stop was pressed while the device was opening
        return false;
      }
      stream = opened;
      choice = c;
      const vtrack = stream.getVideoTracks()[0];
      const atrack = stream.getAudioTracks()[0];
      const devs = await listDevices(navigator.mediaDevices);
      if (g !== gen) return false;
      fill(camSel, devs.cameras, vtrack?.getSettings().deviceId, 'Camera');
      fill(micSel, devs.mics, atrack?.getSettings().deviceId, 'Microphone');
      torchBtn.hidden = !supportsTorch(vtrack);
      if (vtrack) {
        video.srcObject = new MediaStream([vtrack]);
        try {
          await video.play();
        } catch {
          /* autoplay may need a gesture on some browsers; Start was a gesture so this is rare */
        }
        if (g !== gen) return false;
        status.textContent = `Camera: ${vtrack.label || 'unnamed camera'}`;
        stopFps?.();
        const meter = new FpsMeter();
        stopFps = onVideoFrame(video, (now, meta) => {
          const q = (video as { getVideoPlaybackQuality?: () => { totalVideoFrames: number } }).getVideoPlaybackQuality?.();
          meter.frame(now, meta?.mediaTime, q?.totalVideoFrames);
          diag.setVideo(video.videoWidth, video.videoHeight, meter.fps);
        });
        const black = await detectBlackVideo(video);
        if (g !== gen) return false;
        if (black) {
          warn.textContent = 'This camera is sending black frames — try another camera.';
          warn.hidden = false;
          nextBtn.hidden = devs.cameras.length < 2;
        }
      } else {
        status.textContent = 'Microphone on (no camera).';
      }
      poseSession?.restart(); // re-bind the frame loops to the (new) stream
      faceSession?.restart();
      blink?.reset(); // the eye baseline and the one-minute window start over with the new camera
      activity?.breakStream();
      if (audioCards && stream) startAudio(g, audioCards, stream); // (re)start the audio chain; the cough count starts again
      if (nightPanel) {
        // the screen is held only while a microphone is really being listened to
        if (atrack) {
          if (!wake) wake = new WakeLockKeeper(navigator, document, (st) => nightPanel.setWake(st));
          void wake.start();
        } else {
          wake?.stop();
          nightPanel.setSummary(NIGHT_NO_MIC);
        }
      }
      return true;
    };

    camSel.addEventListener('change', () => {
      safeSet('videoDeviceId', camSel.value);
      void openWith({ ...choice, videoDeviceId: camSel.value });
    });
    micSel.addEventListener('change', () => {
      safeSet('audioDeviceId', micSel.value);
      void openWith({ ...choice, audioDeviceId: micSel.value });
    });
    facingSel.addEventListener('change', () => {
      const { videoDeviceId: _drop, ...rest } = choice;
      safeRemove('videoDeviceId'); // facing choice supersedes a remembered device
      void openWith({ ...rest, facing: facingSel.value as Facing });
    });
    nextBtn.addEventListener('click', async () => {
      const devs = await listDevices(navigator.mediaDevices);
      const cur = stream?.getVideoTracks()[0]?.getSettings().deviceId;
      const next = nextDeviceId(devs.cameras, cur);
      if (next) {
        safeSet('videoDeviceId', next);
        void openWith({ ...choice, videoDeviceId: next });
      }
    });
    torchBtn.addEventListener('click', async () => {
      const t = stream?.getVideoTracks()[0];
      if (!t) return;
      try {
        torchOn = !torchOn;
        await setTorch(t, torchOn);
        torchBtn.textContent = torchOn ? 'Torch on' : 'Torch off';
        torchBtn.setAttribute('aria-pressed', String(torchOn));
      } catch {
        torchOn = !torchOn;
      }
    });

    if (!(await openWith(choice))) return;
    if (g !== gen) return;
    if (!cam) return;

    // Face heart rate: FaceLandmarker on every frame, but only while its card is active (front camera is the default).
    if (g !== gen) return;
    const fsession = new FaceHrSession(onVideoFrame, face!.hooks);
    faceSession = fsession;
    handTestHold.add(fsession); // the hand test can start before the camera has opened
    face!.onActiveChange((a) => fsession.setActive(a));
    blink?.onActiveChange((a) => fsession.setBlinkActive(a)); // one face model for both cards: it runs while either is on
    // End-to-end builds only (vite --mode e2e): replay scripted eye landmarks when the test page supplies them, else the real model.
    const loadFace = import.meta.env.VITE_E2E === '1' ? async () => (await import('../e2e/scriptedFace')).createScriptedFace(createFaceLandmarker) : createFaceLandmarker;
    const faceLoad = fsession.load(tracked('face', loadFace), video).then(
      () => { if (!fsession.isEnded) { faceLoadState = 'ready'; face!.setLoadState('ready'); blink?.setLoadState('ready'); if (hero && faceHeroOn) hero.setGuidance(faceGuidanceText('ready', true, null)); } },
      (err) => {
        if (fsession.isEnded) return;
        const m = err instanceof Error ? err.message : String(err);
        faceLoadState = 'failed';
        if (hero && faceHeroOn) hero.setGuidance(faceGuidanceText('failed', true, null, m));
        face!.setLoadState('failed', m);
        blink?.setLoadState('failed', m);
      },
    );

    // Pose: presence, posture, fall + inactivity check-ins and breathing, scheduled at ~8 Hz (PoseScheduler).
    const session = new PoseSession(onVideoFrame, pose!.hooks, (v) => new VideoChestSource(v, params.chest_shift));
    poseSession = session;
    handTestHold.add(session);
    pose!.onInactivityChange((sec) => session.setInactivitySeconds(sec));
    try {
      // End-to-end builds only (vite --mode e2e): replay a scripted landmark sequence instead of the real model.
      // The condition is a build-time constant, so the dynamic import and the provider are removed from production builds.
      const loader = import.meta.env.VITE_E2E === '1' ? (await import('../e2e/scriptedPose')).createScriptedPose : createPoseLandmarker;
      await session.load(tracked('pose', loader), video);
      if (!session.isEnded) pose!.setStatus('Looking for you…');
    } catch (err) {
      if (!session.isEnded) {
        pose!.setModelFailed(err instanceof Error ? err.message : String(err));
        movement?.disable('The pose model failed to load, so movement tests cannot run.');
      }
    }
    await faceLoad;
  }

  // End-to-end builds only (vite --mode e2e): the test page may supply scripted YAMNet scores; without them the real model loads.
  // The condition is a build-time constant, so the dynamic import and the provider are removed from production builds.
  const loadYamnet = import.meta.env.VITE_E2E === '1'
    ? async () => (await import('../e2e/scriptedYamnet')).createScriptedYamnetIfSet() ?? createYamnet()
    : createYamnet;

  /** Mic consent is on: worklet capture + envelope + YAMNet. A failure only affects the two audio cards. */
  function startAudio(g: number, cards: AudioCards, s: MediaStream): void {
    audioSession?.end();
    cards.reset();
    soundCheckins?.reset(); // a new audio session: its trackers start at zero, the totals so far are kept
    const session = new AudioSession(cards.hooks, undefined, recorder?.now() ?? 0);
    audioSession = session;
    session.start(s).then(
      (running) => { if (running && g === gen && !session.isEnded) void session.loadYamnet(loadYamnet); },
      (err) => {
        if (session.isEnded) return;
        cards.reset(); // no stale reading or "no microphone" state from before
        cards.hooks.onYamnet('failed', 'microphone processing unavailable: ' + (err instanceof Error ? err.message : String(err)));
      },
    );
  }

  /** Fingertip heart-rate mode: back camera, torch on when supported, ROI frame loop -> core. */
  async function beginFingertip(): Promise<void> {
    const g = ++gen;
    const rec = startRecorder(['fingertip']);
    const view = buildFingertipView();
    const vh = view.hooks;
    const hrvRec = new HrvRecorder(rec, HRV_PARAMS.min_duration_s);
    view.hooks = {
      ...vh,
      onHrv(res, segS, epoch, last) {
        vh.onHrv?.(res, segS, epoch, last);
        if (res) hrvRec.update(epoch, res);
      },
      onUpdate(u, m, settleLeft) {
        vh.onUpdate(u, m, settleLeft);
        if (m.done && stopBtn.textContent === 'Stop') { stopBtn.textContent = 'See result'; stopBtn.classList.add('primary'); }
        rec.addEstimate({ metric: 'hr_fingertip', value: u.bpm, quality: u.quality, reported: u.reported && u.bpm !== null, reason: u.reason, span_s: u.span_s });
      },
    };
    const stopBtn = el('button', { type: 'button', class: 'btn stop', id: 'fp-stop' }, 'Stop');
    stopBtn.addEventListener('click', () => finish('fingertip'));
    view.actions.append(stopBtn);
    setScreen(view.root, view.hrvRoot);
    let opened: MediaStream;
    try {
      // Prefer the back camera (a stale remembered deviceId from the standard mode is ignored here).
      const r = await openStreamWithFallback(consentFor(true, false), navigator.mediaDevices, { facing: 'environment' });
      opened = r.stream;
    } catch (err) {
      if (g === gen) showHome(describeMediaError(err));
      return;
    }
    if (g !== gen) {
      stopStream(opened);
      return;
    }
    stream = opened;
    const vtrack = stream.getVideoTracks()[0];
    if (!vtrack) {
      showHome('No camera track was available.');
      return;
    }
    let torch = false;
    if (supportsTorch(vtrack)) {
      try {
        torch = await setTorch(vtrack, true);
      } catch {
        torch = false;
      }
    }
    view.setNoTorchNote(!torch);
    view.status.textContent = `${vtrack.label || 'Camera'}${torch ? ', flash on' : ', no flash'}`;
    view.video.srcObject = new MediaStream([vtrack]);
    try {
      await view.video.play();
    } catch {
      /* needs a gesture on some browsers; Start was one */
    }
    if (g !== gen) return;
    const session = new FingertipSession(onVideoFrame, view.hooks);
    fingertipSession = session;
    session.start(view.video);
  }

  function fill(sel: HTMLSelectElement, devices: MediaDeviceInfo[], currentId: string | undefined, fallback: string): void {
    sel.replaceChildren(
      ...devices.map((d, i) => {
        const o = el('option', { value: d.deviceId }, d.label || `${fallback} ${i + 1}`);
        o.selected = d.deviceId === currentId;
        return o;
      }),
    );
  }

  showConsent();
}
