# CareLens — Handoff Guide

Start here to take over CareLens. It covers what exists, where it lives, how it fits together,
and how to change it safely.

> **CareLens is not a medical device.** It shows wellbeing *trends* and "check-in suggested"
> prompts, never diagnoses. Keep it that way in every change. The rules are in §9.

---

## 1. Status at handoff (2026-11-29)

| Item | State |
|---|---|
| **Live website** | https://carelens-three.vercel.app — auto-deploys on every push |
| **Repo / branch** | `kondapallysaicharan63-bot/carelens`, branch `claude/great-carson-0yygpm` (the only branch; Vercel's production branch) |
| **CI** | GitHub Actions `.github/workflows/ci.yml`: `python`, `web`, `e2e` jobs. The last code commit (`ac2fe78`) passed all three. |
| **Tests** | about 656 Python, about 400 web unit, 13 Playwright end-to-end |
| **Vercel** | project `carelens`, team `master-32b9`. Root Directory `web/`, Node 22. Production is public; preview builds need a Vercel login. |

### What's built

- **Website (main track)**, `docs/10-WEB-PLAN.md`:
  - **Tier 1:**
    - fingertip heart rate;
    - face heart rate;
    - in view, posture, possible-fall and inactivity check-ins;
    - breathing from the camera and from breath sounds;
    - cough count;
    - session export and accuracy import.
  - **Tier 2, "Experimental":**
    - heart-rate variability (HRV);
    - movement tests (chair stand, 5× sit-to-stand, Timed Up and Go, walking speed);
    - hand steadiness;
    - blinks and eyes-closed time;
    - activity;
    - snoring;
    - possible pauses in breathing sounds;
    - possible distress sounds;
    - talking time;
    - night mode.
  - **W12:** real-webcam fixes, plus the Details/diagnostics panel.
  - **W13:** guided UI — Home, then Measure, then Result.
- **Python edge pipeline**, for the later Jetson track:
  - camera registry;
  - RTSP/ONVIF and live reconnect;
  - SQLite store with retention;
  - caregiver alerts;
  - encrypted clips;
  - Flask dashboard;
  - accuracy harness.

### What's dropped

**W11, the "help" keyword.** The only permissive in-browser recogniser (vosk-browser) needs
`'unsafe-eval'`, and that would weaken the privacy CSP for the whole site. Details are in
`docs/10-WEB-PLAN.md`.

### What is NOT verified — read before trusting any number

- **Synthetic tuning only.** Every threshold is tuned on **synthetic** data. Real-device testing
  so far is one desk test by the owner, which led to W12.
- **Not tested on real people yet:**
  - face and fingertip heart rate against an Apple Watch;
  - both breathing methods;
  - the blink baseline;
  - hand steadiness;
  - the movement tests;
  - a full night in night mode.
- **Known biases, all stated in the UI:**
  - HRV reads high at camera frame rates, because of timing jitter;
  - face-HR coverage drops for darker skin in synthetic tests;
  - walking speed is approximate and needs a side-on walk.

---

## 2. Repository map

```
carelens/              Python — reference implementation + edge (Jetson) pipeline
  dsp.py               shared FFT/resample/band-pass building blocks (mirrored in web/src/core/dsp.ts)
  ppg.py hrv.py        fingertip heart rate, HRV
  rppg.py vitals.py    face heart rate (POS + CHROM); pipeline vitals (HR/breathing)
  features.py tracking.py events.py   pose → body state → presence/posture/fall/inactivity/activity
  audio.py sleep_sounds.py            breath-sound envelope + breathing, YAMNet label events, pauses
  blink.py tremor.py mobility.py      blinks/eyes-closed, hand steadiness, movement tests
  params.py            loads + validates shared/params.json (pydantic)
  fixtures.py          generates shared/fixtures/* (Python = reference outputs)
  accuracy.py websession.py           accuracy harness; web session export reader
  pipeline.py sources.py pose.py config.py discovery.py store.py alerts.py cliplock.py synth.py record.py
                       edge pipeline: camera registry, RTSP/ONVIF, SQLite, alerts, encrypted clips, synthetic generator
dashboard/             Flask dashboard for the edge pipeline (reads SQLite)
shared/
  params.json          SINGLE source of every threshold/band/window (both languages read it)
  fixtures/            synthetic inputs + Python reference outputs (parity tests) + pending.json
  session.schema.json  website export format (validated in Python and TS)
web/                   the website (Vite + TypeScript, no UI framework)
  src/core/            DOM-free measurement code — TypeScript port of the Python reference
                       (mirrors: dsp, ppg, hrv, rppg, features, tracking, events, breathing, audio,
                        sleepSounds, blink, tremor, mobility; parity.ts = fixture registry; scheduler.ts)
  src/capture/         camera/mic, MediaPipe model adapters (pose/face/hand/yamnet), samplers,
                       frame clock + distinct-frame counting, pause groups, wake lock
  src/ui/              screens and cards (app.ts wires everything; home/hero/result = W13 flow;
                       diagnostics.ts = Details panel; styles.css = design system)
  src/export/          session recorder + per-feature summaries, IndexedDB saves
  src/e2e/             test-only scripted providers (built ONLY with --mode e2e; excluded from production)
  e2e/                 Playwright specs + synthetic media generators
  scripts/             fetch-models.mjs (pinned SHA-256 model downloads), prepare-wasm.mjs
  vercel.json          build/output + security headers (CSP, Permissions-Policy, ...)
tests/                 pytest suite
docs/                  PRD, architecture, security, build plans, accuracy template, this guide
.github/workflows/ci.yml   CI: python / web / e2e
```

---

## 3. How it works

### 3.1 Website architecture

- **Runs on the device.** Everything runs in the visitor's browser. MediaPipe Tasks (WASM/WebGPU)
  produces face, pose and hand landmarks and YAMNet sound scores. `src/core` turns those into
  readings.
- **Uploads are blocked, not just avoided.** The CSP (`index.html` meta and the `vercel.json`
  header) sets `connect-src 'self'` and loads no third-party origins. Models and WASM are
  self-hosted. The page *cannot* send video, audio or results anywhere. The e2e tests assert that
  every request is same-origin.
- **No server-side storage.** Storage is opt-in IndexedDB on the device. Export is a file
  download (JSON or CSV).
- **Frame flow:**
  1. `capture/frames.ts` uses `requestVideoFrameCallback`.
  2. `capture/distinct.ts` counts only distinct camera frames, which keeps the frame-rate gates honest.
  3. `core/scheduler.ts` runs pose at about 8 Hz, and face only while it's needed.
  4. `capture/pauseGroup.ts` pauses pose and face during the hand test.
- **Every reading has a *reason* code.** Examples: `ok`, `no_face`, `motion`, `low_fps`,
  `settling`, `ambiguous`. A number is shown **only** when the reason is `ok`. Otherwise the UI
  shows guidance for that reason. Below the quality gate, no number appears.

### 3.2 Python ↔ browser sync (important)

**Python is the reference; the browser is a hand-written port.** Three things keep them identical:

1. **`shared/params.json`.** Every threshold lives here. Python validates it in `params.py` and TS
   checks it in each core module. Both sides fail if keys diverge.
2. **`shared/fixtures/`.** Synthetic inputs plus the outputs Python produces from the **real**
   code paths. `pytest` and `vitest` both replay them:
   - numbers must match within each fixture's tolerance;
   - show/withhold decisions (`reported`, `reason`) and event counts must match **exactly**.
   - `pending.json` lists fixtures that have no TS port yet. CI fails if that list grows.
3. **CI** runs `python -m carelens.fixtures --check`, which regenerates the fixtures and compares
   them within tolerance.

---

## 4. Feature guide — where each one lives

| Feature (UI) | Core (Python ↔ TS) | Capture / UI | Notes |
|---|---|---|---|
| Fingertip heart rate | `ppg.py` ↔ `core/ppg.ts` | `capture/ppgSampler.ts`, `ui/fingertip.ts` | Back camera + torch. Spectral peak (harmonic-sum) cross-checked against an independent beat count. Never reports a half or double rate. |
| HRV (RMSSD/SDNN) | `hrv.py` ↔ `core/hrv.ts` | `ui/hrvCard.ts` | Fingertip only, at least 60 s. Reads high (timing jitter). |
| Face heart rate | `rppg.py` ↔ `core/rppg.ts` | `capture/face.ts`, `faceRoi.ts`, `ui/faceHr.ts` | POS reported, CHROM cross-check. Forehead and cheek regions come from landmark indices in params. |
| In view / posture / falls / inactivity | `features.py tracking.py events.py` ↔ `core/features.ts tracking.ts events.ts pipeline.ts` | `capture/pose.ts poseSession.ts`, `ui/poseCards.ts`, `checkinSurface.ts` | Desk framing = `upper_body` (presence and inactivity only). Posture and falls need `full_body` (shoulders + hips; knees optional). |
| Breathing (camera) | `vitals.py` ↔ `core/breathing.ts` + `chestShift.ts` | `capture/chestSampler.ts` | Chest movement. Band 0.1–0.7 Hz. |
| Breathing (sound), cough | `audio.py` ↔ `core/audio.ts` | `capture/audioSession.ts yamnet.ts`, `ui/audioCards.ts` | Withholds `ambiguous` rather than ever reporting double the rate. |
| Snoring, possible pauses, distress sounds, talking | `sleep_sounds.py` ↔ `core/sleepSounds.ts` | `ui/sleepCards.ts soundCheckins.ts nightMode.ts` | Never says "apnea" or "emergency". A sound within ±10 s of a fall merges into one check-in. |
| Blinks / eyes-closed / activity | `blink.py`, `events.py` (ActivitySummary) ↔ `core/blink.ts events.ts` | `ui/blinkCard.ts activityCard.ts` | Per-person baseline. Never counts at an unverified frame rate. |
| Hand steadiness | `tremor.py` ↔ `core/tremor.ts` | `capture/hand.ts handSession.ts`, `ui/tremorTest.ts` | Needs at least 25 distinct fps, or it withholds `low_fps`. Never reports an aliased value. |
| Movement tests | `mobility.py` ↔ `core/mobility.ts` | `ui/movementTests.ts` | Safety screen first. No norms or cutoffs. |
| Export / accuracy | `websession.py`, `accuracy.py` | `export/*`, `ui/exportPanel.ts`, `ui/result.ts` | `python -m carelens.accuracy --web-session …` |
| Details panel | — | `ui/diagnostics.ts` | Header → Details → **Copy details**. Use it first when debugging. |

---

## 5. Run, test, deploy

### Setup

```bash
pip install -r requirements.txt mediapipe
```

Linux only, for MediaPipe:

```bash
sudo apt-get install -y libegl1 libgles2 ffmpeg
```

Website setup (from `web/`); this downloads the models with pinned SHA-256 hashes:

```bash
cd web && npm ci && npm run fetch-models
```

### Develop the website

HTTPS dev server on your LAN. It prints a URL your phone (same Wi-Fi) can open; accept the
self-signed warning, or use `mkcert` for a trusted certificate:

```bash
cd web && npm run dev
```

### Tests (run all of these before every commit)

```bash
python -m pytest -q
```

```bash
python -m carelens.fixtures --check
```

```bash
cd web && npm run typecheck && npm run build && CI=true npm test
```

```bash
cd web && npm run build:e2e && npm run e2e
```

`npm run e2e` uses real Chromium with a fake camera and mic. The fake camera pulses at 72 bpm and
the fake mic plays breathing at 15/min.

### Deploy

Push to `claude/great-carson-0yygpm` and Vercel builds and deploys automatically. Vercel runs
`npm ci`, then `fetch-models`, then `build`, with Root Directory `web`.

- **Roll back:** Vercel dashboard → Deployments → "Promote" an older deployment.
- **Different production branch:** if you create `main`, change Production Branch in Vercel
  → Settings → Git.

### Edge pipeline (Python)

```bash
python -m carelens.pipeline --camera demo --inactivity-min 1 --truth-pose output/synthetic_demo.truth.json
```

```bash
python dashboard/app.py
```

---

## 6. How to change things (recipes)

### Change a threshold

1. Edit `shared/params.json` and bump `"version"`.
2. Regenerate the fixtures (`python -m carelens.fixtures`), then commit the changed fixture files.
3. Run the full test list in §5.

Never hard-code a number in Python or TS that belongs in params.

### Change measurement logic

1. Change the **Python** module first; it's the reference.
2. Mirror the change in the matching `web/src/core/*.ts`, operation for operation.
3. Regenerate the fixtures and run both suites. Parity tests show any divergence.

### Add a new measurement

1. Add a Python module with pure functions and a streaming class with `update(...)`. It returns
   `{value, quality, reported, reason, ...}`.
2. Add a `params.json` section with validators on both sides.
3. Add fixtures in `fixtures.py` and the TS port in `src/core`.
4. Register the port in `core/parity.ts`.
5. Add a capture/UI card or Home mode, plus an export summary (`src/export` and the schema on both
   sides, kept backward compatible).
6. Add an e2e spec. If it needs a model, use an e2e-only scripted provider in `src/e2e`.

### Change the UI or design

- Design tokens are at the top of `web/src/ui/styles.css`.
- Screens are `ui/home.ts` (mode tiles), `ui/hero.ts` (measure screen) and `ui/result.ts`.
- Wiring is in `ui/app.ts`.
- Keep element IDs used by the e2e specs, or update the specs.

### Change what users see in wording

Wellness wording only (§9). Tests scan for forbidden phrases.

### Add a library or model

- Permissive licences only (MIT, Apache-2.0, BSD). Add it to the README licence table.
- Models go in `scripts/fetch-models.mjs` with a pinned SHA-256.
- It must run under the current CSP; never add `'unsafe-eval'`.
- **Do not use Ultralytics YOLO (AGPL).**

---

## 7. Debugging real devices

1. Open the site, then Details, then **Copy details**. It shows:
   - resolution and distinct frames per second;
   - each model's load state, GPU/CPU and inference time;
   - what's detected (framing, face size, ROI pixels);
   - every card's reason code.
2. **"In view: no" at a desk:** check the pose model loaded. Presence needs your nose or both
   shoulders visible.
3. **A card stuck on a reason:** search for that reason string in `src/core/*.ts` to find the gate
   and its param.
4. **`low_fps`:** too much running per frame, or a slow camera. Check whether other models are
   paused (`pauseGroup.ts`).
5. **On a phone:** fingertip mode needs the site opened in the phone's own browser. The torch
   doesn't work through a "virtual webcam" link.

---

## 8. Next steps (suggested order)

1. **Real-device pass** on a phone (Chrome, Safari) and a laptop. Fix what Details reveals, then
   retune thresholds in `params.json`.
2. **Accuracy report:**
   1. record consented sessions while wearing an Apple Watch;
   2. run `python -m carelens.accuracy --web-session session.json --metric hr_fingertip --hr-ref export.xml`;
   3. fill `docs/ACCURACY_REPORT_TEMPLATE.md`, including the failures and the per-skin-tone results.
3. **Jetson / edge track** (`docs/07-BUILD-PLAN.md` P2.7+, P3):
   - a TensorRT pose provider (RTMPose/trt_pose only);
   - a systemd service;
   - periodic SQLite checkpointing for long live runs (they currently save only at run end).
4. **Housekeeping:**
   - the ISC licence on the build-time `picocolors` dependency (decide, then update the `CLAUDE.md` rule);
   - the Node 20 GitHub Actions deprecation warnings (bump action versions);
   - the shared fixtures are about 6.5 MB (prune if they keep growing).

---

## 9. Non-negotiable rules (from `CLAUDE.md`)

- **Wellness wording only.**
  - Use "trend", "check-in suggested", "possible …".
  - Never use "diagnosis", "apnea" or "emergency detected", and make no medical claims.
- **Consented or synthetic footage only.** Never commit recordings. Never use images of real
  people for tests; synthetic, or MediaPipe's canonical face mesh.
- **Permissive licences only** (MIT, Apache-2.0, BSD).
- **No secrets** in the repo.
- **Local-first.** The CSP stays as it is, nothing is uploaded, and models are self-hosted.
- **Cloud-app cameras** (Roku, Blink, Nest) are clip-export only. Live video needs RTSP, ONVIF,
  USB or CSI.
- **Every change:** tests first or with it, the full suites green, and a review before commit.
