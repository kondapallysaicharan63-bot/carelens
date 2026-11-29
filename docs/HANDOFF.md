# CareLens — handoff (2026-11-29)

Not a medical device. Wellbeing trends only.

## Where things stand

- **Live site:** https://carelens-three.vercel.app. Vercel project `carelens` in team
  `master-32b9` builds and deploys every push to `claude/great-carson-0yygpm`, which is the
  only branch.
- **CI:** GitHub Actions runs the `python`, `web` and `e2e` jobs. The latest run (`ac2fe78`) is green.
- **Built:**
  - Phase 0/1: the Python edge pipeline, camera registry, RTSP/ONVIF, SQLite, tracking.
  - Hardware-free P2: live-camera reconnect, alerts, encrypted clips, trend charts, accuracy tool.
  - The whole website plan (`docs/10-WEB-PLAN.md`), W0–W10, plus W12 (real-webcam fixes and the
    Details panel) and W13 (UI redesign).
- **Dropped:** W11, the "help" keyword. It would need `'unsafe-eval'` site-wide. See the plan for why.

## Run it yourself

Python reference and tests:

```bash
pip install -r requirements.txt mediapipe
```

```bash
python -m pytest -q
```

```bash
python -m carelens.fixtures --check
```

Website (from `web/`):

```bash
npm ci && npm run fetch-models
```

```bash
npm run dev
```

`npm run dev` serves HTTPS on your LAN, so a phone on the same Wi-Fi can open it.

```bash
npm test && npm run e2e
```

Accuracy against an Apple Watch: export a session JSON from the site, export `export.xml` from
the Health app, then:

```bash
python -m carelens.accuracy --web-session session.json --metric hr_fingertip --hr-ref export.xml
```

## Honest status — what is NOT verified yet

- All thresholds are tuned on **synthetic** data. Real-camera behaviour is only partly tested,
  through the owner's first desk test, which led to W12.
- **Validate on real devices next:**
  - face and fingertip heart rate against an Apple Watch;
  - camera and sound breathing;
  - blink baseline;
  - hand steadiness;
  - movement tests;
  - night mode over a full night.
- **Use the Details panel** (header → Details → Copy details) to diagnose any card that stays waiting.
- **HRV reads high** at camera frame rates (timing jitter). The cards say so; compare trends only.
- **Face heart-rate coverage drops for darker skin** in synthetic tests. This is stated in the UI,
  and must be measured on real data.

## Next steps (suggested order)

1. Real-device test pass on phone (Chrome/Safari) and laptop. Fix anything the Details panel shows.
2. Fill `docs/ACCURACY_REPORT_TEMPLATE.md` from consented sessions plus Apple Watch exports.
3. Jetson track (`docs/07-BUILD-PLAN.md`, P2.7+/P3): TensorRT pose (permissive models only — not
   Ultralytics), systemd service, periodic SQLite checkpointing for long live runs.

## Working rules

The rules are in `CLAUDE.md`:

- wellness wording only;
- consented or synthetic footage only;
- permissive licences only;
- no secrets;
- local-first, with the CSP enforcing "nothing leaves the device".

`shared/params.json` and `shared/fixtures/` keep the Python reference and the browser port in
sync. Change both sides together and regenerate the fixtures.
