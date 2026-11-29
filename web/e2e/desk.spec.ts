// W12: desk framing end to end. Scripted pose landmarks as MediaPipe reports them at a desk (shoulders low in the frame, hips and
// knees outside it with low visibility) on the e2e build: "In view: yes", posture withheld with step-back guidance, the fall check
// says it is paused, and the Details panel shows the models, frame rate, framing and reason codes. Synthetic numbers only.
import { expect, launch, test } from './util';
import { rng, writeGreyY4m } from './media';

const video = writeGreyY4m();
test.use({ launchOptions: launch(`--use-file-for-fake-video-capture=${video}`) });

function deskScript(fps = 8, seconds = 60): { fps: number; landmarks: number[][][] } {
  const r = rng(77);
  const n = (sd: number) => (r() + r() + r() - 1.5) * sd * 2;
  const frames: number[][][] = [];
  for (let i = 0; i < fps * seconds; i++) {
    const t = i / fps, sy = 0.8 + 0.002 * Math.sin(2 * Math.PI * 0.25 * t);
    const lm = Array.from({ length: 33 }, () => [0.5 + n(0.2), 1.6 + n(0.3), 0.01 + 0.05 * r()]);
    const put = (k: number, x: number, y: number, v: number) => { lm[k] = [x + n(0.0008), y + n(0.0008), v]; };
    put(0, 0.5, sy - 0.38, 0.999); put(2, 0.53, sy - 0.43, 0.995); put(5, 0.47, sy - 0.43, 0.995);
    put(7, 0.57, sy - 0.41, 0.93); put(8, 0.43, sy - 0.41, 0.93); put(11, 0.67, sy, 0.985); put(12, 0.33, sy, 0.985);
    lm[23] = [0.6 + n(0.02), sy + 0.65 + n(0.03), 0.05 + 0.25 * r()]; lm[24] = [0.4 + n(0.02), sy + 0.65 + n(0.03), 0.05 + 0.25 * r()];
    lm[25] = [0.62, sy + 1.25, 0.02]; lm[26] = [0.38, sy + 1.25, 0.02];
    frames.push(lm);
  }
  return { fps, landmarks: frames };
}

test('desk framing: present, posture withheld with guidance, fall check paused; Details panel reports it', async ({ page }) => {
  await page.addInitScript((s) => { (window as unknown as { __E2E_POSE__: unknown }).__E2E_POSE__ = s; }, deskScript());
  await page.goto('/');
  await expect(page.locator('#details')).toBeHidden(); // off by default
  await page.locator('#start').click();
  await page.locator('#open-all').click(); // consent -> home -> the full list of readings

  await expect(page.locator('#inview-value')).toHaveText('In view: yes', { timeout: 60_000 });
  await expect(page.locator('#inview-note')).toContainText('Upper body in view');
  await expect(page.locator('#posture-value')).toHaveText('Posture: —');
  await expect(page.locator('#posture-guidance')).toHaveText('To see posture and fall check-ins, step back so your whole body is in view');
  await expect(page.locator('#fall-status')).toContainText('paused until your whole body is in view');

  await page.locator('#details-toggle').click();
  await expect(page.locator('#details-toggle')).toHaveAttribute('aria-expanded', 'true');
  const text = page.locator('#details-text');
  await expect(text).toContainText('Model pose: ready', { timeout: 30_000 });
  await expect(text).toContainText('framing upper_body');
  await expect(text).toContainText(/Video: \d+x\d+, distinct frames \d+\.\d fps/, { timeout: 15_000 });
  await expect(text).toContainText('Reason in view: present (upper_body)');
  await expect(text).toContainText('Reason fall check: paused (upper body only)');
  await expect(text).toContainText(/Model face: (ready|loading)/);
  const report = (await text.textContent()) ?? '';
  console.log('details:\n' + report);
  expect(report).not.toMatch(/deviceId|data:image/);
});
