// W12 regression: "Heart rate (face)" said "Move closer" (too_small) for a normal desk face. Realistic geometry: MediaPipe's
// canonical face mesh (Apache-2.0, an average synthetic face, not a person) projected at desk scales, positions and orientations
// in landscape and portrait frames, then the REAL production mask code (roiMask -> rasterizePolys) and the rPPG core gate.
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { faceWidthFrac, rasterizePolys, roiMask, roiPolygons, type Pt } from '../src/capture/faceRoi';
import { FaceRPPG, type RppgParams } from '../src/core/rppg';

const HERE = dirname(fileURLToPath(import.meta.url));
const P: RppgParams = JSON.parse(readFileSync(join(HERE, '..', '..', 'shared', 'params.json'), 'utf8')).rppg;
const MESH: number[][] = JSON.parse(readFileSync(join(HERE, 'data', 'canonical_face_model.json'), 'utf8')).vertices;

/** 478 normalised landmarks: the 468-vertex canonical mesh (+ 10 iris points at the eye centres), rotated (yaw / pitch / roll,
 *  degrees), scaled so the face is `widthFrac` of the frame width, centred at (cx, cy) (fractions of the frame), orthographic. */
function face(videoW: number, videoH: number, widthFrac: number, o: { cx?: number; cy?: number; yaw?: number; pitch?: number; roll?: number } = {}): Pt[] {
  const v = MESH.map((p) => p.slice());
  const mid = (a: number, b: number) => [0, 1, 2].map((k) => (MESH[a]![k]! + MESH[b]![k]!) / 2);
  for (const [a, b] of [[33, 133], [362, 263]] as const) {
    const c = mid(a, b);
    v.push(c, [c[0]! + 0.6, c[1]!, c[2]!], [c[0]!, c[1]! + 0.6, c[2]!], [c[0]! - 0.6, c[1]!, c[2]!], [c[0]!, c[1]! - 0.6, c[2]!]);
  }
  const r = (d = 0) => (d * Math.PI) / 180;
  const [cy_, sy_] = [Math.cos(r(o.yaw)), Math.sin(r(o.yaw))], [cp, sp] = [Math.cos(r(o.pitch)), Math.sin(r(o.pitch))], [cr, sr] = [Math.cos(r(o.roll)), Math.sin(r(o.roll))];
  const rot = v.map(([x, y, z]) => {
    let X = cy_ * x! + sy_ * z!, Z = -sy_ * x! + cy_ * z!, Y = y!;          // yaw (about y)
    [Y, Z] = [cp * Y - sp * Z, sp * Y + cp * Z];                             // pitch (about x)
    [X, Y] = [cr * X - sr * Y, sr * X + cr * Y];                             // roll (about z)
    return [X, Y];
  });
  const xs = rot.map((p) => p[0]!);
  const s = (widthFrac * videoW) / (Math.max(...xs) - Math.min(...xs));
  const cx = (o.cx ?? 0.5) * videoW, cy = (o.cy ?? 0.45) * videoH;
  return rot.map(([X, Y]) => ({ x: (cx + s * X!) / videoW, y: (cy - s * Y!) / videoH }));
}

/** Analytic polygon area (shoelace) in px of a frame refW wide: the expected gate value. */
function shoelaceRef(lm: Pt[], videoW: number, videoH: number): number {
  const polys = roiPolygons(lm, P.roi_landmarks);
  let a = 0;
  for (const poly of [polys.forehead, polys.left_cheek, polys.right_cheek]) {
    let s = 0;
    for (let i = 0; i < poly.length; i++) {
      const p = poly[i]!, q = poly[(i + 1) % poly.length]!;
      s += p.x * videoW * q.y * videoH - q.x * videoW * p.y * videoH;
    }
    a += Math.abs(s) / 2;
  }
  return a * (P.roi_ref_width_px / videoW) ** 2;
}

function gateReason(refPx: number): string {
  const core = new FaceRPPG(P);
  let reason = '';
  for (let i = 0; i < 31; i++) { const u = core.update(i / 30, [150, 110, 90], refPx, 0, 120, 1); if (u) reason = u.reason; }
  return reason;
}

const FRAMES: [number, number][] = [[1280, 720], [720, 1280], [1920, 1080], [640, 480]];

describe('face ROI at a desk (canonical face mesh, real mask code)', () => {
  for (const [w, h] of FRAMES) {
    for (const frac of [0.2, 0.3, 0.45]) {
      for (const pose of [{}, { yaw: 25 }, { yaw: -25, roll: 10 }, { pitch: 15, cx: 0.4, cy: 0.4 }]) {
        it(`${w}x${h}, face ${frac * 100} % of the width, ${JSON.stringify(pose)}: not too_small`, () => {
          const lm = face(w, h, frac, pose);
          expect(faceWidthFrac(lm)).toBeCloseTo(frac, 2);
          const m = roiMask(roiPolygons(lm, P.roi_landmarks), w, h, P.roi_ref_width_px)!;
          expect(m.refPx).toBeGreaterThanOrEqual(P.min_roi_px);
          // the rasterised mask matches the analytic polygon area (units and scaling are right)
          expect(m.refPx / shoelaceRef(lm, w, h)).toBeGreaterThan(0.85);
          expect(m.refPx / shoelaceRef(lm, w, h)).toBeLessThan(1.15);
          // plenty of pixels really averaged on the crop canvas, and the canvas stays small
          expect(m.maskPx).toBeGreaterThan(1000);
          expect(m.crop.cw * m.crop.ch).toBeLessThanOrEqual(128 * 128);
          expect(gateReason(m.refPx)).not.toBe('too_small');
        });
      }
    }
  }
  it('a genuinely small face (6-7 % of the width) is still too_small, in either orientation', () => {
    for (const [w, h] of FRAMES) {
      for (const frac of [0.06, 0.07]) {
        const lm = face(w, h, frac);
        const m = roiMask(roiPolygons(lm, P.roi_landmarks), w, h, P.roi_ref_width_px)!;
        expect(m.refPx).toBeLessThan(P.min_roi_px);
        expect(gateReason(m.refPx)).toBe('too_small');
      }
    }
  });
  it('the gate is resolution independent: the same framing gives the same reference size at 640 and 1920 px', () => {
    const a = roiMask(roiPolygons(face(640, 360, 0.25), P.roi_landmarks), 640, 360, P.roi_ref_width_px)!;
    const b = roiMask(roiPolygons(face(1920, 1080, 0.25), P.roi_landmarks), 1920, 1080, P.roi_ref_width_px)!;
    expect(a.refPx / b.refPx).toBeGreaterThan(0.9);
    expect(a.refPx / b.refPx).toBeLessThan(1.1);
  });
  it('documents the pre-W12 bug: counting polygon pixels on a 160 px wide whole-frame canvas made a 20 % desk face too_small', () => {
    const [w, h] = [1280, 720];
    const lm = face(w, h, 0.2);
    const polys = roiPolygons(lm, P.roi_landmarks);
    const cw = 160, ch = Math.round((cw * h) / w);
    const old = rasterizePolys([polys.forehead, polys.left_cheek, polys.right_cheek].map((pl) => pl.map((q) => ({ x: q.x * cw, y: q.y * ch }))), cw, ch);
    const oldPx = old.reduce((n, v) => n + v, 0);
    expect(oldPx).toBeLessThan(P.min_roi_px); // what the owner saw: "Move closer"
  });
  it('a face half outside the frame still yields a clipped crop and mask', () => {
    const lm = face(1280, 720, 0.3, { cx: 0.98 });
    const m = roiMask(roiPolygons(lm, P.roi_landmarks), 1280, 720, P.roi_ref_width_px)!;
    expect(m.crop.sx + m.crop.sw).toBeLessThanOrEqual(1280);
    expect(m.maskPx).toBeGreaterThan(0);
  });
});

describe('rasterizePolys', () => {
  it('fills a square by pixel centres and matches its area', () => {
    const m = rasterizePolys([[{ x: 2, y: 2 }, { x: 12, y: 2 }, { x: 12, y: 7 }, { x: 2, y: 7 }]], 20, 10);
    expect(m.reduce((n, v) => n + v, 0)).toBe(50);
    expect(m[2 * 20 + 2]).toBe(1);
    expect(m[2 * 20 + 12]).toBe(0);
  });
  it('clips to the canvas and ignores degenerate polygons', () => {
    const m = rasterizePolys([[{ x: -5, y: -5 }, { x: 5, y: -5 }, { x: 5, y: 5 }, { x: -5, y: 5 }], [{ x: 1, y: 1 }, { x: 2, y: 2 }]], 10, 10);
    expect(m.reduce((n, v) => n + v, 0)).toBe(25);
  });
});
