// Face-ROI capture helpers for "Heart rate (face)": landmark polygons, face motion, skin filter, and the offscreen
// canvas that rasterises the polygons into a mask and averages the video pixels inside it. The signal processing
// lives in the DOM-free core (src/core/rppg.ts); everything here only produces its per-frame input.
import type { RppgParams, Rgb } from '../core/rppg';

export interface Pt { x: number; y: number }
export interface FaceRoiSample {
  rgb: Rgb;
  /** pixels inside the ROI polygons (before the skin filter). From FaceRoiSampler: scaled to a frame rppg.roi_ref_width_px
   *  wide (the units of the min_roi_px gate), so the gate depends on how much of the frame the face fills, not on the
   *  camera resolution or on the size of the sampling canvas. */
  px: number;
  /** pixels actually averaged on the sampling canvas (before the skin filter) */
  maskPx?: number;
  /** fraction of those pixels kept by the skin filter and averaged (1 when the filter is off) */
  skinFrac: number;
  /** mean (R+G+B)/3 over the ROI, 0-255 */
  brightness: number;
}

/** The face crop is sampled on a canvas at most this many px on its longer side (keeps the per-frame cost small on phones while
 *  averaging thousands of pixels for any face size). Before W12 the WHOLE frame was drawn 160 px wide and the polygon pixels were
 *  counted on that canvas, so a typical desk face (20 % of the frame width) gave ~160 px < min_roi_px and was always "too small". */
export const ROI_CROP_MAX_PX = 128;
export const EYE_L = 33, EYE_R = 263; // outer eye corners (normaliser for face motion)

export type RoiPolys = { forehead: Pt[]; left_cheek: Pt[]; right_cheek: Pt[] };

/** The three ROI polygons (normalised image coordinates) from a 478-point landmark list. */
export function roiPolygons(lm: ArrayLike<Pt>, idx: RppgParams['roi_landmarks']): RoiPolys {
  const pick = (ids: number[]) => ids.map((i) => ({ x: lm[i]!.x, y: lm[i]!.y }));
  return { forehead: pick(idx.forehead), left_cheek: pick(idx.left_cheek), right_cheek: pick(idx.right_cheek) };
}

export function polysCentroid(polys: RoiPolys): Pt {
  let x = 0, y = 0, n = 0;
  for (const poly of [polys.forehead, polys.left_cheek, polys.right_cheek]) for (const p of poly) { x += p.x; y += p.y; n++; }
  return { x: x / n, y: y / n };
}

/** Eye span (outer eye corners) in normalised units scaled by the frame aspect so x and y are comparable. */
export function eyeSpan(lm: ArrayLike<Pt>, aspect: number): number {
  return Math.hypot((lm[EYE_R]!.x - lm[EYE_L]!.x) * aspect, lm[EYE_R]!.y - lm[EYE_L]!.y);
}

/** Face motion: speed of the ROI centroid in eye spans per second (0 for the first frame or a non-positive dt). */
export function faceMotion(prev: Pt | null, cur: Pt, dt: number, span: number, aspect: number): number {
  if (!prev || !(dt > 0) || !(span > 0)) return 0;
  return Math.hypot((cur.x - prev.x) * aspect, cur.y - prev.y) / span / dt;
}

/** Full-range BT.601 YCrCb skin test with the ranges from params. */
export function isSkin(r: number, g: number, b: number, p: Pick<RppgParams, 'skin_cr_min' | 'skin_cr_max' | 'skin_cb_min' | 'skin_cb_max'>): boolean {
  const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
  return cr >= p.skin_cr_min && cr <= p.skin_cr_max && cb >= p.skin_cb_min && cb <= p.skin_cb_max;
}

/** Mean RGB over the mask pixels (mask[i] != 0, one entry per pixel; img is RGBA) that pass the skin filter (if asked). `px`
 *  counts all mask pixels; `skinFrac` the share kept. Null if the mask is empty; if no pixel passes the filter the sample has
 *  rgb [0,0,0] and skinFrac 0. */
export function maskedMean(
  img: ArrayLike<number>, mask: ArrayLike<number>, pixels: number, p: RppgParams, useSkin: boolean,
): FaceRoiSample | null {
  let r = 0, g = 0, b = 0, n = 0, inMask = 0;
  for (let i = 0; i < pixels; i++) {
    if (!mask[i]) continue;
    inMask++;
    const R = img[4 * i]!, G = img[4 * i + 1]!, B = img[4 * i + 2]!;
    if (useSkin && !isSkin(R, G, B, p)) continue;
    r += R; g += G; b += B; n++;
  }
  if (inMask === 0) return null;
  if (n === 0) return { rgb: [0, 0, 0], px: inMask, skinFrac: 0, brightness: 0 };
  return { rgb: [r / n, g / n, b / n], px: inMask, skinFrac: n / inMask, brightness: (r + g + b) / (3 * n) };
}

/** The rectangle (in box coordinates) that a video of videoW x videoH occupies inside a boxW x boxH element with
 *  object-fit: contain (centred, letterboxed). Falls back to the whole box for unknown video size. */
export function contentRect(boxW: number, boxH: number, videoW: number, videoH: number): { x: number; y: number; w: number; h: number } {
  if (!(videoW > 0 && videoH > 0 && boxW > 0 && boxH > 0)) return { x: 0, y: 0, w: boxW, h: boxH };
  const s = Math.min(boxW / videoW, boxH / videoH);
  const w = videoW * s, h = videoH * s;
  return { x: (boxW - w) / 2, y: (boxH - h) / 2, w, h };
}

/** Source rectangle in native video pixels (sx, sy, sw, sh) and the canvas it is drawn to (cw x ch). */
export interface RoiCrop { sx: number; sy: number; sw: number; sh: number; cw: number; ch: number }

/** The crop around the ROI polygons (normalised coordinates) in a videoW x videoH frame, with a 2 px margin, clipped to the frame,
 *  drawn at most `maxPx` px on its longer side (never upscaled). Null if nothing of it is inside the frame. */
export function roiCrop(polys: RoiPolys, videoW: number, videoH: number, maxPx = ROI_CROP_MAX_PX): RoiCrop | null {
  if (!(videoW > 0 && videoH > 0)) return null;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const poly of [polys.forehead, polys.left_cheek, polys.right_cheek]) {
    for (const q of poly) { x0 = Math.min(x0, q.x * videoW); x1 = Math.max(x1, q.x * videoW); y0 = Math.min(y0, q.y * videoH); y1 = Math.max(y1, q.y * videoH); }
  }
  const sx = Math.max(0, Math.floor(x0 - 2)), sy = Math.max(0, Math.floor(y0 - 2));
  const ex = Math.min(videoW, Math.ceil(x1 + 2)), ey = Math.min(videoH, Math.ceil(y1 + 2));
  const sw = ex - sx, sh = ey - sy;
  if (!(sw >= 1 && sh >= 1)) return null;
  const k = Math.min(1, maxPx / Math.max(sw, sh));
  return { sx, sy, sw, sh, cw: Math.max(1, Math.round(sw * k)), ch: Math.max(1, Math.round(sh * k)) };
}

/** Rasterise polygons (canvas px) into a w x h mask (1 = inside), sampling pixel centres; each polygon is filled even-odd and the
 *  polygons are OR-ed. Pure, so the exact production mask is unit-testable without a canvas. */
export function rasterizePolys(polys: Pt[][], w: number, h: number): Uint8Array {
  const mask = new Uint8Array(w * h);
  const xs: number[] = [];
  for (const poly of polys) {
    const n = poly.length;
    if (n < 3) continue;
    for (let y = 0; y < h; y++) {
      const yc = y + 0.5;
      xs.length = 0;
      for (let i = 0; i < n; i++) {
        const a = poly[i]!, b = poly[(i + 1) % n]!;
        if ((a.y <= yc) !== (b.y <= yc)) xs.push(a.x + ((yc - a.y) * (b.x - a.x)) / (b.y - a.y));
      }
      xs.sort((u, v) => u - v);
      for (let j = 0; j + 1 < xs.length; j += 2) {
        const from = Math.max(0, Math.ceil(xs[j]! - 0.5)), to = Math.min(w, Math.ceil(xs[j + 1]! - 0.5));
        for (let x = from; x < to; x++) mask[y * w + x] = 1;
      }
    }
  }
  return mask;
}

export interface RoiMask { crop: RoiCrop; mask: Uint8Array; maskPx: number; refPx: number }

/** The ROI mask on the crop canvas and its size in the units of the min_roi_px gate: native pixels scaled to a frame `refW` wide.
 *  Null if the polygons are entirely outside the frame. */
export function roiMask(polys: RoiPolys, videoW: number, videoH: number, refW: number, maxPx = ROI_CROP_MAX_PX): RoiMask | null {
  const crop = roiCrop(polys, videoW, videoH, maxPx);
  if (!crop) return null;
  const kx = crop.cw / crop.sw, ky = crop.ch / crop.sh;
  const toCanvas = (poly: Pt[]) => poly.map((q) => ({ x: (q.x * videoW - crop.sx) * kx, y: (q.y * videoH - crop.sy) * ky }));
  const mask = rasterizePolys([toCanvas(polys.forehead), toCanvas(polys.left_cheek), toCanvas(polys.right_cheek)], crop.cw, crop.ch);
  let maskPx = 0;
  for (let i = 0; i < mask.length; i++) maskPx += mask[i]!;
  const refPx = (maskPx / (kx * ky)) * (refW / videoW) ** 2;
  return { crop, mask, maskPx, refPx };
}

/** Face width (bounding box of all landmarks, clipped to the frame) as a fraction of the frame width; 0 for no landmarks. */
export function faceWidthFrac(lm: ArrayLike<Pt>): number {
  let x0 = Infinity, x1 = -Infinity;
  for (let i = 0; i < lm.length; i++) { const x = lm[i]!.x; x0 = Math.min(x0, x); x1 = Math.max(x1, x); }
  return lm.length ? Math.max(0, Math.min(1, x1) - Math.max(0, x0)) : 0;
}

/** Offscreen canvas: the face crop of the video -> <= ROI_CROP_MAX_PX canvas, masked mean over the rasterised polygons. */
export class FaceRoiSampler {
  private readonly vc = document.createElement('canvas');
  private readonly vctx = this.vc.getContext('2d', { willReadFrequently: true });

  constructor(private readonly p: RppgParams) {}

  sample(video: HTMLVideoElement, polys: RoiPolys): FaceRoiSample | null {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!this.vctx || vw === 0 || vh === 0) return null;
    const m = roiMask(polys, vw, vh, this.p.roi_ref_width_px);
    if (!m) return null;
    const { crop } = m;
    if (this.vc.width !== crop.cw || this.vc.height !== crop.ch) { this.vc.width = crop.cw; this.vc.height = crop.ch; }
    this.vctx.imageSmoothingQuality = 'high'; // area-average when shrinking, not a 4-tap sample
    this.vctx.drawImage(video, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, crop.cw, crop.ch);
    const s = maskedMean(this.vctx.getImageData(0, 0, crop.cw, crop.ch).data, m.mask, crop.cw * crop.ch, this.p, this.p.skin_filter);
    return s ? { ...s, px: m.refPx, maskPx: s.px } : null;
  }
}
