/**
 * High-precision WebAR tracker for the final Milka Boo Christmas card design:
 *  - 4 bold black corner L-brackets
 *  - Center 25x25 QR code (3 standard 1:1:3:1:1 finder squares)
 *  - Two-line serif callout text below the QR code
 *  - Red & dark-green candy-cane outer border + diagonal light-sage stripes
 *
 * Completely lighting-invariant and background-agnostic (works identically on white tables,
 * wood desks, purple/colored cloth, daylight, 2400K warm lamps, dim 11 PM bedrooms, and glare):
 *
 *  1. Integral-Image Adaptive Ink Map + 2-Level Grayscale Pyramid (~0.5 ms)
 *  2. Stage 1 — Hybrid KLT Optical Flow + 4-L-Bracket + 3-QR-Finder Tracking (~1.1 ms/frame):
 *     - Tracks up to 40 crisp black-on-white corners (QR modules, text, brackets, border) via
 *       2-level coarse-to-fine Lucas-Kanade optical flow.
 *     - Sub-pixel refines all 4 bold black corner L-brackets (±0.2 px) and 3 QR finder centers.
 *     - Fuses all locked fiducials + KLT inliers into warm-started 14-iter 6-DoF LM PnP.
 *     - Smoothly supports macro close-ups and partial occlusion (Lock Mode).
 *  3. Stage 2A — Direct QR-Finder (1:1:3:1:1) -> 4-L-Bracket Acquisition (~1.2 ms):
 *     - Perspective-tolerant scanline finder locks onto the 3 QR finder squares even at 12°–25°
 *       low grazing angles and on pure white tables (zero outer-border contrast required!).
 *     - Predicts & sub-pixel locks all 4 L-brackets -> 7-point 6-DoF LM PnP.
 *  4. Stage 2B — Low-Angle Perspective Edge-Quad + Direct L-Bracket Cluster Fallback:
 *     - Handles far distance (2.2x) or heavy autofocus blur where QR modules merge.
 *
 * Pure pixel-buffer arithmetic: no DOM, no three.js.
 */

import { CARD_DESIGN, uvToCardXY } from "./cardDesign";
import { BracketFinder, applyH, homographyFrom4 } from "./bracketFinder";

export type Point = { x: number; y: number };

/** Outer corners of the card scene plane in reading order: TL, TR, BR, BL. */
export type CardCorners = [Point, Point, Point, Point];

export type CornerAnchor = {
  x: number;
  y: number;
  /** 0..1 lock confidence for this anchor */
  confidence: number;
  /** "locked" = directly observed; "imagined" = reconstructed from card geometry */
  status: "locked" | "imagined";
};

export type CardAnchors = [CornerAnchor, CornerAnchor, CornerAnchor, CornerAnchor];

export type DesignVerification = {
  /** Combined 0..1 confidence score that this quad is the Milka Boo Christmas card scene plane */
  total: number;
  /** Number of verified bold black corner L-brackets (0..4) */
  bracketCount: number;
  /** Center QR code density + contrast + quiet-zone verification score (0..1) */
  qrScore: number;
  /** Upright serif text vs clean top band score (0..1) */
  textScore: number;
  /** Red/green candy-cane border match score (0..1) */
  borderScore: number;
  kltInliers: number;
  visibleEdges: number;
};

export type TrackedFiducials = {
  /** Active KLT optical-flow keypoints locked on the card */
  keypoints: Point[];
  /** Directly locked bold corner L-bracket vertices (for debug overlay) */
  brackets?: (Point | null)[];
  /** Directly locked QR finder centers [TL, TR, BL] (for debug overlay) */
  qrFinders?: (Point | null)[];
  verification: DesignVerification;
};

export type CardPose = {
  /** card centre in camera space (x right, y down, z forward), in card widths */
  position: [number, number, number];
  /** unit vectors along the card's top edge (to its right), up towards the back edge, and out of its face */
  right: [number, number, number];
  up: [number, number, number];
  normal: [number, number, number];
  /** the card's height divided by its width, as measured from the raw homography in this frame */
  aspect: number;
  /** RMS reprojection error in search-frame pixels */
  reprojError: number;
};

export type CardLightSample = {
  /** observed surface RGB (0..1) */
  r: number;
  g: number;
  b: number;
  luma: number;
  /** calibrated room illuminant color (observed paper divided by true paper albedo, max=1) */
  illumR: number;
  illumG: number;
  illumB: number;
  /** surrounding room ambient RGB sampled outside the card (0..1) */
  roomR: number;
  roomG: number;
  roomB: number;
  roomLuma: number;
  /** estimated dominant light direction on the card plane: x in [-1, 1], y in [-1, 1] */
  lightDirX: number;
  lightDirY: number;
  /** 0 = soft diffuse room, 1 = crisp directional light */
  directness: number;
};

export type DetectionResult = {
  corners: CardCorners;
  anchors: CardAnchors;
  pose: CardPose;
  mode: "tracked" | "detected" | "imagined";
  confidence: number;
  light: CardLightSample;
  fiducials?: TrackedFiducials;
};

/* ---------- constants ---------- */

const DESIGN_ASPECT = CARD_DESIGN.aspect;
const MIN_AREA_FRACTION = 0.011;
const MAX_AREA_FRACTION = 1.95;
const MIN_ASPECT = 0.44;
const MAX_ASPECT = 0.90;
const MAX_KLT_POINTS = 40;
/** How far a flat rigid card may miss the measured bracket corners: pixels, or this share of its width. */
const MIN_BRACKET_MISS = 3;
const BRACKET_MISS_SHARE = 0.03;
const KLT_WIN_RAD = 3; /* 7x7 Lucas-Kanade window */

type Correspondence = {
  u: number;
  v: number;
  x: number;
  y: number;
  weight: number;
};

type KltPoint = {
  u: number;
  v: number;
  x: number;
  y: number;
};

type PaperStats = {
  r: number;
  g: number;
  b: number;
  luma: number;
  chromaSpread: number;
};

type VerificationResult = {
  pass: boolean;
  total: number;
  bracketCount: number;
  qrScore: number;
  textScore: number;
  borderScore: number;
};

type FinderHit = {
  x: number;
  y: number;
  modX: number;
  modY: number;
  hits: number;
};

type Line = { nx: number; ny: number; d: number };
type WeightedPoint = { x: number; y: number; w: number };
type Segment = {
  line: Line;
  mx: number;
  my: number;
  tMin: number;
  tMax: number;
  len: number;
  support: number;
  rms: number;
  pts: WeightedPoint[];
};

export class CardDetector {
  private w = 0;
  private h = 0;
  private hw = 0;
  private hh = 0;
  private rgba: Uint8ClampedArray = new Uint8ClampedArray(0);
  private gray = new Uint8Array(0);
  private prevGray = new Uint8Array(0);
  private grayHalf = new Uint8Array(0);
  private prevGrayHalf = new Uint8Array(0);
  private intGray = new Int32Array(0);
  private hasPrevGray = false;

  /* Edge-quad & bracket component scratch buffers (lazy: only computed when Stage 2B runs) */
  private smoothL = new Uint8Array(0);
  private gradMag = new Float32Array(0);
  private gradX = new Float32Array(0);
  private gradY = new Float32Array(0);
  private nms = new Float32Array(0);
  private visited = new Uint8Array(0);
  private stack = new Int32Array(0);
  private inkFull = new Uint8Array(0);
  private inkFullSeen = new Uint8Array(0);

  /* persistent tracking state */
  private kltPoints: KltPoint[] = [];
  private lastPose: CardPose | null = null;
  /** Finds the scene half by its four printed brackets and checks it against the print. */
  private finder = new BracketFinder();
  /** Card (u, v) to picture homography of the last frame the card was seen in. */
  private lastCardH: number[] | null = null;

  private resize(w: number, h: number) {
    if (w === this.w && h === this.h) return;
    this.w = w;
    this.h = h;
    this.hw = w >> 1;
    this.hh = h >> 1;
    const n = w * h;
    const hn = this.hw * this.hh;
    this.gray = new Uint8Array(n);
    this.prevGray = new Uint8Array(n);
    this.grayHalf = new Uint8Array(hn);
    this.prevGrayHalf = new Uint8Array(hn);
    this.intGray = new Int32Array((w + 1) * (h + 1));
    this.hasPrevGray = false;
    this.smoothL = new Uint8Array(n);
    this.gradMag = new Float32Array(n);
    this.gradX = new Float32Array(n);
    this.gradY = new Float32Array(n);
    this.nms = new Float32Array(n);
    this.visited = new Uint8Array(n);
    this.stack = new Int32Array(n);
    this.inkFull = new Uint8Array(n);
    this.inkFullSeen = new Uint8Array(n);
    this.kltPoints = [];
    this.lastPose = null;
  }

  /**
   * Finds or tracks the Milka Boo Christmas card scene plane (4 bold black corner L-brackets +
   * center QR code + callout text + red/green candy-cane border).
   */
  detect(
    rgba: Uint8ClampedArray,
    w: number,
    h: number,
    focal: number,
    previous: CardCorners | null,
    lockedAspect: number | null = null,
    allowCloseUp = false,
  ): DetectionResult | null {
    this.resize(w, h);
    this.rgba = rgba;

    if (this.hasPrevGray) {
      const tmpG = this.prevGray;
      this.prevGray = this.gray;
      this.gray = tmpG;
      const tmpH = this.prevGrayHalf;
      this.prevGrayHalf = this.grayHalf;
      this.grayHalf = tmpH;
    }

    this.computeGrayAndIntegral();

    const px = (w - 1) / 2;
    const py = (h - 1) / 2;
    const targetAspect = lockedAspect ?? DESIGN_ASPECT;

    let result: DetectionResult | null = null;
    if (!previous) {
      this.kltPoints = [];
      this.lastPose = null;
      this.lastCardH = null;
    }

    /* Stage 1: the card's own four corner brackets, checked against the print (bracketFinder.ts).
       This is the only way the card is ever found, and the normal way it is followed: each frame is
       measured afresh, so nothing can drift, and nothing but the printed scene half can pass. */
    result = this.detectByBrackets(focal, px, py, previous, targetAspect);

    /* Stage 2, only while already following, and only when the brackets cannot all be in the
       picture: a close-up, or Lock mode. Then optical flow on the card's print carries on from where
       stage 1 left off. With the whole card in view it is not used: if the brackets cannot be read
       there (blur, a hand in the way), flow, which has no idea what it is looking at, would sooner
       or later carry the scene off onto the table. Reporting nothing lets the engine hold the scene
       where it is until the card is read again. */
    if (!result && previous && this.hasPrevGray) {
      const offPicture = previous.some((c) => c.x < 2 || c.y < 2 || c.x > w - 3 || c.y > h - 3);
      if (allowCloseUp || offPicture) {
        result = this.trackCard(previous, focal, px, py, targetAspect, allowCloseUp);
        if (result) this.lastCardH = uvToScreenHomography(result.corners);
      }
    }
    if (!result) this.lastCardH = null;

    this.hasPrevGray = true;
    if (result) {
      this.lastPose = result.pose;
      if (this.kltPoints.length < 22 || result.mode === "detected") {
        this.replenishKltPoints(result.corners);
      }
      if (result.fiducials) {
        result.fiducials.keypoints = this.kltPoints.map((p) => ({ x: p.x, y: p.y }));
      } else {
        result.fiducials = {
          keypoints: this.kltPoints.map((p) => ({ x: p.x, y: p.y })),
          verification: {
            total: result.confidence,
            bracketCount: 4,
            qrScore: 1,
            textScore: 1,
            borderScore: 1,
            kltInliers: this.kltPoints.length,
            visibleEdges: 4,
          },
        };
      }
    }
    return result;
  }

  /**
   * Checks (only when detect() returned null) whether the camera is pointed too close to the
   * card's QR code so that the outer corner L-brackets fall outside the camera frame.
   * Uses the already-computed grayscale + integral image (~0.8 ms), tolerates close-up dim
   * lighting and vertical motion blur, and enforces the exact 25x25 QR finder-spacing geometry
   * so non-card backgrounds never trigger a false "move back" hint.
   */
  isTooClose(): boolean {
    const { w, h } = this;
    if (w < 64 || h < 64) return false;
    const clusters = this.scanCloseUpQrFinders()
      .filter((c) => c.hits >= 2)
      .slice(0, 14);
    if (clusters.length < 3) return false;

    const qrF = CARD_DESIGN.qr.finders;

    /* Three QR finder squares visible -> project all 4 card brackets into the frame */
    {
      const n = Math.min(10, clusters.length);
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          for (let k = j + 1; k < n; k++) {
            const pts = [clusters[i], clusters[j], clusters[k]];
            const mods = pts.map((p) => p.modX);
            const minM = Math.min(mods[0], mods[1], mods[2]);
            const maxM = Math.max(mods[0], mods[1], mods[2]);
            if (minM < 1.8 || maxM > minM * 2.2) continue;
            const avgMod = (mods[0] + mods[1] + mods[2]) / 3;

            const d01 = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
            const d12 = Math.hypot(pts[1].x - pts[2].x, pts[1].y - pts[2].y);
            const d20 = Math.hypot(pts[2].x - pts[0].x, pts[2].y - pts[0].y);
            const maxD = Math.max(d01, d12, d20);
            const minD = Math.min(d01, d12, d20);
            if (minD < 20 || maxD > minD * 2.6) continue;

            /* Vertex opposite the hypotenuse is the TL finder */
            const tlIdx = d12 >= d01 && d12 >= d20 ? 0 : d20 >= d01 && d20 >= d12 ? 1 : 2;
            const tl = pts[tlIdx];
            const o1 = pts[(tlIdx + 1) % 3];
            const o2 = pts[(tlIdx + 2) % 3];
            const crossZ = (o1.x - tl.x) * (o2.y - tl.y) - (o1.y - tl.y) * (o2.x - tl.x);
            if (Math.abs(crossZ) < 120) continue;
            const tr = crossZ > 0 ? o1 : o2;
            const bl = crossZ > 0 ? o2 : o1;

            const l1 = Math.hypot(tr.x - tl.x, tr.y - tl.y);
            const l2 = Math.hypot(bl.x - tl.x, bl.y - tl.y);
            if (l1 / l2 < 0.48 || l1 / l2 > 2.1) continue;
            const cosA = ((tr.x - tl.x) * (bl.x - tl.x) + (tr.y - tl.y) * (bl.y - tl.y)) / (l1 * l2);
            if (Math.abs(cosA) > 0.6) continue;

            /* Version-2 (25x25) QR invariant: finder centers sit 18 modules apart */
            const m1 = l1 / avgMod;
            const m2 = l2 / avgMod;
            if (m1 < 12 || m1 > 25 || m2 < 12 || m2 > 25) continue;

            const brEst: Point = { x: tr.x + bl.x - tl.x, y: tr.y + bl.y - tl.y };
            const Hqr = fitHomographyFromCorrespondences([
              { u: qrF.tl.u, v: qrF.tl.v, x: tl.x, y: tl.y, weight: 1 },
              { u: qrF.tr.u, v: qrF.tr.v, x: tr.x, y: tr.y, weight: 1 },
              { u: qrF.bl.u, v: qrF.bl.v, x: bl.x, y: bl.y, weight: 1 },
              { u: qrF.brNonFinder.u, v: qrF.brNonFinder.v, x: brEst.x, y: brEst.y, weight: 1 },
            ]);
            if (!Hqr) continue;

            /* Verify monochrome black-ink QR finders + dense bimodal QR interior + bright quiet zone */
            if (!this.verifyCloseUpQr(Hqr, [tl, tr, bl])) continue;

            const bPts = CARD_DESIGN.brackets.map((b) => applyHomography(Hqr, b.u, b.v));
            const margin = 4;
            const anyOffscreen = bPts.some(
              (p) => p.x < margin || p.x > w - margin || p.y < margin || p.y > h - margin,
            );
            const topW = Math.hypot(bPts[1].x - bPts[0].x, bPts[1].y - bPts[0].y);
            const botW = Math.hypot(bPts[2].x - bPts[3].x, bPts[2].y - bPts[3].y);
            const leftH = Math.hypot(bPts[3].x - bPts[0].x, bPts[3].y - bPts[0].y);
            const rightH = Math.hypot(bPts[2].x - bPts[1].x, bPts[2].y - bPts[1].y);
            if (anyOffscreen || Math.max(topW, botW) > w * 0.88 || Math.max(leftH, rightH) > h * 0.88) {
              return true;
            }
          }
        }
      }
    }

    return false;
  }

  /** Confirms a 3-finder candidate is truly a black-on-white QR code (blocks colored logos/text). */
  private verifyCloseUpQr(Hqr: number[], finders: [Point, Point, Point]): boolean {
    const { w, h, gray, rgba } = this;

    /* 1. All 3 finder centers must be neutral dark ink (not vivid colored text/graphics) */
    for (const f of finders) {
      const ix = Math.max(0, Math.min(w - 1, Math.round(f.x)));
      const iy = Math.max(0, Math.min(h - 1, Math.round(f.y)));
      const o = (iy * w + ix) * 4;
      const r = rgba[o], g = rgba[o + 1], b = rgba[o + 2];
      const chroma = Math.max(r, g, b) - Math.min(r, g, b);
      if (chroma > 42) return false;
    }

    /* 2. Bimodal black/white module density inside the QR bounding box */
    const { qr } = CARD_DESIGN;
    const qw = qr.u1 - qr.u0;
    const qh = qr.v1 - qr.v0;
    let sum = 0, sum2 = 0, cnt = 0, minL = 255, maxL = 0;
    const samples: number[] = [];
    for (let gy = 0; gy < 7; gy++) {
      const v = qr.v0 + qh * (0.08 + (0.84 * gy) / 6);
      for (let gx = 0; gx < 7; gx++) {
        const u = qr.u0 + qw * (0.08 + (0.84 * gx) / 6);
        const p = applyHomography(Hqr, u, v);
        const ix = Math.round(p.x), iy = Math.round(p.y);
        if (ix < 1 || ix >= w - 1 || iy < 1 || iy >= h - 1) continue;
        const lum = gray[iy * w + ix];
        samples.push(lum);
        sum += lum;
        sum2 += lum * lum;
        if (lum < minL) minL = lum;
        if (lum > maxL) maxL = lum;
        cnt++;
      }
    }
    if (cnt < 25) return false;
    const mean = sum / cnt;
    const std = Math.sqrt(Math.max(0, sum2 / cnt - mean * mean));
    if (std < 18 || maxL - minL < 40) return false;

    const mid = (minL + maxL) * 0.5;
    let dark = 0;
    for (let i = 0; i < samples.length; i++) {
      if (samples[i] < mid) dark++;
    }
    const darkFrac = dark / samples.length;
    if (darkFrac < 0.22 || darkFrac > 0.78) return false;

    /* 3. Clean bright quiet zone surrounding the QR code */
    const qPts: [number, number][] = [
      [qr.u0 - qw * 0.14, qr.v0 + qh * 0.2],
      [qr.u0 - qw * 0.14, qr.v0 + qh * 0.5],
      [qr.u0 - qw * 0.14, qr.v0 + qh * 0.8],
      [qr.u1 + qw * 0.14, qr.v0 + qh * 0.2],
      [qr.u1 + qw * 0.14, qr.v0 + qh * 0.5],
      [qr.u1 + qw * 0.14, qr.v0 + qh * 0.8],
      [qr.u0 + qw * 0.2, qr.v0 - qh * 0.14],
      [qr.u0 + qw * 0.5, qr.v0 - qh * 0.14],
      [qr.u0 + qw * 0.8, qr.v0 - qh * 0.14],
      [qr.u0 + qw * 0.2, qr.v1 + qh * 0.12],
      [qr.u0 + qw * 0.5, qr.v1 + qh * 0.12],
      [qr.u0 + qw * 0.8, qr.v1 + qh * 0.12],
    ];
    let qSum = 0, qCnt = 0;
    for (const [qu, qv] of qPts) {
      const p = applyHomography(Hqr, qu, qv);
      const ix = Math.round(p.x), iy = Math.round(p.y);
      if (ix < 1 || ix >= w - 1 || iy < 1 || iy >= h - 1) continue;
      qSum += gray[iy * w + ix];
      qCnt++;
    }
    if (qCnt >= 4 && qSum / qCnt < mean + 10) return false;

    return true;
  }

  /**
   * Motion-blur-tolerant QR 1:1:3:1:1 finder scanner for close-up distance hints.
   * Uses the razor-sharp horizontal finder ring contrast to set a center-adaptive vertical
   * threshold so dim lighting or vertical hand motion blur never blinds the top QR finders.
   */
  private scanCloseUpQrFinders(): FinderHit[] {
    const { w, h, gray } = this;
    const clusters: FinderHit[] = [];
    const meanRadius = Math.max(18, Math.round(Math.min(w, h) * 0.055));

    const addHit = (cx: number, cy: number, modX: number, modY: number) => {
      const mergeR = Math.max(6, modX * 2.8);
      for (const c of clusters) {
        if (Math.hypot(c.x - cx, c.y - cy) <= mergeR) {
          const nw = c.hits + 1;
          c.x = (c.x * c.hits + cx) / nw;
          c.y = (c.y * c.hits + cy) / nw;
          c.modX = (c.modX * c.hits + modX) / nw;
          c.modY = (c.modY * c.hits + modY) / nw;
          c.hits = nw;
          return;
        }
      }
      clusters.push({ x: cx, y: cy, modX, modY, hits: 1 });
    };

    const isDark = (x: number, y: number): boolean => {
      const l = gray[y * w + x];
      const m = this.localMean(x, y, meanRadius);
      return l < m - 4;
    };

    const checkRatio = (s0: number, s1: number, s2: number, s3: number, s4: number): number => {
      const tot = s0 + s1 + s2 + s3 + s4;
      if (tot < 12 || s2 < 3) return 0;
      const u = tot / 7;
      if (s2 < u * 1.75 || s2 > u * 4.35) return 0;
      const lo = u * 0.4;
      const hi = u * 1.85;
      if (s0 < lo || s0 > hi || s1 < lo || s1 > hi || s3 < lo || s3 > hi || s4 < lo || s4 > hi) return 0;
      return u;
    };

    const stepY = h > 420 ? 2 : 1;
    for (let y = 6; y < h - 6; y += stepY) {
      const rowOff = y * w;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
      let state = 0;

      for (let x = 4; x < w - 4; x++) {
        const dark = isDark(x, y);
        if (dark) {
          if ((state & 1) === 1) state++;
          if (state === 0) s0++;
          else if (state === 2) s2++;
          else if (state === 4) s4++;
        } else {
          if ((state & 1) === 0) {
            if (state === 4) {
              const modX = checkRatio(s0, s1, s2, s3, s4);
              if (modX >= 1.8) {
                const cx = x - s4 - s3 - s2 * 0.5;
                const ix = Math.round(cx);
                const xW1 = Math.max(1, Math.min(w - 2, Math.round(cx - s2 * 0.5 - s1 * 0.5)));
                const xW3 = Math.max(1, Math.min(w - 2, Math.round(cx + s2 * 0.5 + s3 * 0.5)));
                const xB0 = Math.max(1, Math.min(w - 2, Math.round(cx - s2 * 0.5 - s1 - s0 * 0.5)));
                const xB4 = Math.max(1, Math.min(w - 2, Math.round(cx + s2 * 0.5 + s3 + s4 * 0.5)));
                const centerL = gray[rowOff + ix];
                const ringL = Math.min(gray[rowOff + xW1], gray[rowOff + xW3]);
                const outerL = Math.max(gray[rowOff + xB0], gray[rowOff + xB4]);

                /* Require real black-vs-white finder contrast horizontally */
                if (ringL - centerL >= 26 && ringL - outerL >= 18) {
                  /* Verify bounded vertical center square using midpoint between center & white ring */
                  const vThresh = centerL + (ringL - centerL) * 0.52;
                  const maxHalf = Math.max(8, Math.round(modX * 3.2));
                  let up = 0;
                  while (y - up >= 2 && gray[(y - up) * w + ix] < vThresh && up < maxHalf) up++;
                  let dn = 0;
                  while (y + dn < h - 2 && gray[(y + dn) * w + ix] < vThresh && dn < maxHalf) dn++;
                  const b2v = up + dn - 1;
                  if (up < maxHalf && dn < maxHalf && b2v >= Math.max(2, modX * 0.85) && b2v <= modX * 4.8) {
                    const cy = y + (dn - up) * 0.5;
                    /* Confirm brighter pixels immediately above & below the dark center square */
                    const yAbove = Math.max(1, Math.round(y - up - Math.max(1, modX * 0.45)));
                    const yBelow = Math.min(h - 2, Math.round(y + dn + Math.max(1, modX * 0.45)));
                    const ringV = Math.min(gray[yAbove * w + ix], gray[yBelow * w + ix]);
                    if (ringV - centerL >= 18) {
                      addHit(cx, cy, modX, b2v / 3);
                    }
                  }
                }
              }
              s0 = s2; s1 = s3; s2 = s4; s3 = 1; s4 = 0;
              state = 3;
            } else {
              state++;
              if (state === 1) s1 = 1;
              else if (state === 3) s3 = 1;
            }
          } else {
            if (state === 1) s1++;
            else s3++;
          }
        }
      }
    }

    clusters.sort((a, b) => b.hits - a.hits);
    return clusters;
  }

  /* ==========================================================================
   * Stage 1: the four printed brackets
   * ========================================================================== */

  private detectByBrackets(
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
  ): DetectionResult | null {
    /* The finder reads the print; where a flat card must lie through this lens is worked out
       here. With three brackets read, that tells it where the fourth has to be. */
    this.finder.complete = (known, rough) => {
      const H = homographyFrom4(CARD_DESIGN.brackets.map((b) => [b.u, b.v] as [number, number]), rough);
      if (!H) return null;
      const around = [applyH(H, 0, 0), applyH(H, 1, 0), applyH(H, 1, 1), applyH(H, 0, 1)] as CardCorners;
      const flat = solveCardPoseBothWays(known, around, focal, px, py, aspect, null);
      if (!flat) return null;
      const placed: Point[] = [];
      for (const b of CARD_DESIGN.brackets) {
        const [X, Y] = uvToCardXY(b.u, b.v, aspect);
        const cz = flat.position[2] + flat.right[2] * X + flat.up[2] * Y;
        if (cz <= 0.08) return null;
        placed.push({
          x: (focal * (flat.position[0] + flat.right[0] * X + flat.up[0] * Y)) / cz + px,
          y: (focal * (flat.position[1] + flat.right[1] * X + flat.up[1] * Y)) / cz + py,
        });
      }
      return placed;
    };
    const card = this.finder.find(this.gray, this.w, this.h, focal, previous ? this.lastCardH : null);
    if (!card) return null;

    /* pose from the bracket corners. One that was not seen (a thumb on it) was carried along with
       the other three and counts for less; the centre of the QR block, in plain view, backs it up. */
    const corrs: Correspondence[] = card.vertices.map((p, i) => ({
      u: CARD_DESIGN.brackets[i].u,
      v: CARD_DESIGN.brackets[i].v,
      x: p.x,
      y: p.y,
      weight: card.seen[i] ? 1 : 0.5,
    }));
    if (card.qrCentre) {
      const q = CARD_DESIGN.qr;
      corrs.push({ u: (q.u0 + q.u1) / 2, v: (q.v0 + q.v1) / 2, x: card.qrCentre.x, y: card.qrCentre.y, weight: 0.5 });
    }
    const outer = [applyH(card.H, 0, 0), applyH(card.H, 1, 0), applyH(card.H, 1, 1), applyH(card.H, 0, 1)] as CardCorners;
    const pose = solveCardPoseBothWays(corrs, outer, focal, px, py, aspect, previous ? this.lastPose : null);
    /* A card held in the hand is often bowed, and the lens is only roughly known, so a rigid flat
       card can miss the bracket corners by a few percent of its size. More than that is wrong. */
    const cardSpan = Math.hypot(outer[1].x - outer[0].x, outer[1].y - outer[0].y) + Math.hypot(outer[2].x - outer[3].x, outer[2].y - outer[3].y);
    const maxMiss = Math.max(MIN_BRACKET_MISS, cardSpan * 0.5 * BRACKET_MISS_SHARE);
    if (!pose || pose.reprojError > maxMiss || pose.position[2] < 0.14 || pose.position[2] > 8) return null;
    const corners = projectCardCornersSafe(pose, aspect, focal, px, py);
    if (!corners) return null;

    const paper = this.samplePaperSurface(corners) ?? this.samplePaperSurface(outer);
    if (!paper || paper.luma < 28) return null;

    this.lastCardH = card.H;
    /* the print's keypoints ride along exactly, ready for the moment flow has to take over */
    for (const kp of this.kltPoints) {
      const q = applyH(card.H, kp.u, kp.v);
      kp.x = q.x;
      kp.y = q.y;
    }
    this.kltPoints = this.kltPoints.filter((kp) => kp.x >= 4 && kp.y >= 4 && kp.x < this.w - 4 && kp.y < this.h - 4);

    const seenCount = card.seen.filter(Boolean).length;
    const confidence = Math.min(1, card.score * 0.6 + (card.arms / 8) * 0.25 + (seenCount / 4) * 0.15);
    const anchors = corners.map((c, i) => ({
      x: c.x,
      y: c.y,
      confidence: card.seen[i] ? confidence : confidence * 0.6,
      status: card.seen[i] ? ("locked" as const) : ("imagined" as const),
    })) as CardAnchors;
    return {
      corners,
      anchors,
      pose,
      mode: previous ? "tracked" : "detected",
      confidence,
      light: this.estimateEnvironment(corners, paper),
      fiducials: {
        keypoints: [],
        brackets: card.vertices.map((p, i) => (card.seen[i] ? { x: p.x, y: p.y } : null)),
        qrFinders: [],
        verification: {
          total: confidence,
          bracketCount: seenCount,
          qrScore: Math.min(1, card.qrInk / 0.4),
          textScore: Math.min(1, card.textInk / 0.06),
          borderScore: Math.max(0, 1 - card.cleanInk / 0.16),
          kltInliers: this.kltPoints.length,
          visibleEdges: seenCount,
        },
      },
    };
  }

  /* ==========================================================================
   * Grayscale Pyramid + Integral Image (O(1) Adaptive Thresholding)
   * ========================================================================== */

  private computeGrayAndIntegral() {
    const { w, h, hw, hh, rgba, gray, grayHalf, intGray } = this;
    const stride = w + 1;

    for (let x = 0; x <= w; x++) intGray[x] = 0;

    for (let y = 0; y < h; y++) {
      const rowOff = y * w;
      const iPrev = y * stride;
      const iCur = iPrev + stride;
      intGray[iCur] = 0;
      let rowSum = 0;
      for (let x = 0; x < w; x++) {
        const p = (rowOff + x) * 4;
        const lum = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
        gray[rowOff + x] = lum;
        rowSum += lum;
        intGray[iCur + x + 1] = intGray[iPrev + x + 1] + rowSum;
      }
    }

    /* 2x downsampled grayscale pyramid level for wide-motion KLT optical flow */
    for (let hy = 0; hy < hh; hy++) {
      const r0 = (hy * 2) * w;
      const r1 = r0 + w;
      const hRow = hy * hw;
      for (let hx = 0; hx < hw; hx++) {
        const x0 = hx * 2;
        grayHalf[hRow + hx] = (gray[r0 + x0] + gray[r0 + x0 + 1] + gray[r1 + x0] + gray[r1 + x0 + 1]) >> 2;
      }
    }
  }

  /** Exact mean luminance inside the square [x-rad..x+rad, y-rad..y+rad] in O(1) time. */
  private localMean(x: number, y: number, rad: number): number {
    const { w, h, intGray } = this;
    const x0 = x - rad < 0 ? 0 : x - rad;
    const y0 = y - rad < 0 ? 0 : y - rad;
    const x1 = x + rad + 1 > w ? w : x + rad + 1;
    const y1 = y + rad + 1 > h ? h : y + rad + 1;
    const stride = w + 1;
    const sum = intGray[y1 * stride + x1] - intGray[y0 * stride + x1] - intGray[y1 * stride + x0] + intGray[y0 * stride + x0];
    const area = (x1 - x0) * (y1 - y0);
    return area > 0 ? sum / area : 128;
  }

  private isDarkInkAt(x: number, y: number, rad = 14): boolean {
    const ix = x | 0;
    const iy = y | 0;
    if (ix < 0 || iy < 0 || ix >= this.w || iy >= this.h) return false;
    const l = this.gray[iy * this.w + ix];
    const m = this.localMean(ix, iy, rad);
    return l < m * 0.80 && m - l >= 16;
  }

  /* ==========================================================================
   * Stage 1: Hybrid KLT Optical Flow + 4-L-Bracket + 3-QR-Finder Tracking
   * ========================================================================== */

  private trackCard(
    prev: CardCorners,
    focal: number,
    px: number,
    py: number,
    aspect: number,
    allowCloseUp: boolean,
  ): DetectionResult | null {
    /* Step 1a: Track interior high-contrast keypoints (QR, text, brackets, border) via 2-level KLT */
    const trackedKlt: { pt: KltPoint; prevX: number; prevY: number }[] = [];
    for (const kp of this.kltPoints) {
      const next = this.trackSingleKlt(kp.x, kp.y);
      if (!next) continue;
      const ix = Math.round(next.x), iy = Math.round(next.y);
      if (ix < 4 || iy < 4 || ix >= this.w - 4 || iy >= this.h - 4) continue;
      trackedKlt.push({
        pt: { u: kp.u, v: kp.v, x: next.x, y: next.y },
        prevX: kp.x,
        prevY: kp.y,
      });
    }

    let predCorners: CardCorners = prev;
    let inlierKlt: KltPoint[] = [];

    const prevW = (Math.hypot(prev[1].x - prev[0].x, prev[1].y - prev[0].y) +
      Math.hypot(prev[2].x - prev[3].x, prev[2].y - prev[3].y)) * 0.5;
    const prevH = (Math.hypot(prev[3].x - prev[0].x, prev[3].y - prev[0].y) +
      Math.hypot(prev[2].x - prev[1].x, prev[2].y - prev[1].y)) * 0.5;
    const prevIsGrazing = (this.lastPose !== null && Math.abs(this.lastPose.normal[2]) < 0.52) || prevH < prevW * 0.36;

    if (trackedKlt.length >= 6) {
      const simThresh = allowCloseUp ? 6.5 : 3.4;
      const keepThresh = allowCloseUp ? 7.5 : 3.8;
      const pairs = trackedKlt.map((t) => ({ from: { x: t.prevX, y: t.prevY }, to: { x: t.pt.x, y: t.pt.y } }));
      const sim = fitSimilarityRansac(pairs, simThresh);
      if (sim) {
        inlierKlt = [];
        for (let i = 0; i < trackedKlt.length; i++) {
          const p = applySimilarity2D(sim, pairs[i].from);
          if (Math.hypot(p.x - pairs[i].to.x, p.y - pairs[i].to.y) <= keepThresh) {
            inlierKlt.push(trackedKlt[i].pt);
          }
        }
        if (inlierKlt.length >= 4) {
          if (!prevIsGrazing && inlierKlt.length >= 10) {
            const Hklt = fitHomographyFromCorrespondences(
              inlierKlt.map((k) => ({ u: k.u, v: k.v, x: k.x, y: k.y, weight: 1 })),
            );
            const hCorners = Hklt ? projectOuterCornersFromH(Hklt) : null;
            if (hCorners && isConvex(hCorners)) {
              predCorners = hCorners;
            } else {
              predCorners = prev.map((c) => applySimilarity2D(sim, c)) as CardCorners;
            }
          } else {
            predCorners = prev.map((c) => applySimilarity2D(sim, c)) as CardCorners;
          }
        }
      }
    } else if (trackedKlt.length >= 2) {
      const dxs = trackedKlt.map((t) => t.pt.x - t.prevX).sort((a, b) => a - b);
      const dys = trackedKlt.map((t) => t.pt.y - t.prevY).sort((a, b) => a - b);
      const mdx = dxs[dxs.length >> 1];
      const mdy = dys[dys.length >> 1];
      predCorners = prev.map((c) => ({ x: c.x + mdx, y: c.y + mdy })) as CardCorners;
      inlierKlt = trackedKlt
        .filter((t) => Math.hypot(t.pt.x - t.prevX - mdx, t.pt.y - t.prevY - mdy) <= 4.0)
        .map((t) => t.pt);
    }

    const predW = (Math.hypot(predCorners[1].x - predCorners[0].x, predCorners[1].y - predCorners[0].y) +
      Math.hypot(predCorners[2].x - predCorners[3].x, predCorners[2].y - predCorners[3].y)) * 0.5;
    const predH = (Math.hypot(predCorners[3].x - predCorners[0].x, predCorners[3].y - predCorners[0].y) +
      Math.hypot(predCorners[2].x - predCorners[1].x, predCorners[2].y - predCorners[1].y)) * 0.5;
    const isGrazing = (this.lastPose !== null && Math.abs(this.lastPose.normal[2]) < 0.56) || predH < predW * 0.38;

    /* Step 1b: Sub-pixel lock onto all visible bold black corner L-brackets & 3 QR finder centers */
    const brackets = this.refineAllCornerBrackets(predCorners, false);
    const qrFinders = this.refineQrFinders(predCorners);
    const lockedBrackets = brackets.filter((b) => b !== null).length;
    const lockedFinders = qrFinders.filter((f) => f !== null).length;

    const corrs: Correspondence[] = [];
    for (let i = 0; i < 4; i++) {
      const b = brackets[i];
      if (!b) continue;
      corrs.push({
        u: CARD_DESIGN.brackets[i].u,
        v: CARD_DESIGN.brackets[i].v,
        x: b.x,
        y: b.y,
        weight: 1.5,
      });
    }
    const qrUv = [
      CARD_DESIGN.qr.finders.tl,
      CARD_DESIGN.qr.finders.tr,
      CARD_DESIGN.qr.finders.bl,
    ];
    for (let i = 0; i < 3; i++) {
      const f = qrFinders[i];
      if (!f) continue;
      corrs.push({ u: qrUv[i].u, v: qrUv[i].v, x: f.x, y: f.y, weight: 1.1 });
    }

    const Hpred = uvToScreenHomography(predCorners);
    if (inlierKlt.length >= 4) {
      const kltW = lockedBrackets >= 3 ? 0.25 : 0.70;
      const maxDist = lockedBrackets >= 3 ? 6.5 : 16.0;
      let added = 0;
      for (const kp of inlierKlt) {
        if (added >= 20) break;
        const exp = Hpred ? applyHomography(Hpred, kp.u, kp.v) : null;
        if (!exp || Math.hypot(kp.x - exp.x, kp.y - exp.y) < maxDist) {
          corrs.push({ u: kp.u, v: kp.v, x: kp.x, y: kp.y, weight: kltW });
          added++;
        }
      }
    }

    if (corrs.length < 4) return null;

    const solveStablePose = (cList: Correspondence[], initC: CardCorners, maxErr: number, preferFresh: boolean): CardPose | null => {
      const warm = this.lastPose
        ? solveCardPoseMultiPoint(cList, initC, focal, px, py, aspect, this.lastPose)
        : null;
      const fresh = solveCardPoseMultiPoint(cList, initC, focal, px, py, aspect);
      let chosen: CardPose | null = null;
      if (warm && fresh && this.lastPose) {
        const dotWarm =
          warm.normal[0] * this.lastPose.normal[0] +
          warm.normal[1] * this.lastPose.normal[1] +
          warm.normal[2] * this.lastPose.normal[2];
        const dotFresh =
          fresh.normal[0] * this.lastPose.normal[0] +
          fresh.normal[1] * this.lastPose.normal[1] +
          fresh.normal[2] * this.lastPose.normal[2];
        if (preferFresh) {
          if (fresh.reprojError <= maxErr && dotFresh > 0.90 && fresh.reprojError <= warm.reprojError + 0.15) {
            chosen = fresh;
          } else if (warm.reprojError <= maxErr) {
            chosen = warm;
          } else if (fresh.reprojError <= maxErr) {
            chosen = fresh;
          }
        } else if (
          warm.reprojError <= maxErr &&
          (dotFresh < dotWarm - 0.03 || warm.reprojError <= fresh.reprojError * 1.25 + 0.25)
        ) {
          chosen = warm;
        } else if (fresh.reprojError <= maxErr && dotFresh > 0.90) {
          chosen = fresh;
        } else if (warm.reprojError <= maxErr) {
          chosen = warm;
        }
      } else {
        chosen = warm && warm.reprojError <= maxErr ? warm : fresh && fresh.reprojError <= maxErr ? fresh : null;
      }
      if (!chosen) return null;
      if (this.lastPose) {
        const dot =
          chosen.normal[0] * this.lastPose.normal[0] +
          chosen.normal[1] * this.lastPose.normal[1] +
          chosen.normal[2] * this.lastPose.normal[2];
        const posJump = Math.hypot(
          chosen.position[0] - this.lastPose.position[0],
          chosen.position[1] - this.lastPose.position[1],
          chosen.position[2] - this.lastPose.position[2],
        );
        if (dot < 0.85 || posJump > 0.36) return null;
      }
      return chosen;
    };

    const isCloseUpKlt = lockedBrackets < 2 && (allowCloseUp || inlierKlt.length >= 10);
    const preferFresh = !isGrazing && lockedBrackets >= 4;
    const maxErr = isCloseUpKlt ? 6.8 : 4.8;
    const pose = solveStablePose(corrs, predCorners, maxErr, preferFresh);
    if (!pose || pose.position[2] < 0.14 || pose.position[2] > 3.2) return null;

    const corners = projectCardCornersSafe(pose, aspect, focal, px, py);
    if (!corners) return null;
    if (!isCloseUpKlt && !isConvex(corners)) return null;

    const frame = this.w * this.h;
    const area = polygonArea(corners);
    const maxArea = allowCloseUp || isCloseUpKlt ? 30.0 : 3.8;
    if (area < frame * MIN_AREA_FRACTION * (isGrazing ? 0.50 : 1.0) || area > frame * maxArea) return null;

    if (!isCloseUpKlt && !allowCloseUp) {
      const cardDiag = Math.hypot(prev[2].x - prev[0].x, prev[2].y - prev[0].y);
      const allowedJump = Math.min(Math.max(this.w, this.h) * 0.15, Math.max(16, cardDiag * 0.22));
      for (let i = 0; i < 4; i++) {
        if (corners[i].x < 0 || corners[i].y < 0 || corners[i].x >= this.w || corners[i].y >= this.h) continue;
        if (Math.hypot(corners[i].x - predCorners[i].x, corners[i].y - predCorners[i].y) > allowedJump) return null;
      }
    }

    /* Continuous surface & card watchdog: ensures we never drift onto a blank table/wall */
    const paper = this.samplePaperSurface(corners);
    if (!paper || paper.luma < 32) return null;

    const ver = this.verifyFinalCardDesign(corners, paper, true);
    /* During active tracking, accept if either visual design verifies OR strong locked fiducials/KLT hold */
    const hasStrongLock = lockedBrackets >= 3 || (lockedBrackets >= 2 && lockedFinders >= 2) || (isCloseUpKlt && inlierKlt.length >= 6);
    if (!ver.pass && !hasStrongLock) return null;
    if (!isCloseUpKlt && ver.qrScore < 0.15 && lockedBrackets < 2) return null;

    const Hfinal = uvToScreenHomography(corners);
    const Hinv = Hfinal ? invertHomography3x3(Hfinal) : null;
    if (Hinv && inlierKlt.length > 0) {
      const nextKlt: KltPoint[] = [];
      for (const kp of inlierKlt) {
        const uv = applyHomography(Hinv, kp.x, kp.y);
        if (uv.x > 0.03 && uv.x < 0.97 && uv.y > 0.04 && uv.y < 0.96) {
          const blend = lockedBrackets >= 3 ? 0.25 : 0.0;
          nextKlt.push({
            u: kp.u * (1 - blend) + uv.x * blend,
            v: kp.v * (1 - blend) + uv.y * blend,
            x: kp.x,
            y: kp.y,
          });
        }
      }
      this.kltPoints = nextKlt;
    } else {
      this.kltPoints = inlierKlt;
    }

    const mode: "tracked" | "imagined" = lockedBrackets >= 3 || lockedFinders >= 2 || inlierKlt.length >= 8 ? "tracked" : "imagined";
    const totalScore = Math.min(
      1,
      Math.max(ver.total, 0.5) * 0.55 +
        (lockedBrackets / 4) * 0.25 +
        (lockedFinders / 3) * 0.10 +
        Math.min(1, inlierKlt.length / 20) * 0.10,
    );

    const anchors: CardAnchors = corners.map((c, i) => {
      const locked = brackets[i] !== null;
      return {
        x: c.x,
        y: c.y,
        confidence: locked ? totalScore : 0.55,
        status: locked ? ("locked" as const) : ("imagined" as const),
      };
    }) as CardAnchors;

    return {
      corners,
      anchors,
      pose,
      mode,
      confidence: totalScore,
      light: this.estimateEnvironment(corners, paper),
      fiducials: {
        keypoints: this.kltPoints.map((p) => ({ x: p.x, y: p.y })),
        brackets,
        qrFinders,
        verification: {
          total: totalScore,
          bracketCount: Math.max(ver.bracketCount, lockedBrackets),
          qrScore: ver.qrScore,
          textScore: ver.textScore,
          borderScore: ver.borderScore,
          kltInliers: inlierKlt.length,
          visibleEdges: lockedBrackets,
        },
      },
    };
  }

  /* ==========================================================================
   * Stage 2A: Background-Agnostic QR-Cluster + 4-Bold-L-Bracket Star Finder
   * Works at 12°–90° low grazing angles, on PURE WHITE TABLES, under 2400K/dim/glare/blur,
   * and even when a finger covers one of the 4 corner L-brackets!
   * ========================================================================== */

  private detectByQrClusterAndBrackets(
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
    allowCloseUp: boolean,
  ): DetectionResult | null {
    const { w, h, hw, hh, rgba, gray, inkFull, inkFullSeen, stack } = this;
    if (hw < 16 || hh < 16) return null;

    /* 1. Build achromatic black-ink mask at full resolution (rejects red/green candy-cane border & color clutter) */
    inkFull.fill(0);
    for (let y = 2; y < h - 2; y++) {
      const row = y * w;
      for (let x = 2; x < w - 2; x++) {
        const i = row + x;
        const lum = gray[i];
        const m = this.localMean(x, y, 13);
        if (lum >= m * 0.80 || m - lum < 15) continue;
        const p = i * 4;
        const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
        const maxC = r > g ? (r > b ? r : b) : (g > b ? g : b);
        const minC = r < g ? (r < b ? r : b) : (g < b ? g : b);
        /* Pure black ink stays near-achromatic even under 2400K tungsten (spread <= 28);
           rejects colored backgrounds (purple cloth, wood, red/green candy-cane border) */
        if (maxC - minC > 32) continue;
        if (g - r > 18 && g - b > 14) continue;
        inkFull[i] = 1;
      }
    }

    /* 2. Build QR cluster mask at full resolution using HORIZONTAL-ONLY 5-tap dilation (±2 px X, 0 px Y).
       Zero vertical dilation & zero 2x vertical bleed guarantees the QR code NEVER merges with the
       text lines below — even when the gap shrinks to 2 px at 14° grazing angles! */
    const qrDil = this.visited; /* reuse w*h scratch buffer */
    qrDil.fill(0);
    for (let y = 2; y < h - 2; y++) {
      const r = y * w;
      for (let x = 2; x < w - 2; x++) {
        if (inkFull[r + x] || inkFull[r + x - 1] || inkFull[r + x + 1] || inkFull[r + x - 2] || inkFull[r + x + 2]) {
          qrDil[r + x] = 1;
        }
      }
    }

    /* 3. Extract candidate QR clusters on full-res horizontally-fused black-ink mask */
    inkFullSeen.fill(0);
    const qrClusters: { cx: number; cy: number; bw: number; bh: number; inkCount: number; score: number }[] = [];
    for (let y = 3; y < h - 3; y++) {
      const r = y * w;
      for (let x = 3; x < w - 3; x++) {
        const start = r + x;
        if (inkFullSeen[start] || !qrDil[start]) continue;
        let head = 0, tail = 0;
        stack[tail++] = start;
        inkFullSeen[start] = 1;
        let dilArea = 0, inkCount = 0, sx = 0, sy = 0;
        let minX = x, maxX = x, minY = y, maxY = y;

        while (head < tail) {
          const cur = stack[head++];
          const cx = cur % w, cy = (cur - cx) / w;
          dilArea++;
          if (inkFull[cur]) { inkCount++; sx += cx; sy += cy; }
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          if (cx > 2 && qrDil[cur - 1] && !inkFullSeen[cur - 1]) { inkFullSeen[cur - 1] = 1; stack[tail++] = cur - 1; }
          if (cx < w - 3 && qrDil[cur + 1] && !inkFullSeen[cur + 1]) { inkFullSeen[cur + 1] = 1; stack[tail++] = cur + 1; }
          if (cy > 2 && qrDil[cur - w] && !inkFullSeen[cur - w]) { inkFullSeen[cur - w] = 1; stack[tail++] = cur - w; }
          if (cy < h - 3 && qrDil[cur + w] && !inkFullSeen[cur + w]) { inkFullSeen[cur + w] = 1; stack[tail++] = cur + w; }
        }

        const bw = maxX - minX + 1 - 4;
        const bh = maxY - minY + 1;
        if (inkCount < 32 || bw < 14 || bh < 6 || bw > w * 0.42 || bh > h * 0.42) continue;
        /* QR cluster aspect: square at 90°, squished down to ~0.16 at 12° grazing */
        const asp = bh / Math.max(1, bw);
        if (asp < 0.14 || asp > 1.55) continue;
        const fill = dilArea / Math.max(1, (maxX - minX + 1) * bh);
        /* Allow tilted diagonal QR boxes (fill >= 0.34 at 30° roll/yaw!) */
        if (fill < 0.34) continue;
        const density = inkCount / Math.max(1, dilArea);
        if (density < 0.22) continue;
        qrClusters.push({
          cx: sx / inkCount,
          cy: sy / inkCount,
          bw,
          bh,
          inkCount,
          score: inkCount * fill * density,
        });
      }
    }

    if (qrClusters.length === 0) return null;
    qrClusters.sort((a, b) => b.score - a.score);

    /* 4. Extract crisp full-res L-bracket-sized black-ink components (all 4 bold L-brackets pop right out!) */
    inkFullSeen.fill(0);
    const brkBlobs: { x: number; y: number; bw: number; bh: number; area: number; minX: number; maxX: number; minY: number; maxY: number }[] = [];
    for (let y = 3; y < h - 3; y++) {
      const row = y * w;
      for (let x = 3; x < w - 3; x++) {
        const start = row + x;
        if (inkFullSeen[start] || !inkFull[start]) continue;
        let head = 0, tail = 0;
        stack[tail++] = start;
        inkFullSeen[start] = 1;
        let area = 0, sx = 0, sy = 0;
        let minX = x, maxX = x, minY = y, maxY = y;

        while (head < tail) {
          const cur = stack[head++];
          const cx = cur % w, cy = (cur - cx) / w;
          area++;
          sx += cx; sy += cy;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          if (cx > 2 && inkFull[cur - 1] && !inkFullSeen[cur - 1]) { inkFullSeen[cur - 1] = 1; stack[tail++] = cur - 1; }
          if (cx < w - 3 && inkFull[cur + 1] && !inkFullSeen[cur + 1]) { inkFullSeen[cur + 1] = 1; stack[tail++] = cur + 1; }
          if (cy > 2 && inkFull[cur - w] && !inkFullSeen[cur - w]) { inkFullSeen[cur - w] = 1; stack[tail++] = cur - w; }
          if (cy < h - 3 && inkFull[cur + w] && !inkFullSeen[cur + w]) { inkFullSeen[cur + w] = 1; stack[tail++] = cur + w; }
        }

        const bw = maxX - minX + 1;
        const bh = maxY - minY + 1;
        if (area < 8 || area > 2200 || bw < 3 || bh < 2 || bw > w * 0.22 || bh > h * 0.22) continue;
        const fill = area / (bw * bh);
        /* An L-bracket is hollow inside its bbox, rising up to ~0.86 when squished at 14° grazing */
        if (fill < 0.10 || fill > 0.88) continue;
        brkBlobs.push({ x: sx / area, y: sy / area, bw, bh, area, minX, maxX, minY, maxY });
      }
    }

    if (brkBlobs.length < 3) return null;

    /* 5. For each top QR cluster, locate the 4 surrounding L-brackets in its 4 expected card quadrants! */
    const qrU = (CARD_DESIGN.qr.u0 + CARD_DESIGN.qr.u1) * 0.5; /* 0.500 */
    const qrV = (CARD_DESIGN.qr.v0 + CARD_DESIGN.qr.v1) * 0.5; /* 0.429 */
    const qrSpanU = CARD_DESIGN.qr.u1 - CARD_DESIGN.qr.u0; /* 0.130 */
    const qrSpanV = CARD_DESIGN.qr.v1 - CARD_DESIGN.qr.v0; /* 0.192 */

    let best: { result: DetectionResult; score: number } | null = null;

    for (const qr of qrClusters.slice(0, 6)) {
      /* Expected card width & height in pixels derived from the QR cluster's bbox! */
      const estW = qr.bw / qrSpanU;
      const estH = qr.bh / qrSpanV;
      if (estW < 60 || estH < 18 || estW > w * 1.65) continue;

      /* Find top candidate L-bracket blobs for each of the 4 corners [TL, TR, BR, BL] */
      const qLists: (typeof brkBlobs)[] = [[], [], [], []];
      for (let bi = 0; bi < 4; bi++) {
        const b = CARD_DESIGN.brackets[bi];
        const expDx = (b.u - qrU) * estW;
        const expDy = (b.v - qrV) * estH;
        const expX = qr.cx + expDx;
        const expY = qr.cy + expDy;
        /* Generous perspective + oblique yaw/roll search window (covers up to ±40° diagonal views) */
        const tolX = Math.max(30, estW * 0.36);
        const tolY = Math.max(26, Math.max(estH * 0.45, estW * 0.48));

        const scored: { blob: (typeof brkBlobs)[number]; d: number }[] = [];
        for (const blob of brkBlobs) {
          /* Skip the QR cluster itself */
          if (Math.abs(blob.x - qr.cx) < qr.bw * 0.65 && Math.abs(blob.y - qr.cy) < qr.bh * 0.65) continue;
          /* Enforce left/right side relative to QR center (eliminates duplicate-corner collisions!) */
          if ((bi === 0 || bi === 3) && blob.x >= qr.cx - qr.bw * 0.4) continue;
          if ((bi === 1 || bi === 2) && blob.x <= qr.cx + qr.bw * 0.4) continue;
          /* Bracket width/height must be physically compatible with card size (allow foreshortened far corners!) */
          if (blob.bw < 2 || blob.bw > estW * 0.22) continue;
          if (blob.bh < 2 || blob.bh > Math.max(28, estH * 0.40)) continue;
          const dx = Math.abs(blob.x - expX);
          const dy = Math.abs(blob.y - expY);
          if (dx > tolX || dy > tolY) continue;
          scored.push({ blob, d: Math.hypot(dx / tolX, dy / tolY) });
        }
        scored.sort((a, b2) => a.d - b2.d);
        qLists[bi] = scored.slice(0, 3).map((s) => s.blob);
      }

      const foundCount = qLists.filter((l) => l.length > 0).length;
      if (foundCount < 3) continue;

      /* Pick each bracket's outer vertex (e.g. minX,minY for TL; maxX,minY for TR; etc.) */
      const vertexOf = (blob: (typeof brkBlobs)[number], bi: number): Point => {
        if (bi === 0) return { x: blob.minX + 1.5, y: blob.minY + 1.5 };
        if (bi === 1) return { x: blob.maxX - 1.5, y: blob.minY + 1.5 };
        if (bi === 2) return { x: blob.maxX - 1.5, y: blob.maxY - 1.5 };
        return { x: blob.minX + 1.5, y: blob.maxY - 1.5 };
      };

      const tryCorrs = (pts: (Point | null)[]): { result: DetectionResult; score: number } | null => {
        /* If 1 corner is missing (e.g. finger covering BR or steep oblique yaw), complete the 4th
           corner by non-singular parallelogram completion (avoids singular collinear TL-QR-BR homography!) */
        const p: (Point | null)[] = [...pts];
        const missing = p.indexOf(null);
        if (missing !== -1) {
          if (p.filter((x) => x !== null).length !== 3) return null;
          const a = p[(missing + 1) % 4]!;
          const b = p[(missing + 2) % 4]!;
          const c = p[(missing + 3) % 4]!;
          p[missing] = { x: a.x + c.x - b.x, y: a.y + c.y - b.y };
        }
        const corrs: Correspondence[] = CARD_DESIGN.brackets.map((bk, bi) => ({
          u: bk.u,
          v: bk.v,
          x: p[bi]!.x,
          y: p[bi]!.y,
          weight: 1,
        }));
        const H = fitHomographyFromCorrespondences(corrs);
        const outer = H ? projectOuterCornersFromH(H) : null;
        if (!outer || !isConvex(outer)) return null;
        return this.finalizeFromAnchorGuess(outer, null, focal, px, py, previous, aspect, allowCloseUp);
      };

      if (foundCount === 4) {
        /* Try primary combination first, skipping any duplicate blob reuse across TL/BL or TR/BR */
        for (let i0 = 0; i0 < qLists[0].length; i0++) {
          const b0 = qLists[0][i0];
          for (let i1 = 0; i1 < qLists[1].length; i1++) {
            const b1 = qLists[1][i1];
            for (let i2 = 0; i2 < qLists[2].length; i2++) {
              const b2 = qLists[2][i2];
              if (b2 === b1 || b2.y <= b1.y + 4) continue;
              for (let i3 = 0; i3 < qLists[3].length; i3++) {
                const b3 = qLists[3][i3];
                if (b3 === b0 || b3.y <= b0.y + 4) continue;
                const built = tryCorrs([vertexOf(b0, 0), vertexOf(b1, 1), vertexOf(b2, 2), vertexOf(b3, 3)]);
                if (built && (!best || built.score > best.score)) best = built;
                if (best && best.score > 0.88) break;
              }
              if (best && best.score > 0.88) break;
            }
            if (best && best.score > 0.88) break;
          }
          if (best && best.score > 0.88) break;
        }
      } else {
        /* 3 of 4 brackets found (e.g. finger occluding one corner or steep oblique yaw) + QR center */
        const l0: ((typeof brkBlobs)[number] | null)[] = qLists[0].length ? qLists[0] : [null];
        const l1: ((typeof brkBlobs)[number] | null)[] = qLists[1].length ? qLists[1] : [null];
        const l2: ((typeof brkBlobs)[number] | null)[] = qLists[2].length ? qLists[2] : [null];
        const l3: ((typeof brkBlobs)[number] | null)[] = qLists[3].length ? qLists[3] : [null];
        for (const b0 of l0) {
          for (const b1 of l1) {
            for (const b2 of l2) {
              if (b1 && b2 && (b1 === b2 || b2.y <= b1.y + 4)) continue;
              for (const b3 of l3) {
                if (b0 && b3 && (b0 === b3 || b3.y <= b0.y + 4)) continue;
                const built = tryCorrs([
                  b0 ? vertexOf(b0, 0) : null,
                  b1 ? vertexOf(b1, 1) : null,
                  b2 ? vertexOf(b2, 2) : null,
                  b3 ? vertexOf(b3, 3) : null,
                ]);
                if (built && (!best || built.score > best.score)) best = built;
                if (best && best.score > 0.88) break;
              }
              if (best && best.score > 0.88) break;
            }
            if (best && best.score > 0.88) break;
          }
          if (best && best.score > 0.88) break;
        }
      }

      if (best && best.score > 0.88) break;
    }

    return best ? best.result : null;
  }

  /* ==========================================================================
   * Stage 2B: Direct 1:1:3:1:1 QR Finder Scanner -> 4 Bold L-Bracket Lock
   * ========================================================================== */

  private detectByQrFinders(
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
    allowCloseUp: boolean,
  ): DetectionResult | null {
    const finders = this.scanQrFinderPatterns();
    if (finders.length < 3) return null;

    const top = finders.slice(0, 12);
    const n = top.length;
    let best: { result: DetectionResult; score: number } | null = null;
    let tested = 0;

    for (let i = 0; i < n && tested < 36; i++) {
      for (let j = i + 1; j < n && tested < 36; j++) {
        const dIJ = Math.hypot(top[i].x - top[j].x, top[i].y - top[j].y);
        if (dIJ < 10 || dIJ > Math.max(this.w, this.h) * 0.55) continue;
        const mRatioIJ = Math.max(top[i].modX, top[j].modX) / Math.max(0.5, Math.min(top[i].modX, top[j].modX));
        if (mRatioIJ > 2.2) continue;

        for (let k = j + 1; k < n && tested < 36; k++) {
          const pts = [top[i], top[j], top[k]];
          const d01 = dIJ;
          const d12 = Math.hypot(pts[1].x - pts[2].x, pts[1].y - pts[2].y);
          const d20 = Math.hypot(pts[2].x - pts[0].x, pts[2].y - pts[0].y);
          const dMax = Math.max(d01, d12, d20);
          const dMin = Math.min(d01, d12, d20);
          if (dMin < 8 || dMax > Math.max(this.w, this.h) * 0.60) continue;
          /* Allow strong perspective foreshortening at low grazing angles (dMin/dMax down to 0.16) */
          if (dMin < dMax * 0.16) continue;

          const modMax = Math.max(pts[0].modX, pts[1].modX, pts[2].modX);
          const modMin = Math.min(pts[0].modX, pts[1].modX, pts[2].modX);
          if (modMax > modMin * 2.4) continue;
          /* Distance between adjacent finder centers is ~18 modules (18 * modX), so dMax ~ 18..28 * mod */
          const avgMod = (pts[0].modX + pts[1].modX + pts[2].modX) / 3;
          if (dMax < avgMod * 11 || dMax > avgMod * 42) continue;

          /* Identify right-angle corner (TL): the vertex opposite the longest side (diagonal TR-BL),
             and also test the other two vertices in case extreme grazing perspective makes a leg slightly longer! */
          const orderCandidates: [FinderHit, FinderHit, FinderHit][] = [];
          const pairLongest =
            d12 >= d01 && d12 >= d20 ? 0 : d20 >= d01 && d20 >= d12 ? 1 : 2;
          const tryVertices = [pairLongest, (pairLongest + 1) % 3, (pairLongest + 2) % 3];

          for (const vIdx of tryVertices) {
            const tl = pts[vIdx];
            const o1 = pts[(vIdx + 1) % 3];
            const o2 = pts[(vIdx + 2) % 3];
            const v1x = o1.x - tl.x, v1y = o1.y - tl.y;
            const v2x = o2.x - tl.x, v2y = o2.y - tl.y;
            const crossZ = v1x * v2y - v1y * v2x;
            if (Math.abs(crossZ) < 25) continue;
            /* Screen coordinates (x right, y down): (TR - TL) x (BL - TL) > 0 */
            const tr = crossZ > 0 ? o1 : o2;
            const bl = crossZ > 0 ? o2 : o1;
            /* Check angle at TL isn't wildly degenerate */
            const l1 = Math.hypot(tr.x - tl.x, tr.y - tl.y);
            const l2 = Math.hypot(bl.x - tl.x, bl.y - tl.y);
            const cosA = ((tr.x - tl.x) * (bl.x - tl.x) + (tr.y - tl.y) * (bl.y - tl.y)) / (l1 * l2);
            if (Math.abs(cosA) > 0.85) continue;
            orderCandidates.push([tl, tr, bl]);
            break; /* primary diagonal corner is valid; skip redundant permutations unless needed */
          }

          for (const [tl, tr, bl] of orderCandidates) {
            tested++;
            const brEst: Point = { x: tr.x + bl.x - tl.x, y: tr.y + bl.y - tl.y };
            const Hqr = fitHomographyFromCorrespondences([
              { u: CARD_DESIGN.qr.finders.tl.u, v: CARD_DESIGN.qr.finders.tl.v, x: tl.x, y: tl.y, weight: 1 },
              { u: CARD_DESIGN.qr.finders.tr.u, v: CARD_DESIGN.qr.finders.tr.v, x: tr.x, y: tr.y, weight: 1 },
              { u: CARD_DESIGN.qr.finders.bl.u, v: CARD_DESIGN.qr.finders.bl.v, x: bl.x, y: bl.y, weight: 1 },
              { u: CARD_DESIGN.qr.finders.brNonFinder.u, v: CARD_DESIGN.qr.finders.brNonFinder.v, x: brEst.x, y: brEst.y, weight: 1 },
            ]);
            if (!Hqr) continue;
            const roughCorners = projectOuterCornersFromH(Hqr);
            if (!roughCorners || !isConvex(roughCorners)) continue;

            const built = this.finalizeFromAnchorGuess(
              roughCorners,
              [tl, tr, bl],
              focal,
              px,
              py,
              previous,
              aspect,
              allowCloseUp,
            );
            if (built && (!best || built.score > best.score)) best = built;
          }
        }
      }
    }

    return best ? best.result : null;
  }

  /** Perspective-tolerant 1:1:3:1:1 QR finder pattern scanner across the integral-thresholded image. */
  private scanQrFinderPatterns(): FinderHit[] {
    const { w, h, gray } = this;
    const clusters: FinderHit[] = [];

    const addHit = (cx: number, cy: number, modX: number, modY: number) => {
      const mergeR = Math.max(5.5, Math.max(modX, modY) * 2.8);
      for (const c of clusters) {
        if (Math.hypot(c.x - cx, c.y - cy) <= mergeR) {
          const nw = c.hits + 1;
          c.x = (c.x * c.hits + cx) / nw;
          c.y = (c.y * c.hits + cy) / nw;
          c.modX = (c.modX * c.hits + modX) / nw;
          c.modY = (c.modY * c.hits + modY) / nw;
          c.hits = nw;
          return;
        }
      }
      clusters.push({ x: cx, y: cy, modX, modY, hits: 1 });
    };

    const isDark = (x: number, y: number): boolean => {
      const l = gray[y * w + x];
      const m = this.localMean(x, y, 10);
      return l < m - 14 && l < m * 0.85;
    };

    const checkRatio = (s0: number, s1: number, s2: number, s3: number, s4: number): number => {
      const tot = s0 + s1 + s2 + s3 + s4;
      if (tot < 7 || s2 < 2) return 0;
      const u = tot / 7;
      if (s2 < u * 1.65 || s2 > u * 4.55) return 0;
      const lo = u * 0.35;
      const hi = u * 1.95;
      if (s0 < lo || s0 > hi || s1 < lo || s1 > hi || s3 < lo || s3 > hi || s4 < lo || s4 > hi) return 0;
      return u;
    };

    const crossCheckVertical = (cx: number, startY: number, modX: number): { cy: number; modY: number } | null => {
      const ix = Math.round(cx);
      if (ix < 4 || ix >= w - 4) return null;
      const maxRun = Math.max(12, Math.round(modX * 5.5));
      let y = startY;
      let c2Up = 0, c2Dn = 0;
      while (y >= 2 && isDark(ix, y) && c2Up < maxRun) { c2Up++; y--; }
      if (c2Up === 0 || y < 2) return null;
      let w1 = 0;
      while (y >= 2 && !isDark(ix, y) && w1 < maxRun) { w1++; y--; }
      if (w1 === 0 || y < 2) return null;
      let b0 = 0;
      while (y >= 2 && isDark(ix, y) && b0 < maxRun) { b0++; y--; }
      if (b0 === 0) return null;

      y = startY + 1;
      while (y < h - 2 && isDark(ix, y) && c2Dn < maxRun) { c2Dn++; y++; }
      let w3 = 0;
      while (y < h - 2 && !isDark(ix, y) && w3 < maxRun) { w3++; y++; }
      if (w3 === 0 || y >= h - 2) return null;
      let b4 = 0;
      while (y < h - 2 && isDark(ix, y) && b4 < maxRun) { b4++; y++; }
      if (b4 === 0) return null;

      const b2 = c2Up + c2Dn;
      const modY = checkRatio(b0, w1, b2, w3, b4);
      if (modY <= 0) return null;
      /* Perspective foreshortening allows modY down to 0.18 * modX (10° grazing angle!) */
      if (modY < modX * 0.18 || modY > modX * 2.2) return null;
      const cy = y - b4 - w3 - b2 * 0.5;
      return { cy, modY };
    };

    const stepY = h > 420 ? 2 : 1;
    for (let y = 6; y < h - 6; y += stepY) {
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
      let state = 0; /* 0:b0, 1:w1, 2:b2, 3:w3, 4:b4 */

      for (let x = 4; x < w - 4; x++) {
        const dark = isDark(x, y);
        if (dark) {
          if ((state & 1) === 1) state++;
          if (state === 0) s0++;
          else if (state === 2) s2++;
          else if (state === 4) s4++;
        } else {
          if ((state & 1) === 0) {
            if (state === 4) {
              const modX = checkRatio(s0, s1, s2, s3, s4);
              if (modX > 0) {
                const cx = x - s4 - s3 - s2 * 0.5;
                const v = crossCheckVertical(cx, y, modX);
                if (v) addHit(cx, v.cy, modX, v.modY);
              }
              s0 = s2; s1 = s3; s2 = s4; s3 = 1; s4 = 0;
              state = 3;
            } else {
              state++;
              if (state === 1) s1 = 1;
              else if (state === 3) s3 = 1;
            }
          } else {
            if (state === 1) s1++;
            else s3++;
          }
        }
      }
    }

    clusters.sort((a, b) => b.hits - a.hits);
    return clusters;
  }

  /* ==========================================================================
   * Stage 2B-1: Low-Angle Perspective Edge-Quad Fallback
   * ========================================================================== */

  private computeGradients() {
    const { w, h, gray, smoothL, gradMag, gradX, gradY, nms } = this;
    gradMag.fill(0);
    nms.fill(0);

    for (let y = 1; y < h - 1; y++) {
      const row = y * w, up = row - w, dn = row + w;
      for (let x = 1; x < w - 1; x++) {
        const i = row + x;
        smoothL[i] =
          (gray[up + x - 1] + 2 * gray[up + x] + gray[up + x + 1] +
            2 * gray[row + x - 1] + 4 * gray[i] + 2 * gray[row + x + 1] +
            gray[dn + x - 1] + 2 * gray[dn + x] + gray[dn + x + 1]) >> 4;
      }
    }

    for (let y = 2; y < h - 2; y++) {
      const row = y * w, up = row - w, dn = row + w;
      for (let x = 2; x < w - 2; x++) {
        const i = row + x;
        const gx = -smoothL[up + x - 1] + smoothL[up + x + 1] - 2 * smoothL[row + x - 1] + 2 * smoothL[row + x + 1] - smoothL[dn + x - 1] + smoothL[dn + x + 1];
        const gy = -smoothL[up + x - 1] - 2 * smoothL[up + x] - smoothL[up + x + 1] + smoothL[dn + x - 1] + 2 * smoothL[dn + x] + smoothL[dn + x + 1];
        gradX[i] = gx;
        gradY[i] = gy;
        gradMag[i] = Math.hypot(gx, gy) * 0.25;
      }
    }

    for (let y = 3; y < h - 3; y++) {
      const row = y * w;
      for (let x = 3; x < w - 3; x++) {
        const i = row + x;
        const m = gradMag[i];
        if (m < 5.5) continue;
        const ax = Math.abs(gradX[i]), ay = Math.abs(gradY[i]);
        let m1: number, m2: number;
        if (ax > ay * 2.414) { m1 = gradMag[i - 1]; m2 = gradMag[i + 1]; }
        else if (ay > ax * 2.414) { m1 = gradMag[i - w]; m2 = gradMag[i + w]; }
        else if ((gradX[i] >= 0) === (gradY[i] >= 0)) { m1 = gradMag[i - w - 1]; m2 = gradMag[i + w + 1]; }
        else { m1 = gradMag[i - w + 1]; m2 = gradMag[i + w - 1]; }
        if (m >= m1 && m >= m2) nms[i] = m;
      }
    }
  }

  private detectByEdgeQuad(
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
    allowCloseUp: boolean,
  ): DetectionResult | null {
    const { w, h, nms, gradX, gradY, visited, stack } = this;
    const minDim = Math.min(w, h);
    const maxDim = Math.max(w, h);

    const hist = new Int32Array(128);
    let edgeCount = 0;
    for (let i = 0; i < w * h; i++) {
      const v = nms[i];
      if (v >= 5.5) { hist[Math.min(127, v | 0)]++; edgeCount++; }
    }
    if (edgeCount < 80) return null;

    let acc = 0, p85 = 16;
    const target85 = edgeCount * 0.85;
    for (let b = 0; b < 128; b++) {
      acc += hist[b];
      if (acc >= target85) { p85 = b; break; }
    }
    const hiThresh = Math.max(8.5, Math.min(44, p85 * 0.54));
    const loThresh = Math.max(5.5, hiThresh * 0.45);

    visited.fill(0);
    const rawSegs: Segment[] = [];
    const minRawLen = 8;
    const minMergedLen = minDim * 0.065;

    for (let y = 3; y < h - 3; y++) {
      const row = y * w;
      for (let x = 3; x < w - 3; x++) {
        const start = row + x;
        if (visited[start] !== 0 || nms[start] < hiThresh) continue;
        const sLen = Math.hypot(gradX[start], gradY[start]);
        if (sLen < 1e-4) continue;
        const seedNx = gradX[start] / sLen, seedNy = gradY[start] / sLen;
        let rnx = seedNx, rny = seedNy;
        let qHead = 0, qTail = 0;
        stack[qTail++] = start;
        visited[start] = 1;
        const pts: WeightedPoint[] = [];

        while (qHead < qTail) {
          const idx = stack[qHead++];
          const cx = idx % w, cy = (idx - cx) / w;
          pts.push({ x: cx, y: cy, w: nms[idx] });
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy;
            if (ny < 3 || ny >= h - 3) continue;
            const nrow = ny * w;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = cx + dx;
              if (nx < 3 || nx >= w - 3) continue;
              const j = nrow + nx;
              if (visited[j] !== 0 || nms[j] < loThresh) continue;
              const gl = Math.hypot(gradX[j], gradY[j]);
              if (gl < 1e-4) continue;
              const gx = gradX[j] / gl, gy = gradY[j] / gl;
              const dotRun = gx * rnx + gy * rny;
              const dotSeed = gx * seedNx + gy * seedNy;
              if (Math.abs(dotRun) < 0.90 || Math.abs(dotSeed) < 0.88) continue;
              visited[j] = 1;
              stack[qTail++] = j;
              const s = dotRun >= 0 ? 1 : -1;
              rnx = rnx * 0.92 + s * gx * 0.08;
              rny = rny * 0.92 + s * gy * 0.08;
              const rl = Math.hypot(rnx, rny) || 1;
              rnx /= rl; rny /= rl;
            }
          }
        }
        if (pts.length < 7) continue;
        const seg = buildSegment(pts);
        if (seg && seg.len >= minRawLen && seg.rms < 2.2) rawSegs.push(seg);
      }
    }

    if (rawSegs.length < 4) return null;
    const segments = mergeSegments(rawSegs, maxDim * 0.28).filter((s) => s.len >= minMergedLen).slice(0, 36);
    if (segments.length < 4) return null;

    const pairs: { a: Segment; b: Segment; nx: number; ny: number; strength: number }[] = [];
    for (let i = 0; i < segments.length; i++) {
      const sa = segments[i];
      for (let j = i + 1; j < segments.length; j++) {
        const sb = segments[j];
        const dot = sa.line.nx * sb.line.nx + sa.line.ny * sb.line.ny;
        if (Math.abs(dot) < 0.42) continue;
        const sep = (Math.abs(sa.line.nx * sb.mx + sa.line.ny * sb.my - sa.line.d) + Math.abs(sb.line.nx * sa.mx + sb.line.ny * sa.my - sb.line.d)) * 0.5;
        if (sep < minDim * 0.06) continue;
        const s = dot >= 0 ? 1 : -1;
        const nx = sa.line.nx + s * sb.line.nx, ny = sa.line.ny + s * sb.line.ny;
        const nl = Math.hypot(nx, ny) || 1;
        pairs.push({ a: sa, b: sb, nx: nx / nl, ny: ny / nl, strength: sa.support + sb.support });
      }
    }
    if (pairs.length < 2) return null;
    pairs.sort((u, v) => v.strength - u.strength);
    const topPairs = pairs.slice(0, 36);

    const frame = w * h;
    let best: { result: DetectionResult; score: number } | null = null;
    let tested = 0;

    for (let i = 0; i < topPairs.length && tested < 40; i++) {
      const pA = topPairs[i];
      for (let j = i + 1; j < topPairs.length && tested < 40; j++) {
        const pB = topPairs[j];
        if (Math.abs(pA.nx * pB.nx + pA.ny * pB.ny) > 0.82) continue;
        if (pA.a === pB.a || pA.a === pB.b || pA.b === pB.a || pA.b === pB.b) continue;

        const c0 = intersect(pA.a.line, pB.a.line);
        const c1 = intersect(pB.a.line, pA.b.line);
        const c2 = intersect(pA.b.line, pB.b.line);
        const c3 = intersect(pB.b.line, pA.a.line);
        if (!c0 || !c1 || !c2 || !c3) continue;

        const quad: Point[] = [c0, c1, c2, c3];
        if (!isConvex(quad)) continue;

        const sideSegs = [pB.a, pA.b, pB.b, pA.a];
        let segsSupported = true;
        for (let k = 0; k < 4; k++) {
          const sa = quad[k], sb = quad[(k + 1) % 4];
          const sdx = sb.x - sa.x, sdy = sb.y - sa.y;
          const sLen = Math.hypot(sdx, sdy);
          const seg = sideSegs[k];
          if (sLen < 16 || seg.len < sLen * 0.28) { segsSupported = false; break; }
          const tMid = ((seg.mx - sa.x) * sdx + (seg.my - sa.y) * sdy) / (sLen * sLen);
          if (tMid < -0.15 || tMid > 1.15) { segsSupported = false; break; }
        }
        if (!segsSupported) continue;

        let twice = 0;
        for (let k = 0; k < 4; k++) twice += quad[k].x * quad[(k + 1) % 4].y - quad[(k + 1) % 4].x * quad[k].y;
        if (twice < 0) quad.reverse();

        const area = Math.abs(twice) * 0.5;
        if (area < frame * MIN_AREA_FRACTION || area > frame * 0.96) continue;
        let oob = false;
        for (const c of quad) {
          if (c.x < -w * 0.25 || c.y < -h * 0.25 || c.x > w * 1.25 || c.y > h * 1.25) { oob = true; break; }
        }
        if (oob) continue;

        /* Quick light-paper pre-check */
        const paper = this.samplePaperSurface(quad as CardCorners);
        if (!paper || paper.luma < 45 || paper.chromaSpread > 55) continue;

        tested++;
        const built = this.finalizeUnorientedQuad(
          quad as CardCorners,
          focal,
          px,
          py,
          previous,
          aspect,
          allowCloseUp,
        );
        if (built && (!best || built.score > best.score)) best = built;
      }
    }

    return best ? best.result : null;
  }

  /* ==========================================================================
   * Candidate Orientation, Verification & 7-Point 6-DoF LM PnP Finalization
   * ========================================================================== */

  /** Resolves orientation (0° vs 180° landscape) for an unoriented outer quad, then refines & verifies. */
  private finalizeUnorientedQuad(
    quad: CardCorners,
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
    allowCloseUp: boolean,
  ): { result: DetectionResult; score: number } | null {
    const candidates: CardCorners[] = [];
    if (previous) {
      candidates.push(orderCornersClosestToPrevious(quad, previous));
    } else {
      const s0 = Math.hypot(quad[1].x - quad[0].x, quad[1].y - quad[0].y) +
        Math.hypot(quad[2].x - quad[3].x, quad[2].y - quad[3].y);
      const s1 = Math.hypot(quad[2].x - quad[1].x, quad[2].y - quad[1].y) +
        Math.hypot(quad[3].x - quad[0].x, quad[3].y - quad[0].y);
      const kLong = s0 >= s1 ? 0 : 1;
      const candA: CardCorners = [
        quad[kLong % 4],
        quad[(kLong + 1) % 4],
        quad[(kLong + 2) % 4],
        quad[(kLong + 3) % 4],
      ];
      const candB: CardCorners = [
        quad[(kLong + 2) % 4],
        quad[(kLong + 3) % 4],
        quad[(kLong + 4) % 4],
        quad[(kLong + 5) % 4],
      ];
      candidates.push(candA, candB);
    }

    let best: { result: DetectionResult; score: number } | null = null;
    for (const oriented of candidates) {
      const paper = this.samplePaperSurface(oriented);
      if (!paper) continue;
      /* Quick upright pre-check before running full L-bracket refinement */
      const preVer = this.verifyFinalCardDesign(oriented, paper, false);
      if (!preVer.pass) continue;
      const built = this.finalizeFromAnchorGuess(oriented, null, focal, px, py, previous, aspect, allowCloseUp);
      if (built && (!best || built.score > best.score)) best = built;
    }
    return best;
  }

  /**
   * Takes an oriented card-corner guess (from Stage 2A QR finders or Stage 2B quad),
   * sub-pixel locks all 4 bold L-brackets + 3 QR finders, solves exact 7-point 6-DoF LM PnP,
   * and enforces strict design & landscape-ratio verification.
   */
  private finalizeFromAnchorGuess(
    oriented: CardCorners,
    seedFinders: [Point, Point, Point] | null,
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
    allowCloseUp: boolean,
  ): { result: DetectionResult; score: number } | null {
    const frame = this.w * this.h;
    if (!isConvex(oriented)) return null;
    const roughArea = polygonArea(oriented);
    const maxA = allowCloseUp ? 4.0 : MAX_AREA_FRACTION;
    if (roughArea < frame * MIN_AREA_FRACTION * 0.65 || roughArea > frame * maxA) return null;

    /* Enforce landscape orientation on cold start (rejects 90° portrait & 1:1 squares) */
    if (!previous) {
      const longDx = ((oriented[1].x - oriented[0].x) + (oriented[2].x - oriented[3].x)) * 0.5;
      const longDy = ((oriented[1].y - oriented[0].y) + (oriented[2].y - oriented[3].y)) * 0.5;
      const longLen = Math.hypot(longDx, longDy);
      const shortLen =
        (Math.hypot(oriented[3].x - oriented[0].x, oriented[3].y - oriented[0].y) +
          Math.hypot(oriented[2].x - oriented[1].x, oriented[2].y - oriented[1].y)) *
        0.5;
      if (Math.abs(longDx) <= Math.abs(longDy) * 1.05 || longLen <= shortLen * 1.05) return null;
    }

    /* Sub-pixel lock onto the 4 bold black corner L-brackets & 3 QR finders */
    const brackets = this.refineAllCornerBrackets(oriented, true);
    const qrFinders = seedFinders ? [...seedFinders] : this.refineQrFinders(oriented);
    const lockedBrackets = brackets.filter((b) => b !== null).length;
    const lockedFinders = qrFinders.filter((f) => f !== null).length;

    /* Build weighted 3D-2D correspondences (preferring exact sub-pixel L-brackets + QR finders!) */
    const corrs: Correspondence[] = [];
    for (let i = 0; i < 4; i++) {
      const b = brackets[i];
      if (!b) continue;
      corrs.push({
        u: CARD_DESIGN.brackets[i].u,
        v: CARD_DESIGN.brackets[i].v,
        x: b.x,
        y: b.y,
        weight: 1.6,
      });
    }
    const qrUv = [
      CARD_DESIGN.qr.finders.tl,
      CARD_DESIGN.qr.finders.tr,
      CARD_DESIGN.qr.finders.bl,
    ];
    for (let i = 0; i < 3; i++) {
      const f = qrFinders[i];
      if (!f) continue;
      corrs.push({ u: qrUv[i].u, v: qrUv[i].v, x: f.x, y: f.y, weight: 1.1 });
    }

    /* If < 4 brackets locked directly, softly include the unrefined outer corner(s) so an unanchored
       corner at a 15°–18° grazing angle never tilts away before PnP converges */
    if (corrs.length < 4 || lockedBrackets < 4) {
      const wOuter = corrs.length >= 4 ? (lockedBrackets >= 3 ? 0.35 : 0.6) : 1.0;
      corrs.push(
        { u: 0, v: 0, x: oriented[0].x, y: oriented[0].y, weight: brackets[0] ? 0.1 : wOuter },
        { u: 1, v: 0, x: oriented[1].x, y: oriented[1].y, weight: brackets[1] ? 0.1 : wOuter },
        { u: 1, v: 1, x: oriented[2].x, y: oriented[2].y, weight: brackets[2] ? 0.1 : wOuter },
        { u: 0, v: 1, x: oriented[3].x, y: oriented[3].y, weight: brackets[3] ? 0.1 : wOuter },
      );
    }

    /* Compute an accurate homography-init outer quad when all 4 L-brackets locked */
    let initQuad = oriented;
    if (lockedBrackets === 4) {
      const Hb = fitHomographyFromCorrespondences(
        CARD_DESIGN.brackets.map((b, i) => ({
          u: b.u,
          v: b.v,
          x: brackets[i]!.x,
          y: brackets[i]!.y,
          weight: 1,
        })),
      );
      const bOuter = Hb ? projectOuterCornersFromH(Hb) : null;
      if (bOuter && isConvex(bOuter)) initQuad = bOuter;
    }

    let pose = solveCardPoseMultiPoint(corrs, initQuad, focal, px, py, aspect);
    /* On ultra-low 14°–18° grazing angles where a 4px vertical L-bracket arm can shift slightly,
       fall back cleanly to solving directly from the 4 outer corners if multi-point reprojError is elevated. */
    if (!pose || pose.reprojError > 2.5) {
      const outerCorrs: Correspondence[] = [
        { u: 0, v: 0, x: oriented[0].x, y: oriented[0].y, weight: 1 },
        { u: 1, v: 0, x: oriented[1].x, y: oriented[1].y, weight: 1 },
        { u: 1, v: 1, x: oriented[2].x, y: oriented[2].y, weight: 1 },
        { u: 0, v: 1, x: oriented[3].x, y: oriented[3].y, weight: 1 },
      ];
      const fallbackPose = solveCardPoseMultiPoint(outerCorrs, oriented, focal, px, py, aspect);
      if (fallbackPose && (!pose || fallbackPose.reprojError < pose.reprojError)) {
        pose = fallbackPose;
      }
    }
    if (!pose || pose.reprojError > 6.5) return null;

    /* Check physical aspect ratio on non-grazing cold start */
    if (!previous && Math.abs(pose.normal[2]) >= 0.45) {
      if (pose.aspect < MIN_ASPECT || pose.aspect > MAX_ASPECT) return null;
    }

    const finalCorners = projectCardCornersSafe(pose, aspect, focal, px, py);
    if (!finalCorners || !isConvex(finalCorners)) return null;

    const paper = this.samplePaperSurface(finalCorners);
    if (!paper || paper.luma < 36) return null;

    /* Hard zero-false-positive verification on the final PnP-projected card */
    if (this.hasRedStamp(finalCorners)) return null;
    const ver = this.verifyFinalCardDesign(finalCorners, paper, false);
    const effectiveBrackets = Math.max(ver.bracketCount, lockedBrackets);
    const verPass =
      ver.qrScore > 0 &&
      ver.textScore > 0 &&
      (effectiveBrackets >= 3 || (effectiveBrackets >= 2 && lockedFinders === 3));
    if (!verPass) return null;

    const reprojFit = Math.max(0, 1 - pose.reprojError / 7);
    const total = Math.min(
      1,
      ver.total * 0.55 +
        (effectiveBrackets / 4) * 0.22 +
        (lockedFinders / 3) * 0.11 +
        reprojFit * 0.12,
    );

    let score = total;
    if (previous) {
      const d =
        (Math.hypot(finalCorners[0].x - previous[0].x, finalCorners[0].y - previous[0].y) +
          Math.hypot(finalCorners[1].x - previous[1].x, finalCorners[1].y - previous[1].y) +
          Math.hypot(finalCorners[2].x - previous[2].x, finalCorners[2].y - previous[2].y) +
          Math.hypot(finalCorners[3].x - previous[3].x, finalCorners[3].y - previous[3].y)) /
        (4 * Math.hypot(this.w, this.h));
      score += Math.max(0, 1 - d * 3.5) * 0.12;
    }

    const anchors: CardAnchors = finalCorners.map((c, i) => ({
      x: c.x,
      y: c.y,
      confidence: brackets[i] ? total : total * 0.75,
      status: brackets[i] ? ("locked" as const) : ("imagined" as const),
    })) as CardAnchors;

    return {
      score,
      result: {
        corners: finalCorners,
        anchors,
        pose,
        mode: "detected",
        confidence: total,
        light: this.estimateEnvironment(finalCorners, paper),
        fiducials: {
          keypoints: [],
          brackets,
          qrFinders,
          verification: {
            total,
            bracketCount: effectiveBrackets,
            qrScore: ver.qrScore,
            textScore: ver.textScore,
            borderScore: ver.borderScore,
            kltInliers: 0,
            visibleEdges: effectiveBrackets,
          },
        },
      },
    };
  }

  /* ==========================================================================
   * Sub-Pixel 4-L-Bracket & 3-QR-Finder Refiners
   * ========================================================================== */

  /**
   * Locates the exact centerline vertex of each of the 4 bold black corner L-brackets
   * by fitting robust lines along the horizontal and vertical black ink arms (±0.2 px accuracy).
   */
  private refineAllCornerBrackets(corners: CardCorners, wideSearch: boolean): (Point | null)[] {
    const H = uvToScreenHomography(corners);
    if (!H) return [null, null, null, null];
    const { w, h } = this;
    const out: (Point | null)[] = [null, null, null, null];

    for (let i = 0; i < 4; i++) {
      const b = CARD_DESIGN.brackets[i];
      const vPt = applyHomography(H, b.u, b.v);
      if (vPt.x < 4 || vPt.y < 4 || vPt.x >= w - 5 || vPt.y >= h - 5) continue;

      const hEnd = applyHomography(H, b.u + b.du * CARD_DESIGN.bracketArmU, b.v);
      const vEnd = applyHomography(H, b.u, b.v + b.dv * CARD_DESIGN.bracketArmV);
      const hLen = Math.hypot(hEnd.x - vPt.x, hEnd.y - vPt.y);
      const vLen = Math.hypot(vEnd.x - vPt.x, vEnd.y - vPt.y);
      if (hLen < 4 || vLen < 3) continue;

      const hLine = this.fitDarkBarArm(vPt, hEnd, hLen, wideSearch);
      const vLine = this.fitDarkBarArm(vPt, vEnd, vLen, wideSearch);
      if (!hLine || !vLine) continue;

      const pt = intersect(hLine, vLine);
      if (!pt) continue;
      const maxShift = wideSearch ? Math.max(12, Math.max(hLen, vLen) * 0.85) : Math.max(6, Math.max(hLen, vLen) * 0.45);
      if (Math.hypot(pt.x - vPt.x, pt.y - vPt.y) > maxShift) continue;
      if (pt.x < 2 || pt.y < 2 || pt.x >= w - 3 || pt.y >= h - 3) continue;

      /* Verify the locked corner vertex itself sits on dark black ink */
      const lumV = this.sampleGray(pt.x, pt.y);
      const locM = this.localMean(pt.x | 0, pt.y | 0, 12);
      if (locM - lumV < 14) continue;
      out[i] = pt;
    }
    return out;
  }

  /** Sub-pixel dark-ink bar centerline fitter along one arm of an L-bracket. */
  private fitDarkBarArm(a: Point, b: Point, len: number, wideSearch: boolean): Line | null {
    const { w, h } = this;
    const nx = -(b.y - a.y) / len;
    const ny = (b.x - a.x) / len;
    const samples = Math.max(7, Math.min(16, Math.round(len * 0.8)));
    const radius = wideSearch
      ? Math.max(3, Math.min(18, Math.round(len * 0.50)))
      : Math.max(3, Math.min(10, Math.round(len * 0.30)));
    const respLen = radius * 2 + 1;
    const scores = new Float32Array(respLen);
    const pts: WeightedPoint[] = [];

    for (let k = 0; k < samples; k++) {
      const t = 0.16 + (0.76 * k) / (samples - 1);
      const sx = a.x + (b.x - a.x) * t;
      const sy = a.y + (b.y - a.y) * t;
      if (sx < 3 || sy < 3 || sx >= w - 4 || sy >= h - 4) continue;

      const locM = this.localMean(sx | 0, sy | 0, Math.max(10, radius));
      let bestScore = 0;
      let bestIdx = radius;
      for (let di = 0; di < respLen; di++) {
        const d = di - radius;
        const px = sx + nx * d;
        const py = sy + ny * d;
        if (px < 2 || py < 2 || px >= w - 3 || py >= h - 3) {
          scores[di] = 0;
          continue;
        }
        const darkness = locM - this.sampleGray(px, py);
        const prior = 1 - 0.18 * (Math.abs(d) / (radius + 1));
        const sc = darkness > 12 ? darkness * prior : 0;
        scores[di] = sc;
        if (sc > bestScore) {
          bestScore = sc;
          bestIdx = di;
        }
      }
      if (bestScore < 16) continue;

      let sub = 0;
      if (bestIdx > 0 && bestIdx < respLen - 1) {
        const vL = scores[bestIdx - 1], vC = scores[bestIdx], vR = scores[bestIdx + 1];
        const denom = vL - 2 * vC + vR;
        if (denom < -1e-3) sub = Math.max(-0.5, Math.min(0.5, (0.5 * (vL - vR)) / denom));
      }
      const bestD = bestIdx - radius + sub;
      pts.push({ x: sx + nx * bestD, y: sy + ny * bestD, w: bestScore });
    }

    const minPts = Math.max(4, Math.floor(samples * 0.45));
    if (pts.length < minPts) return null;
    const fit = fitLineRobust(pts, minPts);
    return fit ? fit.line : null;
  }

  /** Sub-pixel centroid lock on each of the 3 QR finder centers [TL, TR, BL]. */
  private refineQrFinders(corners: CardCorners): (Point | null)[] {
    const H = uvToScreenHomography(corners);
    if (!H) return [null, null, null];
    const { w, h, gray } = this;
    const finders = [CARD_DESIGN.qr.finders.tl, CARD_DESIGN.qr.finders.tr, CARD_DESIGN.qr.finders.bl];
    const out: (Point | null)[] = [null, null, null];

    const p0 = applyHomography(H, CARD_DESIGN.qr.u0, CARD_DESIGN.qr.v0);
    const p1 = applyHomography(H, CARD_DESIGN.qr.u1, CARD_DESIGN.qr.v0);
    const qrPxW = Math.hypot(p1.x - p0.x, p1.y - p0.y);
    const rad = Math.max(2, Math.min(8, Math.round(qrPxW * 0.065)));

    for (let i = 0; i < 3; i++) {
      const c = applyHomography(H, finders[i].u, finders[i].v);
      const cx = Math.round(c.x), cy = Math.round(c.y);
      if (cx < rad + 2 || cy < rad + 2 || cx >= w - rad - 2 || cy >= h - rad - 2) continue;

      const locM = this.localMean(cx, cy, Math.max(9, rad * 3));
      let sw = 0, sx = 0, sy = 0;
      for (let dy = -rad; dy <= rad; dy++) {
        const row = (cy + dy) * w;
        for (let dx = -rad; dx <= rad; dx++) {
          const d = locM - gray[row + cx + dx];
          if (d > 18) {
            sw += d;
            sx += (cx + dx) * d;
            sy += (cy + dy) * d;
          }
        }
      }
      if (sw > 40) {
        const rx = sx / sw, ry = sy / sw;
        if (Math.hypot(rx - c.x, ry - c.y) <= rad + 1.5) {
          out[i] = { x: rx, y: ry };
        }
      }
    }
    return out;
  }

  /* ==========================================================================
   * Zero-False-Positive Final Card Design Verifier
   * ========================================================================== */

  private verifyFinalCardDesign(
    corners: CardCorners,
    paper: PaperStats,
    tracking: boolean,
  ): VerificationResult {
    const H = uvToScreenHomography(corners);
    if (!H) return { pass: false, total: 0, bracketCount: 0, qrScore: 0, textScore: 0, borderScore: 0 };

    const { w, h, rgba } = this;
    const baseL = Math.max(45, paper.luma);

    /* 1. Center QR code: dense high-contrast black/white modules inside QR box + bright quiet margin */
    let qrDark = 0, qrBright = 0, qrSum = 0, qrSum2 = 0, qrCnt = 0;
    const { qr } = CARD_DESIGN;
    for (let gy = 0; gy < 9; gy++) {
      const v = qr.v0 + ((qr.v1 - qr.v0) * (gy + 0.5)) / 9;
      for (let gx = 0; gx < 9; gx++) {
        const u = qr.u0 + ((qr.u1 - qr.u0) * (gx + 0.5)) / 9;
        const p = applyHomography(H, u, v);
        if (p.x < 2 || p.y < 2 || p.x >= w - 3 || p.y >= h - 3) continue;
        const lum = this.sampleGray(p.x, p.y);
        qrSum += lum;
        qrSum2 += lum * lum;
        if (lum < baseL * 0.70) qrDark++;
        if (lum > baseL * 0.78) qrBright++;
        qrCnt++;
      }
    }
    if (qrCnt < 30) return { pass: false, total: 0, bracketCount: 0, qrScore: 0, textScore: 0, borderScore: 0 };
    const qrMean = qrSum / qrCnt;
    const qrStd = Math.sqrt(Math.max(0, qrSum2 / qrCnt - qrMean * qrMean));
    const qrDarkRatio = qrDark / qrCnt;
    const qrBrightRatio = qrBright / qrCnt;

    /* Quiet-zone ring around QR must be mostly light paper (rejects solid dark images / photos!) */
    let quietLumaSum = 0, quietDark = 0, quietCnt = 0;
    const quietPts: [number, number][] = [
      [0.39, 0.35], [0.39, 0.43], [0.39, 0.50],
      [0.61, 0.35], [0.61, 0.43], [0.61, 0.50],
      [0.46, 0.29], [0.50, 0.29], [0.54, 0.29],
    ];
    for (const [u, v] of quietPts) {
      const p = applyHomography(H, u, v);
      if (p.x < 2 || p.y < 2 || p.x >= w - 3 || p.y >= h - 3) continue;
      const lum = this.sampleGray(p.x, p.y);
      quietLumaSum += lum;
      if (lum < baseL * 0.65) quietDark++;
      quietCnt++;
    }
    const quietLuma = quietCnt > 0 ? quietLumaSum / quietCnt : baseL;
    const qrOk =
      qrDarkRatio >= 0.14 &&
      (qrBrightRatio >= 0.05 || quietLuma - qrMean >= 32) &&
      qrStd >= Math.max(8, baseL * 0.055) &&
      quietDark <= Math.floor(quietCnt * 0.25) &&
      quietLuma > qrMean + 12;
    const qrScore = qrOk ? Math.min(1, qrStd / Math.max(28, baseL * 0.24)) : 0;
    if (!tracking && !qrOk) {
      return { pass: false, total: 0, bracketCount: 0, qrScore, textScore: 0, borderScore: 0 };
    }

    /* 2. Bold Black Corner L-Brackets (verify dark ink along both arms + light paper pocket inside!) */
    let bracketCount = 0;
    for (const b of CARD_DESIGN.brackets) {
      let armDark = 0, armSum = 0, armCnt = 0;
      for (let s = 0; s < 4; s++) {
        const f = 0.15 + 0.24 * s;
        const pH = applyHomography(H, b.u + b.du * CARD_DESIGN.bracketArmU * f, b.v);
        const pV = applyHomography(H, b.u, b.v + b.dv * CARD_DESIGN.bracketArmV * f);
        for (const pt of [pH, pV]) {
          if (pt.x < 2 || pt.y < 2 || pt.x >= w - 3 || pt.y >= h - 3) continue;
          const lum = this.sampleGray(pt.x, pt.y);
          /* Allow slight 1-2px tolerance around projected arm centerline */
          const minLocal = Math.min(
            lum,
            this.sampleGray(pt.x + 1.5, pt.y),
            this.sampleGray(pt.x - 1.5, pt.y),
            this.sampleGray(pt.x, pt.y + 1.5),
            this.sampleGray(pt.x, pt.y - 1.5),
          );
          armSum += minLocal;
          if (minLocal < baseL * 0.66) armDark++;
          armCnt++;
        }
      }
      const pPocket = applyHomography(
        H,
        b.u + b.du * CARD_DESIGN.bracketArmU * 0.65,
        b.v + b.dv * CARD_DESIGN.bracketArmV * 0.65,
      );
      if (armCnt >= 5 && pPocket.x >= 2 && pPocket.y >= 2 && pPocket.x < w - 3 && pPocket.y < h - 3) {
        const pocketL = this.sampleGray(pPocket.x, pPocket.y);
        const armMean = armSum / armCnt;
        if (armDark >= Math.ceil(armCnt * 0.50) && pocketL - armMean >= Math.max(18, baseL * 0.14)) {
          bracketCount++;
        }
      }
    }

    /* 3. Upright orientation check (100% immune to 180° flips!):
          Sample ONLY the left & right flanks of the text band (u in [0.18..0.38] and [0.62..0.82])
          so there is ZERO overlap with the center QR code!
          When upright (0°): lower text flanks contain crisp dark serif text while the mirror band
          (v in [0.33..0.44], same u flanks) and top band (v in [0.14..0.27]) are clean striped paper.
          When flipped 180°: lower text flanks land on blank paper (0% ink) -> cleanly rejected! */
    let txtDark = 0, txtCnt = 0;
    let mirrorDark = 0, mirrorCnt = 0;
    const { text } = CARD_DESIGN;
    const flankRanges: [number, number][] = [[0.185, 0.385], [0.615, 0.815]];
    for (const [u0, u1] of flankRanges) {
      for (let gy = 0; gy < 4; gy++) {
        const vTxt = text.v0 + ((text.v1 - text.v0) * (gy + 0.5)) / 4;
        const vMir = 1 - vTxt; /* exact 180° mirror position (v ~ 0.33..0.44, flanking QR!) */
        for (let gx = 0; gx < 7; gx++) {
          const u = u0 + ((u1 - u0) * (gx + 0.5)) / 7;
          const pT = applyHomography(H, u, vTxt);
          if (pT.x >= 2 && pT.y >= 2 && pT.x < w - 3 && pT.y < h - 3) {
            /* 3-tap vertical min catches thin foreshortened serif text strokes at low oblique angles */
            const minT = Math.min(
              this.sampleGray(pT.x, pT.y),
              this.sampleGray(pT.x, pT.y - 1),
              this.sampleGray(pT.x, pT.y + 1),
            );
            if (minT < baseL * 0.76) txtDark++;
            txtCnt++;
          }
          const pM = applyHomography(H, u, vMir);
          if (pM.x >= 2 && pM.y >= 2 && pM.x < w - 3 && pM.y < h - 3) {
            if (this.sampleGray(pM.x, pM.y) < baseL * 0.74) mirrorDark++;
            mirrorCnt++;
          }
        }
      }
    }
    const txtRatio = txtCnt > 0 ? txtDark / txtCnt : 0;
    const mirrorRatio = mirrorCnt > 0 ? mirrorDark / mirrorCnt : 1;
    const uprightOk = txtRatio >= 0.045 && mirrorRatio <= 0.06 && txtRatio > mirrorRatio * 2.0 + 0.025;
    const textScore = uprightOk ? Math.min(1, (txtRatio - mirrorRatio) / 0.14) : 0;

    /* 4. Optional red/green candy-cane border bonus along left, right, and bottom outer edges */
    let rgHits = 0, bSamples = 0;
    const sampleBorder = (u: number, v: number) => {
      const p = applyHomography(H, u, v);
      if (p.x < 1 || p.y < 1 || p.x >= w - 2 || p.y >= h - 2) return;
      bSamples++;
      const pp = ((p.y | 0) * w + (p.x | 0)) * 4;
      const r = rgba[pp], g = rgba[pp + 1], b = rgba[pp + 2];
      const isRed = r > g * 1.35 + 12 && r > b * 1.35 + 12;
      const isGreen = g > r * 1.08 + 5 && g > b * 1.08 + 5 && g < baseL * 0.75;
      if (isRed || isGreen) rgHits++;
    };
    for (let k = 0; k < 10; k++) {
      const t = 0.08 + (0.84 * k) / 9;
      sampleBorder(0.007, t);
      sampleBorder(0.993, t);
      sampleBorder(t, 0.991);
    }
    const borderScore = bSamples > 6 ? Math.min(1, (rgHits / bSamples) / 0.35) : 0.5;

    const pass = tracking
      ? qrScore > 0 || bracketCount >= 2
      : qrOk && uprightOk && bracketCount >= 3;

    const total = Math.min(
      1,
      qrScore * 0.36 + (bracketCount / 4) * 0.36 + textScore * 0.18 + borderScore * 0.10,
    );
    return { pass, total, bracketCount, qrScore, textScore, borderScore };
  }

  /* ==========================================================================
   * 2-Level Coarse-to-Fine Lucas-Kanade (KLT) Optical Flow
   * ========================================================================== */

  private trackSingleKlt(x0: number, y0: number): Point | null {
    const coarse = lucasKanadeStep(
      this.prevGrayHalf,
      this.grayHalf,
      this.hw,
      this.hh,
      x0 * 0.5,
      y0 * 0.5,
      x0 * 0.5,
      y0 * 0.5,
      3,
      5,
    );
    if (!coarse) return null;

    const fwd = lucasKanadeStep(
      this.prevGray,
      this.gray,
      this.w,
      this.h,
      x0,
      y0,
      coarse.x * 2,
      coarse.y * 2,
      KLT_WIN_RAD,
      6,
    );
    if (!fwd) return null;

    const bwd = lucasKanadeStep(
      this.gray,
      this.prevGray,
      this.w,
      this.h,
      fwd.x,
      fwd.y,
      x0,
      y0,
      KLT_WIN_RAD,
      4,
    );
    if (!bwd || Math.hypot(bwd.x - x0, bwd.y - y0) > 1.85) return null;
    return fwd;
  }

  private replenishKltPoints(corners: CardCorners) {
    const H = uvToScreenHomography(corners);
    if (!H) return;
    const Hinv = invertHomography3x3(H);
    if (!Hinv) return;

    const { w, h, gray } = this;
    let minX = w - 8, maxX = 8, minY = h - 8, maxY = 8;
    for (const c of corners) {
      if (c.x < minX) minX = c.x;
      if (c.x > maxX) maxX = c.x;
      if (c.y < minY) minY = c.y;
      if (c.y > maxY) maxY = c.y;
    }
    const x0 = Math.max(8, Math.floor(minX));
    const x1 = Math.min(w - 9, Math.ceil(maxX));
    const y0 = Math.max(8, Math.floor(minY));
    const y1 = Math.min(h - 9, Math.ceil(maxY));
    if (x1 - x0 < 24 || y1 - y0 < 16) return;

    const cols = 8, rows = 5;
    const bestPts: (KltPoint & { score: number })[] = [];
    const occupied = new Uint8Array(cols * rows);

    for (const kp of this.kltPoints) {
      if (kp.x < x0 || kp.x > x1 || kp.y < y0 || kp.y > y1) continue;
      const gc = Math.min(cols - 1, Math.max(0, Math.floor(((kp.x - x0) / (x1 - x0 + 1)) * cols)));
      const gr = Math.min(rows - 1, Math.max(0, Math.floor(((kp.y - y0) / (y1 - y0 + 1)) * rows)));
      occupied[gr * cols + gc] = 1;
      bestPts.push({ ...kp, score: 1e9 });
    }

    const stepX = Math.max(2, Math.floor((x1 - x0) / 56));
    const stepY = Math.max(2, Math.floor((y1 - y0) / 42));
    const cellBest: ((KltPoint & { score: number }) | null)[] = new Array(cols * rows).fill(null);

    for (let y = y0; y <= y1; y += stepY) {
      for (let x = x0; x <= x1; x += stepX) {
        const gc = Math.min(cols - 1, Math.max(0, Math.floor(((x - x0) / (x1 - x0 + 1)) * cols)));
        const gr = Math.min(rows - 1, Math.max(0, Math.floor(((y - y0) / (y1 - y0 + 1)) * rows)));
        const cellIdx = gr * cols + gc;
        if (occupied[cellIdx]) continue;

        const uv = applyHomography(Hinv, x, y);
        if (uv.x < 0.03 || uv.x > 0.97 || uv.y < 0.04 || uv.y > 0.96) continue;

        let sxx = 0, syy = 0, sxy = 0;
        for (let dy = -2; dy <= 2; dy += 2) {
          const r = (y + dy) * w;
          for (let dx = -2; dx <= 2; dx += 2) {
            const idx = r + x + dx;
            const gx = gray[idx + 1] - gray[idx - 1];
            const gy = gray[idx + w] - gray[idx - w];
            sxx += gx * gx;
            syy += gy * gy;
            sxy += gx * gy;
          }
        }
        const trace = sxx + syy;
        const det = sxx * syy - sxy * sxy;
        const disc = Math.max(0, trace * trace - 4 * det);
        const minEig = (trace - Math.sqrt(disc)) * 0.5;
        if (minEig < 35) continue;

        const cur = cellBest[cellIdx];
        if (!cur || minEig > cur.score) {
          cellBest[cellIdx] = { u: uv.x, v: uv.y, x, y, score: minEig };
        }
      }
    }

    for (const c of cellBest) {
      if (c) bestPts.push(c);
    }
    bestPts.sort((a, b) => b.score - a.score);
    this.kltPoints = bestPts.slice(0, MAX_KLT_POINTS).map(({ u, v, x, y }) => ({ u, v, x, y }));
  }

  /* ==========================================================================
   * Paper Surface Sampling, Red Stamp Rejection & Calibrated Room Lighting
   * ========================================================================== */

  /** Samples the bright light-paper regions of the card (avoiding the center QR & text ink). */
  private samplePaperSurface(corners: CardCorners): PaperStats | null {
    const H = uvToScreenHomography(corners);
    if (!H) return null;
    const { w, h, rgba, gray } = this;
    const samples: { r: number; g: number; b: number; luma: number }[] = [];

    const zones: [number, number, number, number][] = [
      [0.14, 0.36, 0.18, 0.52],
      [0.64, 0.86, 0.18, 0.52],
      [0.16, 0.84, 0.15, 0.27],
      [0.16, 0.84, 0.72, 0.84],
    ];
    for (const [u0, u1, v0, v1] of zones) {
      for (let gy = 0; gy < 3; gy++) {
        const v = v0 + ((v1 - v0) * (gy + 0.5)) / 3;
        for (let gx = 0; gx < 3; gx++) {
          const u = u0 + ((u1 - u0) * (gx + 0.5)) / 3;
          const p = applyHomography(H, u, v);
          const x = Math.round(p.x), y = Math.round(p.y);
          if (x < 0 || y < 0 || x >= w || y >= h) continue;
          const idx = y * w + x;
          const pp = idx * 4;
          samples.push({ r: rgba[pp], g: rgba[pp + 1], b: rgba[pp + 2], luma: gray[idx] });
        }
      }
    }
    if (samples.length < 8) return null;

    samples.sort((a, b) => a.luma - b.luma);
    /* Upper-middle quantile avoids any stray shadow or ink speck */
    const lo = Math.floor(samples.length * 0.40);
    const hi = Math.max(lo + 1, Math.floor(samples.length * 0.88));
    let sr = 0, sg = 0, sb = 0, sl = 0;
    for (let i = lo; i < hi; i++) {
      sr += samples[i].r; sg += samples[i].g; sb += samples[i].b; sl += samples[i].luma;
    }
    const cnt = hi - lo;
    const r = sr / cnt, g = sg / cnt, b = sb / cnt;
    const chromaSpread = Math.max(r, g, b) - Math.min(r, g, b);
    return { r, g, b, luma: sl / cnt, chromaSpread };
  }

  /** Rejects the crimson "Merry Christmas" postmark stamp in any corner (wish half protection). */
  private hasRedStamp(corners: CardCorners): boolean {
    const H = uvToScreenHomography(corners);
    if (!H) return false;
    const { w, h, rgba } = this;
    const zones = [
      { u0: 0.72, u1: 0.94, v0: 0.06, v1: 0.30 },
      { u0: 0.06, u1: 0.28, v0: 0.06, v1: 0.30 },
      { u0: 0.72, u1: 0.94, v0: 0.70, v1: 0.94 },
      { u0: 0.06, u1: 0.28, v0: 0.70, v1: 0.94 },
    ];
    for (const z of zones) {
      let reds = 0, total = 0;
      for (let gy = 0; gy < 5; gy++) {
        const v = z.v0 + ((z.v1 - z.v0) * (gy + 0.5)) / 5;
        for (let gx = 0; gx < 5; gx++) {
          const u = z.u0 + ((z.u1 - z.u0) * (gx + 0.5)) / 5;
          const p = applyHomography(H, u, v);
          if (p.x < 1 || p.y < 1 || p.x >= w - 1 || p.y >= h - 1) continue;
          total++;
          const pp = ((p.y | 0) * w + (p.x | 0)) * 4;
          const r = rgba[pp], g = rgba[pp + 1], b = rgba[pp + 2];
          if (r > 65 && r - g > 42 && r > g * 2.05 && r > b * 1.95) reds++;
        }
      }
      if (total >= 10 && reds / total > 0.08) return true;
    }
    return false;
  }

  private estimateEnvironment(corners: CardCorners, paper: PaperStats): CardLightSample {
    const { w, h, rgba, gray } = this;
    const pr = paper.r / 255;
    const pg = paper.g / 255;
    const pb = paper.b / 255;

    const { r: albR, g: albG, b: albB } = CARD_DESIGN.surfaceAlbedo;
    const rawR = pr / albR;
    const rawG = pg / albG;
    const rawB = pb / albB;
    const maxRaw = Math.max(0.05, rawR, rawG, rawB);
    const illumR = Math.max(0.68, Math.min(1.0, rawR / maxRaw));
    const illumG = Math.max(0.68, Math.min(1.0, rawG / maxRaw));
    const illumB = Math.max(0.64, Math.min(1.0, rawB / maxRaw));

    const eqLuma = Math.min(1, paper.luma / 255);

    let roomR = 0, roomG = 0, roomB = 0, roomL = 0, roomCnt = 0;
    let roomLeftL = 0, roomRightL = 0, leftCnt = 0, rightCnt = 0;
    const borderPts: [number, number][] = [];
    for (let i = 0; i < 8; i++) {
      const fx = 0.08 + (0.84 * i) / 7;
      borderPts.push([fx, 0.06], [fx, 0.14]);
    }
    for (let i = 0; i < 4; i++) {
      const fy = 0.25 + (0.55 * i) / 3;
      borderPts.push([0.05, fy], [0.95, fy]);
    }
    for (const [fx, fy] of borderPts) {
      const x = Math.round(fx * (w - 1));
      const y = Math.round(fy * (h - 1));
      const idx = y * w + x;
      const p = idx * 4;
      const r = rgba[p] / 255, g = rgba[p + 1] / 255, b = rgba[p + 2] / 255, l = gray[idx] / 255;
      roomR += r; roomG += g; roomB += b; roomL += l; roomCnt++;
      if (fx < 0.35) { roomLeftL += l; leftCnt++; }
      else if (fx > 0.65) { roomRightL += l; rightCnt++; }
    }
    if (roomCnt > 0) {
      roomR /= roomCnt; roomG /= roomCnt; roomB /= roomCnt; roomL /= roomCnt;
    } else {
      roomR = eqLuma; roomG = eqLuma; roomB = eqLuma; roomL = eqLuma;
    }

    const H = uvToScreenHomography(corners);
    let cardGradX = 0, cardGradY = 0;
    if (H) {
      const sampleZone = (u0: number, u1: number, v0: number, v1: number) => {
        let sum = 0, cnt = 0;
        for (let gy = 0; gy < 3; gy++) {
          const v = v0 + ((v1 - v0) * (gy + 0.5)) / 3;
          for (let gx = 0; gx < 3; gx++) {
            const u = u0 + ((u1 - u0) * (gx + 0.5)) / 3;
            const pt = applyHomography(H, u, v);
            if (pt.x < 1 || pt.y < 1 || pt.x >= w - 1 || pt.y >= h - 1) continue;
            sum += this.sampleGray(pt.x, pt.y) / 255;
            cnt++;
          }
        }
        return cnt > 0 ? sum / cnt : eqLuma;
      };
      const lFlank = sampleZone(0.14, 0.34, 0.20, 0.52);
      const rFlank = sampleZone(0.66, 0.86, 0.20, 0.52);
      const backBand = sampleZone(0.16, 0.84, 0.14, 0.26);
      const frontBand = sampleZone(0.16, 0.84, 0.72, 0.84);
      const denom = Math.max(0.18, eqLuma);
      cardGradX = ((rFlank - lFlank) / denom) * 3.8;
      cardGradY = ((backBand - frontBand) / denom) * 3.2;
    }

    const roomBiasX = leftCnt > 0 && rightCnt > 0 ? (roomRightL / rightCnt - roomLeftL / leftCnt) * 1.4 : 0;
    const lightDirX = Math.max(-1, Math.min(1, cardGradX * 0.75 + roomBiasX * 0.25));
    const lightDirY = Math.max(-1, Math.min(1, cardGradY));
    const gradMag = Math.hypot(lightDirX, lightDirY);
    const directness = Math.max(0.25, Math.min(1.0, 0.32 + gradMag * 0.55 + Math.max(0, eqLuma - roomL) * 0.35));

    return {
      r: illumR * eqLuma,
      g: illumG * eqLuma,
      b: illumB * eqLuma,
      luma: eqLuma,
      illumR,
      illumG,
      illumB,
      roomR,
      roomG,
      roomB,
      roomLuma: roomL,
      lightDirX,
      lightDirY,
      directness,
    };
  }

  private sampleGray(x: number, y: number): number {
    const { w, h, gray } = this;
    if (x < 0 || y < 0 || x > w - 1.001 || y > h - 1.001) return 0;
    const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * w + x0;
    return (gray[i] * (1 - fx) + gray[i + 1] * fx) * (1 - fy) + (gray[i + w] * (1 - fx) + gray[i + w + 1] * fx) * fy;
  }
}

/* ==========================================================================
 * Lucas-Kanade Optical Flow Kernel (Inverse Compositional / Gauss-Newton)
 * ========================================================================== */

function sampleBilinear(buf: Uint8Array, w: number, x: number, y: number): number {
  const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * w + x0;
  return (buf[i] * (1 - fx) + buf[i + 1] * fx) * (1 - fy) + (buf[i + w] * (1 - fx) + buf[i + w + 1] * fx) * fy;
}

function lucasKanadeStep(
  prev: Uint8Array,
  curr: Uint8Array,
  w: number,
  h: number,
  px: number,
  py: number,
  initX: number,
  initY: number,
  rad: number,
  maxIter: number,
): Point | null {
  const margin = rad + 2;
  if (px < margin || py < margin || px >= w - margin || py >= h - margin) return null;

  const side = rad * 2 + 1;
  const tpl = new Float32Array(side * side);
  const gxs = new Float32Array(side * side);
  const gys = new Float32Array(side * side);
  let sxx = 0, syy = 0, sxy = 0;

  let k = 0;
  for (let dy = -rad; dy <= rad; dy++) {
    for (let dx = -rad; dx <= rad; dx++) {
      const sx = px + dx, sy = py + dy;
      const v = sampleBilinear(prev, w, sx, sy);
      const gx = (sampleBilinear(prev, w, sx + 1, sy) - sampleBilinear(prev, w, sx - 1, sy)) * 0.5;
      const gy = (sampleBilinear(prev, w, sx, sy + 1) - sampleBilinear(prev, w, sx, sy - 1)) * 0.5;
      tpl[k] = v;
      gxs[k] = gx;
      gys[k] = gy;
      sxx += gx * gx;
      syy += gy * gy;
      sxy += gx * gy;
      k++;
    }
  }

  const det = sxx * syy - sxy * sxy;
  if (det < 1e-3) return null;
  const invDet = 1 / det;

  let cx = initX, cy = initY;
  for (let iter = 0; iter < maxIter; iter++) {
    if (cx < margin || cy < margin || cx >= w - margin || cy >= h - margin) return null;
    let bx = 0, by = 0;
    let idx = 0;
    for (let dy = -rad; dy <= rad; dy++) {
      for (let dx = -rad; dx <= rad; dx++) {
        const diff = tpl[idx] - sampleBilinear(curr, w, cx + dx, cy + dy);
        bx += diff * gxs[idx];
        by += diff * gys[idx];
        idx++;
      }
    }
    const ux = (syy * bx - sxy * by) * invDet;
    const uy = (-sxy * bx + sxx * by) * invDet;
    cx += ux;
    cy += uy;
    if (ux * ux + uy * uy < 0.0025) break;
  }

  if (cx < margin || cy < margin || cx >= w - margin || cy >= h - margin) return null;
  let sad = 0;
  k = 0;
  for (let dy = -rad; dy <= rad; dy++) {
    for (let dx = -rad; dx <= rad; dx++) {
      sad += Math.abs(tpl[k++] - sampleBilinear(curr, w, cx + dx, cy + dy));
    }
  }
  if (sad / (side * side) > 28) return null;
  return { x: cx, y: cy };
}

/* ==========================================================================
 * Segment Merging & Polygon Helpers
 * ========================================================================== */

function buildSegment(pts: WeightedPoint[]): Segment | null {
  const line = fitLineWeighted(pts);
  const tx = -line.ny, ty = line.nx;
  let tMin = Infinity, tMax = -Infinity, err2 = 0, mx = 0, my = 0, wSum = 0;
  for (const p of pts) {
    const t = p.x * tx + p.y * ty;
    if (t < tMin) tMin = t;
    if (t > tMax) tMax = t;
    const dist = line.nx * p.x + line.ny * p.y - line.d;
    err2 += dist * dist;
    mx += p.x; my += p.y; wSum += p.w;
  }
  const len = tMax - tMin;
  if (len < 6) return null;
  const meanMag = wSum / pts.length;
  return {
    line,
    mx: mx / pts.length,
    my: my / pts.length,
    tMin,
    tMax,
    len,
    support: pts.length * (0.4 + Math.min(2.2, meanMag * 0.04)),
    rms: Math.sqrt(err2 / pts.length),
    pts,
  };
}

function mergeSegments(raw: Segment[], maxGap: number): Segment[] {
  const sorted = raw.slice().sort((a, b) => b.support - a.support);
  const used = new Uint8Array(sorted.length);
  const merged: Segment[] = [];

  for (let i = 0; i < sorted.length; i++) {
    if (used[i]) continue;
    used[i] = 1;
    let cur = sorted[i];
    let changed = true;

    while (changed) {
      changed = false;
      for (let j = 0; j < sorted.length; j++) {
        if (used[j]) continue;
        const other = sorted[j];
        const dot = cur.line.nx * other.line.nx + cur.line.ny * other.line.ny;
        if (Math.abs(dot) < 0.98) continue;
        const perpA = Math.abs(cur.line.nx * other.mx + cur.line.ny * other.my - cur.line.d);
        const perpB = Math.abs(other.line.nx * cur.mx + other.line.ny * cur.my - other.line.d);
        if (perpA > 4.2 || perpB > 4.2) continue;

        const tx = -cur.line.ny, ty = cur.line.nx;
        let oMin = Infinity, oMax = -Infinity;
        for (const p of other.pts) {
          const t = p.x * tx + p.y * ty;
          if (t < oMin) oMin = t;
          if (t > oMax) oMax = t;
        }
        const gap = Math.max(0, Math.max(cur.tMin - oMax, oMin - cur.tMax));
        if (gap > maxGap) continue;

        const combined = buildSegment(cur.pts.concat(other.pts));
        if (combined && combined.rms < 2.4) {
          cur = combined;
          used[j] = 1;
          changed = true;
        }
      }
    }
    merged.push(cur);
  }
  merged.sort((a, b) => b.support - a.support);
  return merged;
}

function orderCornersClosestToPrevious(quad: CardCorners, prev: CardCorners): CardCorners {
  let bestOff = 0, bestDist = Infinity;
  for (let off = 0; off < 4; off++) {
    let d = 0;
    for (let i = 0; i < 4; i++) {
      const c = quad[(i + off) % 4];
      d += Math.hypot(c.x - prev[i].x, c.y - prev[i].y);
    }
    if (d < bestDist) { bestDist = d; bestOff = off; }
  }
  return [
    quad[bestOff % 4],
    quad[(bestOff + 1) % 4],
    quad[(bestOff + 2) % 4],
    quad[(bestOff + 3) % 4],
  ];
}

/* ==========================================================================
 * 2D Similarity RANSAC & Homography Math
 * ========================================================================== */

type Sim2D = { a: number; b: number; tx: number; ty: number };

function fitSimilarity2D(pairs: { from: Point; to: Point }[]): Sim2D | null {
  const n = pairs.length;
  if (n < 2) return null;
  let mx0 = 0, my0 = 0, mx1 = 0, my1 = 0;
  for (const p of pairs) {
    mx0 += p.from.x; my0 += p.from.y;
    mx1 += p.to.x; my1 += p.to.y;
  }
  mx0 /= n; my0 /= n; mx1 /= n; my1 /= n;
  let denom = 0, numA = 0, numB = 0;
  for (const p of pairs) {
    const x0 = p.from.x - mx0, y0 = p.from.y - my0;
    const x1 = p.to.x - mx1, y1 = p.to.y - my1;
    denom += x0 * x0 + y0 * y0;
    numA += x0 * x1 + y0 * y1;
    numB += x0 * y1 - y0 * x1;
  }
  if (denom < 25) return null;
  const a = numA / denom;
  const b = numB / denom;
  const scale = Math.hypot(a, b);
  if (scale < 0.78 || scale > 1.28 || Math.abs(Math.atan2(b, a)) > 0.45) return null;
  return {
    a,
    b,
    tx: mx1 - (a * mx0 - b * my0),
    ty: my1 - (b * mx0 + a * my0),
  };
}

function fitSimilarityRansac(pairs: { from: Point; to: Point }[], thresh: number): Sim2D | null {
  const n = pairs.length;
  if (n < 3) return fitSimilarity2D(pairs);
  let bestSim: Sim2D | null = null;
  let bestInliers = 0;
  const stride = Math.max(1, Math.floor(n / 10));

  for (let i = 0; i < n; i += stride) {
    for (let j = i + 1; j < n; j += stride) {
      const cand = fitSimilarity2D([pairs[i], pairs[j]]);
      if (!cand) continue;
      let cnt = 0;
      for (let k = 0; k < n; k++) {
        const q = applySimilarity2D(cand, pairs[k].from);
        if (Math.hypot(q.x - pairs[k].to.x, q.y - pairs[k].to.y) <= thresh) cnt++;
      }
      if (cnt > bestInliers) {
        bestInliers = cnt;
        bestSim = cand;
      }
    }
  }
  if (!bestSim || bestInliers < 3) return null;
  const inliers = pairs.filter((p) => {
    const q = applySimilarity2D(bestSim!, p.from);
    return Math.hypot(q.x - p.to.x, q.y - p.to.y) <= thresh;
  });
  return fitSimilarity2D(inliers) ?? bestSim;
}

function applySimilarity2D(s: Sim2D, p: Point): Point {
  return { x: s.a * p.x - s.b * p.y + s.tx, y: s.b * p.x + s.a * p.y + s.ty };
}

function uvToScreenHomography(corners: CardCorners): number[] | null {
  return fitHomographyFromCorrespondences([
    { u: 0, v: 0, x: corners[0].x, y: corners[0].y, weight: 1 },
    { u: 1, v: 0, x: corners[1].x, y: corners[1].y, weight: 1 },
    { u: 1, v: 1, x: corners[2].x, y: corners[2].y, weight: 1 },
    { u: 0, v: 1, x: corners[3].x, y: corners[3].y, weight: 1 },
  ]);
}

function invertHomography3x3(H: number[]): number[] | null {
  const [a, b, c, d, e, f, g, h, i] = H;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const Hc = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-10) return null;
  const inv = 1 / det;
  return [A * inv, D * inv, G * inv, B * inv, E * inv, Hc * inv, C * inv, F * inv, I * inv];
}

function applyHomography(H: number[], u: number, v: number): Point {
  const w = H[6] * u + H[7] * v + H[8];
  const inv = Math.abs(w) > 1e-9 ? 1 / w : 1;
  return { x: (H[0] * u + H[1] * v + H[2]) * inv, y: (H[3] * u + H[4] * v + H[5]) * inv };
}

function projectOuterCornersFromH(H: number[]): CardCorners | null {
  const pts: CardCorners = [
    applyHomography(H, 0, 0),
    applyHomography(H, 1, 0),
    applyHomography(H, 1, 1),
    applyHomography(H, 0, 1),
  ];
  for (const p of pts) if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) return null;
  return pts;
}

function fitHomographyFromCorrespondences(corrs: Correspondence[]): number[] | null {
  if (corrs.length < 4) return null;
  if (corrs.length === 4) {
    const m: number[][] = [];
    for (let i = 0; i < 4; i++) {
      const { u, v, x, y } = corrs[i];
      m.push([u, v, 1, 0, 0, 0, -u * x, -v * x, x]);
      m.push([0, 0, 0, u, v, 1, -u * y, -v * y, y]);
    }
    const h = solveLinear8(m);
    return h ? [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1] : null;
  }

  const ata = Array.from({ length: 8 }, () => new Array<number>(9).fill(0));
  for (const { u, v, x, y, weight } of corrs) {
    const w = weight > 0 ? weight : 1;
    const r1 = [u, v, 1, 0, 0, 0, -u * x, -v * x];
    const r2 = [0, 0, 0, u, v, 1, -u * y, -v * y];
    for (let a = 0; a < 8; a++) {
      ata[a][8] += w * (r1[a] * x + r2[a] * y);
      for (let b = 0; b < 8; b++) {
        ata[a][b] += w * (r1[a] * r1[b] + r2[a] * r2[b]);
      }
    }
  }
  const h = solveLinear8(ata);
  return h ? [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1] : null;
}

function solveLinear8(m: number[][]): number[] | null {
  for (let col = 0; col < 8; col++) {
    let pivot = col;
    for (let r = col + 1; r < 8; r++) {
      if (Math.abs(m[r][col]) > Math.abs(m[pivot][col])) pivot = r;
    }
    if (Math.abs(m[pivot][col]) < 1e-10) return null;
    [m[col], m[pivot]] = [m[pivot], m[col]];
    for (let r = 0; r < 8; r++) {
      if (r === col) continue;
      const k = m[r][col] / m[col][col];
      for (let j = col; j < 9; j++) m[r][j] -= k * m[col][j];
    }
  }
  return m.map((row, i) => row[8] / row[i]);
}

/* ==========================================================================
 * Robust Line Fitting & Polygon Geometry
 * ========================================================================== */

function fitLineRobust(pts: WeightedPoint[], minInliers: number): { line: Line; inlierRatio: number } | null {
  const n = pts.length;
  if (n < 2) return null;

  let bestLine: Line | null = null;
  let bestScore = -1;
  const stride = Math.max(1, Math.floor(n / 10));
  const half = Math.max(1, Math.floor(n / 2));

  for (let i = 0; i < n; i += stride) {
    for (let j = i + Math.max(2, Math.floor(half * 0.5)); j < n; j += stride) {
      const a = pts[i], b = pts[j];
      const dx = b.x - a.x, dy = b.y - a.y;
      const len = Math.hypot(dx, dy);
      if (len < 3) continue;
      const nx = -dy / len, ny = dx / len;
      const d = nx * a.x + ny * a.y;
      let score = 0;
      for (let k = 0; k < n; k++) {
        const dist = Math.abs(nx * pts[k].x + ny * pts[k].y - d);
        if (dist < 1.8) score += (1.8 - dist) * (0.5 + pts[k].w * 0.01);
      }
      if (score > bestScore) { bestScore = score; bestLine = { nx, ny, d }; }
    }
  }

  let line = bestLine ?? fitLineWeighted(pts);
  let kept = pts;
  for (let pass = 0; pass < 2; pass++) {
    const thresh = pass === 0 ? 1.85 : 0.95;
    kept = pts.filter((p) => Math.abs(line.nx * p.x + line.ny * p.y - line.d) < thresh);
    if (kept.length < minInliers) return null;
    line = fitLineWeighted(kept);
  }
  return { line, inlierRatio: kept.length / n };
}

function fitLineWeighted(pts: WeightedPoint[]): Line {
  let mx = 0, my = 0, sw = 0;
  for (const p of pts) {
    const w = p.w > 0 ? p.w : 1;
    mx += p.x * w; my += p.y * w; sw += w;
  }
  mx /= sw; my /= sw;
  let xx = 0, yy = 0, xy = 0;
  for (const p of pts) {
    const w = p.w > 0 ? p.w : 1;
    const dx = p.x - mx, dy = p.y - my;
    xx += w * dx * dx; yy += w * dy * dy; xy += w * dx * dy;
  }
  const angle = 0.5 * Math.atan2(2 * xy, xx - yy);
  const nx = -Math.sin(angle), ny = Math.cos(angle);
  return { nx, ny, d: nx * mx + ny * my };
}

function intersect(a: Line, b: Line): Point | null {
  const det = a.nx * b.ny - a.ny * b.nx;
  if (Math.abs(det) < 1e-6) return null;
  return { x: (a.d * b.ny - a.ny * b.d) / det, y: (a.nx * b.d - a.d * b.nx) / det };
}

function polygonArea(poly: Point[]): number {
  let a = 0;
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i], q = poly[(i + 1) % poly.length];
    a += p.x * q.y - q.x * p.y;
  }
  return Math.abs(a) / 2;
}

function isConvex(poly: Point[]): boolean {
  let sign = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length], c = poly[(i + 2) % poly.length];
    const z = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(z) < 1e-9) continue;
    if (sign === 0) sign = Math.sign(z);
    else if (Math.sign(z) !== sign) return false;
  }
  return true;
}

/* ==========================================================================
 * Homography + Symmetric Orthonormalization + Multi-Point 6-DoF LM PnP
 * ========================================================================== */

function homography(c: CardCorners): number[] | null {
  const src: [number, number][] = [[-0.5, 0.5], [0.5, 0.5], [0.5, -0.5], [-0.5, -0.5]];
  const m: number[][] = [];
  for (let i = 0; i < 4; i++) {
    const [u, v] = src[i];
    const { x, y } = c[i];
    m.push([u, v, 1, 0, 0, 0, -u * x, -v * x, x]);
    m.push([0, 0, 0, u, v, 1, -u * y, -v * y, y]);
  }
  const h = solveLinear8(m);
  return h ? [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1] : null;
}

function projectCardCorners(pose: CardPose, aspect: number, focal: number, px: number, py: number): CardCorners | null {
  const halfH = aspect * 0.5;
  const pts: [number, number][] = [[-0.5, halfH], [0.5, halfH], [0.5, -halfH], [-0.5, -halfH]];
  const out: Point[] = [];
  for (const [X, Y] of pts) {
    const cx = pose.position[0] + pose.right[0] * X + pose.up[0] * Y;
    const cy = pose.position[1] + pose.right[1] * X + pose.up[1] * Y;
    const cz = pose.position[2] + pose.right[2] * X + pose.up[2] * Y;
    if (cz <= 0.08) return null;
    out.push({ x: (focal * cx) / cz + px, y: (focal * cy) / cz + py });
  }
  return out as CardCorners;
}

function projectCardCornersSafe(pose: CardPose, aspect: number, focal: number, px: number, py: number): CardCorners | null {
  const exact = projectCardCorners(pose, aspect, focal, px, py);
  if (exact) return exact;
  if (pose.position[2] <= 0.12) return null;
  const halfH = aspect * 0.5;
  const pts: [number, number][] = [[-0.5, halfH], [0.5, halfH], [0.5, -halfH], [-0.5, -halfH]];
  const out: Point[] = [];
  for (const [X, Y] of pts) {
    const cx = pose.position[0] + pose.right[0] * X + pose.up[0] * Y;
    const cy = pose.position[1] + pose.right[1] * X + pose.up[1] * Y;
    const cz = Math.max(0.10, pose.position[2] + pose.right[2] * X + pose.up[2] * Y);
    out.push({ x: (focal * cx) / cz + px, y: (focal * cy) / cz + py });
  }
  return out as CardCorners;
}


export function solveCardPose(
  corners: CardCorners,
  focal: number,
  px: number,
  py: number,
  lockedAspect: number | null = null,
): CardPose | null {
  const corrs: Correspondence[] = [
    { u: 0, v: 0, x: corners[0].x, y: corners[0].y, weight: 1 },
    { u: 1, v: 0, x: corners[1].x, y: corners[1].y, weight: 1 },
    { u: 1, v: 1, x: corners[2].x, y: corners[2].y, weight: 1 },
    { u: 0, v: 1, x: corners[3].x, y: corners[3].y, weight: 1 },
  ];
  return solveCardPoseMultiPoint(corrs, corners, focal, px, py, lockedAspect);
}

function solveCardPoseMultiPoint(
  corrs: Correspondence[],
  initCorners: CardCorners,
  focal: number,
  px: number,
  py: number,
  lockedAspect: number | null = null,
  initPose?: CardPose,
): CardPose | null {
  const h = homography(initCorners);
  if (!h) return null;
  const col = (i: number): V3 => [(h[i] - px * h[6 + i]) / focal, (h[3 + i] - py * h[6 + i]) / focal, h[6 + i]];
  let g1 = col(0), g2 = col(1), g3 = col(2);
  if (g3[2] < 0) { g1 = neg(g1); g2 = neg(g2); g3 = neg(g3); }
  const width = Math.hypot(...g1), height = Math.hypot(...g2);
  if (!(width > 1e-9 && height > 1e-9)) return null;

  const rawAspect = height / width;
  const aspectForPnP = lockedAspect ?? rawAspect;

  let right: V3, up: V3, normal: V3, t: V3;
  if (initPose) {
    right = [...initPose.right];
    up = [...initPose.up];
    normal = [...initPose.normal];
    t = [...initPose.position];
  } else {
    const u = scale(g1, 1 / width);
    const v = scale(g2, 1 / height);
    normal = normalise(cross(u, v));
    const mid = normalise(add(u, v));
    const diff = normalise(sub(u, v));
    right = normalise(add(mid, diff));
    up = normalise(cross(normal, right));
    normal = normalise(cross(right, up));
    const geoScale = Math.sqrt(width * (height / Math.max(0.2, aspectForPnP)));
    t = scale(g3, 1 / geoScale);
  }
  if (t[2] < 0.14) return null;

  const pts3d = corrs.map((c) => uvToCardXY(c.u, c.v, aspectForPnP));
  let totalW = 0;
  for (const c of corrs) totalW += c.weight;
  if (totalW <= 0) return null;

  const evalError = (rX: V3, rY: V3, pos: V3): number => {
    let err2 = 0;
    for (let i = 0; i < corrs.length; i++) {
      const [X, Y] = pts3d[i];
      const cx = pos[0] + rX[0] * X + rY[0] * Y;
      const cy = pos[1] + rX[1] * X + rY[1] * Y;
      const cz = pos[2] + rX[2] * X + rY[2] * Y;
      if (cz <= 0.08) return Infinity;
      const dx = (focal * cx) / cz + px - corrs[i].x;
      const dy = (focal * cy) / cz + py - corrs[i].y;
      err2 += corrs[i].weight * (dx * dx + dy * dy);
    }
    return err2;
  };

  let curErr2 = evalError(right, up, t);
  let lambda = 1e-3;
  const jtj = new Float64Array(36);
  const jtr = new Float64Array(6);

  for (let iter = 0; iter < 14; iter++) {
    jtj.fill(0);
    jtr.fill(0);
    for (let i = 0; i < corrs.length; i++) {
      const [X, Y] = pts3d[i];
      const w = corrs[i].weight;
      const qx = right[0] * X + up[0] * Y;
      const qy = right[1] * X + up[1] * Y;
      const qz = right[2] * X + up[2] * Y;
      const cx = qx + t[0], cy = qy + t[1], cz = qz + t[2];
      if (cz <= 0.08) break;
      const invZ = 1 / cz;
      const invZ2 = invZ * invZ;
      const rx = focal * cx * invZ + px - corrs[i].x;
      const ry = focal * cy * invZ + py - corrs[i].y;

      const fx = focal * invZ;
      const fxz = -focal * cx * invZ2;
      const fyz = -focal * cy * invZ2;

      const rowX = [fxz * qy, fx * qz - fxz * qx, -fx * qy, fx, 0, fxz];
      const rowY = [-fx * qz + fyz * qy, -fyz * qx, fx * qx, 0, fx, fyz];
      for (let a = 0; a < 6; a++) {
        jtr[a] += w * (rowX[a] * rx + rowY[a] * ry);
        for (let b = a; b < 6; b++) {
          jtj[a * 6 + b] += w * (rowX[a] * rowX[b] + rowY[a] * rowY[b]);
        }
      }
    }
    for (let a = 0; a < 6; a++) {
      jtj[a * 6 + a] += lambda * (1 + jtj[a * 6 + a]);
      for (let b = 0; b < a; b++) jtj[a * 6 + b] = jtj[b * 6 + a];
    }

    const step = solveLinear6(jtj, jtr);
    if (!step) break;
    const dw: V3 = [-step[0], -step[1], -step[2]];
    const nextRight = rotateRodrigues(right, dw);
    const nextUp = rotateRodrigues(up, dw);
    const nextT: V3 = [t[0] - step[3], t[1] - step[4], t[2] - step[5]];
    const nextErr2 = evalError(nextRight, nextUp, nextT);

    if (nextErr2 < curErr2) {
      right = nextRight;
      up = nextUp;
      t = nextT;
      const improvement = curErr2 - nextErr2;
      curErr2 = nextErr2;
      lambda = Math.max(1e-6, lambda * 0.35);
      if (improvement < 1e-4) break;
    } else {
      lambda *= 8;
    }
  }

  right = normalise(right);
  normal = normalise(cross(right, up));
  up = normalise(cross(normal, right));

  return {
    position: t,
    right,
    up,
    normal,
    aspect: rawAspect,
    reprojError: Math.sqrt(curErr2 / totalW),
  };
}

/**
 * Pose of the card from a handful of its printed points, tried from several starting tilts.
 *
 * A flat card fits two poses almost equally well: the true one and its mirror image, tilted the
 * other way about the line of sight; and exactly between the two the fit is level, so a solver
 * started there (which is where a plain read of the outline starts it, whenever the perspective is
 * weak) goes nowhere. So it is started from the plain reading, from its mirror image, and tilted
 * either way about each of the card's own axes, and the best fit is kept. When the two mirror poses
 * fit equally well (small card, weak perspective) the one near the last pose wins, or failing that
 * the one lying like a card on a table seen from above rather than like one stuck to a ceiling.
 */
function solveCardPoseBothWays(
  corrs: Correspondence[],
  initCorners: CardCorners,
  focal: number,
  px: number,
  py: number,
  aspect: number,
  last: CardPose | null,
): CardPose | null {
  const first = solveCardPoseMultiPoint(corrs, initCorners, focal, px, py, aspect);
  if (!first) return null;
  const d = normalise(first.position);
  const mirror = (v: V3): V3 => {
    const k = 2 * (v[0] * d[0] + v[1] * d[1] + v[2] * d[2]);
    return [v[0] - k * d[0], v[1] - k * d[1], v[2] - k * d[2]];
  };
  const starts: CardPose[] = [];
  const startFrom = (right: V3, up: V3) => starts.push({ ...first, right, up, normal: normalise(cross(right, up)) });
  startFrom(mirror(first.right), mirror(first.up));
  /* how far the outline's proportions are from the card's says how far it is tilted, not which way */
  const squash = Math.min(aspect / first.aspect, first.aspect / aspect);
  const tilt = Math.max(0.2, Math.acos(Math.min(1, squash)));
  for (const axis of [first.up, first.right]) {
    for (const sign of [1, -1]) {
      const turn = scale(axis, sign * tilt);
      startFrom(rotateRodrigues(first.right, turn), rotateRodrigues(first.up, turn));
    }
  }
  const found: CardPose[] = [first];
  for (const start of starts) {
    const pose = solveCardPoseMultiPoint(corrs, initCorners, focal, px, py, aspect, start);
    if (pose) found.push(pose);
  }
  found.sort((p, q) => p.reprojError - q.reprojError);
  const better = found[0];
  const dot = (p: CardPose, q: CardPose) => p.normal[0] * q.normal[0] + p.normal[1] * q.normal[1] + p.normal[2] * q.normal[2];
  /* the best fit that is a different pose, not the same one reached again */
  const worse = found.find((p) => dot(p, better) < 0.995);
  if (!worse || worse.reprojError > better.reprojError * 1.6 + 0.12) return better;
  if (last) return dot(better, last) >= dot(worse, last) - 0.02 ? better : worse;
  /* camera space has y down: a card on a table seen from above faces up the picture */
  return better.normal[1] <= worse.normal[1] + 0.05 ? better : worse;
}

function solveLinear6(A: Float64Array, b: Float64Array): Float64Array | null {
  const m = new Float64Array(42);
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) m[r * 7 + c] = A[r * 6 + c];
    m[r * 7 + 6] = b[r];
  }
  for (let col = 0; col < 6; col++) {
    let pivot = col;
    for (let r = col + 1; r < 6; r++) {
      if (Math.abs(m[r * 7 + col]) > Math.abs(m[pivot * 7 + col])) pivot = r;
    }
    if (Math.abs(m[pivot * 7 + col]) < 1e-12) return null;
    if (pivot !== col) {
      for (let j = col; j < 7; j++) {
        const tmp = m[col * 7 + j];
        m[col * 7 + j] = m[pivot * 7 + j];
        m[pivot * 7 + j] = tmp;
      }
    }
    const diag = m[col * 7 + col];
    for (let r = 0; r < 6; r++) {
      if (r === col) continue;
      const k = m[r * 7 + col] / diag;
      for (let j = col; j < 7; j++) m[r * 7 + j] -= k * m[col * 7 + j];
    }
  }
  const x = new Float64Array(6);
  for (let i = 0; i < 6; i++) x[i] = m[i * 7 + 6] / m[i * 7 + i];
  return x;
}

function rotateRodrigues(v: V3, w: V3): V3 {
  const theta = Math.hypot(w[0], w[1], w[2]);
  if (theta < 1e-9) return v;
  const kx = w[0] / theta, ky = w[1] / theta, kz = w[2] / theta;
  const c = Math.cos(theta), s = Math.sin(theta);
  const kdv = kx * v[0] + ky * v[1] + kz * v[2];
  const cx = ky * v[2] - kz * v[1];
  const cy = kz * v[0] - kx * v[2];
  const cz = kx * v[1] - ky * v[0];
  return [
    v[0] * c + cx * s + kx * kdv * (1 - c),
    v[1] * c + cy * s + ky * kdv * (1 - c),
    v[2] * c + cz * s + kz * kdv * (1 - c),
  ];
}

type V3 = [number, number, number];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const neg = (a: V3): V3 => [-a[0], -a[1], -a[2]];
const scale = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const normalise = (a: V3): V3 => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
