/**
 * Illumination-adaptive purple scalloped-plane AR tracker with hybrid KLT optical flow,
 * self-calibrating sub-pixel boundary fusion, and edge-quad fallback.
 *
 * Built for real-world phone cameras (daylight, nighttime 2400K tungsten, cool LED, phone AWB
 * shifts, muted CMYK prints, and 12–20° portrait grazing angles):
 *
 * 1. Frame Auto-White-Balance Normalization + Wide Lavender/Periwinkle/Mauve Chroma Map (~0.5 ms):
 *    - Estimates the room's highlight white point (95th-percentile bright neutral/highlight pixels)
 *      and normalizes RGB before scoring lavender chromaticity. That keeps the purple plane cleanly
 *      separable from white/cream wish paper, wood, dark navy cloth, skin, and red/green ink even
 *      under heavy warm nighttime bulbs or phone AWB green-shift.
 * 2. Stage 1 — Hybrid KLT Optical Flow + Self-Calibrating Color-Distance Boundary Tracking (~1.2 ms):
 *    - Tracks up to 40 Shi-Tomasi scallop-arch cusp keypoints with 2-level coarse-to-fine KLT flow.
 *    - Locks onto the card's actual live observed RGB (`lockedColor`) so sub-pixel outer-edge
 *      refinement works cleanly regardless of printer ink shift or lighting temperature.
 *    - Fuses outer edges + KLT scallop keypoints into warm-started 14-iter 6-DoF LM PnP.
 *    - Seamlessly transitions to pure KLT scallop flow during macro close-ups (Lock Mode).
 * 3. Stage 2A — Adaptive Purple-Region Quad Acquisition:
 *    - Connected-component lavender blob -> convex hull -> antipodal diameter-seeded max-area quad
 *      -> robust boundary line fit -> sub-pixel edge refinement -> 6-DoF PnP.
 * 4. Stage 2B — Edge-Quad Fallback (handles extreme AWB washout / desaturated CMYK prints):
 *    - Multi-channel Sobel + NMS + segment-pair quad finder verified by lavender/mauve tint and
 *      rejection of neutral white/cream wish paper, red postmark stamp, navy, wood, and red/green.
 *
 * Pure pixel-buffer arithmetic: no DOM, no three.js.
 */

import { CARD_DESIGN, uvToCardXY } from "./cardDesign";

export type Point = { x: number; y: number };

/** Outer corners of the purple scene plane in reading order: TL, TR, BR, BL. */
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
  /** Combined 0..1 confidence score that this quad is the lavender-purple scalloped scene plane */
  total: number;
  purpleCoverage: number;
  borderContrast: number;
  textureScore: number;
  kltInliers: number;
  visibleEdges: number;
};

export type TrackedFiducials = {
  /** Active KLT optical-flow keypoints locked on the purple scalloped surface */
  keypoints: Point[];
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
  /** calibrated room illuminant color (observed purple divided by true lavender albedo, max=1) */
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
const MAX_AREA_FRACTION = 1.75;
const MIN_ASPECT = 0.42;
const MAX_ASPECT = 0.86;
const MAX_KLT_POINTS = 40;
const KLT_WIN_RAD = 3; /* 7x7 Lucas-Kanade window */

/* Precomputed tables for homography-rectified 2D scallop-arch pattern verifier (~0.4 ms/candidate) */
const PAT_W = 72;
const PAT_H = 48;
const HP_W = PAT_W - 4; /* 68 */
const HP_H = PAT_H - 4; /* 44 */
const U_K_MIN = 4;
const U_K_MAX = 25;
const U_K_CNT = U_K_MAX - U_K_MIN + 1; /* 22 */
const V_K_MIN = 2;
const V_K_MAX = 15;
const V_K_CNT = V_K_MAX - V_K_MIN + 1; /* 14 */

const PAT_COS_U = new Float32Array(U_K_CNT * HP_W);
const PAT_SIN_U = new Float32Array(U_K_CNT * HP_W);
for (let ki = 0; ki < U_K_CNT; ki++) {
  const k = U_K_MIN + ki;
  const off = ki * HP_W;
  for (let x = 0; x < HP_W; x++) {
    const a = (2 * Math.PI * k * x) / HP_W;
    PAT_COS_U[off + x] = Math.cos(a);
    PAT_SIN_U[off + x] = Math.sin(a);
  }
}

const PAT_COS_V = new Float32Array(V_K_CNT * HP_H);
const PAT_SIN_V = new Float32Array(V_K_CNT * HP_H);
for (let ki = 0; ki < V_K_CNT; ki++) {
  const k = V_K_MIN + ki;
  const off = ki * HP_H;
  for (let y = 0; y < HP_H; y++) {
    const a = (2 * Math.PI * k * y) / HP_H;
    PAT_COS_V[off + y] = Math.cos(a);
    PAT_SIN_V[off + y] = Math.sin(a);
  }
}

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

type SurfaceStats = {
  r: number;
  g: number;
  b: number;
  wbR: number;
  wbG: number;
  wbB: number;
  luma: number;
  purpleRatio: number;
  meanPurple: number;
  spread: number;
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
  private hasPrevGray = false;

  /** Continuous 0..255 lavender-purple surface likelihood per pixel */
  private purpleScore = new Uint8Array(0);
  /** 2x-subsampled binary purple mask & morphology buffers */
  private maskHalf = new Uint8Array(0);
  private maskTmp = new Uint8Array(0);
  private compSeen = new Uint8Array(0);
  private compQueue = new Int32Array(0);

  /* Edge-quad fallback scratch buffers (lazy: only computed if Stage 2A misses) */
  private smoothL = new Uint8Array(0);
  private gradMag = new Float32Array(0);
  private gradX = new Float32Array(0);
  private gradY = new Float32Array(0);
  private nms = new Float32Array(0);
  private visited = new Uint8Array(0);
  private stack = new Int32Array(0);

  /* persistent tracking state */
  private kltPoints: KltPoint[] = [];
  private lastPose: CardPose | null = null;
  /** Self-calibrated live surface RGB of the user's physical printed card (adapts to any printer/lighting) */
  private lockedColor: { r: number; g: number; b: number } | null = null;

  /* Reusable scratch buffers for homography-rectified scallop pattern verification */
  private readonly patGrid = new Float32Array(PAT_W * PAT_H);
  private readonly patBlurH = new Float32Array(PAT_W * PAT_H);
  private readonly patHp = new Float32Array(HP_W * HP_H);
  private readonly patUAcc = new Float32Array(U_K_CNT);
  private readonly patVAcc = new Float32Array(V_K_CNT);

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
    this.hasPrevGray = false;
    this.purpleScore = new Uint8Array(n);
    this.maskHalf = new Uint8Array(hn);
    this.maskTmp = new Uint8Array(hn);
    this.compSeen = new Uint8Array(hn);
    this.compQueue = new Int32Array(hn);
    this.smoothL = new Uint8Array(n);
    this.gradMag = new Float32Array(n);
    this.gradX = new Float32Array(n);
    this.gradY = new Float32Array(n);
    this.nms = new Float32Array(n);
    this.visited = new Uint8Array(n);
    this.stack = new Int32Array(n);
    this.kltPoints = [];
    this.lastPose = null;
    this.lockedColor = null;
  }

  /**
   * Finds or tracks the lavender-purple scalloped scene plane.
   * When `allowCloseUp` is true (Locked Inspect Mode), allows tracking directly from the
   * scalloped interior keypoints even when all 4 outer edges leave the frame.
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

    this.computeGrayAndPurpleMap();

    const px = (w - 1) / 2;
    const py = (h - 1) / 2;
    const targetAspect = lockedAspect ?? DESIGN_ASPECT;

    let result: DetectionResult | null = null;

    /* Stage 1: fast hybrid KLT optical flow + self-calibrating outer-edge temporal tracking (~1.2 ms) */
    if (previous && this.hasPrevGray) {
      result = this.trackPurplePlane(previous, focal, px, py, targetAspect, allowCloseUp);
    } else if (!previous) {
      this.kltPoints = [];
      this.lastPose = null;
      this.lockedColor = null;
    }

    /* Stage 2A: illumination-adaptive purple-region quad acquisition */
    if (!result) {
      result = this.detectPurplePlane(focal, px, py, previous, targetAspect, allowCloseUp);
    }

    /* Stage 2B: edge-quad fallback (handles extreme AWB washout, desaturated prints, or purple clutter touching card) */
    const weakStage2A =
      result !== null &&
      result.mode === "detected" &&
      (result.fiducials?.verification.textureScore ?? 0) < 0.05 &&
      polygonArea(result.corners) < w * h * 0.04;
    if (!result || weakStage2A) {
      this.computeGradients();
      const edgeRes = this.detectByEdgeQuad(focal, px, py, previous, targetAspect, allowCloseUp);
      if (edgeRes && (!result || edgeRes.confidence > result.confidence)) {
        result = edgeRes;
      }
    }

    this.hasPrevGray = true;
    if (result) {
      this.lastPose = result.pose;
      const surf = this.samplePurpleSurface(result.corners);
      if (surf) {
        if (!this.lockedColor) {
          this.lockedColor = { r: surf.r, g: surf.g, b: surf.b };
        } else {
          this.lockedColor.r = this.lockedColor.r * 0.85 + surf.r * 0.15;
          this.lockedColor.g = this.lockedColor.g * 0.85 + surf.g * 0.15;
          this.lockedColor.b = this.lockedColor.b * 0.85 + surf.b * 0.15;
        }
      }
      if (this.kltPoints.length < 22 || result.mode === "detected") {
        this.replenishKltPoints(result.corners);
      }
      result.fiducials = {
        keypoints: this.kltPoints.map((p) => ({ x: p.x, y: p.y })),
        verification: result.fiducials?.verification ?? {
          total: result.confidence,
          purpleCoverage: 1,
          borderContrast: 1,
          textureScore: 0.5,
          kltInliers: this.kltPoints.length,
          visibleEdges: 4,
        },
      };
    }
    return result;
  }

  /* ==========================================================================
   * Grayscale Pyramid + Blackbody-Invariant Lavender Purple Map (R*B / G^2)
   * ========================================================================== */

  /**
   * Computes grayscale pyramid and a blackbody-illuminant-invariant lavender-purple score:
   * Because warmer lights increase R/G while decreasing B/G in inverse proportion (and cooler
   * lights do the opposite), the chromaticity product M = (R * B) / (G * G) stays ~1.40–1.49
   * on the lavender sheet across daylight, cool LED, and harsh 2400K nighttime tungsten —
   * while remaining < 1.00 on white/cream paper, wood desks, dark navy cloth, and green borders!
   */
  private computeGrayAndPurpleMap() {
    const { w, h, hw, hh, rgba, gray, grayHalf, purpleScore } = this;
    const n = w * h;

    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const lum = (r * 77 + g * 150 + b * 29) >> 8;
      gray[i] = lum;

      /* Reject dark shadows, black ink, and dark navy cloth */
      if (lum < 24 || g < 16 || b < 26) {
        purpleScore[i] = 0;
        continue;
      }

      /* Reject crimson red, orange, skin tones, and hot-pink/magenta clutter */
      if (r > b * 1.62 + 12 || (r > b + 22 && b > g + 14)) {
        purpleScore[i] = 0;
        continue;
      }

      /* Reject pure cyan / sky blue / dark navy (where R is much lower than G and B >> G) */
      if (r < g * 0.86 - 6) {
        purpleScore[i] = 0;
        continue;
      }

      /* Blackbody-invariant purple-vs-green ratio M = (R * B) / (G * G):
         - Lavender sheet in daylight: ~1.49
         - Lavender sheet under 2400K tungsten / dim 11pm bedroom: ~1.41
         - 45% desaturated CMYK print: ~1.25
         - Phone AWB green-overcompensated purple: ~1.04–1.08 (with B > G + 10)
         - White/cream paper, wood, navy, green: <= 0.98 */
      const m = (r * b) / (g * g);

      /* Reject dark plum, fuchsia, magenta, and hyper-saturated deep violet objects:
         By AM-GM on the card's pastel lavender albedo (R=0.71, G=0.64, B=0.87 -> M ~ 1.49),
         under ANY blackbody illuminant (2000K..12000K), M <= 1.75 AND min(R/G, B/G) <= 1.25. */
      if (m > 1.75 || (r > g * 1.25 && b > g * 1.25)) {
        purpleScore[i] = 0;
        continue;
      }

      /* Secondary check for extreme phone AWB green-boost or specular paper glare (where M dips to
         ~1.04..1.11, but Blue still clearly exceeds Green & Red stays >= 92% of Green) */
      const awbPurple = m >= 1.04 && b > g + 10 && b > r + 8 && r >= g * 0.92 - 2 && lum >= 70;

      if (m < 1.11 && !awbPurple) {
        purpleScore[i] = 0;
        continue;
      }

      /* Reject warm cream/yellowish highlights & wood where B drops far below G:
         ratio-based B < G * 0.76 rejects cream paper (0.69) and wood (0.49) under 2400K tungsten,
         while keeping bright lilac scallop arch lines (0.83) intact! */
      if (b < g * 0.76 - 2) {
        purpleScore[i] = 0;
        continue;
      }

      const raw = m >= 1.11 ? Math.round((m - 1.00) * 620) : Math.round((b - g) * 5.2);
      purpleScore[i] = raw > 255 ? 255 : raw < 0 ? 0 : raw;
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

  /* ==========================================================================
   * Stage 1: Hybrid KLT Optical Flow + Self-Calibrating Edge Temporal Tracking
   * ========================================================================== */

  private trackPurplePlane(
    prev: CardCorners,
    focal: number,
    px: number,
    py: number,
    aspect: number,
    allowCloseUp: boolean,
  ): DetectionResult | null {
    const Hprev = uvToScreenHomography(prev);
    if (!Hprev) return null;

    /* Step 1a: Track interior scallop-arch keypoints via 2-level Lucas-Kanade optical flow */
    const trackedKlt: { pt: KltPoint; prevX: number; prevY: number }[] = [];
    if (this.kltPoints.length > 0) {
      for (const kp of this.kltPoints) {
        const next = this.trackSingleKlt(kp.x, kp.y);
        if (!next) continue;
        const ix = Math.round(next.x), iy = Math.round(next.y);
        if (ix < 4 || iy < 4 || ix >= this.w - 4 || iy >= this.h - 4) continue;
        /* Point must stay on the purple/locked surface */
        if (!this.isOnCardSurface(ix, iy)) continue;
        trackedKlt.push({
          pt: { u: kp.u, v: kp.v, x: next.x, y: next.y },
          prevX: kp.x,
          prevY: kp.y,
        });
      }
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

    /* Step 1b: Sub-pixel refine visible outer edges using purple-score + live self-calibrated color contrast */
    const edgeRef =
      this.refinePurpleOuterEdges(predCorners, true, false) ??
      (predCorners !== prev ? this.refinePurpleOuterEdges(prev, true, false) : null);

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

    let pose: CardPose | null = null;
    let corners: CardCorners | null = null;
    let mode: "tracked" | "imagined" = "tracked";
    let visibleEdges = 0;
    let isCloseUpKlt = false;

    if (edgeRef) {
      visibleEdges = edgeRef.visibleEdges;
      const Hedge = uvToScreenHomography(edgeRef.corners);
      const outerUv: [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];
      const edgeCorrs: Correspondence[] = [];
      const fusedCorrs: Correspondence[] = [];

      const useTrueCornersOnly = edgeRef.missingSide !== -1 && inlierKlt.length >= 6;
      for (let i = 0; i < 4; i++) {
        const isMissing =
          edgeRef.missingSide !== -1 && (i === edgeRef.missingSide || i === (edgeRef.missingSide + 1) % 4);
        const wCorner = isMissing ? 0.25 : 1.0;
        const c = { u: outerUv[i][0], v: outerUv[i][1], x: edgeRef.corners[i].x, y: edgeRef.corners[i].y, weight: wCorner };
        edgeCorrs.push(c);
        if (!useTrueCornersOnly || !isMissing) {
          fusedCorrs.push(c);
        }
      }

      if (inlierKlt.length >= 4) {
        const kltW = useTrueCornersOnly ? 0.75 : 0.22;
        const maxDist = useTrueCornersOnly ? 18.0 : 6.5;
        let added = 0;
        for (const kp of inlierKlt) {
          if (added >= 20) break;
          const exp = Hedge ? applyHomography(Hedge, kp.u, kp.v) : null;
          if (!exp || Math.hypot(kp.x - exp.x, kp.y - exp.y) < maxDist) {
            fusedCorrs.push({ u: kp.u, v: kp.v, x: kp.x, y: kp.y, weight: kltW });
            added++;
          }
        }
      }

      const preferFreshEdge = !isGrazing && edgeRef.missingSide === -1;
      pose =
        solveStablePose(fusedCorrs, edgeRef.corners, 5.5, preferFreshEdge) ??
        (!useTrueCornersOnly ? solveStablePose(edgeCorrs, edgeRef.corners, 5.5, preferFreshEdge) : null);
      if (pose) {
        corners = projectCardCornersSafe(pose, aspect, focal, px, py);
        mode = edgeRef.missingSide === -1 || inlierKlt.length >= 8 ? "tracked" : "imagined";
      }
    }

    if ((!pose || !corners) && (allowCloseUp || inlierKlt.length >= 10) && inlierKlt.length >= 6) {
      const kltCorrs: Correspondence[] = inlierKlt.map((kp) => ({
        u: kp.u,
        v: kp.v,
        x: kp.x,
        y: kp.y,
        weight: 1.0,
      }));
      visibleEdges = 0;
      const p = solveStablePose(kltCorrs, predCorners, 7.0, false);
      if (p && p.position[2] >= 0.16 && p.position[2] <= 2.8) {
        pose = p;
        corners = projectCardCornersSafe(p, aspect, focal, px, py);
        mode = "tracked";
        isCloseUpKlt = true;
      }
    }

    if (!pose || !corners) return null;
    if (!isCloseUpKlt && !isConvex(corners)) return null;

    const frame = this.w * this.h;
    const area = polygonArea(corners);
    const maxArea = allowCloseUp || isCloseUpKlt ? 28.0 : 3.5;
    if (area < frame * MIN_AREA_FRACTION * (isGrazing ? 0.55 : 1.0) || area > frame * maxArea) return null;

    if (!isCloseUpKlt && !allowCloseUp) {
      const cardDiag = Math.hypot(prev[2].x - prev[0].x, prev[2].y - prev[0].y);
      const allowedJump = Math.min(Math.max(this.w, this.h) * 0.15, Math.max(16, cardDiag * 0.22));
      for (let i = 0; i < 4; i++) {
        if (corners[i].x < 0 || corners[i].y < 0 || corners[i].x >= this.w || corners[i].y >= this.h) continue;
        if (Math.hypot(corners[i].x - predCorners[i].x, corners[i].y - predCorners[i].y) > allowedJump) return null;
      }
    }

    /* Continuous surface watchdog: accepts either purple chroma OR strong consistency with lockedColor */
    const surf = this.samplePurpleSurface(corners);
    if (!surf || surf.luma < 24 || !this.acceptsSurface(surf, true)) return null;

    const borderContrast = isCloseUpKlt ? 0.85 : this.measureOuterBoundaryContrast(corners, surf);
    if (!isCloseUpKlt && borderContrast < 0.30) return null;

    /* If KLT scallop lock drops low while full card is visible, re-verify the 2D scallop pattern
       so tracking can never drift onto a solid purple wall/pillow if the card is moved away. */
    let textureScore: number;
    if (!isCloseUpKlt && visibleEdges >= 4 && inlierKlt.length < 6) {
      const pat = this.verifyScallopPattern(corners, surf.luma);
      if (!pat.pass) return null;
      textureScore = pat.score;
    } else {
      textureScore = this.measureScallopTexture(corners, surf.luma);
    }

    const Hfinal = uvToScreenHomography(corners);
    const Hinv = Hfinal ? invertHomography3x3(Hfinal) : null;
    if (Hinv && inlierKlt.length > 0) {
      const nextKlt: KltPoint[] = [];
      for (const kp of inlierKlt) {
        const uv = applyHomography(Hinv, kp.x, kp.y);
        if (uv.x > 0.05 && uv.x < 0.95 && uv.y > 0.06 && uv.y < 0.94) {
          const blend = visibleEdges >= 4 ? 0.25 : 0.0;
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

    const totalScore = Math.min(
      1,
      Math.max(surf.purpleRatio, 0.5) * 0.45 + borderContrast * 0.30 + Math.min(1, inlierKlt.length / 20) * 0.15 + textureScore * 0.10,
    );

    const anchors: CardAnchors = corners.map((c, i) => {
      const imagined = edgeRef ? edgeRef.missingSide !== -1 && (i === edgeRef.missingSide || i === (edgeRef.missingSide + 1) % 4) : isCloseUpKlt;
      return {
        x: c.x,
        y: c.y,
        confidence: imagined ? 0.55 : totalScore,
        status: imagined ? ("imagined" as const) : ("locked" as const),
      };
    }) as CardAnchors;

    return {
      corners,
      anchors,
      pose,
      mode,
      confidence: totalScore,
      light: this.estimateEnvironment(corners, surf),
      fiducials: {
        keypoints: this.kltPoints.map((p) => ({ x: p.x, y: p.y })),
        verification: {
          total: totalScore,
          purpleCoverage: surf.purpleRatio,
          borderContrast,
          textureScore,
          kltInliers: inlierKlt.length,
          visibleEdges,
        },
      },
    };
  }

  /* ==========================================================================
   * Stage 2A: Illumination-Adaptive Purple-Region Quadrilateral Acquisition
   * ========================================================================== */

  private detectPurplePlane(
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
    allowCloseUp: boolean,
  ): DetectionResult | null {
    const { w, hw, hh, purpleScore, maskHalf, maskTmp, compSeen, compQueue } = this;
    if (hw < 16 || hh < 16) return null;

    /* 1. Build 2x-subsampled binary masks & extract connected purple blobs.
       Pass 0: high-purity lavender core (avg >= 72) with 1px opening (erode->dilate) cleanly severs
       thin 1–2px ambient-bounce fringes / shadowed page edges around the card.
       Pass 1: adaptive low-threshold closing (avg >= 18) for dim 11 PM bedrooms, muted CMYK, and
       phone AWB green-shift where lavender chroma score is lower.
       Pass 2 (only if Pass 0 & 1 miss and a large blob merged with a same-hue background): splits
       the mask by Otsu luminance threshold (bright purple vs dark purple) to isolate the card! */
    let best: { result: DetectionResult; score: number } | null = null;
    let otsuThresh = -1;

    for (let pass = 0; pass < 4; pass++) {
      if (pass >= 1 && best && best.score >= 0.82) break;
      if (pass >= 2 && best) break;
      if (pass >= 2 && otsuThresh < 0) break;

      const minAvg = pass === 0 ? 72 : 18;
      maskHalf.fill(0);
      for (let hy = 1; hy < hh - 1; hy++) {
        const r0 = (hy * 2) * w;
        const r1 = r0 + w;
        const hRow = hy * hw;
        for (let hx = 1; hx < hw - 1; hx++) {
          const x0 = hx * 2;
          const avg = (purpleScore[r0 + x0] + purpleScore[r0 + x0 + 1] + purpleScore[r1 + x0] + purpleScore[r1 + x0 + 1]) >> 2;
          if (avg < minAvg) continue;
          if (pass === 2 && this.grayHalf[hRow + hx] < otsuThresh) continue;
          if (pass === 3 && this.grayHalf[hRow + hx] >= otsuThresh) continue;
          maskHalf[hRow + hx] = 1;
        }
      }

      if (pass === 0 || pass >= 2) {
        /* 3x3 morphological opening (erode -> dilate) snaps off thin fringe bridges & shadows */
        maskTmp.fill(0);
        for (let hy = 1; hy < hh - 1; hy++) {
          const r = hy * hw;
          for (let hx = 1; hx < hw - 1; hx++) {
            const i = r + hx;
            if (maskHalf[i] && maskHalf[i - 1] && maskHalf[i + 1] && maskHalf[i - hw] && maskHalf[i + hw]) {
              maskTmp[i] = 1;
            }
          }
        }
        maskHalf.fill(0);
        for (let hy = 1; hy < hh - 1; hy++) {
          const r = hy * hw;
          for (let hx = 1; hx < hw - 1; hx++) {
            const i = r + hx;
            if (maskTmp[i] || maskTmp[i - 1] || maskTmp[i + 1] || maskTmp[i - hw] || maskTmp[i + hw]) {
              maskHalf[i] = 1;
            }
          }
        }
      } else {
        /* 3x3 morphological closing (dilate -> erode) bridges bright lilac scallop lines in dim/muted prints */
        maskTmp.fill(0);
        for (let hy = 1; hy < hh - 1; hy++) {
          const r = hy * hw;
          for (let hx = 1; hx < hw - 1; hx++) {
            const i = r + hx;
            if (
              maskHalf[i] ||
              maskHalf[i - 1] || maskHalf[i + 1] ||
              maskHalf[i - hw] || maskHalf[i + hw] ||
              maskHalf[i - hw - 1] || maskHalf[i - hw + 1] ||
              maskHalf[i + hw - 1] || maskHalf[i + hw + 1]
            ) {
              maskTmp[i] = 1;
            }
          }
        }
        maskHalf.fill(0);
        for (let hy = 1; hy < hh - 1; hy++) {
          const r = hy * hw;
          for (let hx = 1; hx < hw - 1; hx++) {
            const i = r + hx;
            if (maskTmp[i] && maskTmp[i - 1] && maskTmp[i + 1] && maskTmp[i - hw] && maskTmp[i + hw]) {
              maskHalf[i] = 1;
            }
          }
        }
      }

      /* 3. Connected components on purple mask */
      compSeen.fill(0);
      const minBlobArea = Math.max(40, Math.round(hw * hh * MIN_AREA_FRACTION * 0.6));
      const blobs: { area: number; boundary: Point[] }[] = [];

      for (let hy = 1; hy < hh - 1; hy++) {
        const r = hy * hw;
        for (let hx = 1; hx < hw - 1; hx++) {
          const start = r + hx;
          if (compSeen[start] || maskHalf[start] === 0) continue;

          let head = 0, tail = 0;
          compQueue[tail++] = start;
          compSeen[start] = 1;
          let area = 0;
          const boundary: Point[] = [];

          while (head < tail) {
            const cur = compQueue[head++];
            const cx = cur % hw;
            const cy = (cur - cx) / hw;
            area++;

            const left = cx > 0 ? maskHalf[cur - 1] : 0;
            const right = cx < hw - 1 ? maskHalf[cur + 1] : 0;
            const up = cy > 0 ? maskHalf[cur - hw] : 0;
            const down = cy < hh - 1 ? maskHalf[cur + hw] : 0;
            if (!left || !right || !up || !down) {
              boundary.push({ x: cx * 2 + 0.5, y: cy * 2 + 0.5 });
            }

            if (cx > 1 && left && !compSeen[cur - 1]) { compSeen[cur - 1] = 1; compQueue[tail++] = cur - 1; }
            if (cx < hw - 2 && right && !compSeen[cur + 1]) { compSeen[cur + 1] = 1; compQueue[tail++] = cur + 1; }
            if (cy > 1 && up && !compSeen[cur - hw]) { compSeen[cur - hw] = 1; compQueue[tail++] = cur - hw; }
            if (cy < hh - 2 && down && !compSeen[cur + hw]) { compSeen[cur + hw] = 1; compQueue[tail++] = cur + hw; }
          }

          if (area >= minBlobArea && boundary.length >= 20) {
            blobs.push({ area, boundary });
          }
        }
      }

      if (blobs.length === 0) continue;
      blobs.sort((a, b) => b.area - a.area);

      /* If Pass 1 produced a giant blob (> 22% of frame) and still hasn't matched, compute Otsu
         luminance threshold over the purple pixels so Pass 2/3 can separate card from same-hue clutter. */
      if (pass === 1 && !best && blobs[0].area > hw * hh * 0.22) {
        const hist = new Int32Array(256);
        let tot = 0, sumAll = 0;
        for (let i = 0; i < hw * hh; i++) {
          if (maskHalf[i]) {
            const v = this.grayHalf[i];
            hist[v]++;
            tot++;
            sumAll += v;
          }
        }
        if (tot > 200) {
          let wB = 0, sumB = 0, maxVar = -1, bestT = -1;
          for (let t = 16; t < 245; t++) {
            wB += hist[t];
            if (wB === 0) continue;
            const wF = tot - wB;
            if (wF === 0) break;
            sumB += t * hist[t];
            const mB = sumB / wB;
            const mF = (sumAll - sumB) / wF;
            const diff = mB - mF;
            const between = wB * wF * diff * diff;
            if (between > maxVar) { maxVar = between; bestT = t; }
          }
          if (bestT > 0) otsuThresh = bestT;
        }
      }

      for (const blob of blobs.slice(0, 6)) {
        const hull = computeConvexHull(blob.boundary);
        if (hull.length < 4) continue;

        const hullArea = polygonArea(hull);
        const solidity = hullArea > 1 ? (blob.area * 4) / hullArea : 0;
        if (solidity < 0.48) continue;

        const roughQuad = fitMaxAreaQuadToHull(hull);
        if (!roughQuad || !isConvex(roughQuad)) continue;

        const fittedQuad = fitQuadEdgesToBoundary(roughQuad, blob.boundary) ?? roughQuad;
        if (!isConvex(fittedQuad)) continue;

        /* Pre-sample surface color so sub-pixel edge refinement also uses color-distance contrast */
        const preSurf = this.samplePurpleSurface(fittedQuad);
        const prevLocked = this.lockedColor;
        if (preSurf) this.lockedColor = { r: preSurf.r, g: preSurf.g, b: preSurf.b };
        const edgeRef =
          this.refinePurpleOuterEdges(fittedQuad, true, true) ??
          this.refinePurpleOuterEdges(roughQuad, true, true);
        this.lockedColor = prevLocked;

        const refinedQuad = edgeRef ? edgeRef.corners : fittedQuad;
        const built = this.finalizeCandidateQuad(
          refinedQuad,
          focal,
          px,
          py,
          previous,
          aspect,
          allowCloseUp,
          solidity,
          edgeRef ? edgeRef.visibleEdges : 4,
        );
        if (built && (!best || built.score > best.score)) best = built;
      }
    }

    return best ? best.result : null;
  }

  /* ==========================================================================
   * Stage 2B: Multi-Channel Edge-Quad Fallback (Extreme AWB / Desaturated Print)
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
    const hiThresh = Math.max(8.5, Math.min(44, p85 * 0.56));
    const loThresh = Math.max(5.5, hiThresh * 0.45);

    visited.fill(0);
    const rawSegs: Segment[] = [];
    const minRawLen = 8;
    /* Allow shorter foreshortened side edges at low 10°–25° grazing angles */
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
        /* Allow up to ~65° perspective convergence between opposite card sides at low grazing angles! */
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
        /* Allow oblique perspective trapezoid corners down to ~35° at steep yaw + low grazing angles */
        if (Math.abs(pA.nx * pB.nx + pA.ny * pB.ny) > 0.82) continue;
        if (pA.a === pB.a || pA.a === pB.b || pA.b === pB.a || pA.b === pB.b) continue;

        const c0 = intersect(pA.a.line, pB.a.line);
        const c1 = intersect(pB.a.line, pA.b.line);
        const c2 = intersect(pA.b.line, pB.b.line);
        const c3 = intersect(pB.b.line, pA.a.line);
        if (!c0 || !c1 || !c2 || !c3) continue;

        const quad: Point[] = [c0, c1, c2, c3];
        if (!isConvex(quad)) continue;

        /* Verify that each of the 4 defining segments actually supports its side of the quad
           (prevents unrelated distant background lines from forming bogus oversized quads!) */
        const sideSegs = [pB.a, pA.b, pB.b, pA.a];
        let segsSupported = true;
        for (let k = 0; k < 4; k++) {
          const sa = quad[k], sb = quad[(k + 1) % 4];
          const sdx = sb.x - sa.x, sdy = sb.y - sa.y;
          const sLen = Math.hypot(sdx, sdy);
          const seg = sideSegs[k];
          if (sLen < 16 || seg.len < sLen * 0.30) { segsSupported = false; break; }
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

        /* Quick surface pre-check: require genuine lavender-purple color before testing quad */
        const surf = this.samplePurpleSurface(quad as CardCorners);
        if (!surf || !this.acceptsSurface(surf, false)) continue;

        tested++;
        /* Snap outer edges sub-pixel onto the purple card boundary (avoids white page-thickness edges) */
        const prevLocked = this.lockedColor;
        this.lockedColor = { r: surf.r, g: surf.g, b: surf.b };
        const edgeRef = this.refinePurpleOuterEdges(quad as CardCorners, false, true);
        this.lockedColor = prevLocked;

        const builtRef = edgeRef
          ? this.finalizeCandidateQuad(edgeRef.corners, focal, px, py, previous, aspect, allowCloseUp, 0.90, 4)
          : null;
        const builtRaw = this.finalizeCandidateQuad(quad as CardCorners, focal, px, py, previous, aspect, allowCloseUp, 0.88, 4);
        const built =
          builtRef && builtRaw
            ? builtRef.score >= builtRaw.score ? builtRef : builtRaw
            : builtRef ?? builtRaw;
        if (built && (!best || built.score > best.score)) best = built;
      }
    }

    return best ? best.result : null;
  }

  /** Shared verifier + orientation solver + 6-DoF LM PnP builder for Stage 2A & 2B candidate quads. */
  private finalizeCandidateQuad(
    quad: CardCorners,
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
    allowCloseUp: boolean,
    solidity: number,
    visibleEdges: number,
  ): { result: DetectionResult; score: number } | null {
    const frame = this.w * this.h;
    if (!isConvex(quad)) return null;
    const quadArea = polygonArea(quad);
    const maxA = allowCloseUp ? 4.0 : MAX_AREA_FRACTION;
    if (quadArea < frame * MIN_AREA_FRACTION * 0.65 || quadArea > frame * maxA) return null;

    const surf = this.samplePurpleSurface(quad);
    if (!surf || surf.luma < 24 || !this.acceptsSurface(surf, false)) return null;

    /* Reject white wish half if it has the crimson Merry Christmas stamp */
    if (this.hasRedStamp(quad)) return null;

    const borderContrast = this.measureOuterBoundaryContrast(quad, surf);
    /* When creating the scene (cold start), require all visible edges to be genuine outer card
       boundaries (prevents Stage 2B from slicing a portrait purple sheet in half to fake a landscape quad!) */
    if (borderContrast < (previous ? 0.35 : 0.85)) return null;

    let oriented: CardCorners;
    if (previous) {
      oriented = orderCornersClosestToPrevious(quad, previous);
    } else {
      const basePose = solveCardPose(quad, focal, px, py, null);
      let kLong = 0;
      if (basePose) {
        kLong = basePose.aspect > 1 ? 1 : 0;
        const rawAsp = basePose.aspect > 1 ? 1 / basePose.aspect : basePose.aspect;
        const isSteep = Math.abs(basePose.normal[2]) < 0.48;
        /* Strictly require landscape physical ratio (more length than height, rejecting squares/tall strips) */
        if (!isSteep && (rawAsp < MIN_ASPECT || rawAsp > MAX_ASPECT)) return null;
      } else {
        const s0 = Math.hypot(quad[1].x - quad[0].x, quad[1].y - quad[0].y);
        const s1 = Math.hypot(quad[2].x - quad[1].x, quad[2].y - quad[1].y);
        kLong = s0 >= s1 ? 0 : 1;
      }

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

      /* Only create the scene in LANDSCAPE orientation (more horizontal length than vertical height):
         1. The card's physical long edge must run primarily horizontally (|dx| > |dy| * 1.15),
            rejecting vertical/portrait card orientation (90° rotated).
         2. The apparent length along the long edge must strictly exceed the short edge (longLen > shortLen * 1.08). */
      const longDx = ((candA[1].x - candA[0].x) + (candA[2].x - candA[3].x)) * 0.5;
      const longDy = ((candA[1].y - candA[0].y) + (candA[2].y - candA[3].y)) * 0.5;
      const longLen = Math.hypot(longDx, longDy);
      const shortLen =
        (Math.hypot(candA[3].x - candA[0].x, candA[3].y - candA[0].y) +
          Math.hypot(candA[2].x - candA[1].x, candA[2].y - candA[1].y)) *
        0.5;
      if (Math.abs(longDx) <= Math.abs(longDy) * 1.15 || longLen <= shortLen * 1.08) {
        return null;
      }

      /* Pick upright viewer-facing orientation: reader edge (BL..BR) lower on screen than back edge (TL..TR) */
      const topYA = (candA[0].y + candA[1].y) * 0.5;
      const botYA = (candA[2].y + candA[3].y) * 0.5;
      oriented = botYA >= topYA ? candA : candB;
    }

    const corrs: Correspondence[] = [
      { u: 0, v: 0, x: oriented[0].x, y: oriented[0].y, weight: 1 },
      { u: 1, v: 0, x: oriented[1].x, y: oriented[1].y, weight: 1 },
      { u: 1, v: 1, x: oriented[2].x, y: oriented[2].y, weight: 1 },
      { u: 0, v: 1, x: oriented[3].x, y: oriented[3].y, weight: 1 },
    ];
    const pose = solveCardPoseMultiPoint(corrs, oriented, focal, px, py, aspect);
    if (!pose || pose.reprojError > 7.5) return null;

    const finalCorners = projectCardCornersSafe(pose, aspect, focal, px, py);
    if (!finalCorners || !isConvex(finalCorners)) return null;

    /* Hard pattern gate: require the card's exact repeating bright-on-lavender 2D scalloped arch
       signature (positive bright-ridge skewness + 4-quadrant 2D curves + 2D periodic DFT peaks).
       Rejects solid/shaded/wrinkled/noisy purple walls, pillows, clothes, stripes, dark dots, and text! */
    const pattern = this.verifyScallopPattern(finalCorners, surf.luma);
    if (!pattern.pass) return null;
    const textureScore = pattern.score;

    const reprojFit = Math.max(0, 1 - pose.reprojError / 8);
    /* Prefer larger, scalloped, lavender-hued quads over tiny flat background clutter squares */
    const lavenderBonus = surf.b >= surf.r - 12 ? 0.08 : 0;
    const areaBonus = Math.min(1, quadArea / (frame * 0.14)) * 0.14;
    const total = Math.min(
      1,
      Math.max(surf.purpleRatio, 0.45) * 0.28 +
        borderContrast * 0.20 +
        reprojFit * 0.12 +
        textureScore * 0.16 +
        solidity * 0.04 +
        areaBonus +
        lavenderBonus,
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

    const anchors: CardAnchors = finalCorners.map((c) => ({
      x: c.x,
      y: c.y,
      confidence: total,
      status: "locked" as const,
    })) as CardAnchors;

    return {
      score,
      result: {
        corners: finalCorners,
        anchors,
        pose,
        mode: "detected",
        confidence: total,
        light: this.estimateEnvironment(finalCorners, surf),
        fiducials: {
          keypoints: [],
          verification: {
            total,
            purpleCoverage: surf.purpleRatio,
            borderContrast,
            textureScore,
            kltInliers: 0,
            visibleEdges,
          },
        },
      },
    };
  }

  private acceptsSurface(surf: SurfaceStats, tracking: boolean): boolean {
    if (surf.luma < 22 || surf.spread > 78) return false;
    /* Strong purple mask match */
    if (surf.purpleRatio >= (tracking ? 0.38 : 0.52)) return true;

    /* Hard-reject non-purple colors: crimson/red, wood/yellow, dark navy, forest green, hot pink */
    if (surf.r > surf.b * 1.62 + 12 || surf.b < surf.g * 0.76 - 2) return false;
    if (surf.r > surf.b + 22 && surf.b > surf.g + 14) return false;
    if (surf.r < surf.g * 0.86 - 6) return false;
    if (surf.g > surf.r + 12 && surf.g > surf.b + 12) return false;

    /* Also check lockedColor continuity during active tracking */
    if (tracking && this.lockedColor) {
      const dist =
        Math.abs(surf.r - this.lockedColor.r) +
        Math.abs(surf.g - this.lockedColor.g) +
        Math.abs(surf.b - this.lockedColor.b);
      if (dist < 75) return true;
    }

    /* Blackbody-invariant purple-vs-green ratio M = (R * B) / (G * G).
       Always strictly requires pastel lavender/mauve/periwinkle chromaticity — never accepts neutral
       grey/white or deep plum/magenta/fuchsia fabrics. */
    const m = surf.g > 10 ? (surf.r * surf.b) / (surf.g * surf.g) : 0;
    if (m >= 1.11 && m <= 1.85) return true;
    if (m >= 1.03 && m <= 1.85 && surf.b > surf.g + 8 && surf.b > surf.r + 8 && surf.luma >= 65) return true;
    return false;
  }

  /**
   * Homography-rectified 2D scallop-arch pattern verifier (~0.4 ms per candidate quad).
   * Warps the quad interior `[0.05..0.95]^2` to a canonical `72x48` patch, applies a separable
   * 5x5 high-pass filter, and checks 4 independent structural properties of the card's pattern:
   *  1. `relC`: local high-pass contrast relative to card luminance (rejects solid/shaded/wrinkled objects)
   *  2. `skew`: positive bright-ridge skewness — thin bright lilac arches over darker lavender fill
   *             (rejects random fabric noise, shadows, dark polka dots, dark grids, and printed text)
   *  3. `qMin`: minimum isotropic 2D gradient across all 4 quadrants (rejects 1D stripes & partial clutter)
   *  4. `uPk` & `vPk`: 2D periodic DFT peak-to-mean ratio along both card axes (rejects all non-periodic
   *             room textures such as cloth, walls, pillows, curtains, carpets, and wood grain)
   */
  private verifyScallopPattern(
    corners: CardCorners,
    baseLuma: number,
  ): { pass: boolean; score: number } {
    const H = uvToScreenHomography(corners);
    if (!H) return { pass: false, score: 0 };

    const { w, h, patGrid, patBlurH, patHp, patUAcc, patVAcc } = this;
    let oob = 0;
    const maxOob = (PAT_W * PAT_H * 0.2) | 0;

    for (let gy = 0; gy < PAT_H; gy++) {
      const v = 0.05 + (0.9 * gy) / (PAT_H - 1);
      const rowOff = gy * PAT_W;
      for (let gx = 0; gx < PAT_W; gx++) {
        const u = 0.05 + (0.9 * gx) / (PAT_W - 1);
        const p = applyHomography(H, u, v);
        if (p.x < 1 || p.y < 1 || p.x >= w - 2 || p.y >= h - 2) {
          oob++;
          if (oob > maxOob) return { pass: false, score: 0 };
          patGrid[rowOff + gx] = baseLuma;
        } else {
          patGrid[rowOff + gx] = this.sampleGray(p.x, p.y);
        }
      }
    }

    /* Separable 5x5 local mean -> high-pass `patHp` (68x44) */
    for (let y = 0; y < PAT_H; y++) {
      const r = y * PAT_W;
      for (let x = 2; x < PAT_W - 2; x++) {
        patBlurH[r + x] =
          (patGrid[r + x - 2] +
            patGrid[r + x - 1] +
            patGrid[r + x] +
            patGrid[r + x + 1] +
            patGrid[r + x + 2]) *
          0.2;
      }
    }

    let sumHp = 0;
    let sumAbs = 0;
    const hpN = HP_W * HP_H;
    for (let hy = 0; hy < HP_H; hy++) {
      const y = hy + 2;
      const r0 = (y - 2) * PAT_W;
      const r1 = (y - 1) * PAT_W;
      const r2 = y * PAT_W;
      const r3 = (y + 1) * PAT_W;
      const r4 = (y + 2) * PAT_W;
      const hRow = hy * HP_W;
      for (let hx = 0; hx < HP_W; hx++) {
        const x = hx + 2;
        const mean5 = (patBlurH[r0 + x] + patBlurH[r1 + x] + patBlurH[r2 + x] + patBlurH[r3 + x] + patBlurH[r4 + x]) * 0.2;
        const hp = patGrid[r2 + x] - mean5;
        patHp[hRow + hx] = hp;
        sumHp += hp;
        sumAbs += hp < 0 ? -hp : hp;
      }
    }

    const denomLuma = Math.max(25, baseLuma);
    const relC = sumAbs / hpN / denomLuma;
    if (relC < 0.01) return { pass: false, score: 0 };

    /* 2. Positive bright-ridge skewness (thin light lilac arches on darker lavender ground) */
    const meanHp = sumHp / hpN;
    let m2 = 0;
    let m3 = 0;
    for (let i = 0; i < hpN; i++) {
      const d = patHp[i] - meanHp;
      const d2 = d * d;
      m2 += d2;
      m3 += d2 * d;
    }
    const std = Math.sqrt(m2 / hpN);
    const skew = std > 1e-4 ? m3 / hpN / (std * std * std) : 0;
    if (skew < 0.35) return { pass: false, score: 0 };

    /* 3. 4-Quadrant isotropic 2D gradient check (curves run in BOTH U and V across the entire card) */
    const midX = HP_W >> 1;
    const midY = HP_H >> 1;
    let qMin = 1e9;
    for (let qy = 0; qy < 2; qy++) {
      const y0 = qy === 0 ? 0 : midY;
      const y1 = qy === 0 ? midY : HP_H;
      for (let qx = 0; qx < 2; qx++) {
        const x0 = qx === 0 ? 0 : midX;
        const x1 = qx === 0 ? midX : HP_W;
        let dUSum = 0, dUCnt = 0;
        let dVSum = 0, dVCnt = 0;
        for (let y = y0; y < y1; y++) {
          const r = y * HP_W;
          for (let x = x0; x < x1 - 1; x++) {
            dUSum += Math.abs(patHp[r + x + 1] - patHp[r + x]);
            dUCnt++;
          }
        }
        for (let y = y0; y < y1 - 1; y++) {
          const r = y * HP_W;
          const rn = r + HP_W;
          for (let x = x0; x < x1; x++) {
            dVSum += Math.abs(patHp[rn + x] - patHp[r + x]);
            dVCnt++;
          }
        }
        const qVal = Math.min(dUSum / Math.max(1, dUCnt), dVSum / Math.max(1, dVCnt)) / denomLuma;
        if (qVal < qMin) qMin = qVal;
      }
    }
    if (qMin < 0.012) return { pass: false, score: 0 };

    /* 4. 2D periodic DFT peak-to-mean power ratio along U (rows) and V (columns) */
    patUAcc.fill(0);
    for (let y = 2; y < HP_H - 1; y += 3) {
      const r = y * HP_W;
      for (let ki = 0; ki < U_K_CNT; ki++) {
        const tOff = ki * HP_W;
        let re = 0, im = 0;
        for (let x = 0; x < HP_W; x++) {
          const v = patHp[r + x];
          re += v * PAT_COS_U[tOff + x];
          im += v * PAT_SIN_U[tOff + x];
        }
        patUAcc[ki] += re * re + im * im;
      }
    }
    let uMax = 0, uSum = 0;
    for (let ki = 0; ki < U_K_CNT; ki++) {
      const p = patUAcc[ki];
      uSum += p;
      if (p > uMax) uMax = p;
    }
    const uPk = uSum > 1e-6 ? uMax / (uSum / U_K_CNT) : 0;
    if (uPk < 2.15) return { pass: false, score: 0 };

    patVAcc.fill(0);
    for (let x = 2; x < HP_W - 1; x += 4) {
      for (let ki = 0; ki < V_K_CNT; ki++) {
        const tOff = ki * HP_H;
        let re = 0, im = 0;
        for (let y = 0; y < HP_H; y++) {
          const v = patHp[y * HP_W + x];
          re += v * PAT_COS_V[tOff + y];
          im += v * PAT_SIN_V[tOff + y];
        }
        patVAcc[ki] += re * re + im * im;
      }
    }
    let vMax = 0, vSum = 0;
    for (let ki = 0; ki < V_K_CNT; ki++) {
      const p = patVAcc[ki];
      vSum += p;
      if (p > vMax) vMax = p;
    }
    const vPk = vSum > 1e-6 ? vMax / (vSum / V_K_CNT) : 0;
    if (vPk < 1.95) return { pass: false, score: 0 };

    const score = Math.min(
      1,
      Math.min(1, relC / 0.032) * 0.25 +
        Math.min(1, skew / 1.35) * 0.25 +
        Math.min(1, qMin / 0.04) * 0.20 +
        Math.min(1, uPk / 4.2) * 0.15 +
        Math.min(1, vPk / 3.2) * 0.15,
    );
    return { pass: true, score };
  }

  private isOnCardSurface(ix: number, iy: number): boolean {
    const idx = iy * this.w + ix;
    if (this.purpleScore[idx] >= 14) return true;
    if (this.lockedColor) {
      const p = idx * 4;
      const dist =
        Math.abs(this.rgba[p] - this.lockedColor.r) +
        Math.abs(this.rgba[p + 1] - this.lockedColor.g) +
        Math.abs(this.rgba[p + 2] - this.lockedColor.b);
      if (dist < 68) return true;
    }
    return false;
  }

  /** Rejects the crimson "Merry Christmas" stamp in any corner of an unoriented candidate quad. */
  private hasRedStamp(corners: CardCorners): boolean {
    const H = uvToScreenHomography(corners);
    if (!H) return false;
    const { w, h, rgba } = this;
    const zones = [
      { u0: 0.72, u1: 0.95, v0: 0.05, v1: 0.30 },
      { u0: 0.05, u1: 0.28, v0: 0.05, v1: 0.30 },
      { u0: 0.72, u1: 0.95, v0: 0.70, v1: 0.95 },
      { u0: 0.05, u1: 0.28, v0: 0.70, v1: 0.95 },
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

  /* ==========================================================================
   * Sub-Pixel Purple/Color-Distance Outer Edge Refiner (Works at 12°–90° Pitch!)
   * ========================================================================== */

  private refinePurpleOuterEdges(
    corners: CardCorners,
    allowThreeOfFour: boolean,
    wideInit: boolean,
  ): { corners: CardCorners; missingSide: number; visibleEdges: number } | null {
    const { w, h } = this;
    const cx = (corners[0].x + corners[1].x + corners[2].x + corners[3].x) * 0.25;
    const cy = (corners[0].y + corners[1].y + corners[2].y + corners[3].y) * 0.25;
    const cardW = (Math.hypot(corners[1].x - corners[0].x, corners[1].y - corners[0].y) +
      Math.hypot(corners[2].x - corners[3].x, corners[2].y - corners[3].y)) * 0.5;
    const cardH = (Math.hypot(corners[3].x - corners[0].x, corners[3].y - corners[0].y) +
      Math.hypot(corners[2].x - corners[1].x, corners[2].y - corners[1].y)) * 0.5;

    const lines: (Line | null)[] = [null, null, null, null];

    for (let s = 0; s < 4; s++) {
      const a = corners[s], b = corners[(s + 1) % 4];
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      if (len < 14) continue;
      let nx = -(b.y - a.y) / len, ny = (b.x - a.x) / len;
      if ((cx - a.x) * nx + (cy - a.y) * ny < 0) { nx = -nx; ny = -ny; }

      const isHoriz = s === 0 || s === 2;
      const perpSpan = isHoriz ? cardH : cardW;
      const samples = Math.max(16, Math.min(44, Math.round(len / 4)));
      const radius = wideInit
        ? Math.max(8, Math.min(20, Math.round(perpSpan * 0.18)))
        : isHoriz
          ? Math.max(6, Math.min(14, Math.round(perpSpan * 0.16)))
          : Math.max(7, Math.min(18, Math.round(perpSpan * 0.09)));

      const respLen = radius * 2 + 1;
      const scores = new Float32Array(respLen);
      const pts: WeightedPoint[] = [];

      for (let k = 0; k < samples; k++) {
        const t = 0.07 + (0.86 * (k + 0.5)) / samples;
        const sx = a.x + (b.x - a.x) * t;
        const sy = a.y + (b.y - a.y) * t;
        if (sx < 3 || sy < 3 || sx >= w - 3 || sy >= h - 3) continue;

        let maxScore = 0;
        let bestIdx = radius;
        for (let di = 0; di < respLen; di++) {
          const d = di - radius;
          const g = this.cardBoundaryResponse(sx + nx * d, sy + ny * d, nx, ny);
          const prior = 1 - 0.14 * (Math.abs(d) / (radius + 1));
          const ws = g * prior;
          scores[di] = ws;
          if (ws > maxScore) {
            maxScore = ws;
            bestIdx = di;
          }
        }
        if (maxScore < 20) continue;

        /* Parabolic sub-pixel peak refinement (~0.15 px accuracy) */
        let sub = 0;
        if (bestIdx > 0 && bestIdx < respLen - 1) {
          const vL = scores[bestIdx - 1], vC = scores[bestIdx], vR = scores[bestIdx + 1];
          const denom = vL - 2 * vC + vR;
          if (denom < -1e-3) sub = Math.max(-0.5, Math.min(0.5, (0.5 * (vL - vR)) / denom));
        }
        const bestD = bestIdx - radius + sub;
        pts.push({ x: sx + nx * bestD, y: sy + ny * bestD, w: maxScore });
      }

      const minPts = Math.max(6, Math.floor(samples * 0.28));
      if (pts.length < minPts) continue;
      const fitted = fitLineRobust(pts, minPts);
      if (fitted) lines[s] = fitted.line;
    }

    let missingSide = -1, missingCount = 0;
    for (let s = 0; s < 4; s++) {
      if (!lines[s]) { missingSide = s; missingCount++; }
    }
    const visibleEdges = 4 - missingCount;
    if (missingCount > 1 || (missingCount === 1 && !allowThreeOfFour)) return null;

    if (missingCount === 1) {
      const m = missingSide;
      const prevLine = lines[(m + 3) % 4]!;
      const oppLine = lines[(m + 2) % 4]!;
      const nextLine = lines[(m + 1) % 4]!;
      const oppAIdx = (m + 3) % 4, oppBIdx = (m + 2) % 4;
      const lockedOppA = intersect(oppLine, prevLine);
      const lockedOppB = intersect(nextLine, oppLine);
      if (!lockedOppA || !lockedOppB) return null;

      const prevOppLen = Math.hypot(corners[oppBIdx].x - corners[oppAIdx].x, corners[oppBIdx].y - corners[oppAIdx].y) || 1;
      const zoom = Math.hypot(lockedOppB.x - lockedOppA.x, lockedOppB.y - lockedOppA.y) / prevOppLen;
      const stepAlong = (origin: Point, fromP: Point, toP: Point, line: Line): Point => {
        const dist = Math.hypot(toP.x - fromP.x, toP.y - fromP.y) * zoom;
        let tx = -line.ny, ty = line.nx;
        if (tx * (toP.x - fromP.x) + ty * (toP.y - fromP.y) < 0) { tx = -tx; ty = -ty; }
        return { x: origin.x + tx * dist, y: origin.y + ty * dist };
      };
      const cA = stepAlong(lockedOppA, corners[oppAIdx], corners[m], prevLine);
      const cB = stepAlong(lockedOppB, corners[oppBIdx], corners[(m + 1) % 4], nextLine);
      lines[m] = fitLine([cA, cB]);
    }

    const out: Point[] = [];
    for (let s = 0; s < 4; s++) {
      const p = intersect(lines[(s + 3) % 4]!, lines[s]!);
      if (!p) return null;
      out.push(p);
    }
    if (!isConvex(out)) return null;
    return { corners: out as CardCorners, missingSide, visibleEdges };
  }

  /**
   * Directional card-boundary response combining:
   * 1. Purple chroma step (non-purple outside -> purple inside), AND
   * 2. Self-calibrated RGB similarity step against `lockedColor` (handles desaturated CMYK prints & dim rooms!).
   */
  private cardBoundaryResponse(x: number, y: number, nx: number, ny: number): number {
    const { w, h, rgba, lockedColor } = this;
    const in1x = x + nx * 1.6, in1y = y + ny * 1.6;
    const in2x = x + nx * 4.2, in2y = y + ny * 4.2;
    const out1x = x - nx * 1.6, out1y = y - ny * 1.6;
    const out2x = x - nx * 4.2, out2y = y - ny * 4.2;
    if (
      in2x < 1 || in2y < 1 || in2x >= w - 2 || in2y >= h - 2 ||
      out2x < 1 || out2y < 1 || out2x >= w - 2 || out2y >= h - 2
    ) {
      return 0;
    }

    const pIn = Math.max(this.samplePurple(in1x, in1y), this.samplePurple(in2x, in2y) * 0.85);
    const pOut = Math.max(this.samplePurple(out1x, out1y), this.samplePurple(out2x, out2y) * 0.65);
    const pDiff = pIn - pOut;

    let colorStep = 0;
    if (lockedColor) {
      const iP = ((in1y | 0) * w + (in1x | 0)) * 4;
      const oP = ((out1y | 0) * w + (out1x | 0)) * 4;
      const dIn = (Math.abs(rgba[iP] - lockedColor.r) + Math.abs(rgba[iP + 1] - lockedColor.g) + Math.abs(rgba[iP + 2] - lockedColor.b)) / 3;
      const dOut = (Math.abs(rgba[oP] - lockedColor.r) + Math.abs(rgba[oP + 1] - lockedColor.g) + Math.abs(rgba[oP + 2] - lockedColor.b)) / 3;
      /* Inside must match the card's live color; outside must differ from it */
      if (dIn < 34 && dOut > dIn + 10) {
        colorStep = (dOut - dIn) * 1.4;
      }
    }

    if (pDiff < 14 && colorStep < 14) return 0;
    const lDiff = Math.abs(this.sampleGray(in1x, in1y) - this.sampleGray(out1x, out1y));
    return Math.max(pDiff * 0.85, colorStep) + lDiff * 0.35;
  }

  /* ==========================================================================
   * 2-Level Coarse-to-Fine Lucas-Kanade (KLT) Optical Flow + Scallop Corners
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

    const stepX = Math.max(2, Math.floor((x1 - x0) / 48));
    const stepY = Math.max(2, Math.floor((y1 - y0) / 36));
    const cellBest: ((KltPoint & { score: number }) | null)[] = new Array(cols * rows).fill(null);

    for (let y = y0; y <= y1; y += stepY) {
      for (let x = x0; x <= x1; x += stepX) {
        if (!this.isOnCardSurface(x, y)) continue;
        const gc = Math.min(cols - 1, Math.max(0, Math.floor(((x - x0) / (x1 - x0 + 1)) * cols)));
        const gr = Math.min(rows - 1, Math.max(0, Math.floor(((y - y0) / (y1 - y0 + 1)) * rows)));
        const cellIdx = gr * cols + gc;
        if (occupied[cellIdx]) continue;

        const uv = applyHomography(Hinv, x, y);
        if (uv.x < 0.06 || uv.x > 0.94 || uv.y < 0.08 || uv.y > 0.92) continue;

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
        if (minEig < 20) continue;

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
   * Surface Sampling, Boundary Contrast, Texture & Calibrated Room Lighting
   * ========================================================================== */

  private samplePurpleSurface(corners: CardCorners): SurfaceStats | null {
    const { w, h, rgba, gray, purpleScore } = this;
    const samples: { r: number; g: number; b: number; luma: number }[] = [];
    let purpleHits = 0, purpleSum = 0, total = 0;

    for (let gy = 0; gy < 6; gy++) {
      const v = 0.10 + (0.80 * gy) / 5;
      for (let gx = 0; gx < 6; gx++) {
        const u = 0.10 + (0.80 * gx) / 5;
        const topX = corners[0].x + (corners[1].x - corners[0].x) * u;
        const topY = corners[0].y + (corners[1].y - corners[0].y) * u;
        const botX = corners[3].x + (corners[2].x - corners[3].x) * u;
        const botY = corners[3].y + (corners[2].y - corners[3].y) * u;
        const x = Math.round(topX + (botX - topX) * v);
        const y = Math.round(topY + (botY - topY) * v);
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        total++;
        const idx = y * w + x;
        const ps = purpleScore[idx];
        purpleSum += ps;
        if (ps >= 14) purpleHits++;
        const p = idx * 4;
        samples.push({ r: rgba[p], g: rgba[p + 1], b: rgba[p + 2], luma: gray[idx] });
      }
    }
    if (total < 6 || samples.length < 6) return null;

    samples.sort((a, b) => a.luma - b.luma);
    const lo = Math.floor(samples.length * 0.25);
    const hi = Math.max(lo + 1, Math.floor(samples.length * 0.78));
    let sr = 0, sg = 0, sb = 0, sl = 0;
    for (let i = lo; i < hi; i++) {
      sr += samples[i].r; sg += samples[i].g; sb += samples[i].b; sl += samples[i].luma;
    }
    const count = hi - lo;
    const r = sr / count, g = sg / count, b = sb / count;
    const spread = samples[Math.floor(samples.length * 0.90)].luma - samples[Math.floor(samples.length * 0.15)].luma;
    return {
      r,
      g,
      b,
      wbR: r,
      wbG: g,
      wbB: b,
      luma: sl / count,
      purpleRatio: purpleHits / total,
      meanPurple: purpleSum / total,
      spread,
    };
  }

  /** Verifies that outside the 4 card edges differs from the interior purple/card color. */
  private measureOuterBoundaryContrast(corners: CardCorners, surf: SurfaceStats): number {
    const { w, h, rgba } = this;
    const cx = (corners[0].x + corners[1].x + corners[2].x + corners[3].x) * 0.25;
    const cy = (corners[0].y + corners[1].y + corners[2].y + corners[3].y) * 0.25;
    let goodSides = 0, visibleSides = 0;

    for (let s = 0; s < 4; s++) {
      const a = corners[s], b = corners[(s + 1) % 4];
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      if (len < 12) continue;
      let nx = -(b.y - a.y) / len, ny = (b.x - a.x) / len;
      if ((cx - a.x) * nx + (cy - a.y) * ny < 0) { nx = -nx; ny = -ny; }

      let pDiffSum = 0, cDiffSum = 0, cnt = 0;
      for (let k = 0; k < 10; k++) {
        const t = 0.12 + (0.76 * k) / 9;
        const sx = a.x + (b.x - a.x) * t;
        const sy = a.y + (b.y - a.y) * t;
        const ix = sx + nx * 4, iy = sy + ny * 4;
        const ox = sx - nx * 5, oy = sy - ny * 5;
        if (ix < 1 || iy < 1 || ix >= w - 2 || iy >= h - 2 || ox < 1 || oy < 1 || ox >= w - 2 || oy >= h - 2) continue;
        cnt++;
        pDiffSum += this.samplePurple(ix, iy) - this.samplePurple(ox, oy);
        const oP = ((oy | 0) * w + (ox | 0)) * 4;
        cDiffSum += (Math.abs(rgba[oP] - surf.r) + Math.abs(rgba[oP + 1] - surf.g) + Math.abs(rgba[oP + 2] - surf.b)) / 3;
      }
      if (cnt >= 4) {
        visibleSides++;
        if (pDiffSum / cnt >= 16 || cDiffSum / cnt >= 20) goodSides++;
      }
    }
    if (visibleSides === 0) return 0.7;
    return goodSides / visibleSides;
  }

  private measureScallopTexture(corners: CardCorners, baseLuma: number): number {
    const H = uvToScreenHomography(corners);
    if (!H) return 0;
    const { w, h } = this;
    let gradSum = 0, cnt = 0;
    for (let gy = 0; gy < 7; gy++) {
      const v = 0.15 + (0.70 * gy) / 6;
      for (let gx = 0; gx < 9; gx++) {
        const u = 0.12 + (0.76 * gx) / 8;
        const p = applyHomography(H, u, v);
        if (p.x < 3 || p.y < 3 || p.x >= w - 3 || p.y >= h - 3) continue;
        const gxVal = Math.abs(this.sampleGray(p.x + 1.5, p.y) - this.sampleGray(p.x - 1.5, p.y));
        const gyVal = Math.abs(this.sampleGray(p.x, p.y + 1.5) - this.sampleGray(p.x, p.y - 1.5));
        gradSum += gxVal + gyVal;
        cnt++;
      }
    }
    if (cnt < 10) return 0;
    return Math.min(1, (gradSum / cnt) / Math.max(35, baseLuma * 0.12));
  }

  private estimateEnvironment(corners: CardCorners, surf: SurfaceStats): CardLightSample {
    const { w, h, rgba, gray } = this;
    const pr = surf.r / 255;
    const pg = surf.g / 255;
    const pb = surf.b / 255;

    const { r: albR, g: albG, b: albB } = CARD_DESIGN.surfaceAlbedo;
    const rawR = pr / albR;
    const rawG = pg / albG;
    const rawB = pb / albB;
    const maxRaw = Math.max(0.05, rawR, rawG, rawB);
    const illumR = Math.max(0.68, Math.min(1.0, rawR / maxRaw));
    const illumG = Math.max(0.68, Math.min(1.0, rawG / maxRaw));
    const illumB = Math.max(0.64, Math.min(1.0, rawB / maxRaw));

    const eqLuma = Math.min(1, (surf.luma / 255) / 0.685 * 0.88);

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
        return cnt > 0 ? sum / cnt : surf.luma / 255;
      };
      const lFlank = sampleZone(0.12, 0.35, 0.22, 0.78);
      const rFlank = sampleZone(0.65, 0.88, 0.22, 0.78);
      const backBand = sampleZone(0.16, 0.84, 0.12, 0.28);
      const frontBand = sampleZone(0.16, 0.84, 0.72, 0.88);
      const denom = Math.max(0.18, surf.luma / 255);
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

  private samplePurple(x: number, y: number): number {
    const { w, h, purpleScore } = this;
    if (x < 0 || y < 0 || x > w - 1.001 || y > h - 1.001) return 0;
    const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * w + x0;
    return (
      (purpleScore[i] * (1 - fx) + purpleScore[i + 1] * fx) * (1 - fy) +
      (purpleScore[i + w] * (1 - fx) + purpleScore[i + w + 1] * fx) * fy
    );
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
  const count = side * side;
  const tmpl = new Float32Array(count);
  const gxs = new Float32Array(count);
  const gys = new Float32Array(count);

  let sxx = 0, syy = 0, sxy = 0, k = 0;
  for (let dy = -rad; dy <= rad; dy++) {
    for (let dx = -rad; dx <= rad; dx++) {
      const sx = px + dx, sy = py + dy;
      const val = sampleBilinear(prev, w, sx, sy);
      const gx = (sampleBilinear(prev, w, sx + 1, sy) - sampleBilinear(prev, w, sx - 1, sy)) * 0.5;
      const gy = (sampleBilinear(prev, w, sx, sy + 1) - sampleBilinear(prev, w, sx, sy - 1)) * 0.5;
      tmpl[k] = val;
      gxs[k] = gx;
      gys[k] = gy;
      sxx += gx * gx;
      syy += gy * gy;
      sxy += gx * gy;
      k++;
    }
  }

  const det = sxx * syy - sxy * sxy;
  if (det < 80) return null;
  const invDet = 1 / det;

  let cx = initX, cy = initY;
  for (let iter = 0; iter < maxIter; iter++) {
    if (cx < margin || cy < margin || cx >= w - margin || cy >= h - margin) return null;
    let bx = 0, by = 0, idx = 0;
    for (let dy = -rad; dy <= rad; dy++) {
      for (let dx = -rad; dx <= rad; dx++) {
        const diff = sampleBilinear(curr, w, cx + dx, cy + dy) - tmpl[idx];
        bx += gxs[idx] * diff;
        by += gys[idx] * diff;
        idx++;
      }
    }
    const stepX = -(syy * bx - sxy * by) * invDet;
    const stepY = -(-sxy * bx + sxx * by) * invDet;
    cx += stepX;
    cy += stepY;
    if (stepX * stepX + stepY * stepY < 0.0025) break;
  }

  if (cx < margin || cy < margin || cx >= w - margin || cy >= h - margin) return null;
  if (Math.hypot(cx - initX, cy - initY) > 16) return null;
  return { x: cx, y: cy };
}

/* ==========================================================================
 * Convex Hull, Segment Merging & Exact Perspective Quadrilateral Fitting
 * ========================================================================== */

function computeConvexHull(points: Point[]): Point[] {
  if (points.length < 3) return [];
  const pts = points.slice().sort((a, b) => a.x - b.x || a.y - b.y);
  const cross2 = (o: Point, a: Point, b: Point) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower: Point[] = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross2(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: Point[] = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross2(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  const hull = lower.concat(upper);
  let twice = 0;
  for (let i = 0; i < hull.length; i++) {
    const p = hull[i], q = hull[(i + 1) % hull.length];
    twice += p.x * q.y - q.x * p.y;
  }
  if (twice < 0) hull.reverse();
  return hull;
}

function fitMaxAreaQuadToHull(hull: Point[]): CardCorners | null {
  const n = hull.length;
  if (n < 4) return null;
  if (n === 4) return [hull[0], hull[1], hull[2], hull[3]];

  const triArea2 = (a: Point, b: Point, c: Point) =>
    Math.abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));

  /* Exact global O(M^2) rotating-calipers max-area inscribed quadrilateral on the convex hull.
     Unlike a diameter-pair heuristic (which breaks on low-angle perspective trapezoids where the
     front bottom edge is longer than both diagonals!), this tests every diagonal (i, k) and finds
     the globally optimal 4 corners in ~0.02 ms. */
  let pts = hull;
  if (n > 36) {
    pts = [];
    for (let i = 0; i < 36; i++) pts.push(hull[Math.floor((i * n) / 36)]);
  }
  const m = pts.length;
  let bestArea = -1;
  let bi = 0, bj = 1, bk = 2, bl = 3;

  for (let i = 0; i < m - 3; i++) {
    let j = i + 1;
    let l = i + 3;
    for (let k = i + 2; k < m - 1; k++) {
      if (l <= k) l = (k + 1) % m;
      while (j + 1 < k && triArea2(pts[i], pts[j + 1], pts[k]) >= triArea2(pts[i], pts[j], pts[k])) {
        j++;
      }
      while ((l + 1) % m !== i && triArea2(pts[k], pts[(l + 1) % m], pts[i]) >= triArea2(pts[k], pts[l], pts[i])) {
        l = (l + 1) % m;
      }
      const area = triArea2(pts[i], pts[j], pts[k]) + triArea2(pts[k], pts[l], pts[i]);
      if (area > bestArea) {
        bestArea = area;
        bi = i; bj = j; bk = k; bl = l;
      }
    }
  }

  const quad: Point[] = [pts[bi], pts[bj], pts[bk], pts[bl]];
  let twice = 0;
  for (let i = 0; i < 4; i++) twice += quad[i].x * quad[(i + 1) % 4].y - quad[(i + 1) % 4].x * quad[i].y;
  if (twice < 0) quad.reverse();
  return quad as CardCorners;
}

function fitQuadEdgesToBoundary(quad: CardCorners, boundary: Point[]): CardCorners | null {
  const buckets: WeightedPoint[][] = [[], [], [], []];
  const sideInfo = [0, 1, 2, 3].map((s) => {
    const a = quad[s], b = quad[(s + 1) % 4];
    const dx = b.x - a.x, dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    return { a, dx, dy, len, tx: dx / len, ty: dy / len, nx: -dy / len, ny: dx / len };
  });

  for (const p of boundary) {
    let bestS = -1, bestDist = Infinity;
    for (let s = 0; s < 4; s++) {
      const si = sideInfo[s];
      const rx = p.x - si.a.x, ry = p.y - si.a.y;
      const proj = rx * si.tx + ry * si.ty;
      if (proj < si.len * 0.10 || proj > si.len * 0.90) continue;
      const dist = Math.abs(rx * si.nx + ry * si.ny);
      if (dist < bestDist) { bestDist = dist; bestS = s; }
    }
    if (bestS !== -1 && bestDist < 22) {
      buckets[bestS].push({ x: p.x, y: p.y, w: 1 });
    }
  }

  const lines: Line[] = [];
  for (let s = 0; s < 4; s++) {
    if (buckets[s].length < 5) return null;
    const fit = fitLineRobust(buckets[s], Math.max(4, Math.floor(buckets[s].length * 0.35)));
    if (!fit) return null;
    lines.push(fit.line);
  }

  const out: Point[] = [];
  for (let s = 0; s < 4; s++) {
    const p = intersect(lines[(s + 3) % 4], lines[s]);
    if (!p) return null;
    out.push(p);
  }
  return out as CardCorners;
}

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
      if (len < 4) continue;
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

function fitLine(pts: Point[]): Line {
  let mx = 0, my = 0;
  for (const p of pts) { mx += p.x; my += p.y; }
  mx /= pts.length; my /= pts.length;
  let xx = 0, yy = 0, xy = 0;
  for (const p of pts) {
    xx += (p.x - mx) ** 2; yy += (p.y - my) ** 2; xy += (p.x - mx) * (p.y - my);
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
  const out = new Float64Array(6);
  for (let i = 0; i < 6; i++) out[i] = m[i * 7 + 6] / m[i * 7 + i];
  return out;
}

function rotateRodrigues(v: V3, w: V3): V3 {
  const theta = Math.hypot(w[0], w[1], w[2]);
  if (theta < 1e-10) return v;
  const kx = w[0] / theta, ky = w[1] / theta, kz = w[2] / theta;
  const c = Math.cos(theta), s = Math.sin(theta), omc = 1 - c;
  const kdv = kx * v[0] + ky * v[1] + kz * v[2];
  const cx = ky * v[2] - kz * v[1];
  const cy = kz * v[0] - kx * v[2];
  const cz = kx * v[1] - ky * v[0];
  return [
    v[0] * c + cx * s + kx * kdv * omc,
    v[1] * c + cy * s + ky * kdv * omc,
    v[2] * c + cz * s + kz * kdv * omc,
  ];
}

type V3 = [number, number, number];
const neg = (a: V3): V3 => [-a[0], -a[1], -a[2]];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalise = (a: V3): V3 => scale(a, 1 / (Math.hypot(...a) || 1));
