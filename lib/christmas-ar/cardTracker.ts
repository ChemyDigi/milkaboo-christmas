/**
 * Background-agnostic card tracker with 4 explicit corner anchor points.
 *
 * Works on ANY background (black desk, white table, light wood, bright room, patterned cloth, or
 * held in hand) by combining:
 * 1. Multi-channel edge + line-segment quadrilateral detection (luminance + chroma Sobel -> NMS ->
 *    sign-invariant straight line growing -> collinear merging -> opposite-pair quad assembly ->
 *    uniform pale-paper interior verification).
 * 2. Fast bright-patch fallback for heavily blurred dark-background frames.
 * 3. 4-Corner Anchor Tracking (`TL, TR, BR, BL`):
 *    - 4 local corner patch templates (ZNCC) predict card motion across fast movement.
 *    - Bidirectional background-agnostic edge refiner locks onto ALL edge types: dark background
 *      (in > out), brighter background (out > in), colour-only background (wood/pastel), and
 *      white-on-white hairline contact-shadow creases (valley detector).
 *    - 3-of-4 Card Space Imagination: if 1 edge/corner is temporarily occluded or washed out,
 *      reconstructs the full 3D card space and the missing corner anchor(s) from the 3 locked edges
 *      + known card aspect + 6-DoF PnP.
 *
 * Pure pixel-buffer arithmetic: no DOM, no three.js.
 */

export type Point = { x: number; y: number };

/** The card's corners in the frame, in reading order: top-left, top-right, bottom-right, bottom-left. */
export type CardCorners = [Point, Point, Point, Point];

export type CornerAnchor = {
  x: number;
  y: number;
  /** 0..1 lock confidence for this anchor */
  confidence: number;
  /** "locked" = directly intersected from tracked edges; "imagined" = reconstructed from card geometry */
  status: "locked" | "imagined";
};

export type CardAnchors = [CornerAnchor, CornerAnchor, CornerAnchor, CornerAnchor];

export type CardPose = {
  /** card centre in camera space (x right, y down, z forward), in card widths */
  position: [number, number, number];
  /** unit vectors along the card's top edge (to its right), up its side (to its top), and out of its face */
  right: [number, number, number];
  up: [number, number, number];
  normal: [number, number, number];
  /** the card's height divided by its width, as measured from the raw homography in this frame */
  aspect: number;
  /** RMS corner reprojection error in search-frame pixels */
  reprojError: number;
};

export type CardLightSample = {
  r: number;
  g: number;
  b: number;
  luma: number;
};

export type DetectionResult = {
  corners: CardCorners;
  anchors: CardAnchors;
  pose: CardPose;
  mode: "tracked" | "detected" | "imagined";
  confidence: number;
  light: CardLightSample;
};

/* ---------- constants ---------- */

const PAPER_FLOOR = 0.38;
const PAPER_MATCH = 0.84;
const NEIGHBOURHOOD = 4;
const MIN_AREA_FRACTION = 0.018;
const MAX_AREA_FRACTION = 0.88;
const MIN_ASPECT = 0.48;
const MAX_ASPECT = 0.94;
const PATCH_RAD = 4; /* 9x9 corner anchor template */
const PATCH_SIZE = (PATCH_RAD * 2 + 1) * (PATCH_RAD * 2 + 1);
const MAX_IMAGINED_STREAK = 18;

const SEEDS: [number, number][] = [];
for (let ring = 0; ring <= 4; ring++) {
  for (let gy = -ring; gy <= ring; gy++) {
    for (let gx = -ring; gx <= ring; gx++) {
      if (Math.max(Math.abs(gx), Math.abs(gy)) === ring) {
        const fx = 0.5 + gx * 0.095;
        const fy = 0.5 + gy * 0.095;
        if (fx >= 0.1 && fx <= 0.9 && fy >= 0.1 && fy <= 0.9) SEEDS.push([fx, fy]);
      }
    }
  }
}

export class CardDetector {
  private w = 0;
  private h = 0;
  private rgba: Uint8ClampedArray = new Uint8ClampedArray(0);
  private gray = new Uint8Array(0);
  private smoothL = new Uint8Array(0);
  private c1 = new Int16Array(0); /* R - G */
  private c2 = new Int16Array(0); /* B - G */
  private smoothC1 = new Int16Array(0);
  private smoothC2 = new Int16Array(0);
  private pale = new Uint8Array(0);
  private gradMag = new Float32Array(0);
  private gradX = new Float32Array(0);
  private gradY = new Float32Array(0);
  private nms = new Float32Array(0);
  private visited = new Uint8Array(0);

  /* bright-patch fallback buffers */
  private patch = new Uint8Array(0);
  private stack = new Int32Array(0);
  private paper = new Uint8Array(0);
  private rowMax = new Uint8Array(0);

  /* 4 persistent corner anchor patch templates for fast motion prediction */
  private anchorTemplates: (Float32Array | null)[] = [null, null, null, null];
  private imaginedStreak = 0;

  private resize(w: number, h: number) {
    if (w === this.w && h === this.h) return;
    this.w = w;
    this.h = h;
    const n = w * h;
    this.gray = new Uint8Array(n);
    this.smoothL = new Uint8Array(n);
    this.c1 = new Int16Array(n);
    this.c2 = new Int16Array(n);
    this.smoothC1 = new Int16Array(n);
    this.smoothC2 = new Int16Array(n);
    this.pale = new Uint8Array(n);
    this.gradMag = new Float32Array(n);
    this.gradX = new Float32Array(n);
    this.gradY = new Float32Array(n);
    this.nms = new Float32Array(n);
    this.visited = new Uint8Array(n);
    this.patch = new Uint8Array(n);
    this.stack = new Int32Array(n);
    this.paper = new Uint8Array(n);
    this.rowMax = new Uint8Array(n);
    this.anchorTemplates = [null, null, null, null];
  }

  /**
   * Finds or tracks the card in a downscaled RGBA frame on any background.
   */
  detect(
    rgba: Uint8ClampedArray,
    w: number,
    h: number,
    focal: number,
    previous: CardCorners | null,
    lockedAspect: number | null = null,
  ): DetectionResult | null {
    this.resize(w, h);
    this.rgba = rgba;
    const { gray, c1, c2, pale } = this;
    const n = w * h;
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
      gray[i] = (r * 77 + g * 150 + b * 29) >> 8;
      c1[i] = r - g;
      c2[i] = b - g;
      const hi = r > g ? (r > b ? r : b) : g > b ? g : b;
      const lo = r < g ? (r < b ? r : b) : g < b ? g : b;
      pale[i] = (hi - lo) * 100 < hi * 44 + 2000 ? 1 : 0;
    }

    const px = (w - 1) / 2;
    const py = (h - 1) / 2;

    /* Stage 1: fast 4-anchor tracking (corner patch prediction + bidirectional edge lock + 3-of-4 imagination) */
    if (previous) {
      const tracked = this.trackWithAnchors(previous, focal, px, py, lockedAspect);
      if (tracked) return tracked;
    } else {
      this.anchorTemplates = [null, null, null, null];
      this.imaginedStreak = 0;
    }

    /* Stage 2: background-agnostic edge + line-segment quad detection */
    this.computeGradients();
    const byEdges = this.detectByEdges(focal, px, py, previous, lockedAspect);

    /* Stage 3: bright-patch fallback (great on dark backgrounds or very blurry frames) */
    let best = byEdges;
    if (!best || best.score < 0.65) {
      const byPatch = this.detectByPaperPatch(focal, px, py, previous, lockedAspect);
      if (byPatch && (!best || byPatch.score > best.score)) best = byPatch;
    }

    if (best) {
      this.imaginedStreak = 0;
      this.captureAnchorTemplates(best.result.corners, true);
      return best.result;
    }
    return null;
  }

  /* ---------- Stage 1: 4-corner anchor tracking + 3-of-4 space imagination ---------- */

  private trackWithAnchors(
    prev: CardCorners,
    focal: number,
    px: number,
    py: number,
    lockedAspect: number | null,
  ): DetectionResult | null {
    const { w, h } = this;

    /* Step 1a: track each of the 4 corner anchor templates via fast ZNCC to handle quick camera motion */
    const shiftsX: number[] = [];
    const shiftsY: number[] = [];
    for (let i = 0; i < 4; i++) {
      const tmpl = this.anchorTemplates[i];
      if (!tmpl) continue;
      const hit = this.matchCornerTemplate(prev[i], tmpl, 12);
      if (hit && hit.score > 0.66) {
        shiftsX.push(hit.pt.x - prev[i].x);
        shiftsY.push(hit.pt.y - prev[i].y);
      }
    }

    let pred: CardCorners = prev;
    if (shiftsX.length >= 2) {
      shiftsX.sort((a, b) => a - b);
      shiftsY.sort((a, b) => a - b);
      const mdx = shiftsX[shiftsX.length >> 1];
      const mdy = shiftsY[shiftsY.length >> 1];
      pred = prev.map((c) => ({ x: c.x + mdx, y: c.y + mdy })) as CardCorners;
    }

    const paperRef = this.samplePaperInterior(pred);
    if (!paperRef || paperRef.luma < 48 || paperRef.paleRatio < 0.44) return null;

    /* Step 1b: bidirectional background-agnostic edge refinement (allows 3-of-4 imagination if 1 edge fades) */
    const allowImagine = lockedAspect !== null && this.imaginedStreak < MAX_IMAGINED_STREAK;
    const refined = this.refineEdgesAgnostic(pred, paperRef, true, allowImagine);
    if (!refined) return null;

    let corners = refined.corners;
    const anchors = refined.anchors;
    const isImagined = refined.missingSide !== -1;

    /* geometric sanity */
    if (!isConvex(corners)) return null;
    const area = polygonArea(corners);
    const frame = w * h;
    if (area < frame * MIN_AREA_FRACTION || area > frame * MAX_AREA_FRACTION) return null;
    for (const c of corners) {
      if (c.x < -w * 0.38 || c.y < -h * 0.38 || c.x > w * 1.38 || c.y > h * 1.38) return null;
    }

    /* continuity check against predicted position */
    const diag = Math.hypot(pred[2].x - pred[0].x, pred[2].y - pred[0].y);
    const allowed = Math.min(Math.max(w, h) * 0.18, Math.max(20, diag * 0.28));
    for (let i = 0; i < 4; i++) {
      if (Math.hypot(corners[i].x - pred[i].x, corners[i].y - pred[i].y) > allowed) return null;
    }

    const postPaper = this.samplePaperInterior(corners);
    if (!postPaper || postPaper.luma < 46 || postPaper.paleRatio < 0.46 || postPaper.spread > 48) return null;

    const pose = solveCardPose(corners, focal, px, py, lockedAspect);
    if (!pose) return null;
    if (pose.aspect < MIN_ASPECT * 0.88 || pose.aspect > MAX_ASPECT * 1.1) return null;
    if (pose.reprojError > 8.5) return null;

    /* if 1 side was imagined, reproject the 3D card space so the imagined anchors sit geometrically exact */
    if (isImagined && lockedAspect !== null) {
      const projected = projectCardCorners(pose, lockedAspect, focal, px, py);
      if (!projected) return null;
      const m = refined.missingSide;
      const cA = m, cB = (m + 1) % 4;
      corners = [
        cA === 0 || cB === 0 ? projected[0] : corners[0],
        cA === 1 || cB === 1 ? projected[1] : corners[1],
        cA === 2 || cB === 2 ? projected[2] : corners[2],
        cA === 3 || cB === 3 ? projected[3] : corners[3],
      ];
      anchors[cA] = { x: corners[cA].x, y: corners[cA].y, confidence: 0.55, status: "imagined" };
      anchors[cB] = { x: corners[cB].x, y: corners[cB].y, confidence: 0.55, status: "imagined" };
      this.imaginedStreak++;
    } else {
      this.imaginedStreak = 0;
      this.captureAnchorTemplates(corners, false);
    }

    return {
      corners,
      anchors,
      pose,
      mode: isImagined ? "imagined" : "tracked",
      confidence: Math.min(1, refined.edgeScore),
      light: { r: postPaper.r / 255, g: postPaper.g / 255, b: postPaper.b / 255, luma: postPaper.luma / 255 },
    };
  }

  /* ---------- Stage 2: multi-channel Sobel + NMS + line-segment quad detector (any background!) ---------- */

  private computeGradients() {
    const { w, h, gray, smoothL, c1, c2, smoothC1, smoothC2, gradMag, gradX, gradY, nms } = this;
    gradMag.fill(0);
    nms.fill(0);

    /* 3x3 Gaussian blur on luminance & chroma: eliminates pixel-staircase angle jitter & camera noise */
    for (let y = 1; y < h - 1; y++) {
      const row = y * w, up = row - w, dn = row + w;
      for (let x = 1; x < w - 1; x++) {
        const i = row + x;
        smoothL[i] =
          (gray[up + x - 1] + 2 * gray[up + x] + gray[up + x + 1] +
            2 * gray[row + x - 1] + 4 * gray[i] + 2 * gray[row + x + 1] +
            gray[dn + x - 1] + 2 * gray[dn + x] + gray[dn + x + 1]) >> 4;
        smoothC1[i] =
          (c1[up + x - 1] + 2 * c1[up + x] + c1[up + x + 1] +
            2 * c1[row + x - 1] + 4 * c1[i] + 2 * c1[row + x + 1] +
            c1[dn + x - 1] + 2 * c1[dn + x] + c1[dn + x + 1]) >> 4;
        smoothC2[i] =
          (c2[up + x - 1] + 2 * c2[up + x] + c2[up + x + 1] +
            2 * c2[row + x - 1] + 4 * c2[i] + 2 * c2[row + x + 1] +
            c2[dn + x - 1] + 2 * c2[dn + x] + c2[dn + x + 1]) >> 4;
      }
    }

    for (let y = 2; y < h - 2; y++) {
      const row = y * w;
      const up = row - w;
      const dn = row + w;
      for (let x = 2; x < w - 2; x++) {
        const i = row + x;
        const gxl = -smoothL[up + x - 1] + smoothL[up + x + 1] - 2 * smoothL[row + x - 1] + 2 * smoothL[row + x + 1] - smoothL[dn + x - 1] + smoothL[dn + x + 1];
        const gyl = -smoothL[up + x - 1] - 2 * smoothL[up + x] - smoothL[up + x + 1] + smoothL[dn + x - 1] + 2 * smoothL[dn + x] + smoothL[dn + x + 1];
        const ml = Math.hypot(gxl, gyl);

        const gx1 = -smoothC1[up + x - 1] + smoothC1[up + x + 1] - 2 * smoothC1[row + x - 1] + 2 * smoothC1[row + x + 1] - smoothC1[dn + x - 1] + smoothC1[dn + x + 1];
        const gy1 = -smoothC1[up + x - 1] - 2 * smoothC1[up + x] - smoothC1[up + x + 1] + smoothC1[dn + x - 1] + 2 * smoothC1[dn + x] + smoothC1[dn + x + 1];
        const m1 = Math.hypot(gx1, gy1) * 0.85;

        const gx2 = -smoothC2[up + x - 1] + smoothC2[up + x + 1] - 2 * smoothC2[row + x - 1] + 2 * smoothC2[row + x + 1] - smoothC2[dn + x - 1] + smoothC2[dn + x + 1];
        const gy2 = -smoothC2[up + x - 1] - 2 * smoothC2[up + x] - smoothC2[up + x + 1] + smoothC2[dn + x - 1] + 2 * smoothC2[dn + x] + smoothC2[dn + x + 1];
        const m2 = Math.hypot(gx2, gy2) * 0.85;

        /* combine luminance + colour magnitudes; take orientation from strongest channel */
        const mag = (ml + m1 + m2) * 0.25;
        gradMag[i] = mag;
        if (ml >= m1 && ml >= m2) {
          gradX[i] = gxl;
          gradY[i] = gyl;
        } else if (m1 >= m2) {
          gradX[i] = gx1;
          gradY[i] = gy1;
        } else {
          gradX[i] = gx2;
          gradY[i] = gy2;
        }
      }
    }

    /* 4-direction Non-Maximum Suppression -> crisp 1-pixel edge ridges */
    for (let y = 3; y < h - 3; y++) {
      const row = y * w;
      for (let x = 3; x < w - 3; x++) {
        const i = row + x;
        const m = gradMag[i];
        if (m < 5.5) continue;
        const ax = Math.abs(gradX[i]), ay = Math.abs(gradY[i]);
        let m1: number, m2: number;
        if (ax > ay * 2.414) {
          m1 = gradMag[i - 1]; m2 = gradMag[i + 1];
        } else if (ay > ax * 2.414) {
          m1 = gradMag[i - w]; m2 = gradMag[i + w];
        } else if ((gradX[i] >= 0) === (gradY[i] >= 0)) {
          m1 = gradMag[i - w - 1]; m2 = gradMag[i + w + 1];
        } else {
          m1 = gradMag[i - w + 1]; m2 = gradMag[i + w - 1];
        }
        if (m >= m1 && m >= m2) nms[i] = m;
      }
    }
  }

  private detectByEdges(
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    lockedAspect: number | null,
  ): { result: DetectionResult; score: number } | null {
    const { w, h, nms, gradX, gradY, visited } = this;
    const minDim = Math.min(w, h);
    const maxDim = Math.max(w, h);

    /* adaptive hysteresis thresholds from NMS magnitude histogram */
    const hist = new Int32Array(128);
    let edgeCount = 0;
    for (let i = 0; i < w * h; i++) {
      const v = nms[i];
      if (v >= 5.5) {
        hist[Math.min(127, v | 0)]++;
        edgeCount++;
      }
    }
    if (edgeCount < 80) return null;

    let acc = 0;
    let p85 = 16;
    const target85 = edgeCount * 0.85;
    for (let b = 0; b < 128; b++) {
      acc += hist[b];
      if (acc >= target85) { p85 = b; break; }
    }
    const hiThresh = Math.max(9.5, Math.min(46, p85 * 0.58));
    const loThresh = Math.max(6.0, hiThresh * 0.45);

    /* grow orientation-consistent straight line segments along NMS ridges */
    visited.fill(0);
    const rawSegs: Segment[] = [];
    const queue = this.stack;
    const minRawLen = 9;
    const minMergedLen = minDim * 0.095;

    for (let y = 3; y < h - 3; y++) {
      const row = y * w;
      for (let x = 3; x < w - 3; x++) {
        const start = row + x;
        if (visited[start] !== 0 || nms[start] < hiThresh) continue;

        const sLen = Math.hypot(gradX[start], gradY[start]);
        if (sLen < 1e-4) continue;
        const seedNx = gradX[start] / sLen;
        const seedNy = gradY[start] / sLen;
        let rnx = seedNx;
        let rny = seedNy;

        let qHead = 0, qTail = 0;
        queue[qTail++] = start;
        visited[start] = 1;
        const pts: WeightedPoint[] = [];

        while (qHead < qTail) {
          const idx = queue[qHead++];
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
              /* anchor to BOTH running normal AND seed normal so segments stay straight across staircases & corners */
              const gx = gradX[j] / gl, gy = gradY[j] / gl;
              const dotRun = gx * rnx + gy * rny;
              const dotSeed = gx * seedNx + gy * seedNy;
              if (Math.abs(dotRun) < 0.90 || Math.abs(dotSeed) < 0.88) continue;
              visited[j] = 1;
              queue[qTail++] = j;
              const s = dotRun >= 0 ? 1 : -1;
              rnx = rnx * 0.92 + s * gx * 0.08;
              rny = rny * 0.92 + s * gy * 0.08;
              const rl = Math.hypot(rnx, rny) || 1;
              rnx /= rl; rny /= rl;
            }
          }
        }

        if (pts.length < 7) continue;
        let seg = buildSegment(pts);
        if (seg && seg.rms >= 2.2 && pts.length >= 14) {
          const robust = fitLineRobust(pts, 7);
          if (robust) {
            const inliers = pts.filter((p) => Math.abs(robust.line.nx * p.x + robust.line.ny * p.y - robust.line.d) < 1.8);
            if (inliers.length >= 7) seg = buildSegment(inliers);
          }
        }
        if (seg && seg.len >= minRawLen && seg.rms < 2.2) rawSegs.push(seg);
      }
    }

    if (rawSegs.length < 4) return null;

    /* merge collinear fragments separated by staircase breaks, fingers, shadows, or low-contrast patches */
    const segments = mergeSegments(rawSegs, maxDim * 0.28)
      .filter((s) => s.len >= minMergedLen)
      .slice(0, 32);
    if (segments.length < 4) return null;

    /* build opposite-side parallel pairs */
    const pairs: { a: Segment; b: Segment; nx: number; ny: number; strength: number }[] = [];
    for (let i = 0; i < segments.length; i++) {
      const sa = segments[i];
      for (let j = i + 1; j < segments.length; j++) {
        const sb = segments[j];
        const dot = sa.line.nx * sb.line.nx + sa.line.ny * sb.line.ny;
        if (Math.abs(dot) < 0.85) continue; /* allow up to ~31° perspective convergence */
        /* ensure they are genuinely separated opposite sides, not double edges of the same border */
        const sepA = Math.abs(sa.line.nx * sb.mx + sa.line.ny * sb.my - sa.line.d);
        const sepB = Math.abs(sb.line.nx * sa.mx + sb.line.ny * sa.my - sb.line.d);
        const sep = (sepA + sepB) * 0.5;
        if (sep < minDim * 0.12) continue;
        const s = dot >= 0 ? 1 : -1;
        const nx = sa.line.nx + s * sb.line.nx;
        const ny = sa.line.ny + s * sb.line.ny;
        const nl = Math.hypot(nx, ny) || 1;
        pairs.push({ a: sa, b: sb, nx: nx / nl, ny: ny / nl, strength: sa.support + sb.support });
      }
    }
    if (pairs.length < 2) return null;
    pairs.sort((u, v) => v.strength - u.strength);
    const topPairs = pairs.slice(0, 34);

    /* combine near-perpendicular pairs into candidate quadrilaterals */
    type Candidate = { corners: CardCorners; preScore: number; paperRef: PaperStats };
    const candidates: Candidate[] = [];
    const frame = w * h;

    for (let i = 0; i < topPairs.length; i++) {
      const pA = topPairs[i];
      for (let j = i + 1; j < topPairs.length; j++) {
        const pB = topPairs[j];
        /* pairs must be roughly perpendicular (angle 44°..136°) */
        if (Math.abs(pA.nx * pB.nx + pA.ny * pB.ny) > 0.72) continue;
        if (pA.a === pB.a || pA.a === pB.b || pA.b === pB.a || pA.b === pB.b) continue;

        const c0 = intersect(pA.a.line, pB.a.line);
        const c1 = intersect(pB.a.line, pA.b.line);
        const c2 = intersect(pA.b.line, pB.b.line);
        const c3 = intersect(pB.b.line, pA.a.line);
        if (!c0 || !c1 || !c2 || !c3) continue;

        const quad: Point[] = [c0, c1, c2, c3];
        if (!isConvex(quad)) continue;
        let twice = 0;
        for (let k = 0; k < 4; k++) twice += quad[k].x * quad[(k + 1) % 4].y - quad[(k + 1) % 4].x * quad[k].y;
        if (twice < 0) quad.reverse();

        const area = Math.abs(twice) * 0.5;
        if (area < frame * MIN_AREA_FRACTION || area > frame * MAX_AREA_FRACTION) continue;
        let outOfBounds = false;
        for (const c of quad) {
          if (c.x < -w * 0.25 || c.y < -h * 0.25 || c.x > w * 1.25 || c.y > h * 1.25) { outOfBounds = true; break; }
        }
        if (outOfBounds) continue;

        const sl = (k: number) => Math.hypot(quad[(k + 1) % 4].x - quad[k].x, quad[(k + 1) % 4].y - quad[k].y);
        const s0 = sl(0), s1 = sl(1), s2 = sl(2), s3 = sl(3);
        if (Math.min(s0, s1, s2, s3) < minDim * 0.11) continue;
        if (s0 / s2 > 3.0 || s2 / s0 > 3.0 || s1 / s3 > 3.0 || s3 / s1 > 3.0) continue;

        /* verify uniform pale paper interior */
        const paperRef = this.samplePaperInterior(quad as CardCorners);
        if (!paperRef || paperRef.luma < 55 || paperRef.paleRatio < 0.52 || paperRef.spread > 44) continue;

        /* verify real NMS edge coverage along all 4 sides */
        const sideCov = this.measureQuadEdgeSupport(quad as CardCorners, loThresh);
        if (sideCov.strongSides < 3 || sideCov.minSide < 0.22 || sideCov.mean < 0.42) continue;

        const uniformity = Math.max(0, 1 - paperRef.spread / 45);
        const brightBonus = Math.min(1, paperRef.luma / 220);
        const cx = (quad[0].x + quad[1].x + quad[2].x + quad[3].x) / 4;
        const cy = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) / 4;
        const centerBonus = 1 - Math.hypot((cx - px) / w, (cy - py) / h);
        const preScore = sideCov.mean * 0.40 + paperRef.paleRatio * 0.24 + uniformity * 0.18 + brightBonus * 0.08 + centerBonus * 0.10;
        candidates.push({ corners: quad as CardCorners, preScore, paperRef });
      }
    }

    if (candidates.length === 0) return null;
    candidates.sort((a, b) => b.preScore - a.preScore);

    let best: { result: DetectionResult; score: number } | null = null;
    let tested = 0;
    for (const cand of candidates) {
      if (tested >= 10) break;
      const refined = this.refineEdgesAgnostic(cand.corners, cand.paperRef, false, false);
      if (!refined) continue;
      const oriented = this.orient(refined.corners, focal, px, py, previous);
      if (!oriented) continue;
      const pose = solveCardPose(oriented, focal, px, py, lockedAspect);
      if (!pose || pose.aspect < MIN_ASPECT || pose.aspect > MAX_ASPECT || pose.reprojError > 7.5) continue;

      const lightInfo = this.samplePaperInterior(oriented);
      if (!lightInfo || lightInfo.paleRatio < 0.5 || lightInfo.spread > 45) continue;

      tested++;
      const score = this.scoreFinalCandidate(oriented, pose, refined.edgeScore, lightInfo, px, py, previous);
      const anchors = makeLockedAnchors(oriented, refined.edgeScore);
      const result: DetectionResult = {
        corners: oriented,
        anchors,
        pose,
        mode: "detected",
        confidence: Math.min(1, refined.edgeScore),
        light: { r: lightInfo.r / 255, g: lightInfo.g / 255, b: lightInfo.b / 255, luma: lightInfo.luma / 255 },
      };
      if (!best || score > best.score) best = { result, score };
    }
    return best;
  }

  /** Measures fraction of each side backed by real gradient edges aligned with that side's normal. */
  private measureQuadEdgeSupport(quad: CardCorners, thresh: number): { mean: number; minSide: number; strongSides: number } {
    const { w, h, nms, gradX, gradY } = this;
    let sum = 0;
    let minSide = 1;
    let strongSides = 0;

    for (let s = 0; s < 4; s++) {
      const a = quad[s], b = quad[(s + 1) % 4];
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      const nx = -(b.y - a.y) / len, ny = (b.x - a.x) / len;
      const steps = 16;
      let hits = 0;
      for (let k = 0; k < steps; k++) {
        const t = 0.08 + (0.84 * (k + 0.5)) / steps;
        const sx = a.x + (b.x - a.x) * t;
        const sy = a.y + (b.y - a.y) * t;
        let found = false;
        for (let d = -2; d <= 2; d++) {
          const ix = Math.round(sx + nx * d), iy = Math.round(sy + ny * d);
          if (ix < 1 || iy < 1 || ix >= w - 1 || iy >= h - 1) continue;
          const idx = iy * w + ix;
          if (nms[idx] >= thresh) {
            const gl = Math.hypot(gradX[idx], gradY[idx]) || 1;
            if (Math.abs((gradX[idx] * nx + gradY[idx] * ny) / gl) > 0.78) {
              found = true;
              break;
            }
          }
        }
        if (found) hits++;
      }
      const cov = hits / steps;
      sum += cov;
      if (cov < minSide) minSide = cov;
      if (cov >= 0.42) strongSides++;
    }
    return { mean: sum / 4, minSide, strongSides };
  }

  /* ---------- Stage 3: bright-patch fallback (for dark backgrounds or heavy motion blur) ---------- */

  private detectByPaperPatch(
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    lockedAspect: number | null,
  ): { result: DetectionResult; score: number } | null {
    const { w, h, gray, pale, patch, paper, rowMax } = this;
    patch.fill(0);

    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let m = 0;
        const x1 = x + NEIGHBOURHOOD < w ? x + NEIGHBOURHOOD : w - 1;
        for (let k = x - NEIGHBOURHOOD > 0 ? x - NEIGHBOURHOOD : 0; k <= x1; k++) {
          if (gray[row + k] > m) m = gray[row + k];
        }
        rowMax[row + x] = m;
      }
    }
    for (let y = 0; y < h; y++) {
      const y0 = y - NEIGHBOURHOOD > 0 ? y - NEIGHBOURHOOD : 0;
      const y1 = y + NEIGHBOURHOOD < h ? y + NEIGHBOURHOOD : h - 1;
      for (let x = 0; x < w; x++) {
        let m = 0;
        for (let k = y0; k <= y1; k++) if (rowMax[k * w + x] > m) m = rowMax[k * w + x];
        const i = y * w + x;
        paper[i] = pale[i] === 1 && gray[i] >= m * PAPER_MATCH ? 1 : 0;
      }
    }

    const seedIndices: number[] = [];
    if (previous) {
      const cx = (previous[0].x + previous[1].x + previous[2].x + previous[3].x) / 4;
      const cy = (previous[0].y + previous[1].y + previous[2].y + previous[3].y) / 4;
      const pts: Point[] = [{ x: cx, y: cy }];
      for (const c of previous) pts.push({ x: (cx + c.x) * 0.5, y: (cy + c.y) * 0.5 });
      for (const p of pts) {
        const sx = Math.round(p.x), sy = Math.round(p.y);
        if (sx >= 1 && sx < w - 1 && sy >= 1 && sy < h - 1) seedIndices.push(sy * w + sx);
      }
    }
    for (const [fx, fy] of SEEDS) {
      seedIndices.push(Math.round(fy * (h - 1)) * w + Math.round(fx * (w - 1)));
    }

    let id = 0;
    let best: { result: DetectionResult; score: number } | null = null;
    let checked = 0;

    for (const seed of seedIndices) {
      if (patch[seed] !== 0 || paper[seed] === 0 || gray[seed] < 55) continue;
      if (++id > 250) break;
      const grown = this.grow(seed, id);
      if (!grown) continue;
      const oriented = this.orient(grown.corners, focal, px, py, previous);
      if (!oriented) continue;
      const pose = solveCardPose(oriented, focal, px, py, lockedAspect);
      if (!pose || pose.aspect < MIN_ASPECT || pose.aspect > MAX_ASPECT) continue;

      const lightInfo = this.samplePaperInterior(oriented);
      if (!lightInfo || lightInfo.paleRatio < 0.48) continue;

      const score = this.scoreFinalCandidate(oriented, pose, grown.edgeScore, lightInfo, px, py, previous) * 0.92 + grown.fill * 0.08;
      const result: DetectionResult = {
        corners: oriented,
        anchors: makeLockedAnchors(oriented, grown.edgeScore),
        pose,
        mode: "detected",
        confidence: Math.min(1, grown.edgeScore),
        light: { r: lightInfo.r / 255, g: lightInfo.g / 255, b: lightInfo.b / 255, luma: lightInfo.luma / 255 },
      };
      if (!best || score > best.score) best = { result, score };
      if (++checked >= 4) break;
    }
    return best;
  }

  private scoreFinalCandidate(
    corners: CardCorners,
    pose: CardPose,
    edgeScore: number,
    light: PaperStats,
    px: number,
    py: number,
    previous: CardCorners | null,
  ): number {
    const { w, h } = this;
    const cx = (corners[0].x + corners[1].x + corners[2].x + corners[3].x) / 4;
    const cy = (corners[0].y + corners[1].y + corners[2].y + corners[3].y) / 4;
    const aspectFit = 1 - Math.min(1, Math.abs(pose.aspect - 0.71) / 0.3);
    const uniformity = Math.max(0, 1 - light.spread / 45);
    const reprojFit = Math.max(0, 1 - pose.reprojError / 8);
    let proximity = 1 - Math.hypot((cx - px) / w, (cy - py) / h);
    if (previous) {
      const prevDist =
        (Math.hypot(corners[0].x - previous[0].x, corners[0].y - previous[0].y) +
          Math.hypot(corners[1].x - previous[1].x, corners[1].y - previous[1].y) +
          Math.hypot(corners[2].x - previous[2].x, corners[2].y - previous[2].y) +
          Math.hypot(corners[3].x - previous[3].x, corners[3].y - previous[3].y)) /
        (4 * Math.hypot(w, h));
      proximity = Math.max(0, 1 - prevDist * 3.5) * 1.4;
    }
    return edgeScore * 0.34 + light.paleRatio * 0.18 + uniformity * 0.14 + aspectFit * 0.12 + reprojFit * 0.08 + proximity * 0.14;
  }

  private grow(seed: number, id: number): { corners: CardCorners; edgeScore: number; fill: number } | null {
    const { w, h, gray, paper, patch, stack } = this;
    const sx = seed % w, sy = (seed - sx) / w;
    let level = 0;
    for (let y = Math.max(0, sy - 3); y <= Math.min(h - 1, sy + 3); y++) {
      for (let x = Math.max(0, sx - 3); x <= Math.min(w - 1, sx + 3); x++) {
        const v = gray[y * w + x];
        if (v > level) level = v;
      }
    }
    const floor = level * PAPER_FLOOR;

    let top = 0, area = 0, edge = false;
    let minX = w, maxX = 0, minY = h, maxY = 0;
    stack[top++] = seed;
    patch[seed] = id;
    while (top > 0) {
      const i = stack[--top];
      const x = i % w, y = (i - x) / w;
      area++;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1) { edge = true; continue; }
      let j = i - 1;
      if (patch[j] === 0 && paper[j] === 1 && gray[j] >= floor) { patch[j] = id; stack[top++] = j; }
      j = i + 1;
      if (patch[j] === 0 && paper[j] === 1 && gray[j] >= floor) { patch[j] = id; stack[top++] = j; }
      j = i - w;
      if (patch[j] === 0 && paper[j] === 1 && gray[j] >= floor) { patch[j] = id; stack[top++] = j; }
      j = i + w;
      if (patch[j] === 0 && paper[j] === 1 && gray[j] >= floor) { patch[j] = id; stack[top++] = j; }
    }
    const frame = w * h;
    if (area < frame * MIN_AREA_FRACTION || area > frame * MAX_AREA_FRACTION) return null;

    const outline: Point[] = [];
    for (let y = minY; y <= maxY; y++) {
      const row = y * w;
      for (let x = minX; x <= maxX; x++) {
        const i = row + x;
        if (
          patch[i] === id &&
          (patch[i - 1] !== id || patch[i + 1] !== id || patch[i - w] !== id || patch[i + w] !== id)
        ) {
          outline.push({ x, y });
        }
      }
    }
    const hull = convexHull(outline);
    if (hull.length < 4) return null;
    const hullArea = polygonArea(hull);
    const fill = area / Math.max(1, hullArea);
    if (fill < 0.72) return null;

    const rough = fourSides(hull, hullArea, edge ? { w, h } : null);
    if (!rough) return null;

    const paperRef = this.samplePaperInterior(rough as CardCorners) ?? {
      r: level, g: level, b: level, luma: level, paleRatio: 1, spread: 10,
    };
    const refined = this.refineEdgesAgnostic(rough as CardCorners, paperRef, false, false);
    if (!refined) return null;
    const { corners, edgeScore } = refined;

    const found = polygonArea(corners);
    if (found < hullArea * 0.82 || found > hullArea * (edge ? 1.9 : 1.35)) return null;
    for (const c of corners) {
      if (c.x < -w * 0.35 || c.y < -h * 0.35 || c.x > w * 1.35 || c.y > h * 1.35) return null;
    }
    return { corners, edgeScore, fill };
  }

  private orient(
    clockwise: Point[],
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
  ): CardCorners | null {
    const turned = (k: number): CardCorners => [
      clockwise[k % 4],
      clockwise[(k + 1) % 4],
      clockwise[(k + 2) % 4],
      clockwise[(k + 3) % 4],
    ];
    if (previous) {
      let best: CardCorners = turned(0);
      let bestCost = Infinity;
      for (let k = 0; k < 4; k++) {
        const c = turned(k);
        let cost = 0;
        for (let i = 0; i < 4; i++) cost += Math.hypot(c[i].x - previous[i].x, c[i].y - previous[i].y);
        if (cost < bestCost) { bestCost = cost; best = c; }
      }
      return best;
    }
    const first = solveCardPose(turned(0), focal, px, py, null);
    if (!first) return null;
    const k = first.aspect > 1 ? 1 : 0;
    const a = turned(k), b = turned(k + 2);
    return a[0].y + a[1].y <= b[0].y + b[1].y ? a : b;
  }

  /* ---------- 4-Corner Anchor Patch Templates (ZNCC) ---------- */

  private captureAnchorTemplates(corners: CardCorners, reset: boolean) {
    const { w, h } = this;
    for (let i = 0; i < 4; i++) {
      const cx = Math.round(corners[i].x), cy = Math.round(corners[i].y);
      if (cx < PATCH_RAD + 1 || cy < PATCH_RAD + 1 || cx >= w - PATCH_RAD - 1 || cy >= h - PATCH_RAD - 1) {
        if (reset) this.anchorTemplates[i] = null;
        continue;
      }
      const patch = this.extractNormalizedPatch(cx, cy);
      if (!patch) continue;
      const existing = this.anchorTemplates[i];
      if (reset || !existing) {
        this.anchorTemplates[i] = patch;
      } else {
        /* blend slowly so anchor templates stay fresh under gradual tilt/lighting changes */
        let norm2 = 0;
        for (let k = 0; k < PATCH_SIZE; k++) {
          existing[k] = existing[k] * 0.78 + patch[k] * 0.22;
          norm2 += existing[k] * existing[k];
        }
        const inv = norm2 > 1e-6 ? 1 / Math.sqrt(norm2) : 0;
        for (let k = 0; k < PATCH_SIZE; k++) existing[k] *= inv;
      }
    }
  }

  private extractNormalizedPatch(cx: number, cy: number): Float32Array | null {
    const { w, gray } = this;
    const buf = new Float32Array(PATCH_SIZE);
    let mean = 0;
    let idx = 0;
    for (let dy = -PATCH_RAD; dy <= PATCH_RAD; dy++) {
      const row = (cy + dy) * w;
      for (let dx = -PATCH_RAD; dx <= PATCH_RAD; dx++) {
        const v = gray[row + cx + dx];
        buf[idx++] = v;
        mean += v;
      }
    }
    mean /= PATCH_SIZE;
    let varSum = 0;
    for (let k = 0; k < PATCH_SIZE; k++) {
      buf[k] -= mean;
      varSum += buf[k] * buf[k];
    }
    if (varSum < 160) return null; /* flat patch with no corner contrast */
    const inv = 1 / Math.sqrt(varSum);
    for (let k = 0; k < PATCH_SIZE; k++) buf[k] *= inv;
    return buf;
  }

  private matchCornerTemplate(
    center: Point,
    tmpl: Float32Array,
    radius: number,
  ): { pt: Point; score: number } | null {
    const { w, h, gray } = this;
    const bx = Math.round(center.x), by = Math.round(center.y);
    if (bx < PATCH_RAD + radius || by < PATCH_RAD + radius || bx >= w - PATCH_RAD - radius || by >= h - PATCH_RAD - radius) {
      return null;
    }

    const evalAt = (cx: number, cy: number): number => {
      let sum = 0, sum2 = 0, dot = 0, k = 0;
      for (let dy = -PATCH_RAD; dy <= PATCH_RAD; dy++) {
        const row = (cy + dy) * w;
        for (let dx = -PATCH_RAD; dx <= PATCH_RAD; dx++) {
          const v = gray[row + cx + dx];
          sum += v;
          sum2 += v * v;
          dot += v * tmpl[k++];
        }
      }
      const varSum = sum2 - (sum * sum) / PATCH_SIZE;
      if (varSum < 140) return -1;
      return dot / Math.sqrt(varSum);
    };

    /* coarse 2px grid then fine ±1px refinement */
    let bestX = bx, bestY = by, bestScore = -1;
    for (let dy = -radius; dy <= radius; dy += 2) {
      for (let dx = -radius; dx <= radius; dx += 2) {
        const s = evalAt(bx + dx, by + dy);
        if (s > bestScore) { bestScore = s; bestX = bx + dx; bestY = by + dy; }
      }
    }
    const cx0 = bestX, cy0 = bestY;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const s = evalAt(cx0 + dx, cy0 + dy);
        if (s > bestScore) { bestScore = s; bestX = cx0 + dx; bestY = cy0 + dy; }
      }
    }
    return { pt: { x: bestX, y: bestY }, score: bestScore };
  }

  /* ---------- Interior paper sampling ---------- */

  private samplePaperInterior(corners: CardCorners): PaperStats | null {
    const { w, h, rgba, gray, pale } = this;
    const samples: { r: number; g: number; b: number; luma: number }[] = [];
    let paleHits = 0;
    let total = 0;

    for (let gy = 0; gy < 5; gy++) {
      const v = 0.16 + gy * 0.17;
      for (let gx = 0; gx < 5; gx++) {
        const u = 0.16 + gx * 0.17;
        const topX = corners[0].x + (corners[1].x - corners[0].x) * u;
        const topY = corners[0].y + (corners[1].y - corners[0].y) * u;
        const botX = corners[3].x + (corners[2].x - corners[3].x) * u;
        const botY = corners[3].y + (corners[2].y - corners[3].y) * u;
        const x = Math.round(topX + (botX - topX) * v);
        const y = Math.round(topY + (botY - topY) * v);
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        total++;
        const idx = y * w + x;
        if (pale[idx] === 1) paleHits++;
        const p = idx * 4;
        samples.push({ r: rgba[p], g: rgba[p + 1], b: rgba[p + 2], luma: gray[idx] });
      }
    }
    if (total < 6 || samples.length < 6) return null;
    samples.sort((a, b) => a.luma - b.luma);
    const lo = Math.floor(samples.length * 0.5);
    const hi = Math.max(lo + 1, Math.floor(samples.length * 0.92));
    let sr = 0, sg = 0, sb = 0, sl = 0;
    for (let i = lo; i < hi; i++) {
      sr += samples[i].r;
      sg += samples[i].g;
      sb += samples[i].b;
      sl += samples[i].luma;
    }
    const count = hi - lo;
    const meanL = sl / count;
    /* spread of interior samples (low for clean paper, high for patterned cloth or cluttered scenes) */
    const spread = samples[hi - 1].luma - samples[Math.floor(samples.length * 0.22)].luma;
    return {
      r: sr / count,
      g: sg / count,
      b: sb / count,
      luma: meanL,
      paleRatio: paleHits / total,
      spread,
    };
  }

  /* ---------- Bidirectional background-agnostic edge refiner + 3-of-4 reconstruction ---------- */

  private refineEdgesAgnostic(
    corners: CardCorners,
    paperRef: PaperStats,
    wideSearch: boolean,
    allowThreeOfFour: boolean,
  ): { corners: CardCorners; anchors: CardAnchors; edgeScore: number; missingSide: number } | null {
    const cx = (corners[0].x + corners[1].x + corners[2].x + corners[3].x) / 4;
    const cy = (corners[0].y + corners[1].y + corners[2].y + corners[3].y) / 4;
    const lines: (Line | null)[] = [null, null, null, null];
    const sideScores = [0, 0, 0, 0];

    const minEdge = Math.max(7.5, paperRef.luma * 0.045);
    const paperMinLuma = paperRef.luma * 0.46;

    for (let s = 0; s < 4; s++) {
      const a = corners[s], b = corners[(s + 1) % 4];
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      if (len < 12) continue;

      let nx = -(b.y - a.y) / len, ny = (b.x - a.x) / len;
      if ((cx - a.x) * nx + (cy - a.y) * ny < 0) { nx = -nx; ny = -ny; }

      const samples = Math.max(16, Math.min(54, Math.round(len / 3.2)));
      const radius = wideSearch ? Math.max(10, Math.min(22, Math.round(len * 0.13))) : 7;
      const pts: WeightedPoint[] = [];

      for (let k = 0; k < samples; k++) {
        const t = 0.06 + (0.88 * (k + 0.5)) / samples;
        const px = a.x + (b.x - a.x) * t;
        const py = a.y + (b.y - a.y) * t;

        let bestD = 0;
        let bestScore = 0;
        let prevG = 0;
        let bestPrevG = 0;
        let bestNextG = 0;
        let captureNext = false;

        for (let d = -radius; d <= radius; d++) {
          const g = this.edgeResponseAgnostic(px + nx * d, py + ny * d, nx, ny, paperRef, paperMinLuma);
          if (captureNext) { bestNextG = g; captureNext = false; }
          const prior = wideSearch ? 1 - 0.22 * (Math.abs(d) / (radius + 1)) : 1 - 0.12 * (Math.abs(d) / (radius + 1));
          const weighted = g * prior;
          if (weighted > bestScore) {
            bestScore = weighted;
            bestD = d;
            bestPrevG = prevG;
            bestNextG = g;
            captureNext = true;
          }
          prevG = g;
        }

        if (bestScore < minEdge) continue;

        const gCenter = this.edgeResponseAgnostic(px + nx * bestD, py + ny * bestD, nx, ny, paperRef, paperMinLuma);
        const denom = bestPrevG - 2 * gCenter + bestNextG;
        let offset = 0;
        if (denom < -1e-3) offset = Math.max(-0.5, Math.min(0.5, (0.5 * (bestPrevG - bestNextG)) / denom));
        pts.push({ x: px + nx * (bestD + offset), y: py + ny * (bestD + offset), w: bestScore });
      }

      const minPts = Math.max(6, Math.floor(samples * (wideSearch ? 0.26 : 0.30)));
      if (pts.length < minPts) continue;
      const fitted = fitLineRobust(pts, minPts);
      if (!fitted) continue;
      lines[s] = fitted.line;
      sideScores[s] = fitted.inlierRatio;
    }

    let missingSide = -1;
    let missingCount = 0;
    for (let s = 0; s < 4; s++) {
      if (!lines[s]) { missingSide = s; missingCount++; }
    }
    if (missingCount > 1 || (missingCount === 1 && !allowThreeOfFour)) return null;

    /* 3-of-4 reconstruction: imagine the missing side from the 2 locked opposite corners + 2 adjacent rays */
    if (missingCount === 1) {
      const m = missingSide;
      const prevLine = lines[(m + 3) % 4]!;
      const oppLine = lines[(m + 2) % 4]!;
      const nextLine = lines[(m + 1) % 4]!;
      const oppAIdx = (m + 3) % 4;
      const oppBIdx = (m + 2) % 4;
      const lockedOppA = intersect(oppLine, prevLine);
      const lockedOppB = intersect(nextLine, oppLine);
      if (!lockedOppA || !lockedOppB) return null;

      const prevOppLen = Math.hypot(corners[oppBIdx].x - corners[oppAIdx].x, corners[oppBIdx].y - corners[oppAIdx].y) || 1;
      const newOppLen = Math.hypot(lockedOppB.x - lockedOppA.x, lockedOppB.y - lockedOppA.y);
      const zoom = newOppLen / prevOppLen;

      const stepAlong = (origin: Point, fromPrev: Point, toPrev: Point, line: Line): Point => {
        const dist = Math.hypot(toPrev.x - fromPrev.x, toPrev.y - fromPrev.y) * zoom;
        /* unit tangent along `line` oriented from fromPrev toward toPrev */
        let tx = -line.ny, ty = line.nx;
        if (tx * (toPrev.x - fromPrev.x) + ty * (toPrev.y - fromPrev.y) < 0) { tx = -tx; ty = -ty; }
        return { x: origin.x + tx * dist, y: origin.y + ty * dist };
      };

      const cA = stepAlong(lockedOppA, corners[oppAIdx], corners[m], prevLine);
      const cB = stepAlong(lockedOppB, corners[oppBIdx], corners[(m + 1) % 4], nextLine);
      lines[m] = fitLine([cA, cB]);
      sideScores[m] = 0.55;
    }

    const out: Point[] = [];
    for (let s = 0; s < 4; s++) {
      const p = intersect(lines[(s + 3) % 4]!, lines[s]!);
      if (!p) return null;
      out.push(p);
    }
    if (!isConvex(out)) return null;

    let twice = 0;
    for (let i = 0; i < 4; i++) twice += out[i].x * out[(i + 1) % 4].y - out[(i + 1) % 4].x * out[i].y;
    if (twice < 0) out.reverse();

    const sideLen = (i: number) => Math.hypot(out[(i + 1) % 4].x - out[i].x, out[(i + 1) % 4].y - out[i].y);
    if (
      sideLen(0) / sideLen(2) > 3.2 ||
      sideLen(2) / sideLen(0) > 3.2 ||
      sideLen(1) / sideLen(3) > 3.2 ||
      sideLen(3) / sideLen(1) > 3.2
    ) {
      return null;
    }

    const anchors = out.map((pt, i) => {
      const imagined = missingSide !== -1 && (i === missingSide || i === (missingSide + 1) % 4);
      const conf = (sideScores[(i + 3) % 4] + sideScores[i]) * 0.5;
      return { x: pt.x, y: pt.y, confidence: conf, status: imagined ? "imagined" : "locked" } as CornerAnchor;
    }) as CardAnchors;

    const edgeScore = (sideScores[0] + sideScores[1] + sideScores[2] + sideScores[3]) * 0.25;
    return { corners: out as CardCorners, anchors, edgeScore, missingSide };
  }

  /**
   * Background-agnostic edge response along inward normal (nx, ny).
   * Requires (+3*n) to match the card's paper colour, then scores the strongest of:
   * 1. Bidirectional luminance step (works on BOTH darker and brighter backgrounds!)
   * 2. Colour/chroma transition (works on wood, beige, skin, and pastel tables of equal brightness!)
   * 3. Hairline contact-shadow crease valley at d = 0 (works on pure white-on-white surfaces!)
   */
  private edgeResponseAgnostic(
    x: number,
    y: number,
    nx: number,
    ny: number,
    paperRef: PaperStats,
    paperMinLuma: number,
  ): number {
    const ix = x + nx * 3, iy = y + ny * 3;
    const ox = x - nx * 3, oy = y - ny * 3;
    const { w, h, rgba, gray } = this;
    if (ix < 1 || iy < 1 || ix >= w - 2 || iy >= h - 2 || ox < 1 || oy < 1 || ox >= w - 2 || oy >= h - 2) return 0;

    /* interior point (+3*n) must look like the card's white paper */
    const inIdx = (iy | 0) * w + (ix | 0);
    const inLuma = gray[inIdx];
    if (inLuma < paperMinLuma) return 0;

    const inP = inIdx * 4;
    const ir = rgba[inP], ig = rgba[inP + 1], ib = rgba[inP + 2];
    const paperErr = (Math.abs(ir - paperRef.r) + Math.abs(ig - paperRef.g) + Math.abs(ib - paperRef.b)) / 3;
    if (paperErr > 60) return 0;
    const paperWeight = 1 - paperErr / 92;

    const outIdx = (oy | 0) * w + (ox | 0);
    const outLuma = gray[outIdx];
    const outP = outIdx * 4;
    const or = rgba[outP], og = rgba[outP + 1], ob = rgba[outP + 2];

    /* 1 & 2. Bidirectional luminance + colour step (tight ±1px peak localization) */
    const macroLuma = Math.abs(inLuma - outLuma);
    const macroColor = (Math.abs(ir - or) + Math.abs(ig - og) + Math.abs(ib - ob)) / 3;
    const localIn = this.sampleGray(x + nx, y + ny);
    const localOut = this.sampleGray(x - nx, y - ny);
    const localLuma = Math.abs(localIn - localOut);
    const localColor = this.sampleColorDiff(x + nx, y + ny, x - nx, y - ny);

    const stepSignal =
      (localLuma * 0.72 + macroLuma * 0.28) * 0.92 +
      (localColor * 0.65 + macroColor * 0.35) * 0.68;

    /* 3. White-on-white hairline edge crease / contact shadow valley right at (x, y) */
    const centerLuma = this.sampleGray(x, y);
    const nearIn = this.sampleGray(x + nx * 2.5, y + ny * 2.5);
    const nearOut = this.sampleGray(x - nx * 2.5, y - ny * 2.5);
    const valley = Math.min(nearIn, nearOut) - centerLuma;
    const valleySignal = valley > 4.5 ? valley * 1.85 : 0;

    /* reject faint ripples inside flat paper (must have genuine contrast OR a sharp edge valley) */
    if (macroLuma < 10 && macroColor < 11 && valley < 5.5) return 0;

    return Math.max(stepSignal, valleySignal) * paperWeight;
  }

  private sampleGray(x: number, y: number): number {
    const { w, h, gray } = this;
    if (x < 0 || y < 0 || x > w - 1.001 || y > h - 1.001) return 0;
    const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * w + x0;
    return (gray[i] * (1 - fx) + gray[i + 1] * fx) * (1 - fy) + (gray[i + w] * (1 - fx) + gray[i + w + 1] * fx) * fy;
  }

  private sampleColorDiff(ax: number, ay: number, bx: number, by: number): number {
    const { w, h, rgba } = this;
    if (ax < 0 || ay < 0 || ax >= w - 1 || ay >= h - 1 || bx < 0 || by < 0 || bx >= w - 1 || by >= h - 1) return 0;
    const pa = ((ay | 0) * w + (ax | 0)) * 4;
    const pb = ((by | 0) * w + (bx | 0)) * 4;
    return (Math.abs(rgba[pa] - rgba[pb]) + Math.abs(rgba[pa + 1] - rgba[pb + 1]) + Math.abs(rgba[pa + 2] - rgba[pb + 2])) / 3;
  }
}

/* ---------- line segment building & collinear merging ---------- */

type PaperStats = { r: number; g: number; b: number; luma: number; paleRatio: number; spread: number };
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
    /* weight length by edge strength so crisp card edges outrank faint wood-grain or texture ripples */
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
        if (Math.abs(dot) < 0.98) continue; /* within ~11° */
        const perpA = Math.abs(cur.line.nx * other.mx + cur.line.ny * other.my - cur.line.d);
        const perpB = Math.abs(other.line.nx * cur.mx + other.line.ny * cur.my - other.line.d);
        if (perpA > 4.2 || perpB > 4.2) continue;

        /* check along-line gap */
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

function makeLockedAnchors(corners: CardCorners, confidence: number): CardAnchors {
  return [
    { x: corners[0].x, y: corners[0].y, confidence, status: "locked" },
    { x: corners[1].x, y: corners[1].y, confidence, status: "locked" },
    { x: corners[2].x, y: corners[2].y, confidence, status: "locked" },
    { x: corners[3].x, y: corners[3].y, confidence, status: "locked" },
  ];
}

/* ---------- robust line fitting (deterministic RANSAC + weighted PCA) ---------- */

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
      if (len < 6) continue;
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

/* ---------- polygon geometry helpers ---------- */

function convexHull(points: Point[]): Point[] {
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
  return lower.concat(upper);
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

function fourSides(hull: Point[], hullArea: number, frame: { w: number; h: number } | null): Point[] | null {
  const poly = hull.slice();
  const tri = (i: number) => {
    const a = poly[(i + poly.length - 1) % poly.length], b = poly[i], c = poly[(i + 1) % poly.length];
    return Math.abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)) / 2;
  };
  while (poly.length > 4) {
    let least = 0, leastArea = Infinity;
    for (let i = 0; i < poly.length; i++) {
      const a = tri(i);
      if (a < leastArea) { leastArea = a; least = i; }
    }
    if (leastArea > hullArea * 0.004) break;
    poly.splice(least, 1);
  }
  if (poly.length < 4 || poly.length > 10) return null;

  const onBorder = (p: Point, q: Point) =>
    frame !== null &&
    ((p.x < 2 && q.x < 2) || (p.y < 2 && q.y < 2) || (p.x > frame.w - 3 && q.x > frame.w - 3) || (p.y > frame.h - 3 && q.y > frame.h - 3));
  const sides = poly
    .map((p, i) => {
      const q = poly[(i + 1) % poly.length];
      return { i, len: Math.hypot(q.x - p.x, q.y - p.y), line: fitLine([p, q]), border: onBorder(p, q) };
    })
    .filter((side) => !side.border);
  if (sides.length < 4) return null;
  const longest = sides.slice().sort((a, b) => b.len - a.len).slice(0, 4).sort((a, b) => a.i - b.i);
  if (longest.some((side) => side.len < 10)) return null;
  const corners: Point[] = [];
  for (let s = 0; s < 4; s++) {
    const p = intersect(longest[(s + 3) % 4].line, longest[s].line);
    if (!p) return null;
    corners.push(p);
  }
  if (!isConvex(corners)) return null;
  let twice = 0;
  for (let i = 0; i < 4; i++) twice += corners[i].x * corners[(i + 1) % 4].y - corners[(i + 1) % 4].x * corners[i].y;
  if (twice < 0) corners.reverse();
  const len = (i: number) => Math.hypot(corners[(i + 1) % 4].x - corners[i].x, corners[(i + 1) % 4].y - corners[i].y);
  if (len(0) / len(2) > 3.2 || len(2) / len(0) > 3.2 || len(1) / len(3) > 3.2 || len(3) / len(1) > 3.2) return null;
  return corners;
}

/* ---------- homography + symmetric orthonormalization + 6-DoF Gauss-Newton PnP ---------- */

function homography(c: CardCorners): number[] | null {
  const src: [number, number][] = [[-0.5, 0.5], [0.5, 0.5], [0.5, -0.5], [-0.5, -0.5]];
  const m: number[][] = [];
  for (let i = 0; i < 4; i++) {
    const [u, v] = src[i];
    const { x, y } = c[i];
    m.push([u, v, 1, 0, 0, 0, -u * x, -v * x, x]);
    m.push([0, 0, 0, u, v, 1, -u * y, -v * y, y]);
  }
  for (let col = 0; col < 8; col++) {
    let pivot = col;
    for (let r = col + 1; r < 8; r++) if (Math.abs(m[r][col]) > Math.abs(m[pivot][col])) pivot = r;
    if (Math.abs(m[pivot][col]) < 1e-10) return null;
    [m[col], m[pivot]] = [m[pivot], m[col]];
    for (let r = 0; r < 8; r++) {
      if (r === col) continue;
      const k = m[r][col] / m[col][col];
      for (let j = col; j < 9; j++) m[r][j] -= k * m[col][j];
    }
  }
  const h = m.map((row, i) => row[8] / row[i]);
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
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

export function solveCardPose(
  corners: CardCorners,
  focal: number,
  px: number,
  py: number,
  lockedAspect: number | null = null,
): CardPose | null {
  const h = homography(corners);
  if (!h) return null;
  const col = (i: number): V3 => [(h[i] - px * h[6 + i]) / focal, (h[3 + i] - py * h[6 + i]) / focal, h[6 + i]];
  let g1 = col(0), g2 = col(1), g3 = col(2);
  if (g3[2] < 0) { g1 = neg(g1); g2 = neg(g2); g3 = neg(g3); }
  const width = Math.hypot(...g1), height = Math.hypot(...g2);
  if (!(width > 1e-9 && height > 1e-9)) return null;

  const rawAspect = height / width;
  const aspectForPnP = lockedAspect ?? rawAspect;

  const u = scale(g1, 1 / width);
  const v = scale(g2, 1 / height);
  let normal = normalise(cross(u, v));
  const mid = normalise(add(u, v));
  const diff = normalise(sub(u, v));
  let right = normalise(add(mid, diff));
  let up = normalise(cross(normal, right));
  normal = normalise(cross(right, up));

  const geoScale = Math.sqrt(width * (height / Math.max(0.2, aspectForPnP)));
  let t = scale(g3, 1 / geoScale);
  if (t[2] < 0.15) return null;

  const halfH = aspectForPnP * 0.5;
  const modelPts: [number, number][] = [
    [-0.5, halfH],
    [0.5, halfH],
    [0.5, -halfH],
    [-0.5, -halfH],
  ];

  const evalError = (rX: V3, rY: V3, pos: V3): number => {
    let err2 = 0;
    for (let i = 0; i < 4; i++) {
      const [X, Y] = modelPts[i];
      const cx = pos[0] + rX[0] * X + rY[0] * Y;
      const cy = pos[1] + rX[1] * X + rY[1] * Y;
      const cz = pos[2] + rX[2] * X + rY[2] * Y;
      if (cz <= 0.08) return Infinity;
      const dx = (focal * cx) / cz + px - corners[i].x;
      const dy = (focal * cy) / cz + py - corners[i].y;
      err2 += dx * dx + dy * dy;
    }
    return err2;
  };

  let curErr2 = evalError(right, up, t);
  let lambda = 1e-3;
  const jtj = new Float64Array(36);
  const jtr = new Float64Array(6);

  for (let iter = 0; iter < 6; iter++) {
    jtj.fill(0);
    jtr.fill(0);
    for (let i = 0; i < 4; i++) {
      const [X, Y] = modelPts[i];
      const qx = right[0] * X + up[0] * Y;
      const qy = right[1] * X + up[1] * Y;
      const qz = right[2] * X + up[2] * Y;
      const cx = qx + t[0], cy = qy + t[1], cz = qz + t[2];
      if (cz <= 0.08) break;
      const invZ = 1 / cz;
      const invZ2 = invZ * invZ;
      const rx = focal * cx * invZ + px - corners[i].x;
      const ry = focal * cy * invZ + py - corners[i].y;

      const fx = focal * invZ;
      const fxz = -focal * cx * invZ2;
      const fyz = -focal * cy * invZ2;

      const rowX = [fxz * qy, fx * qz - fxz * qx, -fx * qy, fx, 0, fxz];
      const rowY = [-fx * qz + fyz * qy, -fyz * qx, fx * qx, 0, fx, fyz];
      for (let a = 0; a < 6; a++) {
        jtr[a] += rowX[a] * rx + rowY[a] * ry;
        for (let b = a; b < 6; b++) {
          jtj[a * 6 + b] += rowX[a] * rowX[b] + rowY[a] * rowY[b];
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
    reprojError: Math.sqrt(curErr2 / 4),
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
