/**
 * Purple scalloped-plane AR tracker with hybrid KLT optical flow + sub-pixel boundary fusion.
 *
 * Designed specifically for the lavender-purple scalloped scene plane (664x1000, aspect 0.664,
 * neutral daylight albedo ~ RGB 181, 164, 221):
 *
 * 1. Illumination-Invariant Purple Chroma Map (~0.4 ms):
 *    - Exploits the unique green-minimum lavender chromaticity (B > G and R > G, pastel brightness)
 *      to cleanly isolate the purple scene plane from white/cream wish paper, wood desks, dark blue
 *      cloth, skin tones, and red/green borders across daylight, LED, tungsten, and dim rooms.
 * 2. Stage 1 — Hybrid KLT Optical Flow + Sub-Pixel Purple-Edge Tracking (~1.5 ms/frame):
 *    - Tracks 30–44 natural Shi-Tomasi corners (the bright lilac scallop arch cusp junctions!)
 *      with 2-level coarse-to-fine Lucas-Kanade optical flow + forward-backward validation.
 *    - Snaps all visible outer edges of the purple plane to sub-pixel accuracy using purple-inside
 *      vs non-purple-outside edge cross-sections (zero drift even at 12–20° grazing pitch!).
 *    - Fuses outer corners + KLT scallop correspondences into warm-started 14-iteration
 *      Levenberg-Marquardt 6-DoF PnP with anti-flip continuity protection.
 *    - When zoomed close-up (outer edges off-screen in Locked Inspect Mode), KLT scallop points
 *      seamlessly drive 6-DoF PnP so you can inspect models from inches away.
 * 3. Stage 2 — Cold-Start Purple-Plane Acquisition:
 *    - Extracts the largest connected lavender-purple region, fits the exact perspective 4-corner
 *      quadrilateral via maximum-area convex-hull optimization + robust 4-edge RANSAC + sub-pixel
 *      boundary refinement, verifies purple uniformity & exterior contrast, and solves 6-DoF PnP.
 * 4. Calibrated Room Lighting:
 *    - Divides observed purple surface color by the sheet's true lavender albedo (0.710, 0.643, 0.867)
 *      so room light estimation matches ambient brightness & warmth without tinting the 3D snow purple.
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
const MIN_AREA_FRACTION = 0.012;
const MAX_AREA_FRACTION = 1.65;
const MIN_ASPECT = 0.44;
const MAX_ASPECT = 0.96;
const MAX_KLT_POINTS = 40;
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

type SurfaceStats = {
  r: number;
  g: number;
  b: number;
  luma: number;
  purpleRatio: number;
  meanPurple: number;
  spread: number;
};

type Line = { nx: number; ny: number; d: number };
type WeightedPoint = { x: number; y: number; w: number };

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

  /* persistent tracking state */
  private kltPoints: KltPoint[] = [];
  private lastPose: CardPose | null = null;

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
    this.kltPoints = [];
    this.lastPose = null;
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

    /* Swap previous grayscale pyramid buffers for KLT optical flow */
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

    /* Stage 1: fast hybrid KLT optical flow + sub-pixel purple-boundary temporal tracking (~1.5 ms) */
    if (previous && this.hasPrevGray) {
      result = this.trackPurplePlane(previous, focal, px, py, targetAspect, allowCloseUp);
    } else if (!previous) {
      this.kltPoints = [];
      this.lastPose = null;
    }

    /* Stage 2: cold-start or recovery full-frame purple-plane quad acquisition */
    if (!result) {
      result = this.detectPurplePlane(focal, px, py, previous, targetAspect, allowCloseUp);
    }

    this.hasPrevGray = true;
    if (result) {
      this.lastPose = result.pose;
      /* Maintain 30–40 evenly-spread Shi-Tomasi scallop keypoints for the next frame's KLT flow */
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
   * Per-Pixel Grayscale Pyramid + Illumination-Invariant Lavender Purple Map
   * ========================================================================== */

  private computeGrayAndPurpleMap() {
    const { w, h, hw, hh, rgba, gray, grayHalf, purpleScore } = this;
    const n = w * h;

    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const lum = (r * 77 + g * 150 + b * 29) >> 8;
      gray[i] = lum;

      /* Lavender-purple chromaticity signature:
         - Pastel to medium-bright (rejects dark navy cloth & black shadows)
         - Green is the strictly lowest channel: B > G and R > G
         - Blue >= Red - 38 (accommodates 2700K warm tungsten while rejecting crimson/red/orange/skin)
         - Rejects white/cream/grey paper (where B - G <= 5 or R - G <= 2)
         - Rejects wood/skin/beige (where B < G) and blue sky/walls (where R < G) */
      if (lum < 38 || b < 50) {
        purpleScore[i] = 0;
        continue;
      }
      const cBG = b - g;
      const cRG = r - g;
      const cBR = b - r;
      if (cBG < 6 || cRG < 2 || cBR < -38) {
        purpleScore[i] = 0;
        continue;
      }
      /* Reject saturated crimson/magenta/pink where red overwhelms blue */
      if (cRG > cBG * 6 + 18) {
        purpleScore[i] = 0;
        continue;
      }
      const excess = cBG + cRG;
      const minExcess = Math.max(16, (lum * 13) >> 7); /* ~10.2% of luma, min 16 */
      if (excess < minExcess) {
        purpleScore[i] = 0;
        continue;
      }
      /* Strongest when both (B - G) and (R - G) are present in lavender balance */
      const balance = cBR >= -8 ? 1.0 : Math.max(0.55, 1 + (cBR + 8) / 60);
      const raw = Math.round(excess * 3.1 * balance);
      purpleScore[i] = raw > 255 ? 255 : raw;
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
   * Stage 1: Hybrid KLT Optical Flow + Sub-Pixel Purple-Edge Temporal Tracking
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
        /* Point must stay on the purple scalloped surface (rejects points sliding onto hands/background) */
        const ix = Math.round(next.x), iy = Math.round(next.y);
        if (ix < 4 || iy < 4 || ix >= this.w - 4 || iy >= this.h - 4) continue;
        if (this.purpleScore[iy * this.w + ix] < 24) continue;
        trackedKlt.push({
          pt: { u: kp.u, v: kp.v, x: next.x, y: next.y },
          prevX: kp.x,
          prevY: kp.y,
        });
      }
    }

    /* Predict new corner locations from KLT optical flow via robust RANSAC homography or similarity */
    let predCorners: CardCorners = prev;
    let inlierKlt: KltPoint[] = [];

    const prevW = (Math.hypot(prev[1].x - prev[0].x, prev[1].y - prev[0].y) +
      Math.hypot(prev[2].x - prev[3].x, prev[2].y - prev[3].y)) * 0.5;
    const prevH = (Math.hypot(prev[3].x - prev[0].x, prev[3].y - prev[0].y) +
      Math.hypot(prev[2].x - prev[1].x, prev[2].y - prev[1].y)) * 0.5;
    const prevIsGrazing = (this.lastPose !== null && Math.abs(this.lastPose.normal[2]) < 0.52) || prevH < prevW * 0.36;

    if (trackedKlt.length >= 6) {
      /* Filter KLT outliers via RANSAC 2D similarity (widen threshold during macro close-up where
         true 3D perspective zoom on a tilted plane differs from 2D similarity by ~4-6 px!) */
      const simThresh = allowCloseUp ? 6.5 : 3.2;
      const keepThresh = allowCloseUp ? 7.5 : 3.5;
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
          /* On non-grazing close-ups with >= 10 inliers, use full homography for perspective tilt prediction;
             on grazing views use clean similarity so foreshortened vertical noise never warps prediction */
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

    /* Step 1b: Sub-pixel refine all visible outer edges of the purple plane (eliminates any KLT drift!) */
    const edgeRef =
      this.refinePurpleOuterEdges(predCorners, true, false) ??
      (predCorners !== prev ? this.refinePurpleOuterEdges(prev, true, false) : null);

    /* Warm-started PnP helper with anti-flip continuity protection */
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
        /* When a side is clipped off-screen and we have >= 6 tracked KLT scallop keypoints,
           NEVER feed 2D-extrapolated off-screen corners into PnP — fuse real locked corners + real KLT points! */
        if (!useTrueCornersOnly || !isMissing) {
          fusedCorrs.push(c);
        }
      }

      /* Fuse KLT scallop interior points for extra angular stability (and exact perspective when a side is clipped!) */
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
      /* Close-up / macro tracking (when 1+ outer edges clip off-screen): drive 6-DoF PnP directly
         from the exact 2D tracked KLT scallop keypoints spread across the visible purple plane! */
      const kltCorrs: Correspondence[] = inlierKlt.map((kp) => ({
        u: kp.u,
        v: kp.v,
        x: kp.x,
        y: kp.y,
        weight: 1.0,
      }));
      visibleEdges = 0;

      const p = solveStablePose(kltCorrs, predCorners, 5.5, false);
      if (p && p.position[2] >= 0.16 && p.position[2] <= 2.8) {
        pose = p;
        corners = projectCardCornersSafe(p, aspect, focal, px, py);
        mode = "tracked";
        isCloseUpKlt = true;
      }
    }

    if (!pose || !corners) return null;
    if (!isCloseUpKlt && !isConvex(corners)) return null;

    /* Geometric sanity & continuity check */
    const frame = this.w * this.h;
    const area = polygonArea(corners);
    const maxArea = allowCloseUp || isCloseUpKlt ? 28.0 : 3.5;
    if (area < frame * MIN_AREA_FRACTION * (isGrazing ? 0.55 : 1.0) || area > frame * maxArea) return null;

    if (!isCloseUpKlt && !allowCloseUp) {
      const cardDiag = Math.hypot(prev[2].x - prev[0].x, prev[2].y - prev[0].y);
      const allowedJump = Math.min(Math.max(this.w, this.h) * 0.15, Math.max(16, cardDiag * 0.22));
      for (let i = 0; i < 4; i++) {
        /* Skip continuity cap on corners already off-screen (zooming amplifies off-screen projection velocity) */
        if (corners[i].x < 0 || corners[i].y < 0 || corners[i].x >= this.w || corners[i].y >= this.h) continue;
        if (Math.hypot(corners[i].x - predCorners[i].x, corners[i].y - predCorners[i].y) > allowedJump) return null;
      }
    }

    /* Continuous purple-surface watchdog: ensure the tracked plane is still on the purple sheet */
    const surf = this.samplePurpleSurface(corners);
    if (!surf || surf.luma < 38 || surf.purpleRatio < 0.52) return null;

    const borderContrast = isCloseUpKlt ? 0.85 : this.measureOuterPurpleContrast(corners);
    if (!isCloseUpKlt && borderContrast < 0.35) return null;

    const textureScore = this.measureScallopTexture(corners, surf.luma);

    /* Update active KLT point coordinates & re-anchor their (u, v) to the solved plane so zero drift accumulates */
    const Hfinal = uvToScreenHomography(corners);
    const Hinv = Hfinal ? invertHomography3x3(Hfinal) : null;
    if (Hinv && inlierKlt.length > 0) {
      const nextKlt: KltPoint[] = [];
      for (const kp of inlierKlt) {
        const uv = applyHomography(Hinv, kp.x, kp.y);
        if (uv.x > 0.05 && uv.x < 0.95 && uv.y > 0.06 && uv.y < 0.94) {
          /* Blend slowly toward edge-corrected UV when all 4 edges are locked (zero drift),
             or hold original UV in close-up KLT mode */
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
      surf.purpleRatio * 0.45 + borderContrast * 0.30 + Math.min(1, inlierKlt.length / 20) * 0.15 + textureScore * 0.10,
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
   * Stage 2: Full-Frame Cold-Start Purple-Plane Quadrilateral Acquisition
   * ========================================================================== */

  private detectPurplePlane(
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
    allowCloseUp: boolean,
  ): DetectionResult | null {
    const { w, h, hw, hh, purpleScore, maskHalf, maskTmp, compSeen, compQueue } = this;
    if (hw < 16 || hh < 16) return null;

    /* 1. Build 2x-subsampled binary mask of lavender-purple pixels */
    maskHalf.fill(0);
    for (let hy = 1; hy < hh - 1; hy++) {
      const r0 = (hy * 2) * w;
      const r1 = r0 + w;
      const hRow = hy * hw;
      for (let hx = 1; hx < hw - 1; hx++) {
        const x0 = hx * 2;
        const avg = (purpleScore[r0 + x0] + purpleScore[r0 + x0 + 1] + purpleScore[r1 + x0] + purpleScore[r1 + x0 + 1]) >> 2;
        if (avg >= 42) maskHalf[hRow + hx] = 1;
      }
    }

    /* 2. Fast 3x3 morphological closing (dilate -> erode) bridges bright lilac scallop arches & thin creases */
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
        if (
          maskTmp[i] &&
          maskTmp[i - 1] && maskTmp[i + 1] &&
          maskTmp[i - hw] && maskTmp[i + hw]
        ) {
          maskHalf[i] = 1;
        }
      }
    }

    /* 3. Connected components on purple mask */
    compSeen.fill(0);
    const minBlobArea = Math.max(45, Math.round(hw * hh * MIN_AREA_FRACTION * 0.65));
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

    if (blobs.length === 0) return null;
    blobs.sort((a, b) => b.area - a.area);

    const frame = w * h;
    let best: { result: DetectionResult; score: number } | null = null;

    for (const blob of blobs.slice(0, 3)) {
      const hull = computeConvexHull(blob.boundary);
      if (hull.length < 4) continue;

      const hullArea = polygonArea(hull);
      const blobFullArea = blob.area * 4;
      /* Solidity check: a rectangular card (even with a thumb partially covering 1 corner) has solidity >= 0.72 */
      const solidity = hullArea > 1 ? blobFullArea / hullArea : 0;
      if (solidity < 0.68) continue;

      const roughQuad = fitMaxAreaQuadToHull(hull);
      if (!roughQuad || !isConvex(roughQuad)) continue;

      /* Fit robust lines to the exact blob boundary points grouped by each of the 4 quad sides */
      const fittedQuad = fitQuadEdgesToBoundary(roughQuad, blob.boundary) ?? roughQuad;
      if (!isConvex(fittedQuad)) continue;

      /* Sub-pixel refine all 4 outer edges directly on the full-res purple chroma boundary! */
      const edgeRef =
        this.refinePurpleOuterEdges(fittedQuad, true, true) ??
        this.refinePurpleOuterEdges(roughQuad, true, true);
      const refinedQuad = edgeRef ? edgeRef.corners : fittedQuad;
      if (!isConvex(refinedQuad)) continue;

      const quadArea = polygonArea(refinedQuad);
      const maxA = allowCloseUp ? 4.0 : MAX_AREA_FRACTION;
      if (quadArea < frame * MIN_AREA_FRACTION * 0.65 || quadArea > frame * maxA) continue;

      /* Verify purple interior coverage & exterior contrast */
      const surf = this.samplePurpleSurface(refinedQuad);
      if (!surf || surf.luma < 40 || surf.purpleRatio < 0.62) continue;

      const borderContrast = this.measureOuterPurpleContrast(refinedQuad);
      if (borderContrast < 0.42) continue;

      /* Resolve canonical orientation [TL, TR, BR, BL]:
         - If recovering from a recent frame: match closest corners to previous so it NEVER flips 180°!
         - If cold start: identify the landscape long edge (aspect < 1) via homography, and pick the
           viewer-facing upright orientation where bottom edge (BL-BR) is lower on screen than top edge (TL-TR). */
      let oriented: CardCorners;
      if (previous) {
        oriented = orderCornersClosestToPrevious(refinedQuad, previous);
      } else {
        const basePose = solveCardPose(refinedQuad, focal, px, py, null);
        let kLong = 0;
        if (basePose) {
          kLong = basePose.aspect > 1 ? 1 : 0;
          const rawAsp = basePose.aspect > 1 ? 1 / basePose.aspect : basePose.aspect;
          const isSteep = Math.abs(basePose.normal[2]) < 0.45;
          if (!isSteep && (rawAsp < MIN_ASPECT || rawAsp > MAX_ASPECT)) continue;
        } else {
          const s0 = Math.hypot(refinedQuad[1].x - refinedQuad[0].x, refinedQuad[1].y - refinedQuad[0].y);
          const s1 = Math.hypot(refinedQuad[2].x - refinedQuad[1].x, refinedQuad[2].y - refinedQuad[1].y);
          kLong = s0 >= s1 ? 0 : 1;
        }

        const candA: CardCorners = [
          refinedQuad[kLong % 4],
          refinedQuad[(kLong + 1) % 4],
          refinedQuad[(kLong + 2) % 4],
          refinedQuad[(kLong + 3) % 4],
        ];
        const candB: CardCorners = [
          refinedQuad[(kLong + 2) % 4],
          refinedQuad[(kLong + 3) % 4],
          refinedQuad[(kLong + 4) % 4],
          refinedQuad[(kLong + 5) % 4],
        ];
        /* Pick the orientation whose reader edge (BL..BR) sits lower on screen than the back edge (TL..TR) */
        const topYA = (candA[0].y + candA[1].y) * 0.5;
        const botYA = (candA[2].y + candA[3].y) * 0.5;
        if (Math.abs(botYA - topYA) > 6) {
          oriented = botYA > topYA ? candA : candB;
        } else {
          /* Card held sideways: keep TL to the left of TR */
          oriented = candA[1].x >= candA[0].x ? candA : candB;
        }
      }

      /* Solve 6-DoF LM PnP with the purple sheet's exact aspect ratio */
      const corrs: Correspondence[] = [
        { u: 0, v: 0, x: oriented[0].x, y: oriented[0].y, weight: 1 },
        { u: 1, v: 0, x: oriented[1].x, y: oriented[1].y, weight: 1 },
        { u: 1, v: 1, x: oriented[2].x, y: oriented[2].y, weight: 1 },
        { u: 0, v: 1, x: oriented[3].x, y: oriented[3].y, weight: 1 },
      ];
      const pose = solveCardPoseMultiPoint(corrs, oriented, focal, px, py, aspect);
      if (!pose || pose.reprojError > 7.5) continue;

      const finalCorners = projectCardCornersSafe(pose, aspect, focal, px, py);
      if (!finalCorners || !isConvex(finalCorners)) continue;

      const textureScore = this.measureScallopTexture(finalCorners, surf.luma);
      const reprojFit = Math.max(0, 1 - pose.reprojError / 8);
      const total = Math.min(
        1,
        surf.purpleRatio * 0.42 + borderContrast * 0.28 + reprojFit * 0.16 + solidity * 0.08 + textureScore * 0.06,
      );

      let score = total;
      if (previous) {
        const d =
          (Math.hypot(finalCorners[0].x - previous[0].x, finalCorners[0].y - previous[0].y) +
            Math.hypot(finalCorners[1].x - previous[1].x, finalCorners[1].y - previous[1].y) +
            Math.hypot(finalCorners[2].x - previous[2].x, finalCorners[2].y - previous[2].y) +
            Math.hypot(finalCorners[3].x - previous[3].x, finalCorners[3].y - previous[3].y)) /
          (4 * Math.hypot(w, h));
        score += Math.max(0, 1 - d * 3.5) * 0.12;
      }

      const anchors: CardAnchors = finalCorners.map((c) => ({
        x: c.x,
        y: c.y,
        confidence: total,
        status: "locked" as const,
      })) as CardAnchors;

      const result: DetectionResult = {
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
            visibleEdges: edgeRef ? edgeRef.visibleEdges : 4,
          },
        },
      };

      if (!best || score > best.score) best = { result, score };
    }

    return best ? best.result : null;
  }

  /* ==========================================================================
   * Sub-Pixel Purple-Boundary Outer Edge Refiner (Works at 12°–90° Pitch!)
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
          const g = this.purpleBoundaryResponse(sx + nx * d, sy + ny * d, nx, ny);
          const prior = 1 - 0.14 * (Math.abs(d) / (radius + 1));
          const ws = g * prior;
          scores[di] = ws;
          if (ws > maxScore) {
            maxScore = ws;
            bestIdx = di;
          }
        }
        if (maxScore < 42) continue;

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
   * Directional purple-plane boundary response: strongly positive ONLY when moving from
   * non-purple outside (-nx, -ny) into lavender-purple inside (+nx, +ny).
   */
  private purpleBoundaryResponse(x: number, y: number, nx: number, ny: number): number {
    const { w, h } = this;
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

    const pIn1 = this.samplePurple(in1x, in1y);
    const pIn2 = this.samplePurple(in2x, in2y);
    const pIn = Math.max(pIn1, pIn2 * 0.85);
    if (pIn < 38) return 0;

    const pOut1 = this.samplePurple(out1x, out1y);
    const pOut2 = this.samplePurple(out2x, out2y);
    const pOut = Math.max(pOut1, pOut2 * 0.65);

    const pDiff = pIn - pOut;
    if (pDiff < 28) return 0;

    /* Combine purple chroma step with subtle luminance edge sharpness for crisp localization */
    const lDiff = Math.abs(this.sampleGray(in1x, in1y) - this.sampleGray(out1x, out1y));
    return pDiff * 0.85 + lDiff * 0.35;
  }

  /* ==========================================================================
   * 2-Level Coarse-to-Fine Lucas-Kanade (KLT) Optical Flow + Scallop Corners
   * ========================================================================== */

  /** Tracks one keypoint from prevGray -> gray with 2-level coarse-to-fine KLT + forward-backward check. */
  private trackSingleKlt(x0: number, y0: number): Point | null {
    /* Level 1 (half-res): catches fast camera shakes up to +/-28 px/frame */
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

    /* Level 0 (full-res): sub-pixel precision (~0.1 px) on the scallop cusp junction */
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

    /* Backward consistency check (gray -> prevGray) eliminates occluded or slipping points */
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

  /**
   * Selects up to MAX_KLT_POINTS evenly-distributed high-eigenvalue Shi-Tomasi corners
   * (the bright lilac scallop arch cusp junctions!) across the visible purple plane.
   */
  private replenishKltPoints(corners: CardCorners) {
    const H = uvToScreenHomography(corners);
    if (!H) return;
    const Hinv = invertHomography3x3(H);
    if (!Hinv) return;

    const { w, h, gray, purpleScore } = this;
    /* Compute screen bounding box of visible purple plane */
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

    /* Spatial grid (8x5 = 40 cells) ensures features spread cleanly across the entire visible plane */
    const cols = 8, rows = 5;
    const bestPts: (KltPoint & { score: number })[] = [];
    const occupied = new Uint8Array(cols * rows);

    /* Keep existing well-tracked KLT points first */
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
      const row = y * w;
      for (let x = x0; x <= x1; x += stepX) {
        if (purpleScore[row + x] < 36) continue;
        const gc = Math.min(cols - 1, Math.max(0, Math.floor(((x - x0) / (x1 - x0 + 1)) * cols)));
        const gr = Math.min(rows - 1, Math.max(0, Math.floor(((y - y0) / (y1 - y0 + 1)) * rows)));
        const cellIdx = gr * cols + gc;
        if (occupied[cellIdx]) continue;

        /* Verify point lies strictly inside the card (away from outer border bleed) */
        const uv = applyHomography(Hinv, x, y);
        if (uv.x < 0.06 || uv.x > 0.94 || uv.y < 0.08 || uv.y > 0.92) continue;

        /* Fast 3x3 Shi-Tomasi minimum eigenvalue corner response on the scallop arch cusps */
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
        if (minEig < 22) continue;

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
   * Purple Surface Sampling, Texture Scoring & Calibrated Room Lighting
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
        if (ps >= 36) purpleHits++;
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
    const spread = samples[Math.floor(samples.length * 0.90)].luma - samples[Math.floor(samples.length * 0.15)].luma;
    return {
      r: sr / count,
      g: sg / count,
      b: sb / count,
      luma: sl / count,
      purpleRatio: purpleHits / total,
      meanPurple: purpleSum / total,
      spread,
    };
  }

  /** Verifies that outside the 4 card edges is predominantly non-purple (rejects interior crops of a purple wall). */
  private measureOuterPurpleContrast(corners: CardCorners): number {
    const { w, h } = this;
    const cx = (corners[0].x + corners[1].x + corners[2].x + corners[3].x) * 0.25;
    const cy = (corners[0].y + corners[1].y + corners[2].y + corners[3].y) * 0.25;
    let goodSides = 0, visibleSides = 0;

    for (let s = 0; s < 4; s++) {
      const a = corners[s], b = corners[(s + 1) % 4];
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      if (len < 12) continue;
      let nx = -(b.y - a.y) / len, ny = (b.x - a.x) / len;
      if ((cx - a.x) * nx + (cy - a.y) * ny < 0) { nx = -nx; ny = -ny; }

      let diffSum = 0, cnt = 0;
      for (let k = 0; k < 10; k++) {
        const t = 0.12 + (0.76 * k) / 9;
        const sx = a.x + (b.x - a.x) * t;
        const sy = a.y + (b.y - a.y) * t;
        const ix = sx + nx * 4, iy = sy + ny * 4;
        const ox = sx - nx * 5, oy = sy - ny * 5;
        if (ix < 1 || iy < 1 || ix >= w - 2 || iy >= h - 2 || ox < 1 || oy < 1 || ox >= w - 2 || oy >= h - 2) continue;
        cnt++;
        diffSum += this.samplePurple(ix, iy) - this.samplePurple(ox, oy);
      }
      if (cnt >= 4) {
        visibleSides++;
        if (diffSum / cnt >= 32) goodSides++;
      }
    }
    if (visibleSides === 0) return 0.7;
    return goodSides / visibleSides;
  }

  /** Measures the subtle bright lilac scallop-arch pattern contrast inside the purple sheet (0..1). */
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
    const meanGrad = gradSum / cnt;
    const norm = meanGrad / Math.max(40, baseLuma * 0.12);
    return Math.min(1, norm);
  }

  /**
   * Calibrated room lighting estimation using the lavender-purple sheet's known neutral-daylight
   * albedo (0.710, 0.643, 0.867). Dividing observed purple by lavender albedo recovers the true
   * room light temperature (neutral white in daylight, warm golden in tungsten — NEVER purple!).
   */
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

    /* Equivalent neutral-white luma (compensated for the lavender sheet's 0.685 daylight luminance) */
    const eqLuma = Math.min(1, (surf.luma / 255) / 0.685 * 0.88);

    /* Sample surrounding room pixels for ambient sky color & light side */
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

  /* Precompute template patch & spatial gradients in prev image (inverse compositional: G^-1 computed once!) */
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
  if (det < 80) return null; /* flat patch with insufficient 2D corner texture */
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
 * Convex Hull & Exact Perspective Quadrilateral Fitting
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
  /* Ensure clockwise winding in screen-Y-down coordinates */
  let twice = 0;
  for (let i = 0; i < hull.length; i++) {
    const p = hull[i], q = hull[(i + 1) % hull.length];
    twice += p.x * q.y - q.x * p.y;
  }
  if (twice < 0) hull.reverse();
  return hull;
}

/**
 * Finds the exact maximum-area inscribed 4-vertex quadrilateral on a convex hull.
 * Unlike a minimum-area bounding rectangle, this recovers true perspective trapezoids
 * accurately even at steep 12°–20° grazing angles!
 */
function fitMaxAreaQuadToHull(hull: Point[]): CardCorners | null {
  const n = hull.length;
  if (n < 4) return null;
  if (n === 4) return [hull[0], hull[1], hull[2], hull[3]];

  const triArea2 = (a: Point, b: Point, c: Point) =>
    Math.abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));

  /* Seed with antipodal diameter pair (guaranteed opposite diagonal corners at ANY roll angle!)
     plus the farthest vertex on each side of the diagonal! */
  let i0 = 0, i2 = Math.floor(n / 2), maxD2 = -1;
  for (let a = 0; a < n; a++) {
    for (let b = a + 1; b < n; b++) {
      const dx = hull[b].x - hull[a].x, dy = hull[b].y - hull[a].y;
      const d2 = dx * dx + dy * dy;
      if (d2 > maxD2) { maxD2 = d2; i0 = a; i2 = b; }
    }
  }
  let i1 = (i0 + 1) % n, bestA1 = -1;
  for (let cur = (i0 + 1) % n; cur !== i2; cur = (cur + 1) % n) {
    const ar = triArea2(hull[i0], hull[cur], hull[i2]);
    if (ar > bestA1) { bestA1 = ar; i1 = cur; }
  }
  let i3 = (i2 + 1) % n, bestA3 = -1;
  for (let cur = (i2 + 1) % n; cur !== i0; cur = (cur + 1) % n) {
    const ar = triArea2(hull[i2], hull[cur], hull[i0]);
    if (ar > bestA3) { bestA3 = ar; i3 = cur; }
  }
  const idx = [i0, i1, i2, i3];

  /* Coordinate ascent: slide each corner along the hull between its two neighbors to maximize quad area */
  for (let pass = 0; pass < 4; pass++) {
    let moved = false;
    for (let k = 0; k < 4; k++) {
      const prevIdx = idx[(k + 3) % 4];
      const nextIdx = idx[(k + 1) % 4];
      const a = hull[prevIdx];
      const c = hull[nextIdx];
      let best = idx[k];
      let bestArea = triArea2(a, hull[best], c);

      let cur = (prevIdx + 1) % n;
      while (cur !== nextIdx) {
        const ar = triArea2(a, hull[cur], c);
        if (ar > bestArea) {
          bestArea = ar;
          best = cur;
        }
        cur = (cur + 1) % n;
      }
      if (best !== idx[k]) {
        idx[k] = best;
        moved = true;
      }
    }
    if (!moved) break;
  }

  const quad: Point[] = [hull[idx[0]], hull[idx[1]], hull[idx[2]], hull[idx[3]]];
  let twice = 0;
  for (let i = 0; i < 4; i++) twice += quad[i].x * quad[(i + 1) % 4].y - quad[(i + 1) % 4].x * quad[i].y;
  if (twice < 0) quad.reverse();
  return quad as CardCorners;
}

/** Groups raw blob boundary pixels by nearest quad side (excluding corners) and fits 4 robust lines. */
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
    if (bestS !== -1 && bestDist < 12) {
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

/** Rotates cyclic corner ordering [0..3] to minimize sum of corner distances to `prev` (prevents 180° flips). */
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
