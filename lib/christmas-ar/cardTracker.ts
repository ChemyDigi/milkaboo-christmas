/**
 * Design-aware card plane tracker for the folded Milka Boo Christmas card.
 *
 * The card folds in half into an L-shape:
 * - Upright half: ruled lines for writing a wish + circular red "Merry Christmas" postmark stamp.
 * - Flat scene half (target plane): central QR code + caption text underneath + 4 thin dark
 *   L-shaped corner brackets ("little 4 arrows") + 3-sided red-and-green candy-cane border
 *   (Left, Right, Bottom; NO stripes along the Top fold crease).
 *
 * Tracking architecture:
 * 1. Temporal Design-Anchor Tracking (frame-to-frame, ~1 ms):
 *    - Tracks 5 interior ZNCC patch templates (4 corner L-brackets + QR center) immune to
 *      background parallax.
 *    - Sub-pixel refines all visible L-brackets via oriented perpendicular dark-ridge line
 *      intersection + refines the QR code center/finders.
 *    - Solves 6-DoF Levenberg-Marquardt PnP directly over all locked interior fiducials
 *      (up to 4 L-brackets + 3 QR finders = 7 correspondences) using the exact physical card
 *      aspect ratio, keeping the plane locked even when the top fold crease has zero contrast
 *      or 1–2 corners clip off-screen.
 * 2. Direct QR + 4-Bracket Acquisition (primary detector):
 *    - Adaptive-threshold ISO 1:1:3:1:1 QR finder pattern scanner + quiet-zone dark-cluster
 *      fallback finds the QR code on the scene half and resolves exact 0°/90°/180°/270°
 *      orientation without ambiguity.
 *    - Projects from the QR code out to the 4 L-brackets, locks onto them to sub-pixel accuracy,
 *      verifies the full scene-plane design signature, and solves 6-DoF PnP.
 * 3. Design-Verified Edge-Quad Fallback:
 *    - Multi-channel Sobel + line-segment quad detector (updated for the red/green striped border)
 *      tests both landscape orientations against the full scene-plane verifier (QR + 4 L-brackets +
 *      caption-below-QR asymmetry + 3-sided candy-cane border + negative rejection of the red
 *      postmark stamp and ruled writing lines).
 *
 * Pure pixel-buffer arithmetic: no DOM, no three.js.
 */

import { CARD_DESIGN, uvToCardXY } from "./cardDesign";

export type Point = { x: number; y: number };

/** The scene half's outer corners in reading order: TL (fold left), TR (fold right), BR (reader right), BL (reader left). */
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
  /** Combined 0..1 score that this plane is the true QR + 4-bracket scene half */
  total: number;
  qrScore: number;
  bracketScore: number;
  captionScore: number;
  borderScore: number;
  lockedBrackets: number;
  stampPenalty: number;
};

export type TrackedFiducials = {
  /** The 4 printed L-bracket corners in search-frame pixels */
  brackets: CardAnchors;
  /** Projected or directly detected QR outer corners [TL, TR, BR, BL] */
  qrCorners: CardCorners;
  /** Directly detected QR finder centers [TL, TR, BL], if locked this frame */
  qrFinders: [Point, Point, Point] | null;
  verification: DesignVerification;
};

export type CardPose = {
  /** card centre in camera space (x right, y down, z forward), in card widths */
  position: [number, number, number];
  /** unit vectors along the card's top edge (to its right), up towards the fold crease, and out of its face */
  right: [number, number, number];
  up: [number, number, number];
  normal: [number, number, number];
  /** the card's height divided by its width, as measured from the raw homography in this frame */
  aspect: number;
  /** RMS reprojection error in search-frame pixels */
  reprojError: number;
};

export type CardLightSample = {
  /** observed card paper RGB (0..1) */
  r: number;
  g: number;
  b: number;
  luma: number;
  /** calibrated room illuminant color (observed paper divided by true card albedo, max=1) */
  illumR: number;
  illumG: number;
  illumB: number;
  /** surrounding room ambient RGB sampled outside the card (0..1) */
  roomR: number;
  roomG: number;
  roomB: number;
  roomLuma: number;
  /** estimated dominant light direction on the card plane: x in [-1, 1] (left..right), y in [-1, 1] (front..back) */
  lightDirX: number;
  lightDirY: number;
  /** 0 = soft diffuse room, 1 = crisp directional light (window/lamp) */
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
const MIN_AREA_FRACTION = 0.015;
const MAX_AREA_FRACTION = 1.45; /* allow zoomed-in card where outer corners extend slightly past frame */
const MIN_ASPECT = 0.50;
const MAX_ASPECT = 0.86;
const PATCH_RAD = 5; /* 11x11 interior fiducial template (4 L-brackets + QR center) */
const PATCH_SIZE = (PATCH_RAD * 2 + 1) * (PATCH_RAD * 2 + 1);
const MAX_IMAGINED_STREAK = 14;

type Correspondence = {
  u: number;
  v: number;
  x: number;
  y: number;
  weight: number;
};

type QrFinder = {
  x: number;
  y: number;
  modX: number;
  modY: number;
  count: number;
};

type QrDetection = {
  corners: CardCorners;
  finders: [Point, Point, Point] | null;
  confidence: number;
  refined?: boolean;
};

type BracketLock = {
  x: number;
  y: number;
  confidence: number;
  locked: boolean;
};

type PaperStats = {
  r: number;
  g: number;
  b: number;
  luma: number;
  paleRatio: number;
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
  private rgba: Uint8ClampedArray = new Uint8ClampedArray(0);
  private gray = new Uint8Array(0);
  private smoothL = new Uint8Array(0);
  private c1 = new Int16Array(0); /* R - G */
  private c2 = new Int16Array(0); /* B - G */
  private smoothC1 = new Int16Array(0);
  private smoothC2 = new Int16Array(0);
  private pale = new Uint8Array(0);
  private integral = new Int32Array(0);
  private darkMask = new Uint8Array(0);
  private gradMag = new Float32Array(0);
  private gradX = new Float32Array(0);
  private gradY = new Float32Array(0);
  private nms = new Float32Array(0);
  private visited = new Uint8Array(0);
  private stack = new Int32Array(0);

  /* 5 persistent interior fiducial templates: 4 L-brackets [0..3] + QR center [4] */
  private fiducialTemplates: (Float32Array | null)[] = [null, null, null, null, null];
  private lastPose: CardPose | null = null;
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
    this.integral = new Int32Array((w + 1) * (h + 1));
    this.darkMask = new Uint8Array(n);
    this.gradMag = new Float32Array(n);
    this.gradX = new Float32Array(n);
    this.gradY = new Float32Array(n);
    this.nms = new Float32Array(n);
    this.visited = new Uint8Array(n);
    this.stack = new Int32Array(n);
    this.fiducialTemplates = [null, null, null, null, null];
  }

  /**
   * Finds or tracks the Milka Boo card's scene plane (the QR + text + 4-bracket half).
   * When `allowCloseUp` is true (e.g. Locked Inspect mode), also allows tracking directly from
   * an enlarged close-up QR code when the user moves so close that the 4 outer L-brackets leave the frame.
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
    const { gray, c1, c2, pale } = this;
    const n = w * h;
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
      gray[i] = (r * 77 + g * 150 + b * 29) >> 8;
      c1[i] = r - g;
      c2[i] = b - g;
      const hi = r > g ? (r > b ? r : b) : g > b ? g : b;
      const lo = r < g ? (r < b ? r : b) : g < b ? g : b;
      pale[i] = (hi - lo) * 100 < hi * 46 + 2200 ? 1 : 0;
    }

    const px = (w - 1) / 2;
    const py = (h - 1) / 2;
    const targetAspect = lockedAspect ?? DESIGN_ASPECT;

    /* Stage 1: fast interior-fiducial temporal tracking (skips integral table & Sobel -> ~1ms/frame!) */
    if (previous) {
      const tracked = this.trackWithDesignAnchors(previous, focal, px, py, targetAspect, allowCloseUp);
      if (tracked) {
        this.lastPose = tracked.pose;
        return tracked;
      }
    } else {
      this.fiducialTemplates = [null, null, null, null, null];
      this.lastPose = null;
      this.imaginedStreak = 0;
    }

    /* Lazy summed-area table: only built when Stage 1 misses and Stage 2 acquisition is needed */
    this.buildIntegralImage();

    /* Stage 2: direct QR finder / oriented QR-cluster + 4 L-bracket acquisition (primary detector) */
    this.buildAdaptiveDarkMask();
    const byQr = this.detectByQrAndBrackets(focal, px, py, previous, targetAspect, allowCloseUp);
    if (byQr && byQr.score >= 0.48) {
      this.imaginedStreak = 0;
      this.lastPose = byQr.result.pose;
      this.captureFiducialTemplates(byQr.result.corners, true);
      return byQr.result;
    }

    /* Stage 3: design-verified edge-quad detector (handles blurry/steep frames where QR finders miss) */
    this.computeGradients();
    const byEdges = this.detectByDesignVerifiedEdges(focal, px, py, previous, targetAspect);

    let best = byQr;
    if (byEdges && (!best || byEdges.score > best.score)) best = byEdges;

    if (best) {
      this.imaginedStreak = 0;
      this.lastPose = best.result.pose;
      this.captureFiducialTemplates(best.result.corners, true);
      return best.result;
    }
    return null;
  }

  /* ==========================================================================
   * Stage 1: Fast Temporal Design-Anchor Tracking (4 L-Brackets + QR)
   * ========================================================================== */

  private trackWithDesignAnchors(
    prev: CardCorners,
    focal: number,
    px: number,
    py: number,
    aspect: number,
    allowCloseUp = false,
  ): DetectionResult | null {
    const Hprev = uvToScreenHomography(prev);
    if (!Hprev) return null;

    /* Step 1a: ZNCC motion prediction on the 5 interior fiducials (4 L-brackets + QR center).
       Uses 2D similarity (translation + rotation + zoom) when >= 2 fiducials match so fast orbiting
       or zooming stays locked inside Stage 1 without ever stuttering into Stage 2! */
    const predTargets: { u: number; v: number; prevPt: Point }[] = [
      ...CARD_DESIGN.brackets.map((b) => ({ u: b.u, v: b.v, prevPt: applyHomography(Hprev, b.u, b.v) })),
      { u: CARD_DESIGN.qr.centerU, v: CARD_DESIGN.qr.centerV, prevPt: applyHomography(Hprev, CARD_DESIGN.qr.centerU, CARD_DESIGN.qr.centerV) },
    ];

    const matchedPairs: { from: Point; to: Point }[] = [];
    const cardDiag = Math.hypot(prev[2].x - prev[0].x, prev[2].y - prev[0].y);
    const searchRad = Math.max(12, Math.min(28, Math.round(cardDiag * 0.062)));

    for (let i = 0; i < 5; i++) {
      const tmpl = this.fiducialTemplates[i];
      if (!tmpl) continue;
      const hit = this.matchTemplate(predTargets[i].prevPt, tmpl, searchRad);
      if (hit && hit.score > 0.58) {
        matchedPairs.push({ from: predTargets[i].prevPt, to: hit.pt });
      }
    }

    let predCorners: CardCorners = prev;
    const prevIsGrazing = this.lastPose !== null && Math.abs(this.lastPose.normal[2]) < 0.50;
    if (matchedPairs.length >= 3 && !prevIsGrazing) {
      const sim = fitSimilarity2D(matchedPairs);
      if (sim) {
        predCorners = prev.map((c) => applySimilarity2D(sim, c)) as CardCorners;
      } else {
        const dxs = matchedPairs.map((m) => m.to.x - m.from.x).sort((a, b) => a - b);
        const dys = matchedPairs.map((m) => m.to.y - m.from.y).sort((a, b) => a - b);
        const mdx = dxs[dxs.length >> 1];
        const mdy = dys[dys.length >> 1];
        predCorners = prev.map((c) => ({ x: c.x + mdx, y: c.y + mdy })) as CardCorners;
      }
    } else if (matchedPairs.length >= 2) {
      const dxs = matchedPairs.map((m) => m.to.x - m.from.x).sort((a, b) => a - b);
      const dys = matchedPairs.map((m) => m.to.y - m.from.y).sort((a, b) => a - b);
      const mdx = dxs[dxs.length >> 1];
      const mdy = dys[dys.length >> 1];
      predCorners = prev.map((c) => ({ x: c.x + mdx, y: c.y + mdy })) as CardCorners;
    } else if (matchedPairs.length === 1 && allowCloseUp) {
      const dx = matchedPairs[0].to.x - matchedPairs[0].from.x;
      const dy = matchedPairs[0].to.y - matchedPairs[0].from.y;
      predCorners = prev.map((c) => ({ x: c.x + dx, y: c.y + dy })) as CardCorners;
    }

    const Hpred = uvToScreenHomography(predCorners);
    if (!Hpred) return null;

    const paperRef = this.samplePaperInterior(predCorners) ?? this.samplePaperNearQr(Hpred);
    if (!paperRef || paperRef.luma < 45 || paperRef.paleRatio < 0.42) return null;

    /* Step 1b: sub-pixel refine all visible L-brackets; if 2-3 lock, do a quick 0.2ms second pass
       on the missing 1-2 brackets using the updated homography so orbiting stays 4/4 locked! */
    const bracketRadius = Math.max(10, Math.min(22, Math.round(cardDiag * 0.052)));
    const brackets = this.refineAllBrackets(Hpred, bracketRadius, paperRef.luma);
    let lockedBrackets = brackets.filter((b) => b.locked);

    /* Step 1c: refine QR code locally (gives interior correspondences + close-up tracking anchor) */
    const qrLocal = this.refineQrLocally(Hpred, paperRef.luma);

    if (lockedBrackets.length >= 2 && lockedBrackets.length < 4 && qrLocal) {
      const quickCorrs: Correspondence[] = [];
      for (let i = 0; i < 4; i++) {
        if (brackets[i].locked) {
          const sp = CARD_DESIGN.brackets[i];
          quickCorrs.push({ u: sp.u, v: sp.v, x: brackets[i].x, y: brackets[i].y, weight: 1.0 });
        }
      }
      const { u0, u1, v0, v1 } = CARD_DESIGN.qr;
      const qUv: [number, number][] = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
      for (let i = 0; i < 4; i++) quickCorrs.push({ u: qUv[i][0], v: qUv[i][1], x: qrLocal.corners[i].x, y: qrLocal.corners[i].y, weight: 0.55 });
      const Hretry = fitHomographyFromCorrespondences(quickCorrs);
      if (Hretry) {
        for (let i = 0; i < 4; i++) {
          if (brackets[i].locked) continue;
          const retry = this.refineSingleBracket(Hretry, CARD_DESIGN.brackets[i], Math.min(18, bracketRadius), paperRef.luma);
          if (retry.locked) brackets[i] = retry;
        }
        lockedBrackets = brackets.filter((b) => b.locked);
      }
    }

    /* Step 1d: assemble multi-fiducial 2D<->3D correspondences */
    const corrs: Correspondence[] = [];
    for (let i = 0; i < 4; i++) {
      if (brackets[i].locked) {
        const spec = CARD_DESIGN.brackets[i];
        corrs.push({ u: spec.u, v: spec.v, x: brackets[i].x, y: brackets[i].y, weight: 1.0 });
      }
    }
    if (qrLocal) {
      const { u0, u1, v0, v1 } = CARD_DESIGN.qr;
      const qUv: [number, number][] = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
      const qWeight = lockedBrackets.length >= 4 ? 0.28 : lockedBrackets.length === 3 ? 0.55 : lockedBrackets.length === 2 ? 0.85 : 1.0;
      for (let i = 0; i < 4; i++) {
        corrs.push({ u: qUv[i][0], v: qUv[i][1], x: qrLocal.corners[i].x, y: qrLocal.corners[i].y, weight: qWeight });
      }
    }

    const qrDiag = qrLocal ? Math.hypot(qrLocal.corners[2].x - qrLocal.corners[0].x, qrLocal.corners[2].y - qrLocal.corners[0].y) : 0;
    const isCloseUpQr = Boolean(qrLocal && qrLocal.refined && lockedBrackets.length < 2 && (allowCloseUp || qrDiag >= 52) && qrDiag >= 36);

    /* Detect low grazing angle (e.g. 12-34 deg pitch looking across the card like an eye-level diorama):
       on portrait phones the vertical card span shrinks to ~45-100px, where the 4 outer edges
       (3 striped borders + fold crease) have 50x longer baseline than squashed 4px bracket arms
       and PnP MUST be warm-started to avoid coplanar Necker-cube mirror flips. */
    const predW = (Math.hypot(predCorners[1].x - predCorners[0].x, predCorners[1].y - predCorners[0].y) +
      Math.hypot(predCorners[2].x - predCorners[3].x, predCorners[2].y - predCorners[3].y)) * 0.5;
    const predH = (Math.hypot(predCorners[3].x - predCorners[0].x, predCorners[3].y - predCorners[0].y) +
      Math.hypot(predCorners[2].x - predCorners[1].x, predCorners[2].y - predCorners[1].y)) * 0.5;
    const isGrazing = (this.lastPose !== null && Math.abs(this.lastPose.normal[2]) < 0.58) || predH < predW * 0.38;

    /* Helper: solve PnP warm-started from lastPose to prevent grazing-angle Necker-cube mirror flips */
    const solveStablePose = (cList: Correspondence[], initC: CardCorners, maxErr: number, preferFresh = false): CardPose | null => {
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
      /* Anti-flip guard against lastPose */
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
        if (dot < 0.86 || posJump > 0.35) return null;
      }
      return chosen;
    };

    let corners: CardCorners | null = null;
    let pose: CardPose | null = null;
    let mode: "tracked" | "imagined" = "tracked";
    let usedGrazingEdges = false;

    if (lockedBrackets.length >= 4 && !isGrazing) {
      /* All 4 wide-baseline L-brackets locked on non-grazing view: exact multi-point 6-DoF PnP */
      const Hbr = fitHomographyFromCorrespondences(corrs);
      const initCorners = Hbr ? projectOuterCornersFromH(Hbr) : predCorners;
      if (initCorners && isConvex(initCorners)) {
        pose = solveStablePose(corrs, initCorners, 5.5, true);
        if (pose) corners = projectCardCornersSafe(pose, aspect, focal, px, py);
      }
    } else if (lockedBrackets.length >= 2 && corrs.length >= 4 && qrLocal && !isGrazing) {
      /* 2–3 L-brackets + QR corners on non-grazing view -> exact warm-started 6-DoF PnP */
      pose = solveStablePose(corrs, predCorners, 3.6, false);
      if (pose) {
        corners = projectCardCornersSafe(pose, aspect, focal, px, py);
        mode = lockedBrackets.length === 3 ? "tracked" : "imagined";
      }
    } else if (isCloseUpQr && qrLocal && corrs.length >= 4) {
      /* Close-up QR-only (or QR + 1 visible bracket): warm-start from lastPose so the plane normal stays rock-steady */
      const p = solveStablePose(corrs, predCorners, 5.5, false);
      if (p && p.position[2] >= 0.18 && p.position[2] <= 2.4) {
        pose = p;
        corners = projectCardCornersSafe(p, aspect, focal, px, py);
        mode = "tracked";
      }
    } else if (isGrazing || (this.imaginedStreak < MAX_IMAGINED_STREAK && !allowCloseUp)) {
      /* Grazing-angle fused tracker: lock the 4 sharp outer edges (3 striped borders + fold crease)
         and fuse them with any visible L-brackets + QR corners via warm-started 6-DoF PnP! */
      const edgeRef =
        this.refineCardOuterEdges(predCorners, paperRef, true, false) ??
        (predCorners !== prev ? this.refineCardOuterEdges(prev, paperRef, true, false) : null);
      if (edgeRef) {
        /* If outer edges refined cleanly, also give brackets a tight 0.2ms re-snap on the refined trapezoid */
        const Hedge = uvToScreenHomography(edgeRef.corners);
        if (Hedge && lockedBrackets.length < 4) {
          for (let i = 0; i < 4; i++) {
            if (brackets[i].locked) continue;
            const retry = this.refineSingleBracket(Hedge, CARD_DESIGN.brackets[i], 8, paperRef.luma);
            if (retry.locked) brackets[i] = retry;
          }
          lockedBrackets = brackets.filter((b) => b.locked);
        }

        const edgeOnlyCorrs: Correspondence[] = [];
        const fusedCorrs: Correspondence[] = [];
        const edgeWeight = edgeRef.missingSide === -1 ? 1.0 : 0.75;
        const outerUv: [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];
        for (let i = 0; i < 4; i++) {
          const isMissingCorner =
            edgeRef.missingSide !== -1 && (i === edgeRef.missingSide || i === (edgeRef.missingSide + 1) % 4);
          const c = {
            u: outerUv[i][0],
            v: outerUv[i][1],
            x: edgeRef.corners[i].x,
            y: edgeRef.corners[i].y,
            weight: isMissingCorner ? 0.30 : edgeWeight,
          };
          edgeOnlyCorrs.push(c);
          fusedCorrs.push(c);
        }
        /* include any cleanly locked L-brackets that agree closely with the outer-edge trapezoid */
        for (let i = 0; i < 4; i++) {
          if (brackets[i].locked) {
            const sp = CARD_DESIGN.brackets[i];
            const exp = Hedge ? applyHomography(Hedge, sp.u, sp.v) : null;
            if (!exp || Math.hypot(brackets[i].x - exp.x, brackets[i].y - exp.y) < 10) {
              fusedCorrs.push({ u: sp.u, v: sp.v, x: brackets[i].x, y: brackets[i].y, weight: 0.75 });
            }
          }
        }
        if (qrLocal && qrLocal.refined) {
          const { u0, u1, v0, v1 } = CARD_DESIGN.qr;
          const qUv: [number, number][] = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
          for (let i = 0; i < 4; i++) {
            fusedCorrs.push({ u: qUv[i][0], v: qUv[i][1], x: qrLocal.corners[i].x, y: qrLocal.corners[i].y, weight: 0.25 });
          }
        }
        const p =
          solveStablePose(fusedCorrs, edgeRef.corners, 6.0, false) ??
          solveStablePose(edgeOnlyCorrs, edgeRef.corners, 6.0, false);
        if (p) {
          pose = p;
          corners = projectCardCornersSafe(p, aspect, focal, px, py);
          usedGrazingEdges = true;
          /* When all 4 outer edges lock on a grazing view, treat as continuous tracked (no 14-frame cliff!) */
          mode = isGrazing && edgeRef.missingSide === -1 ? "tracked" : "imagined";
        }
      } else if (lockedBrackets.length >= 3 && corrs.length >= 4) {
        /* Fallback when outer edges are occluded on a grazing view but 3+ brackets still lock */
        const p = solveStablePose(corrs, predCorners, 5.0, false);
        if (p) {
          pose = p;
          corners = projectCardCornersSafe(p, aspect, focal, px, py);
          mode = "tracked";
        }
      }
    }

    if (!corners || !pose) return null;
    if (!isCloseUpQr && !isConvex(corners)) return null;

    /* geometric sanity & continuity check */
    const frame = this.w * this.h;
    const area = polygonArea(corners);
    const maxArea = allowCloseUp || isCloseUpQr ? 24.0 : 3.5;
    if (area < frame * MIN_AREA_FRACTION * (isGrazing ? 0.55 : 1.0) || area > frame * maxArea) return null;
    /* At grazing angles raw unconstrained homography aspect is noisy, while known-aspect PnP reprojError is exact */
    if (!isCloseUpQr && !isGrazing && (pose.aspect < MIN_ASPECT * 0.85 || pose.aspect > MAX_ASPECT * 1.15)) return null;

    if (!isCloseUpQr) {
      /* Tighter continuity guard when fewer than 3 brackets are locked so weak extrapolations never drift */
      const maxFrac = lockedBrackets.length >= 3 || usedGrazingEdges ? 0.20 : 0.095;
      const allowedJump = Math.min(Math.max(this.w, this.h) * 0.14, Math.max(14, cardDiag * maxFrac));
      for (let i = 0; i < 4; i++) {
        if (Math.hypot(corners[i].x - predCorners[i].x, corners[i].y - predCorners[i].y) > allowedJump) return null;
      }
    }

    /* continuous plane-lock watchdog: ensure we are still on the QR + 4-bracket + 3-sided-border scene plane */
    const verification = this.verifyScenePlane(corners, brackets, qrLocal);
    if (verification.stampPenalty > 0.45) return null;
    if (isCloseUpQr) {
      if (verification.qrScore < 0.42) return null;
    } else if (usedGrazingEdges && isGrazing) {
      /* At low grazing angles the 8px-tall QR blurs vertically, so verify via the 3-sided striped border + clean paper */
      if (verification.borderScore < 0.35 && verification.qrScore < 0.25 && verification.lockedBrackets < 2) return null;
    } else {
      if (verification.qrScore < 0.28 && verification.lockedBrackets < 3) return null;
      if (verification.total < 0.34) return null;
    }

    const postPaper = this.samplePaperInterior(corners) ?? paperRef;
    if (!postPaper || postPaper.luma < 44 || postPaper.paleRatio < 0.42) return null;

    if (mode === "imagined") {
      this.imaginedStreak++;
    } else {
      this.imaginedStreak = 0;
      if ((lockedBrackets.length >= 3 || isCloseUpQr) && pose.reprojError < 3.2) {
        this.captureFiducialTemplates(corners, false);
      }
    }

    const Hfinal = uvToScreenHomography(corners);
    const finalBrackets: CardAnchors = CARD_DESIGN.brackets.map((spec, i) => {
      const b = brackets[i];
      if (b.locked) return { x: b.x, y: b.y, confidence: b.confidence, status: "locked" as const };
      const proj = Hfinal ? applyHomography(Hfinal, spec.u, spec.v) : { x: b.x, y: b.y };
      return { x: proj.x, y: proj.y, confidence: 0.4, status: "imagined" as const };
    }) as CardAnchors;

    const outerAnchors: CardAnchors = corners.map((c, i) => ({
      x: c.x,
      y: c.y,
      confidence: finalBrackets[i].confidence,
      status: finalBrackets[i].status,
    })) as CardAnchors;

    const qrProj = qrLocal?.corners ?? (Hfinal ? projectQrFromH(Hfinal) : corners);

    return {
      corners,
      anchors: outerAnchors,
      pose,
      mode,
      confidence: Math.min(1, verification.total),
      light: this.estimateEnvironment(corners, postPaper),
      fiducials: {
        brackets: finalBrackets,
        qrCorners: qrProj,
        qrFinders: qrLocal?.finders ?? null,
        verification,
      },
    };
  }

  /* ==========================================================================
   * Stage 2: Direct QR Code + 4 L-Bracket Acquisition (Primary Detector)
   * ========================================================================== */

  private buildAdaptiveDarkMask() {
    const { w, h, gray, darkMask } = this;
    const rad = Math.max(8, Math.min(18, Math.round(Math.min(w, h) * 0.036)));
    for (let y = 0; y < h; y++) {
      const y0 = Math.max(0, y - rad);
      const y1 = Math.min(h - 1, y + rad);
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const x0 = Math.max(0, x - rad);
        const x1 = Math.min(w - 1, x + rad);
        const mean = this.boxMean(x0, y0, x1, y1);
        const g = gray[row + x];
        const thresh = mean - Math.max(12, mean * 0.14);
        darkMask[row + x] = g < thresh && g < 195 ? 1 : 0;
      }
    }
  }

  private detectByQrAndBrackets(
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
    allowCloseUp = false,
  ): { result: DetectionResult; score: number } | null {
    const qrCands: QrDetection[] = [];

    /* 2A: ISO 1:1:3:1:1 QR finder pattern triplets */
    const finders = this.scanQrFinderPatterns();
    if (finders.length >= 3) {
      const triplets = this.assembleQrTriplets(finders);
      for (const t of triplets) qrCands.push(t);
    }

    /* 2B: Fast morphological-closing oriented QR-cluster detector (handles tilted/far/soft QR codes) */
    const blobCands = this.scanQrClusters();
    for (const b of blobCands) qrCands.push(b);

    if (qrCands.length === 0) return null;

    let best: { result: DetectionResult; score: number } | null = null;
    const limit = Math.min(qrCands.length, 10);
    for (let idx = 0; idx < limit; idx++) {
      const qr = qrCands[idx];
      const built = this.expandQrToCardPlane(qr, focal, px, py, previous, aspect, allowCloseUp);
      if (built && (!best || built.score > best.score)) {
        best = built;
        /* Only early-exit when unambiguous ISO QR finders locked, or after checking all 4 rotations of the primary cluster */
        if (best.score >= 0.78 && (qr.finders !== null || idx >= 3)) break;
      }
    }
    return best;
  }

  /** Scans the adaptive dark mask for QR finder patterns (1:1:3:1:1 dark-light-dark-light-dark runs). */
  private scanQrFinderPatterns(): QrFinder[] {
    const { w, h, darkMask } = this;
    const raw: { x: number; y: number; modX: number; modY: number }[] = [];

    for (let y = 3; y < h - 3; y++) {
      const row = y * w;
      let state = 0; /* 0:B, 1:W, 2:B3, 3:W, 4:B */
      const counts = [0, 0, 0, 0, 0];

      for (let x = 0; x < w; x++) {
        const isDark = darkMask[row + x] === 1;
        if (isDark) {
          if ((state & 1) === 1) state++;
          if (state > 4) {
            counts[0] = counts[2];
            counts[1] = counts[3];
            counts[2] = counts[4];
            counts[3] = 0;
            counts[4] = 1;
            state = 4;
          } else {
            counts[state]++;
          }
        } else {
          if ((state & 1) === 0) {
            if (state === 4) {
              if (checkFinderRatio(counts)) {
                const totalX = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
                const cx = x - counts[4] - counts[3] - counts[2] * 0.5;
                const vCheck = this.crossCheckFinderVertical(Math.round(cx), y, counts[2], totalX);
                if (vCheck) {
                  const hCheck = this.crossCheckFinderHorizontal(Math.round(cx), Math.round(vCheck.cy), counts[2], totalX);
                  if (hCheck) {
                    /* verify achromatic dark ink at finder center (rejects red/green border or red stamp) */
                    const ci = Math.round(vCheck.cy) * w + Math.round(hCheck.cx);
                    if (Math.abs(this.c1[ci]) < 46 && Math.abs(this.c2[ci]) < 48) {
                      raw.push({ x: hCheck.cx, y: vCheck.cy, modX: hCheck.total / 7, modY: vCheck.total / 7 });
                    }
                  }
                }
              }
              counts[0] = counts[2];
              counts[1] = counts[3];
              counts[2] = counts[4];
              counts[3] = 1;
              counts[4] = 0;
              state = 3;
            } else {
              state++;
              counts[state] = 1;
            }
          } else {
            counts[state]++;
          }
        }
      }
    }

    if (raw.length === 0) return [];

    /* cluster hits into distinct finder centers */
    const clusters: QrFinder[] = [];
    for (const hit of raw) {
      let merged = false;
      for (const c of clusters) {
        const tol = Math.max(3.5, Math.max(c.modX, c.modY, hit.modX, hit.modY) * 2.8);
        if (Math.hypot(hit.x - c.x, hit.y - c.y) <= tol) {
          const n = c.count + 1;
          c.x = (c.x * c.count + hit.x) / n;
          c.y = (c.y * c.count + hit.y) / n;
          c.modX = (c.modX * c.count + hit.modX) / n;
          c.modY = (c.modY * c.count + hit.modY) / n;
          c.count = n;
          merged = true;
          break;
        }
      }
      if (!merged) {
        clusters.push({ x: hit.x, y: hit.y, modX: hit.modX, modY: hit.modY, count: 1 });
      }
    }

    /* sort strongest & most repeatedly hit finder centers first */
    clusters.sort((a, b) => b.count - a.count);
    return clusters.slice(0, 18);
  }

  private crossCheckFinderVertical(cx: number, startY: number, maxCenter: number, origTotal: number): { cy: number; total: number } | null {
    const { w, h, darkMask } = this;
    if (cx < 1 || cx >= w - 1) return null;
    const maxCount = Math.max(6, Math.ceil(maxCenter * 2.4));
    const c = [0, 0, 0, 0, 0];

    let y = startY;
    while (y >= 0 && darkMask[y * w + cx] === 1 && c[2] <= maxCount) { c[2]++; y--; }
    if (y < 0 || c[2] > maxCount) return null;
    while (y >= 0 && darkMask[y * w + cx] === 0 && c[1] <= maxCount) { c[1]++; y--; }
    if (y < 0 || c[1] === 0 || c[1] > maxCount) return null;
    while (y >= 0 && darkMask[y * w + cx] === 1 && c[0] <= maxCount) { c[0]++; y--; }
    if (c[0] === 0 || c[0] > maxCount) return null;

    y = startY + 1;
    while (y < h && darkMask[y * w + cx] === 1 && c[2] <= maxCount) { c[2]++; y++; }
    if (y >= h || c[2] > maxCount) return null;
    while (y < h && darkMask[y * w + cx] === 0 && c[3] <= maxCount) { c[3]++; y++; }
    if (y >= h || c[3] === 0 || c[3] > maxCount) return null;
    while (y < h && darkMask[y * w + cx] === 1 && c[4] <= maxCount) { c[4]++; y++; }
    if (c[4] === 0 || c[4] > maxCount) return null;

    const total = c[0] + c[1] + c[2] + c[3] + c[4];
    /* allow up to 2.5x vertical foreshortening under steep card tilt */
    if (total > origTotal * 2.5 || origTotal > total * 2.5) return null;
    if (!checkFinderRatio(c)) return null;
    const cy = y - c[4] - c[3] - c[2] * 0.5;
    return { cy, total };
  }

  private crossCheckFinderHorizontal(startX: number, cy: number, maxCenter: number, origTotal: number): { cx: number; total: number } | null {
    const { w, h, darkMask } = this;
    if (cy < 1 || cy >= h - 1) return null;
    const row = cy * w;
    const maxCount = Math.max(6, Math.ceil(maxCenter * 2.4));
    const c = [0, 0, 0, 0, 0];

    let x = startX;
    while (x >= 0 && darkMask[row + x] === 1 && c[2] <= maxCount) { c[2]++; x--; }
    if (x < 0 || c[2] > maxCount) return null;
    while (x >= 0 && darkMask[row + x] === 0 && c[1] <= maxCount) { c[1]++; x--; }
    if (x < 0 || c[1] === 0 || c[1] > maxCount) return null;
    while (x >= 0 && darkMask[row + x] === 1 && c[0] <= maxCount) { c[0]++; x--; }
    if (c[0] === 0 || c[0] > maxCount) return null;

    x = startX + 1;
    while (x < w && darkMask[row + x] === 1 && c[2] <= maxCount) { c[2]++; x++; }
    if (x >= w || c[2] > maxCount) return null;
    while (x < w && darkMask[row + x] === 0 && c[3] <= maxCount) { c[3]++; x++; }
    if (x >= w || c[3] === 0 || c[3] > maxCount) return null;
    while (x < w && darkMask[row + x] === 1 && c[4] <= maxCount) { c[4]++; x++; }
    if (c[4] === 0 || c[4] > maxCount) return null;

    const total = c[0] + c[1] + c[2] + c[3] + c[4];
    if (total > origTotal * 2.0 || origTotal > total * 2.0) return null;
    if (!checkFinderRatio(c)) return null;
    const cx = x - c[4] - c[3] - c[2] * 0.5;
    return { cx, total };
  }

  /** Assembles valid 3-finder QR triplets [F_TL, F_TR, F_BL] and refines outer QR corners. */
  private assembleQrTriplets(finders: QrFinder[]): QrDetection[] {
    const out: QrDetection[] = [];
    const n = Math.min(finders.length, 14);

    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        for (let k = j + 1; k < n; k++) {
          const pts = [finders[i], finders[j], finders[k]];
          const mods = pts.map((p) => (p.modX + p.modY) * 0.5);
          const minMod = Math.min(...mods);
          const maxMod = Math.max(...mods);
          if (maxMod > minMod * 2.2) continue;

          /* vertex opposite longest edge is F_TL */
          const d01 = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
          const d12 = Math.hypot(pts[2].x - pts[1].x, pts[2].y - pts[1].y);
          const d20 = Math.hypot(pts[0].x - pts[2].x, pts[0].y - pts[2].y);

          let fTL: QrFinder, fA: QrFinder, fB: QrFinder;
          if (d12 >= d01 && d12 >= d20) { fTL = pts[0]; fA = pts[1]; fB = pts[2]; }
          else if (d20 >= d01 && d20 >= d12) { fTL = pts[1]; fA = pts[2]; fB = pts[0]; }
          else { fTL = pts[2]; fA = pts[0]; fB = pts[1]; }

          let ux = fA.x - fTL.x, uy = fA.y - fTL.y;
          let vx = fB.x - fTL.x, vy = fB.y - fTL.y;
          /* ensure clockwise order (screen Y down): u = TL->TR, v = TL->BL => u x v > 0 */
          if (ux * vy - uy * vx < 0) {
            const tmp = fA; fA = fB; fB = tmp;
            const tx = ux; ux = vx; vx = tx;
            const ty = uy; uy = vy; vy = ty;
          }
          const fTR = fA;
          const fBL = fB;

          const uLen = Math.hypot(ux, uy);
          const vLen = Math.hypot(vx, vy);
          if (uLen < 10 || vLen < 10) continue;
          if (uLen > vLen * 2.5 || vLen > uLen * 2.5) continue;

          const cosA = (ux * vx + uy * vy) / (uLen * vLen);
          if (Math.abs(cosA) > 0.72) continue; /* perspective angle within ~44°..136° */

          /* directional module size along u and v (handles strong foreshortening accurately!) */
          const dirMod = (dx: number, dy: number, len: number, f1: QrFinder, f2: QrFinder) => {
            const ax = Math.abs(dx) / len, ay = Math.abs(dy) / len;
            const m1 = Math.hypot(ax * f1.modX, ay * f1.modY);
            const m2 = Math.hypot(ax * f2.modX, ay * f2.modY);
            return (m1 + m2) * 0.5;
          };
          const modU = dirMod(ux, uy, uLen, fTL, fTR);
          const modV = dirMod(vx, vy, vLen, fTL, fBL);
          const spanU = uLen / Math.max(0.5, modU);
          const spanV = vLen / Math.max(0.5, modV);
          /* ISO QR finder center spacing = N - 7 modules (Version 1: 14, Version 3: 22, Version 7: 38) */
          if (spanU < 11 || spanU > 44 || spanV < 11 || spanV > 44) continue;
          if (spanU > spanV * 1.45 || spanV > spanU * 1.45) continue;

          /* extrapolate exact outer QR corners (3.5 modules outward from finder centers along u and v) */
          const avgSpan = (spanU + spanV) * 0.5;
          const outFrac = Math.max(0.10, Math.min(0.25, 3.5 / avgSpan));
          const qTL: Point = { x: fTL.x - ux * outFrac - vx * outFrac, y: fTL.y - uy * outFrac - vy * outFrac };
          const qTR: Point = { x: fTR.x + ux * outFrac - vx * outFrac, y: fTR.y + uy * outFrac - vy * outFrac };
          const qBL: Point = { x: fBL.x - ux * outFrac + vx * outFrac, y: fBL.y - uy * outFrac + vy * outFrac };
          const qBR: Point = { x: qTR.x + qBL.x - qTL.x, y: qTR.y + qBL.y - qTL.y };

          /* verify the QR interior is high-contrast dark & surrounded by a bright quiet zone */
          const rawQuad: CardCorners = [qTL, qTR, qBR, qBL];
          const refined = this.refineQrBoundary(rawQuad);
          const qrQuad = refined ?? rawQuad;
          const qrScore = this.scoreQrBox(qrQuad);
          if (qrScore < 0.48) continue;

          const countWeight = Math.min(1, (fTL.count + fTR.count + fBL.count) / 18);
          out.push({
            corners: qrQuad,
            finders: [
              { x: fTL.x, y: fTL.y },
              { x: fTR.x, y: fTR.y },
              { x: fBL.x, y: fBL.y },
            ],
            confidence: qrScore * 0.7 + countWeight * 0.3,
          });
        }
      }
    }

    out.sort((a, b) => b.confidence - a.confidence);
    return out;
  }

  /**
   * Oriented QR-cluster detector using O(1) 5x5 achromatic dark-density thresholding:
   * - Inside a QR code (even downsampled to 22x16 px at steep 35° tilt), every 5x5 window has
   *   36%–75% achromatic dark pixels.
   * - In the blank gap between QR and caption text (3–6 px), density drops to <15%.
   * - Thin caption letters, L-bracket arms, and ruled writing lines have <=28% density.
   * - Red/green candy-cane stripes and the red postmark stamp are excluded by the neutral-ink check.
   * Thus the QR code pops out cleanly as a single isolated quadrilateral at any rotation or tilt!
   */
  private scanQrClusters(): QrDetection[] {
    const { w, h, darkMask, c1, c2, pale } = this;

    /* build summed-area table of achromatic dark pixels (excludes red/green border & red stamp) */
    const stride = w + 1;
    const sat = new Int32Array((w + 1) * (h + 1));
    for (let y = 0; y < h; y++) {
      let rowSum = 0;
      const gRow = y * w;
      const iRow = (y + 1) * stride;
      const prevRow = y * stride;
      for (let x = 0; x < w; x++) {
        const idx = gRow + x;
        const hit = darkMask[idx] === 1 && !isRedOrGreenInk(c1[idx], c2[idx]) ? 1 : 0;
        rowSum += hit;
        sat[iRow + x + 1] = sat[prevRow + x + 1] + rowSum;
      }
    }

    /* threshold 5x5 local dark density >= 9/25 (36%) on a 2x subsampled grid for fast connected components */
    const gw = w >> 1;
    const gh = h >> 1;
    if (gw < 16 || gh < 16) return [];
    const core = new Uint8Array(gw * gh);
    const r = 2; /* 5x5 box = 25 pixels */
    for (let gy = 2; gy < gh - 2; gy++) {
      const y = gy * 2;
      const y0 = y - r, y1 = y + r + 1;
      const rTop = y0 * stride, rBot = y1 * stride;
      const grow = gy * gw;
      for (let gx = 2; gx < gw - 2; gx++) {
        const x = gx * 2;
        const x0 = x - r, x1 = x + r + 1;
        const sum = sat[rBot + x1] - sat[rTop + x1] - sat[rBot + x0] + sat[rTop + x0];
        if (sum >= 9) core[grow + gx] = 1;
      }
    }

    /* connected components on core QR density mask */
    const seen = new Uint8Array(gw * gh);
    const q = new Int32Array(gw * gh);
    const candidates: { quad: CardCorners; score: number }[] = [];

    for (let gy = 2; gy < gh - 2; gy++) {
      for (let gx = 2; gx < gw - 2; gx++) {
        const start = gy * gw + gx;
        if (seen[start] || core[start] === 0) continue;
        let head = 0, tail = 0;
        q[tail++] = start;
        seen[start] = 1;
        let minX = gx, maxX = gx, minY = gy, maxY = gy, area = 0;

        while (head < tail) {
          const cur = q[head++];
          const cx = cur % gw, cy = (cur - cx) / gw;
          area++;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;
          const nbs = [cur - 1, cur + 1, cur - gw, cur + gw];
          for (const ni of nbs) {
            if (ni < gw || ni >= gw * (gh - 1) || seen[ni] || core[ni] === 0) continue;
            seen[ni] = 1;
            q[tail++] = ni;
          }
        }

        const bw = maxX - minX + 1;
        const bh = maxY - minY + 1;
        /* QR size in 2x coords: allows foreshortened grazing QRs down to 8px tall (bh >= 4) */
        if (bw < 4 || bh < 4 || Math.max(bw, bh) < 6 || bw > gw * 0.36 || bh > gh * 0.42) continue;
        if (bw > bh * 4.2 || bh > bw * 4.2) continue;
        const fill = area / (bw * bh);
        if (fill < 0.42) continue;

        /* verify surrounding margin in full-res is mostly pale cream paper */
        const fx0 = Math.max(2, minX * 2 - 2), fx1 = Math.min(w - 3, (maxX + 1) * 2 + 2);
        const fy0 = Math.max(2, minY * 2 - 2), fy1 = Math.min(h - 3, (maxY + 1) * 2 + 2);
        const pad = Math.max(4, Math.round(Math.min(fx1 - fx0, fy1 - fy0) * 0.25));
        let ringPale = 0, ringTot = 0;
        for (let k = 0; k < 8; k++) {
          const t = (k + 0.5) / 8;
          const rx = Math.round(fx0 + (fx1 - fx0) * t);
          const ry = Math.round(fy0 + (fy1 - fy0) * t);
          const samples: [number, number][] = [
            [rx, fy0 - pad],
            [rx, fy1 + pad],
            [fx0 - pad, ry],
            [fx1 + pad, ry],
          ];
          for (const [sx, sy] of samples) {
            if (sx < 1 || sy < 1 || sx >= w - 1 || sy >= h - 1) continue;
            ringTot++;
            if (pale[sy * w + sx] === 1) ringPale++;
          }
        }
        if (ringTot < 12 || ringPale / ringTot < 0.62) continue;

        /* collect full-res neutral-ink dark pixels strictly inside the dense QR core (prevents caption bleed) */
        const darkPts: Point[] = [];
        for (let y = fy0; y <= fy1; y++) {
          const gy2 = Math.max(0, Math.min(gh - 1, y >> 1));
          const row = y * w;
          for (let x = fx0; x <= fx1; x++) {
            const gx2 = Math.max(0, Math.min(gw - 1, x >> 1));
            const idx = row + x;
            if (core[gy2 * gw + gx2] === 1 && darkMask[idx] === 1 && !isRedOrGreenInk(c1[idx], c2[idx])) {
              darkPts.push({ x, y });
            }
          }
        }
        if (darkPts.length < 30) continue;

        const obb = fitMinAreaRect(darkPts);
        if (!obb) continue;
        const ref = this.refineQrBoundary(obb);
        const sObb = this.scoreQrBox(obb);
        const sRef = ref ? this.scoreQrBox(ref) : 0;
        /* prefer refined boundary when valid (tighter outer QR edges), else fall back to OBB */
        const bestQuad = ref && sRef >= 0.40 ? ref : obb;
        const qrScore = Math.max(sObb, sRef);
        if (qrScore < 0.40) continue;

        candidates.push({ quad: bestQuad, score: qrScore });
      }
    }

    candidates.sort((a, b) => b.score - a.score);
    const out: QrDetection[] = [];
    for (const c of candidates.slice(0, 2)) {
      /* estimate local paper brightness around QR so caption scoring works under dim/warm light too */
      const qx = Math.round((c.quad[0].x + c.quad[2].x) * 0.5);
      const qy = Math.round((c.quad[0].y + c.quad[2].y) * 0.5);
      const qSpan = Math.max(12, Math.round(Math.hypot(c.quad[2].x - c.quad[0].x, c.quad[2].y - c.quad[0].y) * 0.85));
      const localPaper = this.boxMean(
        Math.max(0, qx - qSpan),
        Math.max(0, qy - qSpan),
        Math.min(w - 1, qx + qSpan),
        Math.min(h - 1, qy + qSpan),
      ) * 1.12;
      /* score all 4 rotations by caption-below-QR asymmetry using stable AFFINE QR extrapolation */
      const rots: { corners: CardCorners; capScore: number }[] = [];
      for (let rot = 0; rot < 4; rot++) {
        const turned: CardCorners = [
          c.quad[rot % 4],
          c.quad[(rot + 1) % 4],
          c.quad[(rot + 2) % 4],
          c.quad[(rot + 3) % 4],
        ];
        const H = affineFromQrCorners(turned);
        const capScore = this.scoreCaptionAsymmetry(H, Math.min(240, Math.max(80, localPaper)));
        rots.push({ corners: turned, capScore });
      }
      rots.sort((a, b) => b.capScore - a.capScore);
      for (const r of rots) {
        out.push({ corners: r.corners, finders: null, confidence: c.score });
      }
    }
    return out;
  }

  /**
   * Projects from a detected QR code out to the 4 printed corner L-brackets, snaps onto them,
   * verifies the full scene-plane design, and solves 6-DoF PnP.
   */
  private expandQrToCardPlane(
    qr: QrDetection,
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
    allowCloseUp = false,
  ): { result: DetectionResult; score: number } | null {
    const { u0, u1, v0, v1 } = CARD_DESIGN.qr;
    const qrCorrs: Correspondence[] = [
      { u: u0, v: v0, x: qr.corners[0].x, y: qr.corners[0].y, weight: 1 },
      { u: u1, v: v0, x: qr.corners[1].x, y: qr.corners[1].y, weight: 1 },
      { u: u1, v: v1, x: qr.corners[2].x, y: qr.corners[2].y, weight: 1 },
      { u: u0, v: v1, x: qr.corners[3].x, y: qr.corners[3].y, weight: 1 },
    ];
    /* Use AFFINE extrapolation (h6=0, h7=0) from the small central QR box out to the 4 L-brackets! */
    const Hqr = affineFromQrCorners(qr.corners);
    const roughCorners = projectOuterCornersFromH(Hqr);
    if (!roughCorners || !isConvex(roughCorners)) return null;

    const frame = this.w * this.h;
    const roughArea = polygonArea(roughCorners);
    const maxRoughArea = allowCloseUp ? 28.0 : 2.8;
    if (roughArea < frame * MIN_AREA_FRACTION || roughArea > frame * maxRoughArea) return null;

    const paperRef = this.samplePaperInterior(roughCorners) ?? this.samplePaperNearQr(Hqr);
    if (!paperRef || paperRef.luma < 45 || paperRef.paleRatio < 0.42) return null;

    const capRough = this.scoreCaptionAsymmetry(Hqr, paperRef.luma);
    if (!qr.finders && capRough < -0.25) return null;

    const roughDiag = Math.hypot(roughCorners[2].x - roughCorners[0].x, roughCorners[2].y - roughCorners[0].y);
    const qrW = (Math.hypot(qr.corners[1].x - qr.corners[0].x, qr.corners[1].y - qr.corners[0].y) +
      Math.hypot(qr.corners[2].x - qr.corners[3].x, qr.corners[2].y - qr.corners[3].y)) * 0.5;
    const qrH = (Math.hypot(qr.corners[3].x - qr.corners[0].x, qr.corners[3].y - qr.corners[0].y) +
      Math.hypot(qr.corners[2].x - qr.corners[1].x, qr.corners[2].y - qr.corners[1].y)) * 0.5;
    const isStrongGrazingInit = qrH < qrW * 0.58;
    const isObliqueInit = qrH < qrW * 0.80;
    const roughInFrame = roughCorners.every(
      (c) => c.x >= -this.w * 0.05 && c.y >= -this.h * 0.05 && c.x <= this.w * 1.05 && c.y <= this.h * 1.05,
    );

    const searchRad1 = Math.max(28, Math.min(96, Math.round(roughDiag * 0.22)));
    let brackets = this.refineAllBrackets(Hqr, searchRad1, paperRef.luma);
    let lockedCount = brackets.filter((b) => b.locked).length;

    /* Grazing/oblique cold-start bootstrap: when perspective foreshortening makes the card a steep
       trapezoid (14-32 deg pitch), affine QR extrapolation misses the ±35 deg slanted L-brackets.
       Only invoke when rough corners lie inside the frame AND either we have < 4 brackets or strong grazing! */
    let grazingOuterEdges: CardCorners | null = null;
    if (!allowCloseUp && roughInFrame && (isStrongGrazingInit || (isObliqueInit && lockedCount < 4) || lockedCount < 3)) {
      const e1 = this.refineCardOuterEdges(roughCorners, paperRef, true, true);
      const e2 = e1 ? this.refineCardOuterEdges(e1.corners, paperRef, true, false) ?? e1 : null;
      if (e2 && isConvex(e2.corners)) {
        const Hedge = uvToScreenHomography(e2.corners);
        if (Hedge) {
          const edgeBrackets = this.refineAllBrackets(Hedge, 14, paperRef.luma);
          const edgeLocked = edgeBrackets.filter((b) => b.locked).length;
          if (
            edgeLocked > lockedCount ||
            ((isStrongGrazingInit || (isObliqueInit && e2.missingSide === -1)) && edgeLocked >= lockedCount)
          ) {
            brackets = edgeBrackets;
            lockedCount = edgeLocked;
            grazingOuterEdges = e2.corners;
          } else if ((isStrongGrazingInit || isObliqueInit) && e2.missingSide === -1) {
            grazingOuterEdges = e2.corners;
          }
        }
      }
    }

    /* Pass 2 & Pass 3: iteratively tighten homography from locked brackets + QR until all visible brackets lock */
    for (let pass = 0; pass < 2 && lockedCount >= 2; pass++) {
      const passCorrs: Correspondence[] = [];
      for (let i = 0; i < 4; i++) {
        if (brackets[i].locked) {
          const sp = CARD_DESIGN.brackets[i];
          passCorrs.push({ u: sp.u, v: sp.v, x: brackets[i].x, y: brackets[i].y, weight: 1.0 });
        }
      }
      /* Always retain QR anchor weight so a single outlier bracket in Pass 1 can never warp the homography */
      const qrPassW = lockedCount >= 4 ? 0.30 : lockedCount === 3 ? 0.45 : 0.60;
      for (const q of qrCorrs) passCorrs.push({ ...q, weight: qrPassW });
      if (grazingOuterEdges && isStrongGrazingInit) {
        const outerUv: [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];
        for (let i = 0; i < 4; i++) {
          passCorrs.push({ u: outerUv[i][0], v: outerUv[i][1], x: grazingOuterEdges[i].x, y: grazingOuterEdges[i].y, weight: 0.85 });
        }
      }
      const Hnext = fitHomographyFromCorrespondences(passCorrs);
      if (!Hnext) break;
      const rad = pass === 0 ? Math.max(14, Math.min(38, Math.round(roughDiag * 0.09))) : Math.max(10, Math.min(20, Math.round(roughDiag * 0.045)));
      const nextBrackets = this.refineAllBrackets(Hnext, rad, paperRef.luma);
      const nextCount = nextBrackets.filter((b) => b.locked).length;
      if (nextCount >= lockedCount) {
        brackets = nextBrackets;
        if (nextCount === 4 && lockedCount === 4) break;
        lockedCount = nextCount;
      } else {
        break;
      }
    }

    const qrDiag = Math.hypot(qr.corners[2].x - qr.corners[0].x, qr.corners[2].y - qr.corners[0].y);
    /* In Locked Close-Up mode, allow re-acquiring straight from a large close-up QR code (0-1 visible brackets)
       when its orientation is confirmed by either all 3 ISO QR finders OR the caption text directly underneath! */
    const allowQrOnlyCloseUp =
      allowCloseUp &&
      lockedCount < 2 &&
      qrDiag >= 48 &&
      (qr.finders !== null || (qr.confidence >= 0.60 && capRough >= 0.25));

    const allowGrazingEdgeAcquire = Boolean(grazingOuterEdges && isStrongGrazingInit && !allowCloseUp);
    if (lockedCount < 2 && !allowQrOnlyCloseUp && !allowGrazingEdgeAcquire) return null;

    /* Assemble final multi-fiducial correspondences:
       - On non-grazing views with >= 3 locked L-brackets, trust the exact 0.2px sub-pixel brackets + QR!
       - On strong grazing views (< 24 deg pitch) where vertical bracket arms squash to 3-5px,
         fuse the full-perimeter outer edges with inlier brackets + QR! */
    const useOuterInPnP = Boolean(grazingOuterEdges && (isStrongGrazingInit || lockedCount < 3));
    const finalCorrs: Correspondence[] = [];
    const HedgeFinal = grazingOuterEdges ? uvToScreenHomography(grazingOuterEdges) : null;
    if (useOuterInPnP && grazingOuterEdges) {
      const outerUv: [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];
      const ew = isStrongGrazingInit ? 1.0 : 0.65;
      for (let i = 0; i < 4; i++) {
        finalCorrs.push({ u: outerUv[i][0], v: outerUv[i][1], x: grazingOuterEdges[i].x, y: grazingOuterEdges[i].y, weight: ew });
      }
    }
    for (let i = 0; i < 4; i++) {
      if (brackets[i].locked) {
        const sp = CARD_DESIGN.brackets[i];
        /* On grazing outer-edge locks, reject outlier brackets that disagree strongly with the outer trapezoid */
        const exp = HedgeFinal && useOuterInPnP ? applyHomography(HedgeFinal, sp.u, sp.v) : null;
        if (!exp || Math.hypot(brackets[i].x - exp.x, brackets[i].y - exp.y) < 16) {
          finalCorrs.push({ u: sp.u, v: sp.v, x: brackets[i].x, y: brackets[i].y, weight: 1.0 });
        }
      }
    }
    const qWeight = lockedCount >= 4 ? 0.25 : lockedCount === 3 ? 0.55 : lockedCount === 2 ? 0.85 : 0.45;
    for (const q of qrCorrs) finalCorrs.push({ ...q, weight: qWeight });

    const Hfinal = finalCorrs.length >= 4 ? fitHomographyFromCorrespondences(finalCorrs) : Hqr;
    if (!Hfinal) return null;
    const fittedCorners = useOuterInPnP && grazingOuterEdges ? grazingOuterEdges : projectOuterCornersFromH(Hfinal);
    if (!fittedCorners || !isConvex(fittedCorners)) return null;

    let pose = solveCardPoseMultiPoint(finalCorrs, fittedCorners, focal, px, py, aspect);
    /* If non-grazing bracket PnP failed, had high residual, or distorted rawAspect on an oblique view
       where all 4 outer edges locked cleanly, fall back to fusing outer edges + inlier brackets + QR! */
    if (
      (!pose || pose.reprojError > 3.5 || pose.aspect < MIN_ASPECT * 0.85 || pose.aspect > MAX_ASPECT * 1.15) &&
      grazingOuterEdges &&
      !useOuterInPnP
    ) {
      const fbCorrs: Correspondence[] = [];
      const outerUv: [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];
      for (let i = 0; i < 4; i++) {
        fbCorrs.push({ u: outerUv[i][0], v: outerUv[i][1], x: grazingOuterEdges[i].x, y: grazingOuterEdges[i].y, weight: 1.0 });
      }
      for (let i = 0; i < 4; i++) {
        if (brackets[i].locked) {
          const sp = CARD_DESIGN.brackets[i];
          const exp = HedgeFinal ? applyHomography(HedgeFinal, sp.u, sp.v) : null;
          if (!exp || Math.hypot(brackets[i].x - exp.x, brackets[i].y - exp.y) < 16) {
            fbCorrs.push({ u: sp.u, v: sp.v, x: brackets[i].x, y: brackets[i].y, weight: 0.9 });
          }
        }
      }
      for (const q of qrCorrs) fbCorrs.push({ ...q, weight: 0.35 });
      const fbPose = solveCardPoseMultiPoint(fbCorrs, grazingOuterEdges, focal, px, py, aspect);
      if (fbPose && (!pose || fbPose.reprojError < pose.reprojError || pose.aspect < MIN_ASPECT * 0.85 || pose.aspect > MAX_ASPECT * 1.15)) {
        pose = fbPose;
      }
    }
    if (!pose || pose.reprojError > (allowQrOnlyCloseUp ? 5.5 : 7.5)) return null;
    const minRawAspect = isObliqueInit && pose.reprojError <= 6.0 ? MIN_ASPECT * 0.62 : MIN_ASPECT * 0.85;
    if (!allowQrOnlyCloseUp && !allowGrazingEdgeAcquire && (pose.aspect < minRawAspect || pose.aspect > MAX_ASPECT * 1.15)) return null;

    const finalCorners = projectCardCornersSafe(pose, aspect, focal, px, py);
    if (!finalCorners) return null;
    if (!allowQrOnlyCloseUp && !isConvex(finalCorners)) return null;

    const area = polygonArea(finalCorners);
    if (area < frame * MIN_AREA_FRACTION * (allowGrazingEdgeAcquire ? 0.55 : 1.0) || area > frame * (allowQrOnlyCloseUp ? 28.0 : MAX_AREA_FRACTION)) return null;

    /* Full scene-plane verification (rejects wish half, unfolded card, flipped orientation, random paper) */
    const verification = this.verifyScenePlane(finalCorners, brackets, qr);
    if (allowQrOnlyCloseUp) {
      if (verification.stampPenalty > 0.35 || verification.qrScore < 0.52) return null;
      if (qr.finders === null && verification.captionScore < 0.20) return null;
    } else if (allowGrazingEdgeAcquire && lockedCount < 2) {
      if (verification.stampPenalty > 0.30 || verification.qrScore < 0.45 || verification.borderScore < 0.38 || verification.captionScore < 0.15) {
        return null;
      }
    } else if (!this.acceptsVerification(verification, qr.finders !== null)) {
      return null;
    }

    const lightInfo = this.samplePaperInterior(finalCorners) ?? paperRef;
    if (!lightInfo || lightInfo.paleRatio < 0.44) return null;

    const Hproj = uvToScreenHomography(finalCorners);
    const finalBrackets: CardAnchors = CARD_DESIGN.brackets.map((sp, i) => {
      const b = brackets[i];
      if (b.locked) return { x: b.x, y: b.y, confidence: b.confidence, status: "locked" as const };
      const p = Hproj ? applyHomography(Hproj, sp.u, sp.v) : { x: b.x, y: b.y };
      return { x: p.x, y: p.y, confidence: 0.45, status: "imagined" as const };
    }) as CardAnchors;

    const outerAnchors: CardAnchors = finalCorners.map((c, i) => ({
      x: c.x,
      y: c.y,
      confidence: finalBrackets[i].confidence,
      status: finalBrackets[i].status,
    })) as CardAnchors;

    const reprojFit = Math.max(0, 1 - pose.reprojError / 8);
    let continuityBonus = 0;
    if (previous) {
      const d =
        (Math.hypot(finalCorners[0].x - previous[0].x, finalCorners[0].y - previous[0].y) +
          Math.hypot(finalCorners[1].x - previous[1].x, finalCorners[1].y - previous[1].y) +
          Math.hypot(finalCorners[2].x - previous[2].x, finalCorners[2].y - previous[2].y) +
          Math.hypot(finalCorners[3].x - previous[3].x, finalCorners[3].y - previous[3].y)) /
        (4 * Math.hypot(this.w, this.h));
      continuityBonus = Math.max(0, 1 - d * 3.5) * 0.12;
    }

    const score =
      verification.total * 0.62 +
      (lockedCount / 4) * 0.22 +
      reprojFit * 0.10 +
      (qr.finders ? 0.08 : 0) +
      continuityBonus;

    return {
      score,
      result: {
        corners: finalCorners,
        anchors: outerAnchors,
        pose,
        mode: "detected",
        confidence: Math.min(1, verification.total),
        light: this.estimateEnvironment(finalCorners, lightInfo),
        fiducials: {
          brackets: finalBrackets,
          qrCorners: qr.corners,
          qrFinders: qr.finders,
          verification,
        },
      },
    };
  }

  /* ==========================================================================
   * 4 Corner L-Bracket ("Little 4 Arrows") Detector & Sub-Pixel Refiner
   * ========================================================================== */

  private refineAllBrackets(H: number[], searchRadius: number, paperLuma: number): [BracketLock, BracketLock, BracketLock, BracketLock] {
    return CARD_DESIGN.brackets.map((spec) =>
      this.refineSingleBracket(H, spec, searchRadius, paperLuma),
    ) as [BracketLock, BracketLock, BracketLock, BracketLock];
  }

  /**
   * Locates one printed L-bracket corner in a local search window around H(spec.u, spec.v):
   * 1. Evaluates an oriented achromatic dark-ridge L-corner matched filter (requiring BOTH arms
   *    present, NO dark continuation past the corner, and bright cream paper inside the elbow).
   * 2. Fits sub-pixel dark-ridge lines to both arms and intersects them for ~0.2px precision.
   */
  private refineSingleBracket(
    H: number[],
    spec: (typeof CARD_DESIGN.brackets)[number],
    radius: number,
    paperLuma: number,
  ): BracketLock {
    const { w, h } = this;
    const p0 = applyHomography(H, spec.u, spec.v);
    const pH = applyHomography(H, spec.u + spec.du, spec.v);
    const pV = applyHomography(H, spec.u, spec.v + spec.dv);

    const vecHx = pH.x - p0.x, vecHy = pH.y - p0.y;
    const vecVx = pV.x - p0.x, vecVy = pV.y - p0.y;
    const lenH = Math.hypot(vecHx, vecHy);
    const lenV = Math.hypot(vecVx, vecVy);

    if (
      lenH < 2.8 || lenV < 2.8 || lenH > Math.max(w, h) * 0.25 || lenV > Math.max(w, h) * 0.25 ||
      p0.x < -radius || p0.y < -radius || p0.x >= w + radius || p0.y >= h + radius
    ) {
      return { x: p0.x, y: p0.y, confidence: 0, locked: false };
    }

    /* unit directions and perpendicular normals for each arm (separate flank distances handle grazing foreshortening!) */
    const uhx = vecHx / lenH, uhy = vecHy / lenH;
    const uvx = vecVx / lenV, uvy = vecVy / lenV;
    const nhx = -uhy, nhy = uhx;
    const nvx = -uvy, nvy = uvx;
    const flankH = Math.max(1.8, Math.min(3.5, lenV * 0.28));
    const flankV = Math.max(1.8, Math.min(3.5, lenH * 0.24));
    const minContrast = Math.max(9.5, paperLuma * 0.068);

    /* Achromatic thin-line dark-valley score at point (x, y) perpendicular to (nx, ny) */
    const ridgeAt = (x: number, y: number, nx: number, ny: number, flankD: number, dilate: boolean): number => {
      if (x < 3 || y < 3 || x >= w - 3 || y >= h - 3) return 0;
      const ix = x | 0, iy = y | 0;
      const idx = iy * w + ix;
      /* reject red candy-cane stripes/stamp AND dark forest-green stripes, while keeping warm-lit grey ink! */
      if (isRedOrGreenInk(this.c1[idx], this.c2[idx])) return 0;

      let center = this.sampleGray(x, y);
      if (dilate) {
        for (const off of [-1.6, -0.8, 0.8, 1.6]) {
          const v = this.sampleGray(x + nx * off, y + ny * off);
          if (v < center) center = v;
        }
      }
      const pA = this.sampleGray(x + nx * flankD, y + ny * flankD);
      const pB = this.sampleGray(x - nx * flankD, y - ny * flankD);
      /* require paper on both sides of the thin bracket arm */
      const flankMin = pA < pB ? pA : pB;
      if (flankMin < paperLuma * 0.54) return 0;
      const diff = flankMin - center;
      return diff > 4.5 ? diff : 0;
    };

    const evalCorner = (cx: number, cy: number, dilate: boolean): number => {
      /* interior elbow must be bright cream paper (rejects filled dark shapes & red stamp) */
      const ex = cx + vecHx * 0.55 + vecVx * 0.55;
      const ey = cy + vecHy * 0.55 + vecVy * 0.55;
      if (ex < 2 || ey < 2 || ex >= w - 2 || ey >= h - 2) return 0;
      const eIdx = (ey | 0) * w + (ex | 0);
      if (this.gray[eIdx] < paperLuma * 0.56 || this.c1[eIdx] > 32) return 0;

      /* outer corner margin (between L-bracket and candy-cane border) must also be bright cream paper */
      const ox = cx - vecHx * 0.25 - vecVx * 0.25;
      const oy = cy - vecHy * 0.25 - vecVy * 0.25;
      if (ox >= 2 && oy >= 2 && ox < w - 2 && oy < h - 2) {
        const oIdx = (oy | 0) * w + (ox | 0);
        if (this.gray[oIdx] < paperLuma * 0.50 || this.c1[oIdx] > 30) return 0;
      }

      let sumH = 0, hitsH = 0;
      let sumV = 0, hitsV = 0;
      const samples = 6;
      for (let k = 0; k < samples; k++) {
        const t = 0.14 + (0.76 * k) / (samples - 1);
        const rH = ridgeAt(cx + vecHx * t, cy + vecHy * t, nhx, nhy, flankH, dilate);
        const rV = ridgeAt(cx + vecVx * t, cy + vecVy * t, nvx, nvy, flankV, dilate);
        sumH += rH;
        sumV += rV;
        if (rH > minContrast * 0.58) hitsH++;
        if (rV > minContrast * 0.58) hitsV++;
      }
      if (hitsH < 3 || hitsV < 3) return 0;

      const meanH = sumH / samples;
      const meanV = sumV / samples;
      const bothMin = meanH < meanV ? meanH : meanV;
      if (bothMin < minContrast * 0.65) return 0;

      /* penalize dark lines continuing PAST the corner (kills ruled writing lines & T-junctions) */
      let extPenalty = 0;
      for (let k = 0; k < 2; k++) {
        const t = 0.24 + k * 0.28;
        extPenalty += ridgeAt(cx - vecHx * t, cy - vecHy * t, nhx, nhy, flankH, false);
        extPenalty += ridgeAt(cx - vecVx * t, cy - vecVy * t, nvx, nvy, flankV, false);
      }
      extPenalty *= 0.25;

      /* slight distance prior to stay near prediction when scores tie */
      const dist = Math.hypot(cx - p0.x, cy - p0.y);
      const prior = 1 - 0.16 * (dist / (radius + 1));
      return (bothMin * 0.65 + (meanH + meanV) * 0.175 - extPenalty * 0.65) * prior;
    };

    /* Coarse pass with O(1) dark-vertex early-exit (skips ~95% blank paper pixels!) */
    const bx0 = Math.round(p0.x), by0 = Math.round(p0.y);
    const step = radius > 16 ? 2 : 1;
    const cornerDarkCeiling = paperLuma - minContrast * 0.45;
    let bestX = bx0, bestY = by0, bestScore = 0;

    for (let dy = -radius; dy <= radius; dy += step) {
      const cy = by0 + dy;
      if (cy < 4 || cy >= h - 4) continue;
      const rowC = cy * w;
      for (let dx = -radius; dx <= radius; dx += step) {
        const cx = bx0 + dx;
        if (cx < 4 || cx >= w - 4) continue;
        /* fast vertex pre-check: at least one pixel near the corner vertex must be darker than paper */
        const gC = this.gray[rowC + cx];
        if (
          gC > cornerDarkCeiling &&
          this.gray[rowC + cx - 1] > cornerDarkCeiling &&
          this.gray[rowC + cx + 1] > cornerDarkCeiling &&
          this.gray[rowC - w + cx] > cornerDarkCeiling &&
          this.gray[rowC + w + cx] > cornerDarkCeiling
        ) {
          continue;
        }
        const s = evalCorner(cx, cy, step > 1);
        if (s > bestScore) {
          bestScore = s;
          bestX = cx;
          bestY = cy;
        }
      }
    }

    /* Fine 1px pass around coarse peak */
    if (step > 1 && bestScore > 0) {
      const cx0 = bestX, cy0 = bestY;
      const keepTol = radius > 24;
      bestScore = 0;
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const s = evalCorner(cx0 + dx, cy0 + dy, keepTol);
          if (s > bestScore) {
            bestScore = s;
            bestX = cx0 + dx;
            bestY = cy0 + dy;
          }
        }
      }
    }

    if (bestScore < minContrast * 0.72) {
      return { x: p0.x, y: p0.y, confidence: 0, locked: false };
    }

    /* Sub-pixel refinement: fit dark-ridge lines along Arm H and Arm V and intersect */
    const fitArmLine = (vx: number, vy: number, nx: number, ny: number, flankD: number): Line | null => {
      const pts: WeightedPoint[] = [];
      const steps = Math.max(5, Math.min(12, Math.round(Math.hypot(vx, vy) * 0.7)));
      for (let k = 0; k < steps; k++) {
        const t = 0.15 + (0.76 * k) / (steps - 1);
        const sx = bestX + vx * t;
        const sy = bestY + vy * t;
        let bD = 0, bVal = 0;
        const vals = [0, 0, 0, 0, 0, 0, 0]; /* d = -3..+3 */
        for (let di = -3; di <= 3; di++) {
          const v = ridgeAt(sx + nx * di, sy + ny * di, nx, ny, flankD, false);
          vals[di + 3] = v;
          if (v > bVal) { bVal = v; bD = di; }
        }
        if (bVal < minContrast * 0.55) continue;
        let sub = 0;
        const idx = bD + 3;
        if (idx > 0 && idx < 6) {
          const denom = vals[idx - 1] - 2 * vals[idx] + vals[idx + 1];
          if (denom < -1e-3) sub = Math.max(-0.5, Math.min(0.5, (0.5 * (vals[idx - 1] - vals[idx + 1])) / denom));
        }
        pts.push({ x: sx + nx * (bD + sub), y: sy + ny * (bD + sub), w: bVal });
      }
      if (pts.length < 4) return null;
      return fitLineWeighted(pts);
    };

    const lineH = fitArmLine(vecHx, vecHy, nhx, nhy, flankH);
    const lineV = fitArmLine(vecVx, vecVy, nvx, nvy, flankV);
    let rx = bestX, ry = bestY;
    if (lineH && lineV) {
      const inter = intersect(lineH, lineV);
      if (inter && Math.hypot(inter.x - bestX, inter.y - bestY) < 3.2) {
        rx = inter.x;
        ry = inter.y;
      }
    }

    const conf = Math.min(1, bestScore / Math.max(28, paperLuma * 0.28));
    return { x: rx, y: ry, confidence: conf, locked: true };
  }

  /* ==========================================================================
   * Local QR Code Boundary Refiner & Scorer
   * ========================================================================== */

  private refineQrLocally(Hpred: number[], paperLuma: number): QrDetection | null {
    const predQuad = projectQrFromH(Hpred);
    const refined = this.refineQrBoundary(predQuad);
    const quad = refined ?? predQuad;
    const score = this.scoreQrBox(quad, paperLuma);
    if (score < 0.36) return null;
    return { corners: quad, finders: null, confidence: score, refined: refined !== null };
  }

  /**
   * Refines the 4 outer dark edges of the QR square (dark QR modules inside, cream quiet zone outside)
   * to sub-pixel precision so the QR corners accurately capture perspective tilt.
   */
  private refineQrBoundary(quad: CardCorners): CardCorners | null {
    const cx = (quad[0].x + quad[1].x + quad[2].x + quad[3].x) * 0.25;
    const cy = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) * 0.25;
    const lines: Line[] = [];

    for (let s = 0; s < 4; s++) {
      const a = quad[s], b = quad[(s + 1) % 4];
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      if (len < 6) return null;
      let nx = -(b.y - a.y) / len, ny = (b.x - a.x) / len;
      if ((cx - a.x) * nx + (cy - a.y) * ny < 0) { nx = -nx; ny = -ny; }

      const samples = Math.max(8, Math.min(18, Math.round(len * 0.45)));
      /* Keep search radius tight on small/distant QRs so it never leaps onto caption text,
         and widen proportionally on large close-up QRs (where the gap to caption is 15-24px). */
      const rad = len >= 48
        ? Math.max(5, Math.min(13, Math.round(len * 0.13)))
        : Math.max(2, Math.min(4, Math.round(len * 0.11)));
      const pts: WeightedPoint[] = [];

      for (let k = 0; k < samples; k++) {
        const t = 0.08 + (0.84 * k) / (samples - 1);
        const sx = a.x + (b.x - a.x) * t;
        const sy = a.y + (b.y - a.y) * t;

        /* step outward->inward to find the transition from bright quiet zone to dark QR ink */
        let bestD = 0, bestGrad = 0;
        for (let d = -rad; d <= rad; d++) {
          const outG = this.sampleGray(sx + nx * (d - 1.4), sy + ny * (d - 1.4));
          const inG = this.sampleGray(sx + nx * (d + 1.4), sy + ny * (d + 1.4));
          const grad = outG - inG;
          if (grad > bestGrad) {
            bestGrad = grad;
            bestD = d;
          }
        }
        if (bestGrad < 22) continue;
        pts.push({ x: sx + nx * bestD, y: sy + ny * bestD, w: bestGrad });
      }

      if (pts.length < 4) return null;
      const fitted = fitLineRobust(pts, 4);
      if (!fitted) return null;
      lines.push(fitted.line);
    }

    const out: Point[] = [];
    for (let s = 0; s < 4; s++) {
      const p = intersect(lines[(s + 3) % 4], lines[s]);
      if (!p) return null;
      out.push(p);
    }
    if (!isConvex(out)) return null;
    /* guard against runaway collapse or blowup */
    const oldArea = polygonArea(quad);
    const newArea = polygonArea(out);
    if (newArea < oldArea * 0.55 || newArea > oldArea * 1.65) return null;
    return out as CardCorners;
  }

  /** Scores how strongly a 4-corner box matches a high-transition dark QR code inside a pale quiet zone. */
  private scoreQrBox(quad: CardCorners, knownPaperLuma?: number): number {
    const H = uvToScreenHomography(quad);
    if (!H) return 0;

    /* Rotation-invariant quiet-zone check: measure all 4 sides separately and take the 3 cleanest
       sides (since the caption text sits close to the bottom side of the QR code at any rotation). */
    const sideSpecs: [number, number][][] = [[], [], [], []];
    for (let i = 0; i < 6; i++) {
      const t = 0.08 + (0.84 * i) / 5;
      sideSpecs[0].push([t, -0.24]); /* top */
      sideSpecs[1].push([1.24, t]);  /* right */
      sideSpecs[2].push([t, 1.24]);  /* bottom */
      sideSpecs[3].push([-0.24, t]); /* left */
    }
    const sideStats = sideSpecs.map((pts) => {
      let sum = 0, cnt = 0;
      const vals: number[] = [];
      for (const [u, v] of pts) {
        const p = applyHomography(H, u, v);
        if (p.x < 1 || p.y < 1 || p.x >= this.w - 1 || p.y >= this.h - 1) continue;
        const g = this.sampleGray(p.x, p.y);
        sum += g; cnt++; vals.push(g);
      }
      return { mean: cnt > 0 ? sum / cnt : 0, cnt, vals };
    });
    /* sort brightest (cleanest) 3 sides to estimate paper luma without text contamination */
    const cleanSides = sideStats.filter((s) => s.cnt >= 3).sort((a, b) => b.mean - a.mean).slice(0, 3);
    let qzSum = 0, qzCount = 0;
    for (const s of cleanSides) {
      for (const g of s.vals) { qzSum += g; qzCount++; }
    }
    const paperLuma = qzCount >= 6 ? qzSum / qzCount : knownPaperLuma ?? 180;
    if (paperLuma < 45) return 0;

    const qzThresh = paperLuma - Math.max(22, paperLuma * 0.20);
    let qzDark = 0;
    for (const s of cleanSides) {
      for (const g of s.vals) if (g < qzThresh) qzDark++;
    }
    const qzDarkFrac = qzCount > 0 ? qzDark / qzCount : 0;
    if (qzDarkFrac > 0.22) return 0; /* surrounding quiet zone is not clean paper */

    /* Sample 11x11 grid inside the QR box and threshold at the adaptive midpoint between
       surrounding paper brightness and the darkest QR modules (handles bilinear downsampling cleanly!) */
    const G = 11;
    const gridLuma = new Float32Array(G * G);
    const gridValid = new Uint8Array(G * G);
    const lumaVals: number[] = [];
    let validCount = 0;
    for (let gy = 0; gy < G; gy++) {
      const v = (gy + 0.5) / G;
      for (let gx = 0; gx < G; gx++) {
        const u = (gx + 0.5) / G;
        const p = applyHomography(H, u, v);
        if (p.x < 1 || p.y < 1 || p.x >= this.w - 1 || p.y >= this.h - 1) continue;
        const gi = gy * G + gx;
        const lum = this.sampleGray(p.x, p.y);
        gridLuma[gi] = lum;
        gridValid[gi] = 1;
        lumaVals.push(lum);
        validCount++;
      }
    }
    if (validCount < 55) return 0;

    lumaVals.sort((a, b) => a - b);
    const p15 = lumaVals[Math.floor(lumaVals.length * 0.15)];
    const p85 = lumaVals[Math.floor(lumaVals.length * 0.85)];
    const contrast = paperLuma - p15;
    if (contrast < Math.max(26, paperLuma * 0.20)) return 0; /* no genuine dark QR ink */
    const internalRange = p85 - p15;
    if (internalRange < Math.max(14, contrast * 0.18)) return 0; /* rejects solid uniform dark blobs */

    /* Threshold at the QR box's own internal midpoint (works even when blur softens white modules!) */
    const midThresh = (p15 + p85) * 0.5;
    const gridDark = new Uint8Array(G * G);
    let darkCount = 0, chromaCount = 0;
    for (let gy = 0; gy < G; gy++) {
      const v = (gy + 0.5) / G;
      for (let gx = 0; gx < G; gx++) {
        const gi = gy * G + gx;
        if (!gridValid[gi]) continue;
        if (gridLuma[gi] < midThresh) {
          gridDark[gi] = 1;
          darkCount++;
          const u = (gx + 0.5) / G;
          const p = applyHomography(H, u, v);
          const idx = (p.y | 0) * this.w + (p.x | 0);
          if (isRedOrGreenInk(this.c1[idx], this.c2[idx])) chromaCount++;
        }
      }
    }
    const darkFrac = darkCount / validCount;
    if (darkFrac < 0.20 || darkFrac > 0.84) return 0;
    if (darkCount > 0 && chromaCount / darkCount > 0.25) return 0; /* QR must be neutral dark ink */

    /* 2D spatial activity: both horizontal AND vertical gradients/transitions must be strong
       (kills solid black patches AND kills horizontal ruled writing lines!) */
    let hTrans = 0, vTrans = 0, hGrad = 0, vGrad = 0, pairs = 0;
    for (let gy = 0; gy < G; gy++) {
      for (let gx = 0; gx < G - 1; gx++) {
        const a = gy * G + gx, b = a + 1;
        if (gridDark[a] !== gridDark[b]) hTrans++;
        hGrad += Math.abs(gridLuma[a] - gridLuma[b]);
        pairs++;
      }
    }
    for (let gy = 0; gy < G - 1; gy++) {
      for (let gx = 0; gx < G; gx++) {
        const a = gy * G + gx, b = a + G;
        if (gridDark[a] !== gridDark[b]) vTrans++;
        vGrad += Math.abs(gridLuma[a] - gridLuma[b]);
      }
    }
    const minRate = Math.min(hTrans / pairs, vTrans / pairs);
    const minGrad = Math.min(hGrad / pairs, vGrad / pairs) / Math.max(20, internalRange);
    const texScore = Math.max(Math.min(1, minRate / 0.34), Math.min(1, minGrad / 0.32));
    if (minRate < 0.12 && minGrad < 0.14) return 0;

    const fillScore = 1 - Math.min(1, Math.abs(darkFrac - 0.50) / 0.38);
    const qzScore = Math.max(0, 1 - qzDarkFrac * 4.0);
    return fillScore * 0.30 + texScore * 0.50 + qzScore * 0.20;
  }

  /* ==========================================================================
   * Full Scene-Plane Design Verifier & Wish-Half Rejection
   * ========================================================================== */

  private verifyScenePlane(
    corners: CardCorners,
    brackets: [BracketLock, BracketLock, BracketLock, BracketLock],
    qrLocal: QrDetection | null,
  ): DesignVerification {
    const H = uvToScreenHomography(corners);
    if (!H) {
      return { total: 0, qrScore: 0, bracketScore: 0, captionScore: 0, borderScore: 0, lockedBrackets: 0, stampPenalty: 1 };
    }

    const paper = this.samplePaperInterior(corners);
    const paperLuma = paper?.luma ?? 180;

    /* 1. QR code score */
    const qrQuad = qrLocal?.corners ?? projectQrFromH(H);
    const qrScore = Math.max(qrLocal?.confidence ?? 0, this.scoreQrBox(qrQuad, paperLuma));

    /* 2. 4 Corner L-brackets score */
    let lockedBrackets = 0;
    let bSum = 0;
    for (const b of brackets) {
      if (b.locked) {
        lockedBrackets++;
        bSum += b.confidence;
      }
    }
    const bracketScore = (lockedBrackets / 4) * 0.65 + (bSum / 4) * 0.35;

    /* 3. Caption text below QR vs blank paper above QR (breaks 180° flip) */
    const captionScore = Math.max(0, this.scoreCaptionAsymmetry(H, paperLuma));

    /* 4. 3-sided red-and-green candy-cane border (L, R, Bottom present; Top fold crease clear) */
    const borderScore = this.scoreThreeSidedBorder(H, paperLuma);

    /* 5. Negative check: red postmark stamp in top-right or bottom-left corner (wish half!) */
    const stampPenalty = this.measureRedStampPenalty(H);

    /* 6. Clean cream paper flanks left/right of QR (wish half has ruled writing lines here) */
    const flankClean = this.measureCleanFlanks(H, paperLuma);

    const raw =
      qrScore * 0.32 +
      bracketScore * 0.28 +
      borderScore * 0.22 +
      captionScore * 0.10 +
      flankClean * 0.08 -
      stampPenalty * 0.65;

    return {
      total: Math.max(0, Math.min(1, raw)),
      qrScore,
      bracketScore,
      captionScore,
      borderScore,
      lockedBrackets,
      stampPenalty,
    };
  }

  private acceptsVerification(v: DesignVerification, hasQrFinders: boolean): boolean {
    if (v.stampPenalty > 0.35) return false;
    if (v.qrScore < 0.38) return false;
    /* Reject inverted 180° orientation or borderless fakes (scoreThreeSidedBorder returns >= 0.35 when off-screen!) */
    if (v.borderScore < 0.12) return false;
    if (hasQrFinders) {
      return v.lockedBrackets >= 2 && v.total >= 0.44;
    }
    /* require strong multi-fiducial corroboration (2+ brackets when zoomed in + strong caption/border, or 3+ brackets) */
    if (v.lockedBrackets >= 3) {
      return v.total >= 0.46 && (v.captionScore > 0.08 || v.borderScore > 0.35);
    }
    return v.lockedBrackets >= 2 && v.total >= 0.52 && v.captionScore > 0.25 && v.borderScore > 0.45;
  }

  /** Positive when dark text is below QR and blank paper is above QR; negative if upside-down. */
  private scoreCaptionAsymmetry(H: number[], paperLuma: number): number {
    const darkThresh = paperLuma - Math.max(16, paperLuma * 0.13);
    const measureBand = (band: { u0: number; u1: number; v0: number; v1: number }): number => {
      let dark = 0, total = 0;
      for (let gy = 0; gy < 4; gy++) {
        const v = band.v0 + ((band.v1 - band.v0) * (gy + 0.5)) / 4;
        for (let gx = 0; gx < 14; gx++) {
          const u = band.u0 + ((band.u1 - band.u0) * (gx + 0.5)) / 14;
          const p = applyHomography(H, u, v);
          if (p.x < 1 || p.y < 1 || p.x >= this.w - 1 || p.y >= this.h - 1) continue;
          total++;
          if (this.sampleGray(p.x, p.y) < darkThresh) dark++;
        }
      }
      return total > 0 ? dark / total : 0;
    };

    const below = measureBand(CARD_DESIGN.caption);
    const above = measureBand(CARD_DESIGN.aboveQrBlank);
    if (below < 0.03 && above < 0.03) return 0;
    return Math.max(-1, Math.min(1, (below - above * 1.4) * 5.5));
  }

  /**
   * Scores the 3-sided red-and-green candy-cane border:
   * - Present on Left (u~0.011), Right (u~0.988), and Bottom (v~0.983)
   * - ABSENT on Top fold crease (v~0.014)
   */
  private scoreThreeSidedBorder(H: number[], paperLuma: number): number {
    const { w, h, rgba, gray } = this;
    const sideStripe = (pts: [number, number][]): { score: number; visible: number } => {
      let reds = 0, greens = 0, vis = 0;
      for (const [u, v] of pts) {
        const p = applyHomography(H, u, v);
        if (p.x < 1 || p.y < 1 || p.x >= w - 1 || p.y >= h - 1) continue;
        vis++;
        const idx = (p.y | 0) * w + (p.x | 0);
        const pp = idx * 4;
        const r = rgba[pp], g = rgba[pp + 1], b = rgba[pp + 2];
        const l = gray[idx];
        if (r - g > 22 && r - b > 16 && r > 55) reds++;
        else if (g - r > 7 && g - b > 5 && l < paperLuma * 0.78) greens++;
      }
      if (vis < 6) return { score: 0.5, visible: vis }; /* side off-screen: neutral */
      const chromaFrac = (reds + greens) / vis;
      const bothColors = reds >= 2 && greens >= 2 ? 1 : reds >= 2 || greens >= 2 ? 0.65 : 0;
      return { score: Math.min(1, chromaFrac * 2.2) * bothColors, visible: vis };
    };

    const leftPts: [number, number][] = [];
    const rightPts: [number, number][] = [];
    const botPts: [number, number][] = [];
    const topPts: [number, number][] = [];
    for (let k = 0; k < 18; k++) {
      const t = 0.08 + (0.84 * k) / 17;
      leftPts.push([0.010, t], [0.017, t]);
      rightPts.push([0.990, t], [0.983, t]);
      botPts.push([t, 0.986], [t, 0.975]);
      topPts.push([t, 0.012], [t, 0.024]);
    }

    const L = sideStripe(leftPts);
    const R = sideStripe(rightPts);
    const B = sideStripe(botPts);
    const T = sideStripe(topPts);

    const presentMean = (L.score + R.score + B.score) / 3;
    /* top crease should NOT have red/green candy-cane stripes */
    const topClear = T.visible >= 6 ? Math.max(0, 1 - T.score * 1.8) : 0.7;
    /* extra penalty if bottom lacks stripes while top has them (upside-down card!) */
    const orientMatch = B.visible >= 6 && T.visible >= 6 && T.score > B.score + 0.15 ? 0 : 1;
    return presentMean * (0.45 + 0.55 * topClear) * orientMatch;
  }

  /**
   * Measures crimson-red ink density in the inner corners where the wish-writing half's circular
   * "Merry Christmas" postmark stamp lives (TR upright or BL if rotated 180°).
   * Uses high red-saturation ratio so a warm skin-toned finger/thumb holding a corner is never flagged!
   */
  private measureRedStampPenalty(H: number[]): number {
    const { w, h, rgba } = this;
    const zones = [
      { u0: 0.76, u1: 0.94, v0: 0.06, v1: 0.28 }, /* TR stamp (upright wish half) */
      { u0: 0.06, u1: 0.24, v0: 0.72, v1: 0.94 }, /* BL stamp (180° rotated wish half) */
    ];
    let maxRed = 0;
    for (const z of zones) {
      let reds = 0, total = 0;
      for (let gy = 0; gy < 6; gy++) {
        const v = z.v0 + ((z.v1 - z.v0) * (gy + 0.5)) / 6;
        for (let gx = 0; gx < 6; gx++) {
          const u = z.u0 + ((z.u1 - z.u0) * (gx + 0.5)) / 6;
          const p = applyHomography(H, u, v);
          if (p.x < 1 || p.y < 1 || p.x >= w - 1 || p.y >= h - 1) continue;
          total++;
          const pp = ((p.y | 0) * w + (p.x | 0)) * 4;
          const r = rgba[pp], g = rgba[pp + 1], b = rgba[pp + 2];
          /* true crimson red stamp ink: high r/g and r/b ratio (excludes warm skin tones) */
          if (r > 70 && r - g > 38 && r > g * 1.65 && r > b * 1.55) reds++;
        }
      }
      if (total >= 12) maxRed = Math.max(maxRed, reds / total);
    }
    return Math.min(1, maxRed * 5.0);
  }

  /** Measures how clean & uniform the cream paper zones flanking the QR code are. */
  private measureCleanFlanks(H: number[], paperLuma: number): number {
    const { w, h, pale } = this;
    const darkThresh = paperLuma - Math.max(24, paperLuma * 0.20);
    let clean = 0, total = 0;
    for (const z of CARD_DESIGN.cleanFlanks) {
      for (let gy = 0; gy < 5; gy++) {
        const v = z.v0 + ((z.v1 - z.v0) * (gy + 0.5)) / 5;
        for (let gx = 0; gx < 4; gx++) {
          const u = z.u0 + ((z.u1 - z.u0) * (gx + 0.5)) / 4;
          const p = applyHomography(H, u, v);
          if (p.x < 1 || p.y < 1 || p.x >= w - 1 || p.y >= h - 1) continue;
          total++;
          const idx = (p.y | 0) * w + (p.x | 0);
          if (pale[idx] === 1 && this.gray[idx] >= darkThresh) clean++;
        }
      }
    }
    return total > 0 ? clean / total : 0;
  }

  /* ==========================================================================
   * Stage 3: Design-Verified Edge-Quad Fallback (Striped-Border Aware)
   * ========================================================================== */

  private computeGradients() {
    const { w, h, gray, smoothL, c1, c2, smoothC1, smoothC2, gradMag, gradX, gradY, nms } = this;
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
      const row = y * w, up = row - w, dn = row + w;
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

        const mag = (ml + m1 + m2) * 0.25;
        gradMag[i] = mag;
        if (ml >= m1 && ml >= m2) { gradX[i] = gxl; gradY[i] = gyl; }
        else if (m1 >= m2) { gradX[i] = gx1; gradY[i] = gy1; }
        else { gradX[i] = gx2; gradY[i] = gy2; }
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

  private detectByDesignVerifiedEdges(
    focal: number,
    px: number,
    py: number,
    previous: CardCorners | null,
    aspect: number,
  ): { result: DetectionResult; score: number } | null {
    const { w, h, nms, gradX, gradY, visited } = this;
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
    const hiThresh = Math.max(9.5, Math.min(46, p85 * 0.58));
    const loThresh = Math.max(6.0, hiThresh * 0.45);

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
        const seedNx = gradX[start] / sLen, seedNy = gradY[start] / sLen;
        let rnx = seedNx, rny = seedNy;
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
    const segments = mergeSegments(rawSegs, maxDim * 0.28).filter((s) => s.len >= minMergedLen).slice(0, 32);
    if (segments.length < 4) return null;

    const pairs: { a: Segment; b: Segment; nx: number; ny: number; strength: number }[] = [];
    for (let i = 0; i < segments.length; i++) {
      const sa = segments[i];
      for (let j = i + 1; j < segments.length; j++) {
        const sb = segments[j];
        const dot = sa.line.nx * sb.line.nx + sa.line.ny * sb.line.ny;
        if (Math.abs(dot) < 0.84) continue;
        const sep = (Math.abs(sa.line.nx * sb.mx + sa.line.ny * sb.my - sa.line.d) + Math.abs(sb.line.nx * sa.mx + sb.line.ny * sa.my - sb.line.d)) * 0.5;
        if (sep < minDim * 0.12) continue;
        const s = dot >= 0 ? 1 : -1;
        const nx = sa.line.nx + s * sb.line.nx, ny = sa.line.ny + s * sb.line.ny;
        const nl = Math.hypot(nx, ny) || 1;
        pairs.push({ a: sa, b: sb, nx: nx / nl, ny: ny / nl, strength: sa.support + sb.support });
      }
    }
    if (pairs.length < 2) return null;
    pairs.sort((u, v) => v.strength - u.strength);
    const topPairs = pairs.slice(0, 32);

    const frame = w * h;
    type QuadCand = { corners: CardCorners; preScore: number; paperRef: PaperStats };
    const candidates: QuadCand[] = [];

    for (let i = 0; i < topPairs.length; i++) {
      const pA = topPairs[i];
      for (let j = i + 1; j < topPairs.length; j++) {
        const pB = topPairs[j];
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
        if (area < frame * MIN_AREA_FRACTION || area > frame * 0.95) continue;
        let oob = false;
        for (const c of quad) {
          if (c.x < -w * 0.25 || c.y < -h * 0.25 || c.x > w * 1.25 || c.y > h * 1.25) { oob = true; break; }
        }
        if (oob) continue;

        const sl = (k: number) => Math.hypot(quad[(k + 1) % 4].x - quad[k].x, quad[(k + 1) % 4].y - quad[k].y);
        const s0 = sl(0), s1 = sl(1), s2 = sl(2), s3 = sl(3);
        if (Math.min(s0, s1, s2, s3) < minDim * 0.11) continue;
        if (s0 / s2 > 3.2 || s2 / s0 > 3.2 || s1 / s3 > 3.2 || s3 / s1 > 3.2) continue;

        const paperRef = this.samplePaperInterior(quad as CardCorners);
        if (!paperRef || paperRef.luma < 50 || paperRef.paleRatio < 0.50 || paperRef.spread > 52) continue;

        candidates.push({ corners: quad as CardCorners, preScore: pA.strength + pB.strength, paperRef });
      }
    }

    if (candidates.length === 0) return null;
    candidates.sort((a, b) => b.preScore - a.preScore);

    let best: { result: DetectionResult; score: number } | null = null;
    let tested = 0;

    for (const cand of candidates) {
      if (tested >= 14) break;
      /* determine which pair of sides is the landscape long edge (aspect < 1) */
      const basePose = solveCardPose(cand.corners, focal, px, py, null);
      if (!basePose) continue;
      const kLong = basePose.aspect > 1 ? 1 : 0;
      const rawAsp = basePose.aspect > 1 ? 1 / basePose.aspect : basePose.aspect;
      if (rawAsp < MIN_ASPECT || rawAsp > MAX_ASPECT) continue;

      tested++;
      /* test BOTH 0° and 180° landscape orientations and keep the true upright scene plane */
      for (const offset of [kLong, kLong + 2]) {
        const oriented: CardCorners = [
          cand.corners[offset % 4],
          cand.corners[(offset + 1) % 4],
          cand.corners[(offset + 2) % 4],
          cand.corners[(offset + 3) % 4],
        ];
        const Hinit = uvToScreenHomography(oriented);
        if (!Hinit) continue;

        const diag = Math.hypot(oriented[2].x - oriented[0].x, oriented[2].y - oriented[0].y);
        const rad = Math.max(10, Math.min(28, Math.round(diag * 0.068)));
        const brackets = this.refineAllBrackets(Hinit, rad, cand.paperRef.luma);
        const qrLocal = this.refineQrLocally(Hinit, cand.paperRef.luma);

        /* refine quad via locked brackets + QR whenever >= 3 brackets lock */
        let finalCorners = oriented;
        let pose: CardPose | null = null;
        const lockedBrackets = brackets.filter((b) => b.locked);

        if (lockedBrackets.length >= 3) {
          const corrs: Correspondence[] = [];
          for (let i = 0; i < 4; i++) {
            if (brackets[i].locked) {
              const sp = CARD_DESIGN.brackets[i];
              corrs.push({ u: sp.u, v: sp.v, x: brackets[i].x, y: brackets[i].y, weight: 1.0 });
            }
          }
          if (qrLocal) {
            const { u0, u1, v0, v1 } = CARD_DESIGN.qr;
            const qUv: [number, number][] = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
            for (let i = 0; i < 4; i++) {
              corrs.push({ u: qUv[i][0], v: qUv[i][1], x: qrLocal.corners[i].x, y: qrLocal.corners[i].y, weight: 0.45 });
            }
          }
          const Href = fitHomographyFromCorrespondences(corrs);
          const initC = Href ? projectOuterCornersFromH(Href) : oriented;
          if (initC && isConvex(initC)) {
            pose = solveCardPoseMultiPoint(corrs, initC, focal, px, py, aspect);
            if (pose) {
              const proj = projectCardCorners(pose, aspect, focal, px, py);
              if (proj && isConvex(proj)) finalCorners = proj;
            }
          }
        } else {
          pose = solveCardPose(oriented, focal, px, py, aspect);
        }

        if (!pose || pose.reprojError > 7.5) continue;

        const verification = this.verifyScenePlane(finalCorners, brackets, qrLocal);
        if (!this.acceptsVerification(verification, false)) continue;

        const lightInfo = this.samplePaperInterior(finalCorners);
        if (!lightInfo || lightInfo.paleRatio < 0.46) continue;

        const Hproj = uvToScreenHomography(finalCorners);
        const finalBrackets: CardAnchors = CARD_DESIGN.brackets.map((sp, i) => {
          const b = brackets[i];
          if (b.locked) return { x: b.x, y: b.y, confidence: b.confidence, status: "locked" as const };
          const p = Hproj ? applyHomography(Hproj, sp.u, sp.v) : { x: b.x, y: b.y };
          return { x: p.x, y: p.y, confidence: 0.45, status: "imagined" as const };
        }) as CardAnchors;

        const outerAnchors: CardAnchors = finalCorners.map((c, i) => ({
          x: c.x,
          y: c.y,
          confidence: finalBrackets[i].confidence,
          status: finalBrackets[i].status,
        })) as CardAnchors;

        let score = verification.total * 0.68 + (lockedBrackets.length / 4) * 0.20 + Math.max(0, 1 - pose.reprojError / 8) * 0.12;
        if (previous) {
          const d =
            (Math.hypot(finalCorners[0].x - previous[0].x, finalCorners[0].y - previous[0].y) +
              Math.hypot(finalCorners[1].x - previous[1].x, finalCorners[1].y - previous[1].y) +
              Math.hypot(finalCorners[2].x - previous[2].x, finalCorners[2].y - previous[2].y) +
              Math.hypot(finalCorners[3].x - previous[3].x, finalCorners[3].y - previous[3].y)) /
            (4 * Math.hypot(w, h));
          score += Math.max(0, 1 - d * 3.5) * 0.10;
        }

        const result: DetectionResult = {
          corners: finalCorners,
          anchors: outerAnchors,
          pose,
          mode: "detected",
          confidence: Math.min(1, verification.total),
          light: this.estimateEnvironment(finalCorners, lightInfo),
          fiducials: {
            brackets: finalBrackets,
            qrCorners: qrLocal?.corners ?? (Hproj ? projectQrFromH(Hproj) : finalCorners),
            qrFinders: null,
            verification,
          },
        };
        if (!best || score > best.score) best = { result, score };
      }
    }

    return best;
  }

  /* ==========================================================================
   * Striped-Border-Aware Outer Edge Refiner (Fallback During Heavy Blur)
   * ========================================================================== */

  private refineCardOuterEdges(
    corners: CardCorners,
    paperRef: PaperStats,
    allowThreeOfFour: boolean,
    wideInit = false,
  ): { corners: CardCorners; missingSide: number } | null {
    const cx = (corners[0].x + corners[1].x + corners[2].x + corners[3].x) / 4;
    const cy = (corners[0].y + corners[1].y + corners[2].y + corners[3].y) / 4;
    const cardW = (Math.hypot(corners[1].x - corners[0].x, corners[1].y - corners[0].y) +
      Math.hypot(corners[2].x - corners[3].x, corners[2].y - corners[3].y)) * 0.5;
    const cardH = (Math.hypot(corners[3].x - corners[0].x, corners[3].y - corners[0].y) +
      Math.hypot(corners[2].x - corners[1].x, corners[2].y - corners[1].y)) * 0.5;

    const lines: (Line | null)[] = [null, null, null, null];
    const minEdge = Math.max(8, paperRef.luma * 0.05);

    for (let s = 0; s < 4; s++) {
      const a = corners[s], b = corners[(s + 1) % 4];
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      if (len < 14) continue;
      let nx = -(b.y - a.y) / len, ny = (b.x - a.x) / len;
      if ((cx - a.x) * nx + (cy - a.y) * ny < 0) { nx = -nx; ny = -ny; }

      const isFoldCrease = s === 0; /* Top edge = fold crease (cream on both sides, no red/green border!) */
      const isHoriz = s === 0 || s === 2;
      /* Scale perpendicular search radius by the PERPENDICULAR card span so grazing-angle horizontal
         edges never jump onto ruled wish lines above the fold crease or caption text inside! */
      const perpSpan = isHoriz ? cardH : cardW;
      const deepDist = Math.max(5, Math.min(10, Math.round(perpSpan * 0.16)));
      const samples = Math.max(14, Math.min(40, Math.round(len / 4)));
      const radius = wideInit
        ? isHoriz
          ? Math.max(10, Math.min(26, Math.round(perpSpan * 0.34)))
          : Math.max(18, Math.min(48, Math.round(perpSpan * 0.16)))
        : isFoldCrease
          ? Math.max(5, Math.min(10, Math.round(perpSpan * 0.13)))
          : isHoriz
            ? Math.max(6, Math.min(12, Math.round(perpSpan * 0.15)))
            : Math.max(7, Math.min(16, Math.round(perpSpan * 0.075)));

      const priorWeight = wideInit ? 0.12 : isFoldCrease ? 0.30 : 0.22;
      const pts: WeightedPoint[] = [];
      const respLen = radius * 2 + 1;
      const scores = new Float32Array(respLen);

      for (let k = 0; k < samples; k++) {
        const t = 0.08 + (0.84 * (k + 0.5)) / samples;
        const sx = a.x + (b.x - a.x) * t;
        const sy = a.y + (b.y - a.y) * t;
        let maxScore = 0;
        let bestIdx = radius;

        for (let di = 0; di < respLen; di++) {
          const d = di - radius;
          const x = sx + nx * d, y = sy + ny * d;
          const g = isFoldCrease
            ? this.foldCreaseResponse(x, y, nx, ny, paperRef)
            : this.stripedEdgeResponse(x, y, nx, ny, paperRef, deepDist);
          const prior = 1 - priorWeight * (Math.abs(d) / (radius + 1));
          const wScore = g * prior;
          scores[di] = wScore;
          if (wScore > maxScore) {
            maxScore = wScore;
            bestIdx = di;
          }
        }
        if (maxScore < minEdge) continue;

        /* For striped outer borders, prefer the OUTERMOST strong local peak so we lock onto
           the card's true outer silhouette rather than the inner edge of the candy-cane stripe!
           For the top fold crease (s=0), prefer the INNERMOST strong local peak (scanning from the
           blank scene interior outward) so we NEVER jump past the fold crease onto ruled writing lines! */
        if (!isFoldCrease && bestIdx > 1) {
          const outerThresh = maxScore * 0.70;
          for (let di = 1; di < bestIdx; di++) {
            if (scores[di] >= outerThresh && scores[di] >= scores[di - 1] && scores[di] >= scores[di + 1]) {
              bestIdx = di;
              maxScore = scores[di];
              break;
            }
          }
        } else if (isFoldCrease && bestIdx < respLen - 2) {
          const innerThresh = maxScore * 0.62;
          for (let di = respLen - 2; di > bestIdx; di--) {
            if (scores[di] >= innerThresh && scores[di] >= scores[di - 1] && scores[di] >= scores[di + 1]) {
              bestIdx = di;
              maxScore = scores[di];
              break;
            }
          }
        }

        /* Parabolic sub-pixel peak refinement */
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
    return { corners: out as CardCorners, missingSide };
  }

  /** Edge response for Left/Right/Bottom outer edges: locks onto the OUTER card silhouette (not inner stripe!). */
  private stripedEdgeResponse(
    x: number,
    y: number,
    nx: number,
    ny: number,
    paperRef: PaperStats,
    deepDist: number,
  ): number {
    const { w, h, rgba, gray, pale } = this;
    const inX = x + nx * 1.5, inY = y + ny * 1.5;
    const deepX = x + nx * deepDist, deepY = y + ny * deepDist;
    const outX = x - nx * 2.0, outY = y - ny * 2.0;
    const out2X = x - nx * 4.0, out2Y = y - ny * 4.0;
    if (
      inX < 1 || inY < 1 || inX >= w - 2 || inY >= h - 2 ||
      outX < 1 || outY < 1 || outX >= w - 2 || outY >= h - 2 ||
      deepX < 1 || deepY < 1 || deepX >= w - 2 || deepY >= h - 2
    ) {
      return 0;
    }
    /* deeper inside the border should be clean cream paper */
    const deepIdx = (deepY | 0) * w + (deepX | 0);
    if (gray[deepIdx] < paperRef.luma * 0.48 || pale[deepIdx] === 0) return 0;

    /* Reject inner edge of the candy-cane border: only reject true saturated crimson-red or forest-green
       border ink (never warm brown wood or beige surfaces whose r-g ~ 35-42 has lower r/g ratio!). */
    const isStripeColor = (pOff: number): boolean => {
      const r = rgba[pOff], g = rgba[pOff + 1], b = rgba[pOff + 2];
      const isCrimson = r > 65 && r - g > 42 && r > g * 1.55 && r > b * 1.55;
      const isForest = g > 38 && g - r > 12 && g - b > 8;
      return isCrimson || isForest;
    };

    const outIdx = (outY | 0) * w + (outX | 0);
    const outP = outIdx * 4;
    if (isStripeColor(outP)) return 0;
    if (out2X >= 1 && out2Y >= 1 && out2X < w - 2 && out2Y < h - 2) {
      const out2P = ((out2Y | 0) * w + (out2X | 0)) * 4;
      if (isStripeColor(out2P)) return 0;
    }

    const inIdx = (inY | 0) * w + (inX | 0);
    const inP = inIdx * 4;
    const lDiff = Math.abs(this.sampleGray(inX, inY) - this.sampleGray(outX, outY));
    const cDiff =
      (Math.abs(rgba[inP] - rgba[outP]) + Math.abs(rgba[inP + 1] - rgba[outP + 1]) + Math.abs(rgba[inP + 2] - rgba[outP + 2])) /
      3;
    /* Bonus when inside pixel is actual red/green candy-cane border ink transitioning from background */
    const stripeBonus = isStripeColor(inP) ? 1.55 : 1.0;
    return (lDiff * 0.7 + cDiff * 0.65) * stripeBonus;
  }

  /** Edge response for the Top fold crease (shadow valley or shading step between flat and upright halves). */
  private foldCreaseResponse(x: number, y: number, nx: number, ny: number, paperRef: PaperStats): number {
    const { w, h } = this;
    if (x < 4 || y < 4 || x >= w - 4 || y >= h - 4) return 0;
    const c = this.sampleGray(x, y);
    const pIn = this.sampleGray(x + nx * 2.8, y + ny * 2.8);
    const pIn2 = this.sampleGray(x + nx * 5.5, y + ny * 5.5);
    const pOut = this.sampleGray(x - nx * 2.8, y - ny * 2.8);
    if (pIn < paperRef.luma * 0.50 || pIn2 < paperRef.luma * 0.48) return 0;
    const valley = Math.min(pIn, pOut) - c;
    const step = Math.abs(pIn - pOut);
    return Math.max(valley > 3.5 ? valley * 2.2 : 0, step > 9 ? step * 0.95 : 0);
  }

  /* ==========================================================================
   * 5 Interior Fiducial ZNCC Patch Templates (4 L-Brackets + QR Center)
   * ========================================================================== */

  private captureFiducialTemplates(corners: CardCorners, reset: boolean) {
    const H = uvToScreenHomography(corners);
    if (!H) return;
    const uvs: [number, number][] = [
      ...CARD_DESIGN.brackets.map((b) => [b.u, b.v] as [number, number]),
      [CARD_DESIGN.qr.centerU, CARD_DESIGN.qr.centerV],
    ];
    for (let i = 0; i < 5; i++) {
      const pt = applyHomography(H, uvs[i][0], uvs[i][1]);
      const cx = Math.round(pt.x), cy = Math.round(pt.y);
      if (cx < PATCH_RAD + 1 || cy < PATCH_RAD + 1 || cx >= this.w - PATCH_RAD - 1 || cy >= this.h - PATCH_RAD - 1) {
        if (reset) this.fiducialTemplates[i] = null;
        continue;
      }
      const patch = this.extractNormalizedPatch(cx, cy);
      if (!patch) continue;
      const existing = this.fiducialTemplates[i];
      if (reset || !existing) {
        this.fiducialTemplates[i] = patch;
      } else {
        let norm2 = 0;
        for (let k = 0; k < PATCH_SIZE; k++) {
          existing[k] = existing[k] * 0.82 + patch[k] * 0.18;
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
    let mean = 0, idx = 0;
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
    if (varSum < 140) return null;
    const inv = 1 / Math.sqrt(varSum);
    for (let k = 0; k < PATCH_SIZE; k++) buf[k] *= inv;
    return buf;
  }

  private matchTemplate(center: Point, tmpl: Float32Array, radius: number): { pt: Point; score: number } | null {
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
      if (varSum < 120) return -1;
      return dot / Math.sqrt(varSum);
    };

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

  /* ==========================================================================
   * Interior Paper Sampling & Low-Level Pixel Helpers
   * ========================================================================== */

  private samplePaperInterior(corners: CardCorners): PaperStats | null {
    const { w, h, rgba, gray, pale } = this;
    const samples: { r: number; g: number; b: number; luma: number }[] = [];
    let paleHits = 0, total = 0;

    for (let gy = 0; gy < 5; gy++) {
      const v = 0.14 + gy * 0.18;
      for (let gx = 0; gx < 5; gx++) {
        const u = 0.14 + gx * 0.18;
        /* skip central QR zone when estimating ambient cream paper color */
        if (u > 0.42 && u < 0.58 && v > 0.36 && v < 0.64) continue;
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
    const lo = Math.floor(samples.length * 0.45);
    const hi = Math.max(lo + 1, Math.floor(samples.length * 0.92));
    let sr = 0, sg = 0, sb = 0, sl = 0;
    for (let i = lo; i < hi; i++) {
      sr += samples[i].r; sg += samples[i].g; sb += samples[i].b; sl += samples[i].luma;
    }
    const count = hi - lo;
    const spread = samples[hi - 1].luma - samples[Math.floor(samples.length * 0.20)].luma;
    return { r: sr / count, g: sg / count, b: sb / count, luma: sl / count, paleRatio: paleHits / total, spread };
  }

  /** Fallback paper sampler around the QR quiet zone for macro close-ups where outer card flanks are off-screen. */
  private samplePaperNearQr(H: number[]): PaperStats | null {
    const { w, h, rgba, gray, pale } = this;
    const samples: { r: number; g: number; b: number; luma: number }[] = [];
    let paleHits = 0, total = 0;
    const pts: [number, number][] = [
      [0.39, 0.40], [0.39, 0.46], [0.39, 0.52],
      [0.61, 0.40], [0.61, 0.46], [0.61, 0.52],
      [0.45, 0.34], [0.50, 0.34], [0.55, 0.34],
      [0.42, 0.34], [0.58, 0.34], [0.35, 0.46], [0.65, 0.46],
    ];
    for (const [u, v] of pts) {
      const p = applyHomography(H, u, v);
      const x = Math.round(p.x), y = Math.round(p.y);
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      total++;
      const idx = y * w + x;
      if (pale[idx] === 1) paleHits++;
      const pp = idx * 4;
      samples.push({ r: rgba[pp], g: rgba[pp + 1], b: rgba[pp + 2], luma: gray[idx] });
    }
    if (total < 4) return null;
    samples.sort((a, b) => a.luma - b.luma);
    const lo = Math.floor(samples.length * 0.35);
    const hi = Math.max(lo + 1, samples.length);
    let sr = 0, sg = 0, sb = 0, sl = 0;
    for (let i = lo; i < hi; i++) {
      sr += samples[i].r; sg += samples[i].g; sb += samples[i].b; sl += samples[i].luma;
    }
    const count = hi - lo;
    return {
      r: sr / count,
      g: sg / count,
      b: sb / count,
      luma: sl / count,
      paleRatio: paleHits / total,
      spread: samples[hi - 1].luma - samples[0].luma,
    };
  }

  private buildIntegralImage() {
    const { w, h, gray, integral } = this;
    const stride = w + 1;
    integral.fill(0, 0, stride);
    for (let y = 0; y < h; y++) {
      let rowSum = 0;
      const gRow = y * w;
      const iRow = (y + 1) * stride;
      const prevRow = y * stride;
      integral[iRow] = 0;
      for (let x = 0; x < w; x++) {
        rowSum += gray[gRow + x];
        integral[iRow + x + 1] = integral[prevRow + x + 1] + rowSum;
      }
    }
  }

  /**
   * Calibrated real-time room lighting & environment estimation (<0.1ms):
   * - Uses the Milka Boo card's known neutral-daylight paper albedo (229, 226, 217) as a live
   *   color-checker reference card to solve the exact color temperature of the room's light source.
   * - Measures brightness gradient across the uniform cream card flanks + surrounding room border
   *   to steer the 3D key light direction & shadow contrast to match the real room.
   */
  private estimateEnvironment(corners: CardCorners, paper: PaperStats): CardLightSample {
    const { w, h, rgba, gray } = this;
    const pr = paper.r / 255;
    const pg = paper.g / 255;
    const pb = paper.b / 255;
    const pl = paper.luma / 255;

    /* Calibrated illuminant color = observed paper / true cream card albedo (0.898, 0.886, 0.851) */
    const rawR = pr / 0.898;
    const rawG = pg / 0.886;
    const rawB = pb / 0.851;
    const maxRaw = Math.max(0.05, rawR, rawG, rawB);
    /* clamp extreme channel imbalance so auto-white-balance quirks never produce harsh colour casts */
    const illumR = Math.max(0.62, Math.min(1.0, rawR / maxRaw));
    const illumG = Math.max(0.62, Math.min(1.0, rawG / maxRaw));
    const illumB = Math.max(0.60, Math.min(1.0, rawB / maxRaw));

    /* Sample surrounding room pixels along upper frame & edges for ambient sky color + room light side */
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
      roomR = pr; roomG = pg; roomB = pb; roomL = pl;
    }

    /* Estimate dominant light direction on the card plane from shading gradient across the clean cream flanks */
    const H = uvToScreenHomography(corners);
    let cardGradX = 0;
    let cardGradY = 0;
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
        return cnt > 0 ? sum / cnt : pl;
      };
      const lFlank = sampleZone(0.14, 0.34, 0.25, 0.75);
      const rFlank = sampleZone(0.66, 0.86, 0.25, 0.75);
      const backBand = sampleZone(0.16, 0.84, 0.14, 0.28);
      const frontBand = sampleZone(0.16, 0.84, 0.70, 0.84);
      const denom = Math.max(0.18, pl);
      cardGradX = ((rFlank - lFlank) / denom) * 4.0;
      cardGradY = ((backBand - frontBand) / denom) * 3.5;
    }

    const roomBiasX = leftCnt > 0 && rightCnt > 0 ? (roomRightL / rightCnt - roomLeftL / leftCnt) * 1.4 : 0;
    const lightDirX = Math.max(-1, Math.min(1, cardGradX * 0.75 + roomBiasX * 0.25));
    const lightDirY = Math.max(-1, Math.min(1, cardGradY));
    const gradMag = Math.hypot(lightDirX, lightDirY);
    const directness = Math.max(0.25, Math.min(1.0, 0.32 + gradMag * 0.55 + Math.max(0, pl - roomL) * 0.35));

    return {
      r: pr,
      g: pg,
      b: pb,
      luma: pl,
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

  private boxMean(x0: number, y0: number, x1: number, y1: number): number {
    const stride = this.w + 1;
    const s =
      this.integral[(y1 + 1) * stride + (x1 + 1)] -
      this.integral[y0 * stride + (x1 + 1)] -
      this.integral[(y1 + 1) * stride + x0] +
      this.integral[y0 * stride + x0];
    return s / ((x1 - x0 + 1) * (y1 - y0 + 1));
  }

  private sampleGray(x: number, y: number): number {
    const { w, h, gray } = this;
    if (x < 0 || y < 0 || x > w - 1.001 || y > h - 1.001) return 0;
    const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * w + x0;
    return (gray[i] * (1 - fx) + gray[i + 1] * fx) * (1 - fy) + (gray[i + w] * (1 - fx) + gray[i + w + 1] * fx) * fy;
  }
}

/* ==========================================================================
 * QR Ratio & Homography Helpers
 * ========================================================================== */

/** Fits a clamped 2D similarity transform (scale + rotation + translation) from >= 2 fiducial matches. */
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
  /* guard against wild single-frame noise: reject implausible per-frame scale (>25%) or spin (>25°) */
  if (scale < 0.78 || scale > 1.28 || Math.abs(Math.atan2(b, a)) > 0.45) return null;
  return {
    a,
    b,
    tx: mx1 - (a * mx0 - b * my0),
    ty: my1 - (b * mx0 + a * my0),
  };
}

function applySimilarity2D(s: Sim2D, p: Point): Point {
  return {
    x: s.a * p.x - s.b * p.y + s.tx,
    y: s.b * p.x + s.a * p.y + s.ty,
  };
}

/** True for saturated red stripes/stamp or forest-green stripes; false for neutral/warm-lit black & grey ink. */
function isRedOrGreenInk(c1: number, c2: number): boolean {
  return (c1 > 26 && c1 - c2 > 20) || (c1 < -10 && c2 < -10);
}

function checkFinderRatio(c: number[]): boolean {
  const total = c[0] + c[1] + c[2] + c[3] + c[4];
  if (total < 6 || total > 120) return false;
  const mod = total / 7;
  const maxVar = Math.max(0.85, mod * 0.62);
  return (
    Math.abs(c[0] - mod) <= maxVar &&
    Math.abs(c[1] - mod) <= maxVar &&
    Math.abs(c[2] - 3 * mod) <= maxVar * 2.3 &&
    Math.abs(c[3] - mod) <= maxVar &&
    Math.abs(c[4] - mod) <= maxVar
  );
}

/** Homography mapping normalized card coordinates (u, v) in [0, 1]^2 -> screen (x, y). */
function uvToScreenHomography(corners: CardCorners): number[] | null {
  return fitHomographyFromCorrespondences([
    { u: 0, v: 0, x: corners[0].x, y: corners[0].y, weight: 1 },
    { u: 1, v: 0, x: corners[1].x, y: corners[1].y, weight: 1 },
    { u: 1, v: 1, x: corners[2].x, y: corners[2].y, weight: 1 },
    { u: 0, v: 1, x: corners[3].x, y: corners[3].y, weight: 1 },
  ]);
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

function projectQrFromH(H: number[]): CardCorners {
  const { u0, u1, v0, v1 } = CARD_DESIGN.qr;
  return [
    applyHomography(H, u0, v0),
    applyHomography(H, u1, v0),
    applyHomography(H, u1, v1),
    applyHomography(H, u0, v1),
  ];
}

/**
 * Builds a noise-resistant AFFINE mapping (h6=0, h7=0) from normalized card (u, v) to screen (x, y)
 * directly from the QR code's 4 corners [TL, TR, BR, BL].
 */
function affineFromQrCorners(qr: CardCorners): number[] {
  const cx = (qr[0].x + qr[1].x + qr[2].x + qr[3].x) * 0.25;
  const cy = (qr[0].y + qr[1].y + qr[2].y + qr[3].y) * 0.25;
  /* mean horizontal and vertical edge vectors of the QR box */
  const ux = ((qr[1].x - qr[0].x) + (qr[2].x - qr[3].x)) * 0.5 / CARD_DESIGN.qr.widthU;
  const uy = ((qr[1].y - qr[0].y) + (qr[2].y - qr[3].y)) * 0.5 / CARD_DESIGN.qr.widthU;
  const vx = ((qr[3].x - qr[0].x) + (qr[2].x - qr[1].x)) * 0.5 / CARD_DESIGN.qr.heightV;
  const vy = ((qr[3].y - qr[0].y) + (qr[2].y - qr[1].y)) * 0.5 / CARD_DESIGN.qr.heightV;
  const ox = cx - ux * CARD_DESIGN.qr.centerU - vx * CARD_DESIGN.qr.centerV;
  const oy = cy - uy * CARD_DESIGN.qr.centerU - vy * CARD_DESIGN.qr.centerV;
  return [ux, vx, ox, uy, vy, oy, 0, 0, 1];
}

/**
 * Weighted Direct Linear Transform (normal equations with h8 = 1) for 4+ (u, v) -> (x, y) correspondences.
 * Uses centered coordinates internally for numerical stability.
 */
function fitHomographyFromCorrespondences(corrs: Correspondence[]): number[] | null {
  if (corrs.length < 4) return null;
  if (corrs.length === 4) {
    /* exact 8x8 solve */
    const m: number[][] = [];
    for (let i = 0; i < 4; i++) {
      const { u, v, x, y } = corrs[i];
      m.push([u, v, 1, 0, 0, 0, -u * x, -v * x, x]);
      m.push([0, 0, 0, u, v, 1, -u * y, -v * y, y]);
    }
    const h = solveLinear8(m);
    return h ? [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1] : null;
  }

  /* over-determined weighted least-squares (A^T W A) h = A^T W b */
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
 * Line Fitting & Polygon Geometry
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

/** Monotone chain convex hull -> minimum-area oriented bounding rectangle (clockwise in screen-Y-down). */
function fitMinAreaRect(points: Point[]): CardCorners | null {
  if (points.length < 4) return null;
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
  if (hull.length < 3) return null;

  let bestArea = Infinity;
  let bestRect: CardCorners | null = null;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i], b = hull[(i + 1) % hull.length];
    const ex = b.x - a.x, ey = b.y - a.y;
    const len = Math.hypot(ex, ey);
    if (len < 1e-5) continue;
    const ux = ex / len, uy = ey / len;
    const vx = -uy, vy = ux;
    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    for (const p of hull) {
      const pu = p.x * ux + p.y * uy;
      const pv = p.x * vx + p.y * vy;
      if (pu < minU) minU = pu;
      if (pu > maxU) maxU = pu;
      if (pv < minV) minV = pv;
      if (pv > maxV) maxV = pv;
    }
    const area = (maxU - minU) * (maxV - minV);
    if (area < bestArea) {
      bestArea = area;
      const toPt = (u: number, v: number): Point => ({ x: u * ux + v * vx, y: u * uy + v * vy });
      const rect: Point[] = [toPt(minU, minV), toPt(maxU, minV), toPt(maxU, maxV), toPt(minU, maxV)];
      let twice = 0;
      for (let k = 0; k < 4; k++) twice += rect[k].x * rect[(k + 1) % 4].y - rect[(k + 1) % 4].x * rect[k].y;
      if (twice < 0) rect.reverse();
      bestRect = rect as CardCorners;
    }
  }
  return bestRect;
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

/** Projects outer card corners safely even during macro close-ups when a corner approaches the camera plane. */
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

/**
 * Solves 6-DoF planar pose over arbitrary weighted fiducial correspondences (4 L-brackets + QR corners)
 * using symmetric homography initialization + Levenberg-Marquardt reprojection refinement.
 */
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
  if (t[2] < 0.15) return null;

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
