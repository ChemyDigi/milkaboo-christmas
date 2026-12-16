/**
 * Finds the scene half of the Milka Boo Christmas card: the flat half with the QR code, framed by
 * four printed corner brackets. Nothing else in the picture is ever reported: not the lined half
 * of the card, not the table, not another sheet of paper.
 *
 * The method is "guess, then check against the print":
 *
 *  A guess at where the card lies comes from one of four places:
 *   - where it was in the previous frame;
 *   - four L-shaped marks that point at each other in a ring. Each bracket's arms lie along the
 *     sides of one rectangle, so from any viewpoint an arm of one bracket aims straight at the next
 *     bracket (straight lines stay straight in a photograph). Nothing else around does that;
 *   - two such marks at the ends of one side. Seen from low down the two far brackets shrink to
 *     little hooks that no longer read as L shapes, but the near pair still does. Their free arms
 *     show which way the other two sides run; the far brackets are the small dark marks out along
 *     them (or, failing that, a range of distances is tried);
 *   - one such mark alone, with three small dark marks where its arms say the others must be.
 *
 *  Every guess is then checked the same way:
 *   1. each bracket is looked for near where the guess puts it, by sliding its expected outline
 *      over the grey picture: along the centre line of each arm it must be darker than the paper
 *      on both sides and stop at both ends. That reads a sharp black bracket and a far one blurred
 *      to a pale bar alike, and the fat pieces of the border do not pass. At least two must show
 *      both arms. One may be missing altogether (lost in the fold's shadow, or under a thumb): it
 *      is then placed where a flat card through the other three must have it;
 *   2. the inside must match the print: the QR block in its place, clean paper beside and above
 *      it, the caption under it. This is also what tells the fold side from the reader's side;
 *   3. the whole thing must be a flat rectangle of the card's proportions as seen through a phone
 *      lens;
 *   4. the sides of the bracket rectangle are measured to a fraction of a pixel from the grey
 *      picture, through the dark centre of both arms on each side.
 *
 * Everything is measured against the white of the paper right there, never in fixed grey levels,
 * and nothing outside the scene half is used: the table, the background and the light can be
 * anything. The card's grey stripes (0.85 to 0.9 of the white) are told from its black print by
 * how much darker than the paper each is.
 *
 * Pure arithmetic on pixel buffers: no DOM, no three.js.
 */

import { CARD_DESIGN } from "./cardDesign";

export type FinderPoint = { x: number; y: number };

export type BracketCard = {
  /** Centre-line corner of each bracket, in the order of CARD_DESIGN.brackets: TL, TR, BR, BL. */
  vertices: [FinderPoint, FinderPoint, FinderPoint, FinderPoint];
  /** Whether each bracket was seen in the picture (false: placed from the other three). */
  seen: [boolean, boolean, boolean, boolean];
  /** Card (u, v) to picture homography, row-major 3x3. */
  H: number[];
  /**
   * Set when a bracket was not seen: where the centre of the QR block (CARD_DESIGN.qr) is in the
   * picture. With three brackets it fixes the card's pose; the unseen bracket's place is a guess.
   */
  qrCentre: FinderPoint | null;
  /** 0..1: how well the inside matches the print. */
  score: number;
  qrInk: number;
  textInk: number;
  cleanInk: number;
  /** How many of the eight bracket arms were found in place (two for each bracket seen). */
  arms: number;
  /** Where the guess came from. */
  source: "previous" | "ring" | "pair" | "seed";
};

/**
 * Where the four bracket corners of a flat card would be in the picture, given some points of the
 * card that are known (card u, v and picture x, y) and a rough idea of all four. The finder cannot
 * work this out itself (it needs the lens); the tracker lends it the means.
 */
export type CardCompleter = (
  known: { u: number; v: number; x: number; y: number; weight: number }[],
  rough: FinderPoint[],
) => FinderPoint[] | null;

type LShape = {
  /** corner, from the two arm lines */
  cx: number;
  cy: number;
  /** unit directions of the two arms, pointing away from the corner */
  ax: number;
  ay: number;
  bx: number;
  by: number;
  /** arm lengths */
  la: number;
  lb: number;
};

type Quad = [FinderPoint, FinderPoint, FinderPoint, FinderPoint];
/** `sure`: both arms of the bracket were read in the grey picture, which nothing else on the card passes for. */
type Located = { p: FinderPoint; found: boolean; sure?: boolean };

const BLOCK = 8;
/**
 * A pixel is ink (the black of the brackets, the QR block, the caption, the border's colours) when
 * it is darker than this share of the brightest paper nearby. The card's grey stripes are about
 * 0.85 to 0.9 of the white between them and must stay clear of both levels below.
 */
const INK_RATIO = 0.66;
/**
 * ...and a "mark" when it is darker than this: in a soft picture the QR block and the caption blur
 * to a mid grey that is no longer ink, but is still plainly darker than any stripe.
 */
const MARK_RATIO = 0.77;
/** ...and that paper is at least this bright: keeps dark tables and shadows from being "paper". */
const MIN_PAPER = 45;
/** Paper, white or grey-striped, is within this share of the brightest paper nearby (print, and most cloth and wood grain, are not). */
const FLAT_RATIO = 0.78;
/**
 * How much darker than the paper on both sides a stroke pixel must be: a share of the paper's
 * brightness, and at least this many grey levels. The card's own grey stripes are 10 to 15%
 * darker than the white between them (and narrow enough, far off, to look like strokes): they
 * must stay under this with sensor noise on top. The brackets are black.
 */
const STROKE_STEP = 0.22;
const STROKE_MIN_STEP = 10;
/** A stroke pixel counts only with this share of paper in the square of this half-size around it. */
const PAPER_RAD = 7;
const PAPER_SHARE = 0.3;
const PAPER_SHARE_DARK = 0.14;
const DARK_RATIO = 0.62;
const MAX_SHAPES = 260;
const MAX_RINGS = 200;
const MAX_PAIRS = 12;
const MAX_MARKS = 500;
/** Marks tried as the far bracket on each side of a pair (the best lined-up ones). */
const PAIR_MARKS = 5;
/** A bracket read as an L can seed a search by itself when its arms are at least this long, in pixels... */
const SEED_MIN_ARM = 5;
const MAX_SEEDS = 8;
/** ...and its neighbours are looked for between this many and this many of its arm-lengths away (in print: 11 and 17). */
const SEED_NEAR = 4.5;
const SEED_FAR = 27;
/** Lengths tried for the unseen sides when only one side's two brackets were read (see checkPair). */
const PAIR_MIN = 0.3;
const PAIR_GROWTH = 1.1;
const PAIR_STEPS = 22;
/** Furthest a guessed bracket of a pair is looked for from its guessed place, as a share of the picture's long side. */
const PAIR_REACH = 0.05;
/** Places tried for the cut between a bracket's two arms. */
const CUT_BINS = 16;
/**
 * How far from its expected place a bracket is looked for while the card is followed, as a share of
 * the frame's long side: at most, and when the card has been still (it grows with the card's speed).
 */
const TRACK_REACH = 0.035;
const TRACK_REACH_STILL = 0.008;

const D = CARD_DESIGN;
const BRACKET_UV: [number, number][] = D.brackets.map((b) => [b.u, b.v] as [number, number]);
/** Height / width of the rectangle the four bracket corners make. */
const BRACKET_RECT_ASPECT =
  (((D.brackets[2].v + D.brackets[3].v - D.brackets[0].v - D.brackets[1].v) / 2) * D.aspect) /
  ((D.brackets[1].u + D.brackets[2].u - D.brackets[0].u - D.brackets[3].u) / 2);
const UNIT_SQUARE: [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];
/** How much darker than clean paper (as a share of its brightness) the caption band must be when no letter reads as ink. */
const TEXT_SHADE = 0.02;
/** A faint bracket's bar must be darker than the paper beside it by this share of the paper's brightness (and at least FAINT_MIN_STEP grey levels). */
const FAINT_STEP = 0.07;
const FAINT_MIN_STEP = 6;
/** The paper on the darker side of a stroke is at least this share as much lighter than the stroke as on the other side. */
const FLANK_BALANCE = 0.45;
/** An arm shorter than this many pixels is too small to look for at all; one at least SURE_ARM long is read with confidence. */
const FAINT_MIN_ARM = 2.5;
const SURE_ARM = 4;
/** Places that fit a bracket at least this well, compared with the best, are taken to be as good: the innermost of them wins. */
const FAINT_RIVAL = 0.4;
/** Darker than this share of the stripes, just inside what was taken for a bracket's corner, is ink that should not be there. */
const INSIDE_DARK = 0.8;
/** A bracket nearer than this to the edge of the picture is not read. */
const EDGE_MARGIN = 6;

export class BracketFinder {
  private w = 0;
  private h = 0;
  private gray: Uint8Array = new Uint8Array(0);
  private focal = 500;
  private ink = new Uint8Array(0);
  private thin = new Uint8Array(0);
  private paperSum = new Int32Array(0);
  private seenPx = new Uint8Array(0);
  private white = new Uint8Array(0);
  private bw = 0;
  private bh = 0;
  private blockMax = new Uint8Array(0);
  private blockPaper = new Uint8Array(0);
  /** the window of the frame the maps were last built for */
  private rx0 = 0;
  private ry0 = 0;
  private rx1 = 0;
  private ry1 = 0;
  private stack = new Int32Array(0);
  private comp = new Int32Array(0);
  private moments = new Float64Array(CUT_BINS * 6);
  private faintFits = new Float32Array(129 * 129);
  private insides = new Float32Array(32);
  /** Every small dark mark of the last full search: middle of its box, and the box's longer side. */
  private marks: { x: number; y: number; size: number }[] = [];
  /** Set by the tracker: lets the finder place a bracket it cannot see from the three it can. */
  complete: CardCompleter | null = null;
  /** The card as last reported, while it is being followed, and how far each bracket had moved. */
  private last: BracketCard | null = null;
  private lastMove: FinderPoint[] | null = null;
  /** What the last frame's search looked at, for the debug overlay. */
  lastShapes: FinderPoint[] = [];

  private resize(w: number, h: number) {
    if (w === this.w && h === this.h) return;
    this.w = w;
    this.h = h;
    const n = w * h;
    this.ink = new Uint8Array(n);
    this.thin = new Uint8Array(n);
    this.paperSum = new Int32Array((w + 1) * (h + 1));
    this.seenPx = new Uint8Array(n);
    this.white = new Uint8Array(n);
    this.bw = Math.ceil(w / BLOCK);
    this.bh = Math.ceil(h / BLOCK);
    this.blockMax = new Uint8Array(this.bw * this.bh);
    this.blockPaper = new Uint8Array(this.bw * this.bh);
    this.stack = new Int32Array(n);
    this.comp = new Int32Array(4096);
  }

  /** True where the last frame has ink (`thinMap`: where it has a thin stroke). */
  inkAt(x: number, y: number, thinMap = false): boolean {
    const ix = Math.round(x), iy = Math.round(y);
    if (ix < this.rx0 || iy < this.ry0 || ix >= this.rx1 || iy >= this.ry1) return false;
    return thinMap ? this.thin[iy * this.w + ix] === 1 : this.ink[iy * this.w + ix] === 2;
  }

  /**
   * Looks for the card in one grey frame. `focal` is the lens's focal length in pixels of this
   * frame. `previous`, when given, is the card-to-picture homography found a moment ago.
   */
  find(gray: Uint8Array, w: number, h: number, focal: number, previous: number[] | null = null): BracketCard | null {
    this.resize(w, h);
    this.gray = gray;
    this.focal = focal;
    this.lastShapes = [];
    if (!previous) {
      this.last = null;
      this.lastMove = null;
    }

    /* 1. still where it was a moment ago? Only the part of the picture around it is looked at. */
    if (previous) {
      /* A hand moves smoothly: the card is expected where its last move would carry it, and looked
         for only a short way from there. Being stingy with that distance matters: the border's
         corner pieces sit right beside the brackets and look just like them. */
      let guess = previous;
      let reach = Math.max(6, Math.max(w, h) * TRACK_REACH);
      const last = this.last, move = this.lastMove;
      if (last && move) {
        const speed = Math.max(...move.map((m) => Math.hypot(m.x, m.y)));
        const carried = homographyFrom4(BRACKET_UV, last.vertices.map((p, i) => ({ x: p.x + move[i].x, y: p.y + move[i].y })));
        if (carried && speed < reach * 1.5) {
          guess = carried;
          reach = Math.min(reach, Math.max(w, h) * TRACK_REACH_STILL + speed * 0.5);
        }
      }
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const [u, v] of UNIT_SQUARE) {
        const p = applyH(guess, u, v);
        if (p.x < x0) x0 = p.x;
        if (p.x > x1) x1 = p.x;
        if (p.y < y0) y0 = p.y;
        if (p.y > y1) y1 = p.y;
      }
      const pad = reach + 3 * BLOCK;
      if (x1 - x0 < w * 3 && y1 - y0 < h * 3) {
        this.buildMaps(Math.max(0, x0 - pad), Math.max(0, y0 - pad), Math.min(w, x1 + pad), Math.min(h, y1 + pad), false);
        const kept = this.follow(guess, reach);
        if (kept) return this.remember(this.refine(kept));
      }
    }
    this.last = null;
    this.lastMove = null;
    this.buildMaps(0, 0, w, h, true);

    /* 2. a ring of four brackets */
    let best: BracketCard | null = null;
    const shapes = this.findLShapes();
    this.lastShapes = shapes.map((s) => ({ x: s.cx, y: s.cy }));
    const { rings, pairs } = this.findRings(shapes);
    for (const ring of rings) {
      const card = this.checkAllWaysUp(ring);
      if (card && better(card, best)) best = card;
    }
    if (best) return this.remember(this.refine(best));

    /* 3. two brackets at the ends of one side */
    for (const [i, a, j, b] of pairs) {
      const card = this.checkPair(shapes[i], a, shapes[j], b);
      if (card && better(card, best)) best = card;
    }
    if (best) return this.remember(this.refine(best));

    /* 4. one bracket read as an L (the nearest is always the clearest), the other three as plain
       dark marks: from low down, in a soft picture, they are too small to show their shape */
    const seeds = shapes
      .filter((sh) => sh.la >= SEED_MIN_ARM && sh.lb >= SEED_MIN_ARM)
      .sort((p, q) => q.la + q.lb - (p.la + p.lb))
      .slice(0, MAX_SEEDS);
    for (const seed of seeds) {
      const card = this.checkSeed(seed);
      if (card && better(card, best)) best = card;
    }
    return best ? this.remember(this.refine(best)) : null;
  }

  /**
   * One bracket is known, corner and both arms. The brackets next to it lie out along its two
   * arms, some eleven to seventeen arm-lengths away, and the fourth across the card from it:
   * every way of picking three dark marks in those places is tried, and the one whose print
   * (the QR block where it belongs, clean paper beside it) looks best is checked in full.
   */
  private checkSeed(seed: LShape): BracketCard | null {
    let { ax, ay, la, bx, by, lb } = seed;
    /* walk round the card clockwise on screen: corner, along the first arm, across, back along the second */
    if (ax * by - ay * bx < 0) [ax, ay, la, bx, by, lb] = [bx, by, lb, ax, ay, la];
    const corner = { x: seed.cx, y: seed.cy };
    const firsts = this.marksAlong(corner.x, corner.y, ax, ay, la * SEED_NEAR, la * SEED_FAR);
    const seconds = this.marksAlong(corner.x, corner.y, bx, by, lb * SEED_NEAR, lb * SEED_FAR);
    if (!firsts.length || !seconds.length) return null;
    let bestH: number[] | null = null, bestGuess = 0.12, bestReach = 0;
    for (const m1 of firsts) {
      for (const m2 of seconds) {
        if (m1 === m2) continue;
        /* across the card: near where a parallelogram would close, give or take the perspective */
        const gx = m1.x + m2.x - corner.x, gy = m1.y + m2.y - corner.y;
        const span = Math.max(Math.hypot(m1.x - corner.x, m1.y - corner.y), Math.hypot(m2.x - corner.x, m2.y - corner.y));
        const across = this.marks
          .filter((m) => m !== m1 && m !== m2 && Math.hypot(m.x - gx, m.y - gy) < span * 0.5)
          .sort((p, q) => Math.hypot(p.x - gx, p.y - gy) - Math.hypot(q.x - gx, q.y - gy))
          .slice(0, PAIR_MARKS);
        for (const m3 of across) {
          const quad: Quad = [corner, { x: m1.x, y: m1.y }, { x: m3.x, y: m3.y }, { x: m2.x, y: m2.y }];
          if (!isConvexQuad(quad)) continue;
          for (let k = 0; k < 4; k++) {
            const uv: [number, number][] = [BRACKET_UV[k], BRACKET_UV[(k + 1) & 3], BRACKET_UV[(k + 2) & 3], BRACKET_UV[(k + 3) & 3]];
            const H = homographyFrom4(uv, quad);
            if (!H || !this.plausibleRectangle(H)) continue;
            const guess = this.quickInside(H);
            if (guess > bestGuess) {
              bestGuess = guess;
              bestH = H;
              bestReach = Math.max(m1.size, m2.size, m3.size) * 0.7 + 3;
            }
          }
        }
      }
    }
    if (!bestH) return null;
    return this.check(bestH, Math.max(6, Math.min(PAIR_REACH * Math.max(this.w, this.h), bestReach)), "seed");
  }

  private remember(card: BracketCard): BracketCard {
    const before = this.last;
    this.lastMove = before ? card.vertices.map((p, i) => ({ x: p.x - before.vertices[i].x, y: p.y - before.vertices[i].y })) : null;
    this.last = card;
    return card;
  }

  /**
   * Follows the card from the previous frame. The brackets are looked for near where they were;
   * then each is held against the other three: between two frames a moment apart the four corners
   * move together, so one that has jumped somewhere else (onto the border's corner piece next to
   * it, typically) shows up at once, and is looked for again exactly where the others say it must
   * be. A bracket that cannot be seen (a thumb on it) is carried along with the other three in the
   * same way. Two or more unseen: the card is lost, and found again from scratch.
   */
  private follow(previous: number[], reach: number): BracketCard | null {
    const last = this.last;
    const located = this.locateBrackets(previous, reach);
    let count = located.filter((l) => l.found).length;
    if (count < 3) return null;
    const before = last ? last.vertices : BRACKET_UV.map(([u, v]) => applyH(previous, u, v));
    const span = Math.hypot(before[2].x - before[0].x, before[2].y - before[0].y);
    const tolerance = Math.max(3, span * 0.018);
    if (count === 4) {
      /* Which one, if any, did not move with the rest? Four points cannot say by themselves, but
         between two frames the card mostly just shifts, so the suspect is the bracket whose own
         shift is furthest from the typical one; it is dropped if the other three, taken together,
         put it somewhere else. */
      const dx = located.map((l, i) => l.p.x - before[i].x), dy = located.map((l, i) => l.p.y - before[i].y);
      const mid = (v: number[]) => { const o = [...v].sort((p, q) => p - q); return (o[1] + o[2]) / 2; };
      const mx = mid(dx), my = mid(dy);
      let suspect = 0, far = -1;
      for (let i = 0; i < 4; i++) {
        const off = Math.hypot(dx[i] - mx, dy[i] - my);
        if (off > far) { far = off; suspect = i; }
      }
      const others = [0, 1, 2, 3].filter((k) => k !== suspect);
      const move = affineFrom3(others.map((k) => before[k]), others.map((k) => located[k].p));
      if (move && far > tolerance * 0.6) {
        const want = applyAffine(move, before[suspect]);
        if (Math.hypot(located[suspect].p.x - want.x, located[suspect].p.y - want.y) > tolerance) {
          located[suspect] = { p: located[suspect].p, found: false };
          count = 3;
        }
      }
    }
    if (count === 3) {
      const missing = located.findIndex((l) => !l.found);
      const others = [0, 1, 2, 3].filter((k) => k !== missing);
      const move = affineFrom3(others.map((k) => before[k]), others.map((k) => located[k].p));
      if (!move) return null;
      const want = applyAffine(move, before[missing]);
      /* look once more, just there */
      const again = this.locateBracket(missing, previous, want, 3.5);
      located[missing] = again.found ? again : { p: want, found: false };
      if (again.found) count = 4;
    }
    const H = homographyFrom4(BRACKET_UV, located.map((l) => l.p));
    if (!H || !this.plausibleRectangle(H)) return null;
    const inside = this.scoreInside(H);
    if (!inside) return null;
    let qrCentre: FinderPoint | null = null;
    if (count === 3) {
      qrCentre = this.findQrCentre(H);
      if (!qrCentre || inside.score < 0.7) return null;
    }
    return {
      vertices: located.map((l) => l.p) as Quad,
      seen: located.map((l) => l.found) as [boolean, boolean, boolean, boolean],
      H,
      qrCentre,
      ...inside,
      arms: count * 2,
      source: "previous",
    };
  }

  /** Tries the four ways a ring can be turned and keeps the one the print agrees with. */
  private checkAllWaysUp(pts: Quad): BracketCard | null {
    /* the card is seen from its printed side, so TL, TR, BR, BL run clockwise on screen (y down) */
    let p = pts;
    if (quadArea(p) < 0) p = [p[0], p[3], p[2], p[1]];
    let best: BracketCard | null = null;
    let second = 0;
    for (let rot = 0; rot < 4; rot++) {
      const turned: Quad = [p[rot], p[(rot + 1) & 3], p[(rot + 2) & 3], p[(rot + 3) & 3]];
      const H0 = homographyFrom4(BRACKET_UV, turned);
      if (!H0) continue;
      const card = this.check(H0, 3, "ring");
      if (!card) continue;
      if (!best || card.score > best.score) {
        if (best) second = Math.max(second, best.score);
        best = card;
      } else {
        second = Math.max(second, card.score);
      }
    }
    /* the right way up must beat the others clearly, or the reading is not to be trusted */
    return best && best.score >= second + 0.12 ? best : null;
  }

  /**
   * Two brackets whose arms run towards each other are the two ends of one side of the rectangle.
   * Their other arms show the directions of the two neighbouring sides, but not how long those
   * sides look from here. So a range of lengths is tried for each, on each of the four sides the
   * pair could be, and the guess that puts a block of ink where the QR code is printed, with clean
   * paper around it, goes on to the full check.
   */
  private checkPair(si: LShape, a: number, sj: LShape, b: number): BracketCard | null {
    let A = si, B = sj;
    const armA = 1 - a, armB = 1 - b;
    const free = (s: LShape, arm: number): [number, number, number] => (arm === 0 ? [s.ax, s.ay, s.la] : [s.bx, s.by, s.lb]);
    let [fax, fay, fla] = free(A, armA);
    let [fbx, fby, flb] = free(B, armB);
    const abx = B.cx - A.cx, aby = B.cy - A.cy;
    const za = abx * fay - aby * fax, zb = abx * fby - aby * fbx;
    if (za * zb <= 0) return null; /* the free arms must leave on the same side */
    if (za < 0) {
      /* walk the side so that the inside of the card is on the right (clockwise on screen) */
      [A, B] = [B, A];
      [fax, fay, fla, fbx, fby, flb] = [fbx, fby, flb, fax, fay, fla];
    }
    const side = Math.hypot(abx, aby);
    const nearest = Math.max(8, side * 0.2);
    const marksA = this.marksAlong(A.cx, A.cy, fax, fay, nearest, side * 5), marksB = this.marksAlong(B.cx, B.cy, fbx, fby, nearest, side * 5);
    let best: BracketCard | null = null;
    let second = 0;
    for (let s = 0; s < 4; s++) {
      const uv: [number, number][] = [BRACKET_UV[s], BRACKET_UV[(s + 1) & 3], BRACKET_UV[(s + 2) & 3], BRACKET_UV[(s + 3) & 3]];
      /* how many arm-lengths long the neighbouring sides are in print */
      const horizontal = s === 0 || s === 2;
      const perArm = horizontal
        ? Math.abs(BRACKET_UV[3][1] - BRACKET_UV[0][1]) / D.bracketArmV
        : Math.abs(BRACKET_UV[1][0] - BRACKET_UV[0][0]) / D.bracketArmU;
      /* First the surest guess: the two far brackets are themselves dark marks somewhere along
         the two free arms, however small. Each such couple of marks gives the whole card. */
      let markH: number[] | null = null, markGuess = 0.12, markReach = 0;
      for (const ma of marksA) {
        for (const mb of marksB) {
          if (ma === mb) continue;
          const quad: Quad = [{ x: A.cx, y: A.cy }, { x: B.cx, y: B.cy }, { x: mb.x, y: mb.y }, { x: ma.x, y: ma.y }];
          if (!isConvexQuad(quad)) continue;
          const H = homographyFrom4(uv, quad);
          if (!H || !this.plausibleRectangle(H)) continue;
          const guess = this.quickInside(H);
          if (guess > markGuess) { markGuess = guess; markH = H; markReach = Math.max(ma.size, mb.size) * 0.7 + 3; }
        }
      }
      if (markH) {
        const card = this.check(markH, Math.max(6, Math.min(PAIR_REACH * Math.max(this.w, this.h), markReach)), "pair");
        if (card) {
          if (!best || card.score > best.score) {
            if (best) second = Math.max(second, best.score);
            best = card;
          } else {
            second = Math.max(second, card.score);
          }
          continue;
        }
      }
      /* Otherwise the far side is guessed by trying lengths for the two free sides. */
      let bestH: number[] | null = null, bestGuess = 0.12, bestFar = 0;
      for (let ia = 0; ia < PAIR_STEPS; ia++) {
        const da = fla * perArm * PAIR_MIN * Math.pow(PAIR_GROWTH, ia);
        if (da > side * 4) break;
        for (let ib = Math.max(0, ia - 4); ib <= Math.min(PAIR_STEPS - 1, ia + 4); ib++) {
          const db = flb * perArm * PAIR_MIN * Math.pow(PAIR_GROWTH, ib);
          const quad: Quad = [
            { x: A.cx, y: A.cy },
            { x: B.cx, y: B.cy },
            { x: B.cx + fbx * db, y: B.cy + fby * db },
            { x: A.cx + fax * da, y: A.cy + fay * da },
          ];
          if (!isConvexQuad(quad)) continue;
          const H = homographyFrom4(uv, quad);
          if (!H || !this.plausibleRectangle(H)) continue;
          const guess = this.quickInside(H);
          if (guess > bestGuess) { bestGuess = guess; bestH = H; bestFar = da > db ? da : db; }
        }
      }
      if (!bestH) continue;
      /* the two far brackets are only guessed: the range was tried in steps of a tenth, and a short
         arm gives the direction to a few degrees, so the miss grows with the distance guessed */
      const far = bestFar > side ? bestFar : side;
      const card = this.check(bestH, Math.max(8, Math.min(PAIR_REACH * Math.max(this.w, this.h), far * 0.08)), "pair");
      if (!card) continue;
      if (!best || card.score > best.score) {
        if (best) second = Math.max(second, best.score);
        best = card;
      } else {
        second = Math.max(second, card.score);
      }
    }
    return best && best.score >= second + 0.12 ? best : null;
  }

  /** A rough "is the QR block here, alone on clean paper": its ink minus the ink beside and above it. */
  /** The dark marks lying out along an arm of a bracket (best lined-up first): where the next bracket may be. */
  private marksAlong(cx: number, cy: number, dx: number, dy: number, near: number, far: number): { x: number; y: number; size: number }[] {
    const found: { m: { x: number; y: number; size: number }; off: number }[] = [];
    for (const m of this.marks) {
      const rx = m.x - cx, ry = m.y - cy;
      const along = rx * dx + ry * dy;
      if (along < near || along > far) continue;
      const off = Math.abs(rx * dy - ry * dx) / along;
      if (off < 0.12) found.push({ m, off });
    }
    found.sort((p, q) => p.off - q.off);
    return found.slice(0, PAIR_MARKS).map((f) => f.m);
  }

  private quickInside(H: number[]): number {
    const q = D.qr;
    const qw = q.u1 - q.u0, qh = q.v1 - q.v0;
    const qrInk = this.inkShare(H, q.u0 + qw * 0.2, q.u1 - qw * 0.2, q.v0 + qh * 0.2, q.v1 - qh * 0.2, 6, 6);
    if (qrInk < 0.25) return -1;
    const left = this.inkShare(H, q.u0 - qw * 1.2, q.u0 - qw * 0.4, q.v0, q.v1, 4, 5);
    const right = this.inkShare(H, q.u1 + qw * 0.4, q.u1 + qw * 1.2, q.v0, q.v1, 4, 5);
    const top = this.inkShare(H, D.cleanTop.u0, D.cleanTop.u1, D.cleanTop.v0, D.cleanTop.v1, 10, 3);
    if (left < 0 || right < 0 || top < 0) return -1;
    return qrInk - 1.5 * Math.max(left, right, top);
  }

  /**
   * Checks one guess (a card-to-picture homography) against the picture: finds the brackets near
   * where it puts them, then tests the result against the print. Null if it is not the card.
   */
  private check(H0: number[], reach: number, source: BracketCard["source"]): BracketCard | null {
    /* cheap first: is there a block of ink where the QR code should be? */
    const q = D.qr;
    const loose = this.inkShare(H0, q.u0, q.u1, q.v0, q.v1, 6, 6);
    if (loose >= 0 && loose < 0.15) return null;

    let located = this.locateBrackets(H0, reach);
    /* Seen from low down the far two shrink to a bar with a stub: at least two must show both
       arms, the others may be read from the one arm that is long enough. One may be missing
       altogether (lost in the shadow of the fold, or under a thumb) if the other three and the
       print inside carry the card by themselves. */
    if (this.countSure(located) < 2) return null;
    let missing = located.filter((l) => !l.found).length;
    if (missing > 1) return null;
    if (missing === 1) {
      /* the guess was only rough: carry its fourth corner along with the three that were found */
      const m = located.findIndex((l) => !l.found), others = [0, 1, 2, 3].filter((k) => k !== m);
      const move = affineFrom3(others.map((k) => applyH(H0, BRACKET_UV[k][0], BRACKET_UV[k][1])), others.map((k) => located[k].p));
      if (!move) return null;
      located[m] = { p: applyAffine(move, located[m].p), found: false };
    } else {
      const H1 = homographyFrom4(BRACKET_UV, located.map((l) => l.p));
      if (!H1) return null;
      /* second look with the better estimate and a short reach, to steady the first */
      located = this.locateBrackets(H1, Math.min(reach, 4));
      if (this.countSure(located) < 2) return null;
      missing = located.filter((l) => !l.found).length;
      if (missing > 1) return null;
    }
    if (missing === 1 && !this.placeFourth(located)) return null;
    const allSeen = located.every((l) => l.found);
    const H = homographyFrom4(BRACKET_UV, located.map((l) => l.p));
    if (!H || !this.plausibleRectangle(H)) return null;

    const inside = this.scoreInside(H);
    if (!inside || (!allSeen && inside.score < 0.8)) return null;
    /* the QR block must be where the four corners say it is, and the caption under it */
    const centre = this.findQrCentre(H);
    if (!centre || inside.textInk < 0.03) return null;
    const expected = applyH(H, (q.u0 + q.u1) / 2, (q.v0 + q.v1) / 2), corner = applyH(H, q.u1, q.v1);
    const qrSpan = Math.hypot(expected.x - corner.x, expected.y - corner.y);
    if (Math.hypot(centre.x - expected.x, centre.y - expected.y) > Math.max(2.5, qrSpan * 0.3)) return null;
    return {
      vertices: located.map((l) => l.p) as Quad,
      seen: located.map((l) => l.found) as [boolean, boolean, boolean, boolean],
      H,
      qrCentre: allSeen ? null : centre,
      ...inside,
      arms: located.filter((l) => l.found).length * 2,
      source,
    };
  }

  /**
   * Three brackets are in hand and one is not. A flat card seen through the lens leaves only one
   * place for the fourth: it is looked for just there, sharp or faint, and if it still does not
   * show it is put there unseen. False if no such place can be worked out.
   */
  private placeFourth(located: Located[]): boolean {
    if (!this.complete) return false;
    const m = located.findIndex((l) => !l.found);
    const rough = located.map((l) => l.p);
    const roughH = homographyFrom4(BRACKET_UV, rough);
    if (!roughH) return false;
    const known = located
      .map((l, k) => ({ u: BRACKET_UV[k][0], v: BRACKET_UV[k][1], x: l.p.x, y: l.p.y, weight: 1 }))
      .filter((_, k) => k !== m);
    const qr = this.findQrCentre(roughH);
    if (qr) known.push({ u: (D.qr.u0 + D.qr.u1) / 2, v: (D.qr.v0 + D.qr.v1) / 2, x: qr.x, y: qr.y, weight: 0.5 });
    const four = this.complete(known, rough);
    if (!four) return false;
    const span = Math.hypot(rough[2].x - rough[0].x, rough[2].y - rough[0].y);
    const at = four[m];
    if (!(Math.hypot(at.x - rough[m].x, at.y - rough[m].y) < span * 0.3)) return false;
    const placed = located.map((l, k) => (k === m ? at : l.p));
    const H = homographyFrom4(BRACKET_UV, placed);
    if (!H) return false;
    const near = Math.max(4, span * 0.03);
    const seen = this.locateBracket(m, H, at, near);
    located[m] = seen.found ? seen : { p: at, found: false };
    return true;
  }

  /**
   * Where the centre of the QR block is in the picture, read off the ink map through the current
   * estimate (which only has to be roughly right). Null if the block's outline cannot be read.
   */
  private findQrCentre(H: number[]): FinderPoint | null {
    const q = D.qr;
    const qw = q.u1 - q.u0, qh = q.v1 - q.v0;
    const N = 40;
    /* ink per column and per row of a window around where the block should be */
    const u0 = q.u0 - qw * 0.45, u1 = q.u1 + qw * 0.45, v0 = q.v0 - qh * 0.45, v1 = q.v1 + qh * 0.45;
    const cols = new Array<number>(N).fill(0), rows = new Array<number>(N).fill(0);
    const { w, ink, rx0, ry0, rx1, ry1 } = this;
    for (let j = 0; j < N; j++) {
      const v = v0 + ((j + 0.5) / N) * (v1 - v0);
      for (let i = 0; i < N; i++) {
        const u = u0 + ((i + 0.5) / N) * (u1 - u0);
        const p = applyH(H, u, v);
        const x = Math.round(p.x), y = Math.round(p.y);
        if (x < rx0 || y < ry0 || x >= rx1 || y >= ry1) return null;
        if (ink[y * w + x]) { cols[i]++; rows[j]++; }
      }
    }
    const cu = denseRunCentre(cols, N * 0.12), cv = denseRunCentre(rows, N * 0.12);
    if (cu < 0 || cv < 0) return null;
    return applyH(H, u0 + (cu / N) * (u1 - u0), v0 + (cv / N) * (v1 - v0));
  }

  /* ---------- maps ---------- */

  /**
   * Builds the ink, paper and thin-stroke maps for the block-aligned window (x0..x1, y0..y1) of the
   * frame. While the card is being followed only the part of the picture around it is needed.
   */
  private buildMaps(x0: number, y0: number, x1: number, y1: number, strokes: boolean) {
    const { w, h, gray, ink, white, bw, bh, blockMax, blockPaper, paperSum } = this;
    const bx0 = Math.max(0, Math.floor(x0 / BLOCK)), by0 = Math.max(0, Math.floor(y0 / BLOCK));
    const bx1 = Math.min(bw, Math.ceil(x1 / BLOCK)), by1 = Math.min(bh, Math.ceil(y1 / BLOCK));
    x0 = bx0 * BLOCK; y0 = by0 * BLOCK;
    x1 = Math.min(w, bx1 * BLOCK); y1 = Math.min(h, by1 * BLOCK);
    this.rx0 = x0; this.ry0 = y0; this.rx1 = x1; this.ry1 = y1;
    /* brightness of each small block: the brightest of its four quarters, each averaged, so that
       sensor noise and single hot pixels do not push the paper level up */
    const HALF = BLOCK >> 1;
    for (let by = by0; by < by1; by++) {
      const ya = by * BLOCK;
      for (let bx = bx0; bx < bx1; bx++) {
        const xa = bx * BLOCK;
        let m = 0;
        for (let qy = 0; qy < 2; qy++) {
          const yq = ya + qy * HALF, yq1 = Math.min(h, yq + HALF);
          for (let qx = 0; qx < 2; qx++) {
            const xq = xa + qx * HALF, xq1 = Math.min(w, xq + HALF);
            let sum = 0;
            for (let y = yq; y < yq1; y++) {
              const row = y * w;
              for (let x = xq; x < xq1; x++) sum += gray[row + x];
            }
            const count = (yq1 - yq) * (xq1 - xq);
            if (count > 0 && sum > m * count) m = sum / count;
          }
        }
        blockMax[by * bw + bx] = m;
      }
    }
    /* paper level of a block: the brightest of the 3x3 blocks around it */
    for (let by = by0; by < by1; by++) {
      for (let bx = bx0; bx < bx1; bx++) {
        let m = 0;
        for (let yy = Math.max(by0, by - 1); yy <= Math.min(by1 - 1, by + 1); yy++) {
          for (let xx = Math.max(bx0, bx - 1); xx <= Math.min(bx1 - 1, bx + 1); xx++) {
            const v = blockMax[yy * bw + xx];
            if (v > m) m = v;
          }
        }
        blockPaper[by * bw + bx] = m;
      }
    }
    /* one pass: paper level, ink, and running sums of "this pixel is bare paper" */
    const stride = w + 1;
    for (let x = x0; x <= x1; x++) paperSum[y0 * stride + x] = 0;
    for (let y = y0; y < y1; y++) {
      const row = y * w, cur = (y + 1) * stride, prev = y * stride, brow = ((y / BLOCK) | 0) * bw;
      let rowSum = 0;
      paperSum[cur + x0] = 0;
      for (let bx = bx0; bx < bx1; bx++) {
        const m = blockPaper[brow + bx];
        const xa = bx * BLOCK, xb = Math.min(x1, xa + BLOCK);
        if (m < MIN_PAPER) {
          for (let x = xa; x < xb; x++) {
            white[row + x] = m;
            ink[row + x] = 0;
            paperSum[cur + x + 1] = paperSum[prev + x + 1] + rowSum;
          }
          continue;
        }
        const inkBelow = m * INK_RATIO, markBelow = m * MARK_RATIO, flatFrom = m * FLAT_RATIO;
        for (let x = xa; x < xb; x++) {
          const g = gray[row + x];
          white[row + x] = m;
          ink[row + x] = g < inkBelow ? 2 : g < markBelow ? 1 : 0;
          if (g >= flatFrom) rowSum++;
          paperSum[cur + x + 1] = paperSum[prev + x + 1] + rowSum;
        }
      }
    }
    /* the thin-stroke map is only needed to find brackets from nothing */
    if (strokes) this.buildThin();
  }

  private isPaper(x: number, y: number): boolean {
    const ix = Math.round(x), iy = Math.round(y);
    if (ix < this.rx0 || iy < this.ry0 || ix >= this.rx1 || iy >= this.ry1) return false;
    const i = iy * this.w + ix;
    return this.ink[i] === 0 && this.white[i] >= MIN_PAPER;
  }

  /** Share of bare paper in the square of half-size `rad` around a pixel. */
  private paperShare(x: number, y: number, rad: number): number {
    const { w, paperSum, rx0, ry0, rx1, ry1 } = this;
    const x0 = x - rad < rx0 ? rx0 : x - rad, y0 = y - rad < ry0 ? ry0 : y - rad;
    const x1 = x + rad + 1 > rx1 ? rx1 : x + rad + 1, y1 = y + rad + 1 > ry1 ? ry1 : y + rad + 1;
    if (x1 <= x0 || y1 <= y0) return 0;
    const stride = w + 1;
    const sum = paperSum[y1 * stride + x1] - paperSum[y0 * stride + x1] - paperSum[y1 * stride + x0] + paperSum[y0 * stride + x0];
    return sum / ((x1 - x0) * (y1 - y0));
  }

  /**
   * Thin-stroke map: a pixel is on a stroke when it is darker than the pixels a little way off on
   * BOTH sides of it, in some direction. A printed line passes; the inside of anything broad (a dark
   * table, a shadow, the card's edge against the cloth) does not, however dark it is. That keeps a
   * bracket separate from the border and the table even when only a sliver of paper lies between.
   */
  private buildThin() {
    const { w, h, gray, white, thin, rx0, ry0, rx1, ry1 } = this;
    const R1 = 2, R2 = 4;
    thin.fill(0);
    for (let y = Math.max(R2, ry0); y < Math.min(h - R2, ry1); y++) {
      const row = y * w;
      for (let x = Math.max(R2, rx0); x < Math.min(w - R2, rx1); x++) {
        const i = row + x;
        const paper = white[i];
        if (paper < MIN_PAPER) continue;
        const g = gray[i];
        const need = g + Math.max(STROKE_MIN_STEP, paper * STROKE_STEP);
        if (need > paper) continue;
        let on = false;
        for (let r = R1; r <= R2 && !on; r += R2 - R1) {
          const rw = r * w;
          on =
            (gray[i - r] >= need && gray[i + r] >= need) ||
            (gray[i - rw] >= need && gray[i + rw] >= need) ||
            (gray[i - rw - r] >= need && gray[i + rw + r] >= need) ||
            (gray[i - rw + r] >= need && gray[i + rw - r] >= need);
        }
        /* a printed mark sits on paper: woven cloth and wood grain are full of thin dark lines too.
           Less paper is asked for around a really dark stroke, so that a bracket half under a
           thumb, or hard against the card's edge, still counts. */
        if (on && this.paperShare(x, y, PAPER_RAD) >= (g < paper * DARK_RATIO ? PAPER_SHARE_DARK : PAPER_SHARE)) {
          thin[i] = 1;
        }
      }
    }
  }

  /* ---------- brackets near a guess ---------- */

  /**
   * Looks for each bracket within `reach` pixels of where the homography puts it, by sliding the
   * bracket's expected outline (its two arms as the homography draws them) over the stroke map.
   */
  private locateBrackets(H: number[], reach: number): Located[] {
    const out: Located[] = [];
    for (let b = 0; b < 4; b++) out.push(this.locateBracket(b, H, null, reach));
    return out;
  }

  /** How many brackets were read with both arms. */
  private countSure(located: Located[]): number {
    let sure = 0;
    for (let b = 0; b < 4; b++) if (located[b].found && located[b].sure) sure++;
    return sure;
  }

  /**
   * Looks for bracket `b` within `reach` of `centre` (or of where the homography puts it); the
   * homography always supplies the bracket's expected outline. From low down, in a phone's soft
   * video picture, the two far brackets are pale bars less than a pixel thick: no single pixel
   * of them is clearly dark, but the whole bar, averaged along its length, is. So the outline is
   * slid over the grey picture itself, and a place is kept when each arm
   *  - is darker along its centre line than the paper just clear of it on either side, by about
   *    as much on each (the fat pieces of the border are dark on one side of any such line), and
   *  - stops: just past both of its ends there is paper again. (That is what tells it from the
   *    fold, a ruled line or the edge of the sheet, which run on.)
   * Of the places that fit, the one furthest in towards the middle of the card is taken, and it
   * must have nothing dark just inside its corner.
   */
  private locateBracket(b: number, H: number[], centre: FinderPoint | null, reach: number): Located {
    const { w, h, gray, white, rx0, ry0, rx1, ry1 } = this;
    const R = Math.ceil(reach);
    const [u, v] = BRACKET_UV[b];
    const du = D.brackets[b].du * D.bracketArmU, dv = D.brackets[b].dv * D.bracketArmV;
    const h0 = applyH(H, u, v);
    const ha = applyH(H, u + du, v), hb = applyH(H, u, v + dv);
    const p0 = centre ?? h0;
    const none: Located = { p: p0, found: false };
    const ax = ha.x - h0.x, ay = ha.y - h0.y, bx = hb.x - h0.x, by = hb.y - h0.y;
    const la = Math.hypot(ax, ay), lb = Math.hypot(bx, by);
    /* each arm long enough to be looked for: direction, length, how far to the side "beside it"
       is (clear of the stroke's own width), and how far the other arm's stroke reaches past the corner */
    const strokePerArm = D.bracketStrokeU / D.bracketArmU;
    const arms: { tx: number; ty: number; len: number; off: number; heel: number; n: number }[] = [];
    if (la >= FAINT_MIN_ARM) arms.push({ tx: ax / la, ty: ay / la, len: la, off: Math.max(2, lb * strokePerArm * 0.5 + 1.6), heel: la * strokePerArm * 0.5, n: Math.max(3, Math.min(12, Math.round(la / 1.2))) });
    if (lb >= FAINT_MIN_ARM) arms.push({ tx: bx / lb, ty: by / lb, len: lb, off: Math.max(2, la * strokePerArm * 0.5 + 1.6), heel: lb * strokePerArm * 0.5, n: Math.max(3, Math.min(12, Math.round(lb / 1.2))) });
    if (arms.length === 0) return none;
    const margin = Math.max(la, lb) + 8;
    const side = 2 * R + 1;
    if (side * side > this.faintFits.length) return none;
    const fits = this.faintFits;
    let best = 0, bestDx = 0, bestDy = 0;
    for (let dy = -R; dy <= R; dy++) {
      for (let dx = -R; dx <= R; dx++) {
        const at = (dy + R) * side + dx + R;
        fits[at] = 0;
        if (dx * dx + dy * dy > reach * reach + 1) continue;
        const cx = p0.x + dx, cy = p0.y + dy;
        if (cx < rx0 + margin || cy < ry0 + margin || cx >= rx1 - margin || cy >= ry1 - margin) continue;
        if (cx < margin || cy < margin || cx >= w - margin || cy >= h - margin) continue;
        const paper = white[Math.round(cy) * w + Math.round(cx)];
        if (paper < MIN_PAPER) continue;
        const need = Math.max(FAINT_MIN_STEP, paper * FAINT_STEP);
        let score = 0;
        for (const arm of arms) {
          const { tx, ty, len, off, heel, n } = arm;
          const nx = -ty, ny = tx;
          let on = 0, one = 0, two = 0;
          for (let k = 0; k < n; k++) {
            const t = (0.3 + (0.65 * k) / (n - 1)) * len;
            const x = cx + tx * t, y = cy + ty * t;
            on += bilinear(gray, w, x, y);
            one += bilinear(gray, w, x + nx * off, y + ny * off);
            two += bilinear(gray, w, x - nx * off, y - ny * off);
          }
          on /= n; one /= n; two /= n;
          const beside = (one + two) / 2, step = beside - on;
          /* lighter on both sides, and about as much on each: the fat pieces of the border are
             dark on one side of any line drawn along them */
          const less = one < two ? one - on : two - on, more = one < two ? two - on : one - on;
          if (step < need || less < need * 0.6 || less < more * FLANK_BALANCE || beside < paper * FLAT_RATIO * 0.95) { score = 0; break; }
          /* past the far end, and past the corner, the line must not go on */
          const far = (bilinear(gray, w, cx + tx * (len + 2.5), cy + ty * (len + 2.5)) + bilinear(gray, w, cx + tx * (len + 4.5), cy + ty * (len + 4.5))) / 2;
          const near = (bilinear(gray, w, cx - tx * (heel + 2.5), cy - ty * (heel + 2.5)) + bilinear(gray, w, cx - tx * (heel + 4.5), cy - ty * (heel + 4.5))) / 2;
          if (far - on < step * 0.55 || near - on < step * 0.55) { score = 0; break; }
          score += step * len;
        }
        if (score <= 0) continue;
        fits[at] = score;
        if (score > best) { best = score; bestDx = dx; bestDy = dy; }
      }
    }
    if (best <= 0) return none;
    /* a best place on the very rim of the search is only the nearest the search could get to
       something that lies beyond it */
    if (reach >= 3 && bestDx * bestDx + bestDy * bestDy > (reach - 1) * (reach - 1)) return none;
    /* The pieces of the border look much like a bracket, and lie just outside one. So of the
       places that fit about as well as the best, the one furthest in towards the middle of the
       card is the bracket. */
    const mid = applyH(H, 0.5, 0.5);
    const inLen = Math.hypot(mid.x - h0.x, mid.y - h0.y) || 1;
    const inX = (mid.x - h0.x) / inLen, inY = (mid.y - h0.y) / inLen;
    let inner = bestDx * inX + bestDy * inY, innerDx = bestDx, innerDy = bestDy;
    for (let dy = -R; dy <= R; dy++) {
      for (let dx = -R; dx <= R; dx++) {
        const f = fits[(dy + R) * side + dx + R];
        if (f < best * FAINT_RIVAL) continue;
        const d = Math.hypot(dx - bestDx, dy - bestDy), along = dx * inX + dy * inY;
        if (d > 3.5 && along > inner) { inner = along; innerDx = dx; innerDy = dy; }
      }
    }
    if (innerDx !== bestDx || innerDy !== bestDy) {
      /* settle on the best place close to that inner one */
      let top = 0, tx = innerDx, ty = innerDy;
      for (let dy = Math.max(-R, innerDy - 2); dy <= Math.min(R, innerDy + 2); dy++) {
        for (let dx = Math.max(-R, innerDx - 2); dx <= Math.min(R, innerDx + 2); dx++) {
          const f = fits[(dy + R) * side + dx + R];
          if (f > top) { top = f; tx = dx; ty = dy; }
        }
      }
      bestDx = tx; bestDy = ty;
      if (reach >= 3 && bestDx * bestDx + bestDy * bestDy > (reach - 1) * (reach - 1)) return none;
    }
    let sx = 0, sy = 0, sw = 0;
    for (let dy = Math.max(-R, bestDy - 2); dy <= Math.min(R, bestDy + 2); dy++) {
      for (let dx = Math.max(-R, bestDx - 2); dx <= Math.min(R, bestDx + 2); dx++) {
        const f = fits[(dy + R) * side + dx + R];
        if (f > 0 && Math.hypot(dx - bestDx, dy - bestDy) <= 1.5) { sx += f * dx; sy += f * dy; sw += f; }
      }
    }
    const fx = p0.x + sx / sw, fy = p0.y + sy / sw;
    const edge = Math.max(EDGE_MARGIN, Math.min(la, lb) * 0.5);
    if (fx < edge || fy < edge || fx > w - 1 - edge || fy > h - 1 - edge) return none;
    /* Inside a bracket's corner there is nothing but paper and pale stripes for a long way. Inside
       a corner piece of the border there is, an arm-length in, the bracket itself. */
    const insides = this.insides;
    let count = 0;
    for (let i = 0.5; i <= 1.5; i += 0.25) {
      for (let j = 0.5; j <= 1.5; j += 0.25) {
        const x = Math.round(fx + ax * i + bx * j), y = Math.round(fy + ay * i + by * j);
        if (x < rx0 || y < ry0 || x >= rx1 || y >= ry1) continue;
        insides[count++] = gray[y * w + x];
      }
    }
    if (count >= 12) {
      /* "ink" here is whatever is clearly darker than the stripes, taken as the darker quarter of what is there */
      const sorted = insides.subarray(0, count).sort();
      const stripe = sorted[count >> 2];
      if (sorted[1] < stripe * INSIDE_DARK) return none;
    }
    return { p: { x: fx, y: fy }, found: true, sure: la >= SURE_ARM && lb >= SURE_ARM };
  }

  /* ---------- L shapes and rings ---------- */

  private findLShapes(): LShape[] {
    const { w, h, seenPx, stack } = this;
    const ink = this.thin;
    seenPx.fill(0);
    this.marks.length = 0;
    const shapes: LShape[] = [];
    const maxSide = Math.max(w, h);
    const maxPixels = Math.max(600, Math.round(maxSide * maxSide * 0.004));
    const maxBox = Math.round(maxSide * 0.2);
    if (this.comp.length < maxPixels + 8) this.comp = new Int32Array(maxPixels + 8);
    const comp = this.comp;

    for (let y0 = 1; y0 < h - 1; y0++) {
      for (let x0 = 1; x0 < w - 1; x0++) {
        const start = y0 * w + x0;
        if (!ink[start] || seenPx[start]) continue;
        let top = 0, n = 0;
        let minX = x0, maxX = x0, minY = y0, maxY = y0;
        stack[top++] = start;
        seenPx[start] = 1;
        while (top > 0) {
          const p = stack[--top];
          const py = (p / w) | 0, px = p - py * w;
          if (n < maxPixels) comp[n] = p;
          n++;
          if (px < minX) minX = px; else if (px > maxX) maxX = px;
          if (py < minY) minY = py; else if (py > maxY) maxY = py;
          for (let dy = -1; dy <= 1; dy++) {
            const yy = py + dy;
            if (yy < 0 || yy >= h) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const xx = px + dx;
              if (xx < 0 || xx >= w) continue;
              const q = yy * w + xx;
              if (ink[q] && !seenPx[q]) {
                seenPx[q] = 1;
                stack[top++] = q;
              }
            }
          }
        }
        if (n > maxPixels || n < 5) continue;
        const bx = maxX - minX + 1, by = maxY - minY + 1;
        if (bx > maxBox || by > maxBox || Math.max(bx, by) < 4) continue;
        /* a bracket never touches the edge of the picture whole */
        if (minX <= 1 || minY <= 1 || maxX >= w - 2 || maxY >= h - 2) continue;
        /* every small dark mark is kept: a far bracket too small to read as an L is still one of these */
        if (this.marks.length < MAX_MARKS) this.marks.push({ x: (minX + maxX) / 2, y: (minY + maxY) / 2, size: Math.max(bx, by) });
        if (n < 12 || Math.max(bx, by) < 6) continue;
        const shape = this.fitL(comp, n);
        if (shape) {
          shapes.push(shape);
          if (shapes.length >= MAX_SHAPES) return shapes;
        }
      }
    }
    return shapes;
  }

  /**
   * Fits "two thin straight arms from one corner" to a blob of ink pixels; null when it is not an L.
   *
   * The blob is cut in two along some direction and a straight line is fitted to each part; the cut
   * and direction that leave the least ink off the two lines win. Seen at an angle a bracket can be
   * a narrow V or a shallow bend, so nothing here assumes a right angle.
   */
  private fitL(comp: Int32Array, n: number): LShape | null {
    const w = this.w;
    const m = this.moments;
    /* whole-blob line fit: how far from "one straight bar" is it? */
    let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    for (let i = 0; i < n; i++) {
      const p = comp[i], y = (p / w) | 0, x = p - y * w;
      sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
    }
    const mx = sx / n, my = sy / n;
    const cxx = sxx / n - mx * mx, cyy = syy / n - my * my, cxy = sxy / n - mx * my;
    const ang0 = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
    const tr = cxx + cyy, det = cxx * cyy - cxy * cxy;
    const oneLineErr = Math.max(0, tr * 0.5 - Math.sqrt(Math.max(0, tr * tr * 0.25 - det))) * n;

    let bestErr = Infinity, bestDir = 0, bestCut = 0;
    for (let d = 0; d < 4; d++) {
      /* cut along the blob's long axis, across it, and the two diagonals between */
      const a = ang0 + (d * Math.PI) / 4;
      const ex = Math.cos(a), ey = Math.sin(a);
      let tMin = Infinity, tMax = -Infinity;
      for (let i = 0; i < n; i++) {
        const p = comp[i], y = (p / w) | 0, x = p - y * w;
        const t = (x - mx) * ex + (y - my) * ey;
        if (t < tMin) tMin = t;
        if (t > tMax) tMax = t;
      }
      const span = tMax - tMin;
      if (span < 2) continue;
      m.fill(0);
      const scale = (CUT_BINS - 1e-6) / span;
      for (let i = 0; i < n; i++) {
        const p = comp[i], y = (p / w) | 0, x = p - y * w;
        const b = (((x - mx) * ex + (y - my) * ey - tMin) * scale) | 0;
        const o = b * 6;
        const rx = x - mx, ry = y - my;
        m[o]++; m[o + 1] += rx; m[o + 2] += ry; m[o + 3] += rx * rx; m[o + 4] += ry * ry; m[o + 5] += rx * ry;
      }
      let an = 0, ax = 0, ay = 0, axx = 0, ayy = 0, axy = 0;
      const tx = sx - n * mx, ty = sy - n * my;
      const txx = sxx - 2 * mx * sx + n * mx * mx, tyy = syy - 2 * my * sy + n * my * my, txy = sxy - mx * sy - my * sx + n * mx * my;
      for (let c = 0; c < CUT_BINS - 1; c++) {
        const o = c * 6;
        an += m[o]; ax += m[o + 1]; ay += m[o + 2]; axx += m[o + 3]; ayy += m[o + 4]; axy += m[o + 5];
        const bn = n - an;
        if (an < 3 || bn < 3) continue;
        const err = scatterAcross(an, ax, ay, axx, ayy, axy) + scatterAcross(bn, tx - ax, ty - ay, txx - axx, tyy - ayy, txy - axy);
        if (err < bestErr) { bestErr = err; bestDir = d; bestCut = tMin + (c + 1) / scale; }
      }
    }
    if (!(bestErr < Infinity)) return null;
    /* two lines must explain the blob clearly better than one: otherwise it is a bar, not a corner */
    if (bestErr > oneLineErr * 0.45 && oneLineErr / n < 1.2) return null;

    /* fit the two parts again, now from the pixels themselves */
    const a = ang0 + (bestDir * Math.PI) / 4;
    const ex = Math.cos(a), ey = Math.sin(a);
    let n1 = 0, s1x = 0, s1y = 0, s1xx = 0, s1yy = 0, s1xy = 0;
    let n2 = 0, s2x = 0, s2y = 0, s2xx = 0, s2yy = 0, s2xy = 0;
    for (let i = 0; i < n; i++) {
      const p = comp[i], y = (p / w) | 0, x = p - y * w;
      if ((x - mx) * ex + (y - my) * ey < bestCut) {
        n1++; s1x += x; s1y += y; s1xx += x * x; s1yy += y * y; s1xy += x * y;
      } else {
        n2++; s2x += x; s2y += y; s2xx += x * x; s2yy += y * y; s2xy += x * y;
      }
    }
    if (n1 < 3 || n2 < 3) return null;
    const line1 = principalLine(n1, s1x, s1y, s1xx, s1yy, s1xy);
    const line2 = principalLine(n2, s2x, s2y, s2xx, s2yy, s2xy);
    const cross = line1.dx * line2.dy - line1.dy * line2.dx;
    if (Math.abs(cross) < 0.2) return null; /* under about 12 degrees apart: a bar with a kink */
    const corner = intersectLines(line1.mx, line1.my, line1.dx, line1.dy, line2.mx, line2.my, line2.dx, line2.dy);
    if (!corner) return null;
    /* each arm runs from the corner out through its own pixels */
    if ((line1.mx - corner.x) * line1.dx + (line1.my - corner.y) * line1.dy < 0) { line1.dx = -line1.dx; line1.dy = -line1.dy; }
    if ((line2.mx - corner.x) * line2.dx + (line2.my - corner.y) * line2.dy < 0) { line2.dx = -line2.dx; line2.dy = -line2.dy; }

    /* extent of the ink along each arm, how much sits off both lines, and gaps */
    let near1 = Infinity, far1 = -Infinity, near2 = Infinity, far2 = -Infinity, off = 0;
    for (let i = 0; i < n; i++) {
      const p = comp[i], y = (p / w) | 0, x = p - y * w;
      const rx = x - corner.x, ry = y - corner.y;
      const t1 = rx * line1.dx + ry * line1.dy, o1 = Math.abs(rx * line1.dy - ry * line1.dx);
      const t2 = rx * line2.dx + ry * line2.dy, o2 = Math.abs(rx * line2.dy - ry * line2.dx);
      if (o1 > 2.6 && o2 > 2.6) { off++; continue; }
      if (o1 <= o2) { if (t1 < near1) near1 = t1; if (t1 > far1) far1 = t1; }
      else { if (t2 < near2) near2 = t2; if (t2 > far2) far2 = t2; }
    }
    if (off > n * 0.2) return null;
    const la = far1, lb = far2;
    if (!(la >= 4 && lb >= 4)) return null;
    /* the arms meet at the corner: neither starts far along its line, nor runs on far behind it */
    const slack = Math.max(2.5, Math.min(la, lb) * 0.45);
    if (near1 > slack || near2 > slack || near1 < -slack - 2 || near2 < -slack - 2) return null;
    const ratio = la > lb ? la / lb : lb / la;
    if (ratio > 7) return null;
    /* thin: not much more ink than two strokes */
    const stroke = n / (la + lb);
    if (stroke > Math.max(3.6, Math.min(la, lb) * 0.55)) return null;
    /* no holes along either arm */
    const g1 = [0, 0, 0, 0], g2 = [0, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      const p = comp[i], y = (p / w) | 0, x = p - y * w;
      const rx = x - corner.x, ry = y - corner.y;
      const t1 = rx * line1.dx + ry * line1.dy, o1 = Math.abs(rx * line1.dy - ry * line1.dx);
      const t2 = rx * line2.dx + ry * line2.dy, o2 = Math.abs(rx * line2.dy - ry * line2.dx);
      if (o1 <= 2.6 && t1 >= 0) g1[Math.min(3, ((t1 / la) * 4) | 0)]++;
      if (o2 <= 2.6 && t2 >= 0) g2[Math.min(3, ((t2 / lb) * 4) | 0)]++;
    }
    for (let b = 0; b < 4; b++) if (g1[b] === 0 || g2[b] === 0) return null;
    /* a bracket has open paper inside its corner */
    const ix = corner.x + (line1.dx * la + line2.dx * lb) * 0.55, iy = corner.y + (line1.dy * la + line2.dy * lb) * 0.55;
    if (!this.isPaper(ix, iy) || this.paperShare(Math.round(ix), Math.round(iy), 2) < 0.7) return null;
    return { cx: corner.x, cy: corner.y, ax: line1.dx, ay: line1.dy, bx: line2.dx, by: line2.dy, la, lb };
  }

  /**
   * Arm `arm` (0 or 1) of shape s runs towards shape t along a side of the rectangle: t's corner lies
   * ahead of the arm, at a distance that fits a bracket's arm against a side of the rectangle.
   * 2: on the arm's line, as well as a short arm's direction can be known (about a pixel across its
   * length). 1: roughly that way; a stubby arm seen at a low angle is no better than this. 0: no.
   */
  private pointsAt(s: LShape, arm: number, t: LShape): 0 | 1 | 2 {
    const dx = arm === 0 ? s.ax : s.bx, dy = arm === 0 ? s.ay : s.by;
    const len = arm === 0 ? s.la : s.lb;
    const rx = t.cx - s.cx, ry = t.cy - s.cy;
    const along = rx * dx + ry * dy;
    if (along < len * 3.2 || along > len * 90) return 0;
    const off = Math.abs(rx * dy - ry * dx);
    if (off <= 1.5 + along * Math.min(0.2, 1.1 / len)) return 2;
    return off <= along * 0.42 ? 1 : 0;
  }

  /** Sets of four L shapes whose arms run towards each other all the way round. */
  private findRings(shapes: LShape[]): { rings: Quad[]; pairs: [number, number, number, number][] } {
    const n = shapes.length;
    const rings: Quad[] = [];
    /* pairs of brackets at the two ends of one side, best aligned first */
    const pairs: [number, number, number, number][] = [];
    if (n < 2) return { rings, pairs };
    const links: { j: number; back: number }[][][] = [];
    for (let i = 0; i < n; i++) links.push([[], []]);
    const linked = new Set<number>();
    const key = (i: number, a: number, j: number, b: number) => (i * 2 + a) * 2 * n + j * 2 + b;
    for (let i = 0; i < n; i++) {
      const si = shapes[i];
      for (let j = i + 1; j < n; j++) {
        const sj = shapes[j];
        for (let a = 0; a < 2; a++) {
          const there = this.pointsAt(si, a, sj);
          if (!there) continue;
          for (let b = 0; b < 2; b++) {
            const back = this.pointsAt(sj, b, si);
            /* the two arms face each other, at least one of them exactly, and are prints of the
               same length seen at similar range */
            const li = a === 0 ? si.la : si.lb, lj = b === 0 ? sj.la : sj.lb;
            if (!back || there + back < 3 || li > lj * 5 || lj > li * 5) continue;
            links[i][a].push({ j, back: b });
            links[j][b].push({ j: i, back: a });
            linked.add(key(i, a, j, b));
            linked.add(key(j, b, i, a));
            if (there + back === 4) pairs.unshift([i, a, j, b]);
            else pairs.push([i, a, j, b]);
          }
        }
      }
    }
    if (pairs.length > MAX_PAIRS) pairs.length = MAX_PAIRS;
    const seenKeys = new Set<string>();
    const P = (i: number): FinderPoint => ({ x: shapes[i].cx, y: shapes[i].cy });
    for (let i = 0; i < n; i++) {
      for (const e1 of links[i][0]) {
        const j = e1.j;
        for (const e2 of links[i][1]) {
          const l = e2.j;
          if (l === j) continue;
          /* j's other arm and l's other arm must meet at one more bracket k */
          for (const e3 of links[j][1 - e1.back]) {
            const k = e3.j;
            if (k === i || k === l) continue;
            if (!linked.has(key(k, 1 - e3.back, l, 1 - e2.back))) continue;
            const id = [i, j, k, l].sort((p, q) => p - q).join(",");
            if (seenKeys.has(id)) continue;
            seenKeys.add(id);
            const pts: Quad = [P(i), P(j), P(k), P(l)];
            if (!this.roughlyRectangular(pts)) continue;
            rings.push(pts);
            if (rings.length >= MAX_RINGS) return { rings, pairs };
          }
        }
      }
    }
    return { rings, pairs };
  }

  /* ---------- checks against the print ---------- */

  /**
   * Could this be a flat rectangle of the card's proportions seen through the phone's lens? Four
   * random marks almost never are: the shape they imply is skewed or has the wrong proportions.
   * (The lens is only roughly known, and a card in the hand is rarely quite flat, so the limits
   * are generous: this only weeds out the wildest guesses, the print does the real checking.)
   */
  private plausibleRectangle(H: number[]): boolean {
    const f = this.focal, px = (this.w - 1) / 2, py = (this.h - 1) / 2;
    const ax = (H[0] - px * H[6]) / f, ay = (H[3] - py * H[6]) / f, az = H[6];
    const bx = (H[1] - px * H[7]) / f, by = (H[4] - py * H[7]) / f, bz = H[7];
    const la = Math.hypot(ax, ay, az), lb = Math.hypot(bx, by, bz);
    if (!(la > 1e-9 && lb > 1e-9)) return false;
    const aspect = lb / la;
    const skew = Math.abs(ax * bx + ay * by + az * bz) / (la * lb);
    return aspect > D.aspect * 0.5 && aspect < D.aspect * 1.9 && skew < 0.5;
  }

  /** The same test before a ring is turned the right way up: either side may be the long one. */
  private roughlyRectangular(pts: FinderPoint[]): boolean {
    if (!isConvexQuad(pts)) return false;
    if (Math.abs(quadArea(pts)) < this.w * this.h * 0.004) return false;
    const H = homographyFrom4(UNIT_SQUARE, pts);
    if (!H) return false;
    const f = this.focal, px = (this.w - 1) / 2, py = (this.h - 1) / 2;
    const ax = (H[0] - px * H[6]) / f, ay = (H[3] - py * H[6]) / f, az = H[6];
    const bx = (H[1] - px * H[7]) / f, by = (H[4] - py * H[7]) / f, bz = H[7];
    const la = Math.hypot(ax, ay, az), lb = Math.hypot(bx, by, bz);
    if (!(la > 1e-9 && lb > 1e-9)) return false;
    if (Math.abs(ax * bx + ay * by + az * bz) / (la * lb) > 0.5) return false;
    const r = la > lb ? lb / la : la / lb;
    return r > BRACKET_RECT_ASPECT * 0.5;
  }

  /** Share of ink in a patch of the card, sampled on a grid through the homography; -1 if off-picture. */
  /** Share of a patch of the card that is marked (`dark`: that is ink proper); -1 if mostly off the picture. */
  private inkShare(H: number[], u0: number, u1: number, v0: number, v1: number, nu: number, nv: number, dark = false): number {
    const { w, ink, rx0, ry0, rx1, ry1 } = this;
    const from = dark ? 2 : 1;
    let hit = 0, total = 0;
    for (let j = 0; j < nv; j++) {
      const v = v0 + ((j + 0.5) / nv) * (v1 - v0);
      for (let i = 0; i < nu; i++) {
        const u = u0 + ((i + 0.5) / nu) * (u1 - u0);
        const d = H[6] * u + H[7] * v + H[8];
        const x = Math.round((H[0] * u + H[1] * v + H[2]) / d), y = Math.round((H[3] * u + H[4] * v + H[5]) / d);
        if (x < rx0 || y < ry0 || x >= rx1 || y >= ry1) continue;
        total++;
        if (ink[y * w + x] >= from) hit++;
      }
    }
    return total >= nu * nv * 0.7 ? hit / total : -1;
  }

  /** Mean darkness of a patch of the card against the paper's own brightness there (0 = bare paper); -1 if mostly off the picture. */
  private shade(H: number[], u0: number, u1: number, v0: number, v1: number, nu: number, nv: number): number {
    const { w, gray, white, rx0, ry0, rx1, ry1 } = this;
    let sum = 0, total = 0;
    for (let j = 0; j < nv; j++) {
      const v = v0 + ((j + 0.5) / nv) * (v1 - v0);
      for (let i = 0; i < nu; i++) {
        const u = u0 + ((i + 0.5) / nu) * (u1 - u0);
        const d = H[6] * u + H[7] * v + H[8];
        const x = Math.round((H[0] * u + H[1] * v + H[2]) / d), y = Math.round((H[3] * u + H[4] * v + H[5]) / d);
        if (x < rx0 || y < ry0 || x >= rx1 || y >= ry1) continue;
        const paper = white[y * w + x];
        if (paper < MIN_PAPER) continue;
        total++;
        const dark = (paper - gray[y * w + x]) / paper;
        if (dark > 0) sum += dark;
      }
    }
    return total >= nu * nv * 0.7 ? sum / total : -1;
  }

  private scoreInside(H: number[]): { score: number; qrInk: number; textInk: number; cleanInk: number } | null {
    const q = D.qr;
    const qw = q.u1 - q.u0, qh = q.v1 - q.v0;
    const qrInk = this.inkShare(H, q.u0 + qw * 0.1, q.u1 - qw * 0.1, q.v0 + qh * 0.1, q.v1 - qh * 0.1, 10, 10);
    if (qrInk < 0.22) return null;
    /* the block fills its square: every quarter of it has ink (a caption or a block that is only
       partly in the square does not), and a frame drawn close round it is clean on all four sides */
    const um = (q.u0 + q.u1) / 2, vm = (q.v0 + q.v1) / 2;
    for (const [a0, a1, b0, b1] of [[q.u0, um, q.v0, vm], [um, q.u1, q.v0, vm], [q.u0, um, vm, q.v1], [um, q.u1, vm, q.v1]]) {
      if (this.inkShare(H, a0 + qw * 0.06, a1 - qw * 0.06, b0 + qh * 0.06, b1 - qh * 0.06, 5, 5) < 0.14) return null;
    }
    const fu = qw * 0.16, fv = qh * 0.16, gu = qw * 0.1, gv = qh * 0.1;
    const frame = Math.max(
      this.inkShare(H, q.u0 - gu - fu, q.u0 - gu, q.v0 - gv, q.v1 + gv, 3, 10, true),
      this.inkShare(H, q.u1 + gu, q.u1 + gu + fu, q.v0 - gv, q.v1 + gv, 3, 10, true),
      this.inkShare(H, q.u0 - gu, q.u1 + gu, q.v0 - gv - fv, q.v0 - gv, 10, 3, true),
      this.inkShare(H, q.u0 - gu, q.u1 + gu, q.v1 + gv, q.v1 + gv + fv * 0.6, 10, 2, true),
    );
    if (frame > 0.2) return null;
    /* clean paper beside the QR block, above it, and along the bottom */
    const left = this.inkShare(H, q.u0 - qw * 1.3, q.u0 - qw * 0.25, q.v0, q.v1, 8, 8, true);
    const right = this.inkShare(H, q.u1 + qw * 0.25, q.u1 + qw * 1.3, q.v0, q.v1, 8, 8, true);
    const top = this.inkShare(H, D.cleanTop.u0, D.cleanTop.u1, D.cleanTop.v0, D.cleanTop.v1, 16, 5, true);
    const bottom = this.inkShare(H, 0.18, 0.82, 0.74, 0.88, 16, 5, true);
    const cleans = [left, right, top, bottom].filter((c) => c >= 0);
    if (cleans.length < 3) return null;
    const cleanInk = Math.max(...cleans);
    if (cleanInk > 0.16) return null;
    const t = D.text;
    let textInk = Math.max(0, this.inkShare(H, t.u0 + 0.04, t.u1 - 0.04, t.v0, t.v1, 24, 6));
    if (textInk < 0.06) {
      /* In a soft picture, or from low down, the caption's thin letters blur into a grey band
         with no pixel dark enough to count as ink. The band as a whole is still darker than the
         clean paper beside the QR block and below the caption: that counts as the caption too. */
      const band = this.shade(H, t.u0 + 0.04, t.u1 - 0.04, t.v0, t.v1, 24, 6);
      const clean = Math.max(
        this.shade(H, 0.18, 0.82, 0.74, 0.88, 16, 5),
        this.shade(H, q.u0 - qw * 1.3, q.u0 - qw * 0.25, q.v0, q.v1, 8, 8),
        this.shade(H, q.u1 + qw * 0.25, q.u1 + qw * 1.3, q.v0, q.v1, 8, 8),
      );
      if (band >= 0 && clean >= 0 && band - clean >= TEXT_SHADE) textInk = Math.max(textInk, Math.min(0.06, (band - clean) * 2));
    }
    const score =
      0.5 * Math.min(1, qrInk / 0.4) +
      0.3 * Math.max(0, 1 - cleanInk / 0.16) +
      0.2 * Math.min(1, textInk / 0.06);
    return score >= 0.5 ? { score, qrInk, textInk, cleanInk } : null;
  }

  /* ---------- sub-pixel measurement ---------- */

  /**
   * Re-measures the bracket rectangle from the grey picture. The two brackets on one side share a
   * line (their arms along that side), so each side is fitted through the dark centre of both arms:
   * a long baseline, good to a fraction of a pixel. The corners are where the four lines cross.
   */
  private refine(card: BracketCard): BracketCard {
    const v = card.vertices;
    const sides: ({ px: number; py: number; dx: number; dy: number } | null)[] = [];
    for (let s = 0; s < 4; s++) {
      const a = v[s], b = v[(s + 1) & 3];
      const pts: number[] = [];
      const armUv = s === 0 || s === 2 ? D.bracketArmU : D.bracketArmV;
      /* the arm of bracket s along this side, and the arm of bracket s+1 back along it */
      let ends = 0;
      if (card.seen[s] && this.sampleArm(card.H, BRACKET_UV[s], BRACKET_UV[(s + 1) & 3], armUv, s, pts)) ends++;
      if (card.seen[(s + 1) & 3] && this.sampleArm(card.H, BRACKET_UV[(s + 1) & 3], BRACKET_UV[s], armUv, s, pts)) ends++;
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      /* only a line held at both ends is better than the first reading */
      const fitted = ends === 2 && pts.length >= 6 ? fitLinePoints(pts) : null;
      if (fitted) {
        const da = Math.abs((a.x - fitted.px) * fitted.dy - (a.y - fitted.py) * fitted.dx);
        const db = Math.abs((b.x - fitted.px) * fitted.dy - (b.y - fitted.py) * fitted.dx);
        if (da < 3 && db < 3) { sides.push(fitted); continue; }
      }
      sides.push(len > 1 ? { px: a.x, py: a.y, dx: (b.x - a.x) / len, dy: (b.y - a.y) / len } : null);
    }
    const out: FinderPoint[] = [];
    for (let i = 0; i < 4; i++) {
      const s0 = sides[(i + 3) & 3], s1 = sides[i];
      const p = s0 && s1 ? intersectLines(s0.px, s0.py, s0.dx, s0.dy, s1.px, s1.py, s1.dx, s1.dy) : null;
      out.push(p && Math.hypot(p.x - v[i].x, p.y - v[i].y) < 4 ? p : v[i]);
    }
    const vertices = out as Quad;
    const H = homographyFrom4(BRACKET_UV, vertices);
    return H ? { ...card, vertices, H } : card;
  }

  /**
   * Walks along one arm of a bracket (from its corner towards the bracket at `toUv`) and records,
   * at each step, the darkness-weighted centre of the stroke across the arm. True if the arm gave
   * at least two good readings.
   */
  private sampleArm(H: number[], fromUv: [number, number], toUv: [number, number], armUv: number, side: number, out: number[]): boolean {
    const { w, h, gray, white } = this;
    const horizontal = side === 0 || side === 2;
    const dirU = horizontal ? Math.sign(toUv[0] - fromUv[0]) : 0;
    const dirV = horizontal ? 0 : Math.sign(toUv[1] - fromUv[1]);
    const p0 = applyH(H, fromUv[0], fromUv[1]);
    const p1 = applyH(H, fromUv[0] + dirU * armUv, fromUv[1] + dirV * armUv);
    const len = Math.hypot(p1.x - p0.x, p1.y - p0.y);
    if (len < 2.5) return false;
    const tx = (p1.x - p0.x) / len, ty = (p1.y - p0.y) / len;
    const nx = -ty, ny = tx;
    /* how wide the stroke looks across this arm, to size the search across it */
    const strokeUv = D.bracketStrokeU;
    const q = applyH(H, fromUv[0] + (horizontal ? 0 : strokeUv), fromUv[1] + (horizontal ? strokeUv / D.aspect : 0));
    const across = Math.abs((q.x - p0.x) * nx + (q.y - p0.y) * ny);
    const reach = Math.max(2.5, across * 1.2 + 1.5);
    const steps = Math.max(3, Math.min(24, Math.round(len)));
    /* start past the corner, where the other arm's ink would pull the centre sideways */
    const startT = Math.min(0.45, (across * 1.2 + 1) / len);
    let got = 0;
    for (let i = 0; i < steps; i++) {
      const t = startT + ((i + 0.5) / steps) * (0.94 - startT);
      const bx = p0.x + tx * len * t, by = p0.y + ty * len * t;
      let sw = 0, so = 0, peak = 0;
      for (let o = -reach; o <= reach; o += 0.5) {
        const x = bx + nx * o, y = by + ny * o;
        if (x < 0 || y < 0 || x >= w - 1 || y >= h - 1) { sw = 0; break; }
        const g = bilinear(gray, w, x, y);
        const paper = white[Math.round(y) * w + Math.round(x)];
        const dark = paper - g - paper * 0.06;
        if (dark <= 0) continue;
        const wgt = dark * dark;
        sw += wgt;
        so += wgt * o;
        if (dark > peak) peak = dark;
      }
      if (sw <= 0 || peak < 10) continue;
      const o = so / sw;
      if (Math.abs(o) > reach * 0.85) continue;
      out.push(bx + nx * o, by + ny * o);
      got++;
    }
    return got >= 2;
  }
}

/* ---------- small helpers ---------- */

/**
 * Middle of the longest run of entries above `level` (gaps of one entry allowed); -1 if that run is
 * shorter than a third of the list or touches either end.
 */
function denseRunCentre(counts: number[], level: number): number {
  let bestA = -1, bestB = -1, a = -1, gap = 0;
  for (let i = 0; i <= counts.length; i++) {
    const on = i < counts.length && counts[i] >= level;
    if (on) {
      if (a < 0) a = i;
      gap = 0;
    } else if (a >= 0) {
      gap++;
      if (gap > 1 || i === counts.length) {
        const b = i - gap + 1;
        if (b - a > bestB - bestA) { bestA = a; bestB = b; }
        a = -1;
        gap = 0;
      }
    }
  }
  if (bestA <= 0 || bestB >= counts.length || bestB - bestA < counts.length / 3) return -1;
  return (bestA + bestB) / 2;
}

type Affine = [number, number, number, number, number, number];

/** The affine map taking three points to three others; null if they are in line. */
function affineFrom3(from: FinderPoint[], to: FinderPoint[]): Affine | null {
  const [a, b, c] = from;
  const det = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
  if (Math.abs(det) < 1e-6) return null;
  const solve = (ta: number, tb: number, tc: number): [number, number, number] => {
    const m = ((tb - ta) * (c.y - a.y) - (tc - ta) * (b.y - a.y)) / det;
    const n = ((tc - ta) * (b.x - a.x) - (tb - ta) * (c.x - a.x)) / det;
    return [m, n, ta - m * a.x - n * a.y];
  };
  const [m0, n0, t0] = solve(to[0].x, to[1].x, to[2].x);
  const [m1, n1, t1] = solve(to[0].y, to[1].y, to[2].y);
  return [m0, n0, t0, m1, n1, t1];
}

function applyAffine(m: Affine, p: FinderPoint): FinderPoint {
  return { x: m[0] * p.x + m[1] * p.y + m[2], y: m[3] * p.x + m[4] * p.y + m[5] };
}

function rank(card: BracketCard): number {
  return card.score + card.arms * 0.05 + (card.seen.every(Boolean) ? 0.2 : 0);
}

/**
 * Which of two readings to keep. Between two that check out about equally well the smaller wins:
 * the brackets lie inside the border, so an outline that takes a piece of the border for a
 * bracket is always the bigger one.
 */
function better(card: BracketCard, than: BracketCard | null): boolean {
  if (!than) return true;
  const gain = rank(card) - rank(than);
  if (Math.abs(gain) > 0.05) return gain > 0;
  return Math.abs(quadArea(card.vertices)) < Math.abs(quadArea(than.vertices));
}

/** Sum of squared distances of a set of points from their own best-fit line, from their running sums. */
function scatterAcross(n: number, sx: number, sy: number, sxx: number, syy: number, sxy: number): number {
  const mx = sx / n, my = sy / n;
  const cxx = sxx / n - mx * mx, cyy = syy / n - my * my, cxy = sxy / n - mx * my;
  const tr = cxx + cyy, det = cxx * cyy - cxy * cxy;
  return Math.max(0, tr * 0.5 - Math.sqrt(Math.max(0, tr * tr * 0.25 - det))) * n;
}

function principalLine(n: number, sx: number, sy: number, sxx: number, syy: number, sxy: number) {
  const mx = sx / n, my = sy / n;
  const cxx = sxx / n - mx * mx, cyy = syy / n - my * my, cxy = sxy / n - mx * my;
  const ang = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  return { mx, my, dx: Math.cos(ang), dy: Math.sin(ang) };
}

function fitLinePoints(pts: number[]): { px: number; py: number; dx: number; dy: number } | null {
  const n = pts.length / 2;
  let keep = new Array<boolean>(n).fill(true);
  let line: { px: number; py: number; dx: number; dy: number } | null = null;
  /* fit, drop the points that sit off the line, fit again */
  for (let pass = 0; pass < 3; pass++) {
    let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, m = 0;
    for (let i = 0; i < n; i++) {
      if (!keep[i]) continue;
      const x = pts[i * 2], y = pts[i * 2 + 1];
      m++; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
    }
    if (m < 5) return line;
    const l = principalLine(m, sx, sy, sxx, syy, sxy);
    line = { px: l.mx, py: l.my, dx: l.dx, dy: l.dy };
    const next = keep.slice();
    let dropped = 0;
    for (let i = 0; i < n; i++) {
      if (!keep[i]) continue;
      const d = Math.abs((pts[i * 2] - line.px) * line.dy - (pts[i * 2 + 1] - line.py) * line.dx);
      if (d > 0.9) { next[i] = false; dropped++; }
    }
    if (dropped === 0) break;
    keep = next;
  }
  return line;
}

function intersectLines(p1x: number, p1y: number, d1x: number, d1y: number, p2x: number, p2y: number, d2x: number, d2y: number): FinderPoint | null {
  const det = d1x * d2y - d1y * d2x;
  if (Math.abs(det) < 1e-6) return null;
  const t = ((p2x - p1x) * d2y - (p2y - p1y) * d2x) / det;
  return { x: p1x + d1x * t, y: p1y + d1y * t };
}

function quadArea(p: FinderPoint[]): number {
  let a = 0;
  for (let i = 0; i < 4; i++) {
    const q = p[(i + 1) & 3];
    a += p[i].x * q.y - q.x * p[i].y;
  }
  return a / 2;
}

function isConvexQuad(p: FinderPoint[]): boolean {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = p[i], b = p[(i + 1) & 3], c = p[(i + 2) & 3];
    const z = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(z) < 1e-6) return false;
    const s = z > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (s !== sign) return false;
  }
  return true;
}

export function applyH(H: number[], u: number, v: number): FinderPoint {
  const d = H[6] * u + H[7] * v + H[8];
  return { x: (H[0] * u + H[1] * v + H[2]) / d, y: (H[3] * u + H[4] * v + H[5]) / d };
}

function bilinear(buf: Uint8Array, w: number, x: number, y: number): number {
  const x0 = x | 0, y0 = y | 0;
  const fx = x - x0, fy = y - y0;
  const i = y0 * w + x0;
  return (buf[i] * (1 - fx) + buf[i + 1] * fx) * (1 - fy) + (buf[i + w] * (1 - fx) + buf[i + w + 1] * fx) * fy;
}

/** Homography taking four (u, v) points to four picture points; null if they are degenerate. */
export function homographyFrom4(uv: [number, number][], pts: FinderPoint[]): number[] | null {
  const m: number[][] = [];
  for (let i = 0; i < 4; i++) {
    const [u, v] = uv[i];
    const { x, y } = pts[i];
    m.push([u, v, 1, 0, 0, 0, -u * x, -v * x, x]);
    m.push([0, 0, 0, u, v, 1, -u * y, -v * y, y]);
  }
  /* Gaussian elimination with partial pivoting on the 8x9 system */
  for (let c = 0; c < 8; c++) {
    let piv = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(m[r][c]) > Math.abs(m[piv][c])) piv = r;
    if (Math.abs(m[piv][c]) < 1e-10) return null;
    if (piv !== c) [m[piv], m[c]] = [m[c], m[piv]];
    for (let r = 0; r < 8; r++) {
      if (r === c) continue;
      const f = m[r][c] / m[c][c];
      if (f === 0) continue;
      for (let k = c; k < 9; k++) m[r][k] -= f * m[c][k];
    }
  }
  const hh: number[] = [];
  for (let i = 0; i < 8; i++) hh.push(m[i][8] / m[i][i]);
  hh.push(1);
  return hh;
}
