/**
 * Exact normalized geometry of the Milka Boo Christmas card's scene half (the flat bottom plane
 * with the QR code, caption text, 4 corner L-brackets, and 3-sided candy-cane striped border).
 *
 * Coordinate convention on the scene plane:
 *   u in [0, 1]: left edge -> right edge
 *   v in [0, 1]: top edge (fold crease next to the upright wish half) -> bottom edge (reader side)
 *
 * In 3D card space (1 unit = card width, aspect = height / width):
 *   X = u - 0.5
 *   Y = (0.5 - v) * aspect   (+Y points towards the fold crease / upright wish half)
 */

export type BracketSpec = {
  readonly id: "TL" | "TR" | "BR" | "BL";
  /** Outer corner vertex of the printed L-bracket in normalized card coordinates. */
  readonly u: number;
  readonly v: number;
  /** Signed horizontal arm span pointing inward along u. */
  readonly du: number;
  /** Signed vertical arm span pointing inward along v. */
  readonly dv: number;
};

export const CARD_DESIGN = {
  /** Exact height / width of the scene half (512 / 769). */
  aspect: 0.666,

  /** The 4 printed L-shaped corner brackets ("little 4 arrows") framing the scene stage. */
  brackets: [
    { id: "TL", u: 0.0572, v: 0.0723, du: 0.0481, dv: 0.0723 },
    { id: "TR", u: 0.9402, v: 0.0723, du: -0.0481, dv: 0.0723 },
    { id: "BR", u: 0.9402, v: 0.9296, du: -0.0481, dv: -0.0723 },
    { id: "BL", u: 0.0572, v: 0.9296, du: 0.0481, dv: -0.0723 },
  ] as readonly [BracketSpec, BracketSpec, BracketSpec, BracketSpec],

  /** Outer bounding box of the printed QR code on the scene half (any QR version fits this box). */
  qr: {
    u0: 0.4486,
    u1: 0.5475,
    v0: 0.3867,
    v1: 0.5332,
    centerU: 0.4980,
    centerV: 0.4600,
    widthU: 0.0989,
    heightV: 0.1465,
  },

  /** "Scan the QR code to Unlock Milka Boo's / Christmas Magic!" text band directly below the QR code. */
  caption: {
    u0: 0.31,
    u1: 0.685,
    v0: 0.56,
    v1: 0.628,
  },

  /** Blank cream paper band symmetrically above the QR code (breaks 180-degree flip ambiguity). */
  aboveQrBlank: {
    u0: 0.31,
    u1: 0.685,
    v0: 0.275,
    v1: 0.355,
  },

  /** Clean cream paper flanking zones left & right of the QR code (writing half has ruled lines here). */
  cleanFlanks: [
    { u0: 0.14, u1: 0.37, v0: 0.22, v1: 0.78 },
    { u0: 0.63, u1: 0.86, v0: 0.22, v1: 0.78 },
  ] as readonly { readonly u0: number; readonly u1: number; readonly v0: number; readonly v1: number }[],

  /** Inner boundary of the red-and-green candy-cane striped border (present on Left, Right, Bottom only). */
  border: {
    leftU: 0.022,
    rightU: 0.975,
    bottomV: 0.967,
    /** Top edge is the fold crease — no red/green stripes. */
    topClearV: 0.032,
  },
} as const;

/** Convert normalized card coordinates (u, v) to canonical 3D plane coordinates (X, Y) in card widths. */
export function uvToCardXY(u: number, v: number, aspect: number = CARD_DESIGN.aspect): [number, number] {
  return [u - 0.5, (0.5 - v) * aspect];
}
