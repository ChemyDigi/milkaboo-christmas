/**
 * Exact normalized geometry and surface colorimetry of the final Milka Boo Christmas card
 * scene plane (1024 x 688 artwork -> aspect 0.6719 landscape).
 *
 * Visual anchors printed on the scene plane:
 *  - 4 bold black corner L-brackets framing the active scene area
 *  - Center 25x25 QR code with 3 standard 1:1:3:1:1 finder squares (TL, TR, BL)
 *  - Two-line serif callout text directly below the QR code
 *  - Subtle diagonal light-sage stripes on white cardstock
 *  - Red & dark-green candy-cane outer border along left, right, and bottom edges
 *
 * Coordinate convention on the scene plane:
 *   u in [0, 1]: left edge -> right edge
 *   v in [0, 1]: top edge (fold crease) -> bottom edge (reader side)
 *
 * In 3D card space (1 unit = card width, aspect = height / width):
 *   X = u - 0.5
 *   Y = (0.5 - v) * aspect   (+Y points towards the back / fold edge)
 */

export const CARD_DESIGN = {
  /** Exact height / width of the final scene plane artwork (688 / 1024). */
  aspect: 0.6719,

  /**
   * Neutral-daylight calibrated albedo of the off-white/light-sage striped interior
   * (measured median RGB 232, 235, 231 -> 0.910, 0.922, 0.906).
   */
  surfaceAlbedo: {
    r: 0.910,
    g: 0.922,
    b: 0.906,
  },

  /**
   * Exact centerlines of the 4 bold black corner L-brackets in normalized [u, v] space.
   * Outer vertices sit at u in {0.0518, 0.9478}, v in {0.0748, 0.9397}, with ~0.0088 W stroke width.
   * Using the centerline (+half stroke inward) makes sub-pixel dark-bar peak fitting dead-on!
   */
  brackets: [
    { name: "TL" as const, u: 0.0562, v: 0.0835, du: 1, dv: 1 },
    { name: "TR" as const, u: 0.9430, v: 0.0792, du: -1, dv: 1 },
    { name: "BR" as const, u: 0.9438, v: 0.9310, du: -1, dv: -1 },
    { name: "BL" as const, u: 0.0562, v: 0.9353, du: 1, dv: -1 },
  ],
  bracketArmU: 0.052,
  bracketArmV: 0.076,
  bracketStrokeU: 0.0088,

  /** Center QR code bounding box and exact 3 finder-pattern centers (TL, TR, BL). */
  qr: {
    u0: 0.4355,
    u1: 0.5654,
    v0: 0.3328,
    v1: 0.5247,
    finderSizeU: 0.0371,
    finders: {
      tl: { u: 0.4541, v: 0.3605 },
      tr: { u: 0.5469, v: 0.3605 },
      bl: { u: 0.4541, v: 0.4971 },
      /** Bottom-right corner of QR (has NO finder square -> uniquely defines upright 0° orientation) */
      brNonFinder: { u: 0.5469, v: 0.4971 },
    },
  },

  /** Two-line serif callout text directly below the QR code ("Scan the QR code to Unlock..."). */
  text: {
    u0: 0.1885,
    u1: 0.8125,
    v0: 0.5640,
    v1: 0.6715,
  },

  /** Clean striped paper zone above the QR code (contrasts with the dark text band below QR). */
  cleanTop: {
    u0: 0.18,
    u1: 0.82,
    v0: 0.14,
    v1: 0.27,
  },

  /** Red & dark-green candy-cane border thickness along left, right, and bottom edges. */
  borderThickness: {
    u: 0.013,
    v: 0.018,
  },
} as const;

/** Convert normalized card coordinates (u, v) to canonical 3D plane coordinates (X, Y) in card widths. */
export function uvToCardXY(u: number, v: number, aspect: number = CARD_DESIGN.aspect): [number, number] {
  return [u - 0.5, (0.5 - v) * aspect];
}
