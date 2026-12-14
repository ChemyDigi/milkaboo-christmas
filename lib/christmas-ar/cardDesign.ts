/**
 * Exact normalized geometry and surface colorimetry of the lavender-purple scalloped scene plane
 * (664 x 1000 sheet -> aspect 0.664 when placed landscape in front of the viewer).
 *
 * Coordinate convention on the scene plane:
 *   u in [0, 1]: left edge -> right edge
 *   v in [0, 1]: top edge (back / fold crease) -> bottom edge (reader side)
 *
 * In 3D card space (1 unit = card width, aspect = height / width):
 *   X = u - 0.5
 *   Y = (0.5 - v) * aspect   (+Y points towards the back edge)
 */

export const CARD_DESIGN = {
  /** Exact height / width of the purple scalloped scene plane (664 / 1000). */
  aspect: 0.664,

  /**
   * Neutral-daylight calibrated albedo of the lavender-purple scalloped sheet
   * (measured median RGB 181, 164, 221 -> 0.710, 0.643, 0.867).
   * Used by room-lighting estimation so the purple plane never casts a purple tint onto the 3D scene!
   */
  surfaceAlbedo: {
    r: 0.710,
    g: 0.643,
    b: 0.867,
  },
} as const;

/** Convert normalized card coordinates (u, v) to canonical 3D plane coordinates (X, Y) in card widths. */
export function uvToCardXY(u: number, v: number, aspect: number = CARD_DESIGN.aspect): [number, number] {
  return [u - 0.5, (0.5 - v) * aspect];
}
