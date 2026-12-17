import { CARD_DESIGN } from "./cardDesign";

/** Everything worth tuning for the Christmas card AR experience, in one place. */
export const AR = {
  /** What the visitor is asked to point the camera at. */
  markerName: "your Christmas card",

  card: {
    /**
     * Exact height / width of the final Christmas card scene plane (688 / 1024 = 0.6719).
     */
    aspect: CARD_DESIGN.aspect,
  },

  /**
   * Field of view assumed along the long side of the camera picture, in degrees. Browsers do not
   * report the real lens, and modern phone main cameras sit right around 65–68°. Combined with
   * PnP corner refinement, the scene locks tightly onto all four corners of the card.
   */
  cameraFov: 66,

  /**
   * Long side of the downscaled frame the card is searched in, in pixels. Seen from a low angle the
   * two far corner brackets shrink to a few pixels; at 800 they are still readable (640 is cheaper
   * if a slow phone needs it, at the cost of losing the card sooner at low angles).
   */
  searchSize: 800,

  /**
   * The 3D models, slimmed down for phones. Each file holds named pieces; lib/christmas-ar/scene.ts
   * places them across the snowy diorama floor.
   */
  models: [
    "/christmas/models/christmas-pack.glb",
    "/christmas/models/boba-cups.glb",
    "/christmas/models/milkaboo-cow.glb",
  ],

  /**
   * Santa and the elf again, each with a small skeleton and a looping "Wave" clip. Same mesh, size
   * and footing as the still pieces in the pack, so they stand exactly where those did. Any GLB with
   * one skinned mesh and one animation clip can replace either file.
   */
  animated: {
    santa: "/christmas/models/santa-waving.glb",
    elf: "/christmas/models/elf-waving.glb",
  },

  /** Shown on the opening screen. The models are free to use commercially on condition their makers are credited. */
  credits: [
    { title: "Stylized Christmas Pack", author: "willowboxart", url: "https://sketchfab.com/3d-models/ea57b1cc9a1644229d2b1aef1901ca3a" },
    { title: "Boba Milk Tea Set", author: "qanitaarif0207", url: "https://sketchfab.com/3d-models/8af92804de1a4cf0bbad13d9d7a83cc9" },
  ],

  /** Snapchat-style dual-regime One-Euro filter: statue-still when steady, zero-lag snap in motion. */
  filter: {
    posMinCutoff: 1.1,
    posBeta: 14.0,
    rotMinCutoff: 0.9,
    rotBeta: 12.0,
  },

  /** How long the scene holds its place after the card is lost before it folds away, in seconds. */
  holdAfterLoss: 0.55,

  /**
   * Facebook Page post URL where customers comment with their captured AR photo.
   * Set NEXT_PUBLIC_FACEBOOK_POST_URL in Vercel/env, or paste the post link directly below.
   */
  facebookPostUrl:
    process.env.NEXT_PUBLIC_FACEBOOK_POST_URL ||
    "https://www.facebook.com/share/p/1A8qygs2NH/",
} as const;
