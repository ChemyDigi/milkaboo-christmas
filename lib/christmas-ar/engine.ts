import * as THREE from "three";
import { AR } from "./config";
import {
  CardDetector,
  type CardAnchors,
  type CardCorners,
  type CardLightSample,
  type TrackedFiducials,
} from "./cardTracker";
import { GyroSource } from "./gyro";
import { LockedInspectController } from "./lockedInspect";
import { createChristmasScene, type ChristmasScene } from "./scene";
import { WorldLock } from "./worldLock";

export type TrackingState = "searching" | "tracking";

export type ArEngineOptions = {
  /** already playing the camera stream */
  video: HTMLVideoElement;
  /** full-viewport WebGL canvas laid over the video */
  canvas: HTMLCanvasElement;
  onTracking: (state: TrackingState) => void;
  /** optional canvas, same box as the video, to outline what the tracker sees */
  debug?: HTMLCanvasElement | null;
  /** the phone's motion sensors may be used (see motionPermission.ts): turns on the world lock */
  motion?: boolean;
};

/**
 * Runs the AR experience:
 * - Tracks the printed card via temporal sub-pixel edge tracking + 6-DoF PnP refinement
 * - World lock: fuses each sighting with the gyroscope so the scene stays put in the room, follows
 *   turns of the phone without filter lag, and keeps its place when the card leaves the picture
 * - Without motion sensors (or with ?classic): stabilizes pose with an adaptive One-Euro filter
 * - Composites the lit, shadow-casting 3D Christmas scene & foreground snowfall cleanly over the live camera feed
 */
export class ArEngine {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly stage = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(50, 1, 0.02, 100);
  /** card local frame: origin at centre, x right, y towards top edge, z out of face, 1 unit = width */
  private readonly anchor = new THREE.Group();

  private readonly quadCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly cardCornersUv: [THREE.Vector2, THREE.Vector2, THREE.Vector2, THREE.Vector2] = [
    new THREE.Vector2(0.25, 0.75),
    new THREE.Vector2(0.75, 0.75),
    new THREE.Vector2(0.75, 0.25),
    new THREE.Vector2(0.25, 0.25),
  ];
  private envMap: THREE.Texture;

  /* frame-locked WebGL camera backdrop (0ms phase lag between live video and 3D diorama!) */
  private readonly cameraBackdrop: CameraBackdrop;
  /* ambient foreground screen-space snow (bridges the room and the 3D card diorama) */
  private readonly fgSnow: ForegroundSnow;

  private readonly detector = new CardDetector();
  private readonly inspect = new LockedInspectController();
  private readonly searchCanvas = document.createElement("canvas");
  private readonly searchCtx: CanvasRenderingContext2D;

  /* pose filtering state (One-Euro filter) */
  private readonly targetPosition = new THREE.Vector3();
  private readonly targetRotation = new THREE.Quaternion();
  private readonly visualPosition = new THREE.Vector3();
  private readonly visualRotation = new THREE.Quaternion();
  private readonly prevRawPos = new THREE.Vector3();
  private readonly prevRawRot = new THREE.Quaternion();
  private readonly posVel = new THREE.Vector3();
  private rotSpeed = 0;
  private hasFilterPrev = false;

  /* world lock: gyroscope + tracker fused so the scene stays put in the room (null = classic filter only) */
  private readonly gyro: GyroSource | null;
  private readonly world: WorldLock | null;
  private readonly worldPosition = new THREE.Vector3();
  private readonly worldRotation = new THREE.Quaternion();
  /** the pose on screen came from the world lock on the latest camera picture */
  private worldActive = false;
  /** timestamp of the camera picture being tracked, on the performance.now() clock */
  private frameTime = 0;
  private lastWorldFrameTime = 0;
  private pendingFrameTime = 0;
  private hasCaptureTime = false;
  private latencyHinted = false;

  /** card height / width, anchored to the printed card's exact aspect ratio */
  private aspect: number = AR.card.aspect;
  private lastCorners: CardCorners | null = null;
  private lastAnchors: CardAnchors | null = null;
  private lastFiducials: TrackedFiducials | null = null;
  private lastSeen = -Infinity;
  private lastMode: "tracked" | "detected" | "imagined" | "none" = "none";
  private lastReproj = 0;
  private placed = false;
  private locked = false;
  private visualLockFresh = false;
  private presence = 0;
  private snowOpacity = 0;
  private state: TrackingState = "searching";
  private readonly ambientLight: CardLightSample = {
    r: 0.89,
    g: 0.88,
    b: 0.85,
    luma: 0.87,
    illumR: 1.0,
    illumG: 1.0,
    illumB: 1.0,
    roomR: 0.72,
    roomG: 0.72,
    roomB: 0.74,
    roomLuma: 0.72,
    lightDirX: -0.35,
    lightDirY: 0.25,
    directness: 0.55,
  };

  private raf = 0;
  private videoFrameHandle = 0;
  private hasFreshVideoFrame = false;
  private clock = 0;
  private lastTick = 0;
  private lastVideoTime = -1;
  private fps = 60;
  private trackMs = 0;
  private dprCap = 2;
  private lowFpsSeconds = 0;
  private disposed = false;

  private constructor(private readonly options: ArEngineOptions, private readonly content: ChristmasScene) {
    this.renderer = new THREE.WebGLRenderer({
      canvas: options.canvas,
      alpha: true,
      antialias: true,
      powerPreference: "high-performance",
    });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.autoClear = false;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    /* procedural warm festive studio environment map for glossy, vibrant PBR reflections */
    this.envMap = createFestiveEnvMap(this.renderer);
    this.stage.environment = this.envMap;

    this.searchCtx = this.searchCanvas.getContext("2d", { willReadFrequently: true })!;
    this.anchor.add(content.root);
    this.anchor.visible = false;
    this.stage.add(this.anchor);

    if (options.motion && AR.world.enabled) {
      this.gyro = new GyroSource();
      this.gyro.start();
      this.world = new WorldLock(this.gyro.history, AR.world);
    } else {
      this.gyro = null;
      this.world = null;
    }

    this.cameraBackdrop = createCameraBackdrop(options.video);
    this.fgSnow = createForegroundSnow();
    this.dprCap = Math.min(window.devicePixelRatio || 1, 2);
    this.scheduleVideoFrameCallback();
  }

  private scheduleVideoFrameCallback() {
    const video = this.options.video as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: number, metadata?: { captureTime?: number }) => void) => number;
      cancelVideoFrameCallback?: (id: number) => void;
    };
    if (typeof video.requestVideoFrameCallback !== "function") return;
    const onFrame = (now: number, metadata?: { captureTime?: number }) => {
      if (this.disposed) return;
      this.hasFreshVideoFrame = true;
      /* when the camera took this picture if the browser says (and says it on the page's own clock),
         otherwise when it was handed over */
      const capture = metadata?.captureTime;
      this.hasCaptureTime = typeof capture === "number" && Math.abs(now - capture) < 1000;
      this.pendingFrameTime = this.hasCaptureTime ? (capture as number) : now;
      this.videoFrameHandle = video.requestVideoFrameCallback!(onFrame);
    };
    this.videoFrameHandle = video.requestVideoFrameCallback(onFrame);
  }

  static async create(options: ArEngineOptions): Promise<ArEngine> {
    const content = await createChristmasScene();
    const engine = new ArEngine(options, content);
    engine.lastTick = performance.now();
    engine.raf = requestAnimationFrame(engine.tick);
    return engine;
  }

  /**
   * Locks or unlocks the 3D scene in place so the visitor can move closer to the postcard
   * (enlarging the models) and point the camera freely around to inspect the diorama.
   * Call inside a user click/tap handler so iOS grants gyroscope permission.
   */
  async setLocked(lock: boolean): Promise<boolean> {
    if (lock) {
      if (!this.placed) return false;
      this.locked = true;
      await this.inspect.start(this.anchor.position, this.anchor.quaternion);
      return true;
    }
    this.locked = false;
    this.inspect.stop();
    this.hasFilterPrev = false;
    this.world?.reset();
    this.worldActive = false;
    return false;
  }

  isLocked(): boolean {
    return this.locked;
  }

  /** Optional pinch-to-zoom multiplier while locked (1.0 = natural physical scale). */
  setInspectZoom(zoom: number) {
    if (!this.locked) return;
    this.inspect.setUserZoom(zoom);
  }

  getInspectZoom(): number {
    return this.inspect.getUserZoom();
  }

  dispose() {
    this.disposed = true;
    this.inspect.stop();
    this.gyro?.stop();
    cancelAnimationFrame(this.raf);
    const video = this.options.video as HTMLVideoElement & { cancelVideoFrameCallback?: (id: number) => void };
    if (this.videoFrameHandle && typeof video.cancelVideoFrameCallback === "function") {
      video.cancelVideoFrameCallback(this.videoFrameHandle);
    }
    this.content.dispose();
    this.cameraBackdrop.dispose();
    this.fgSnow.dispose();
    this.envMap.dispose();
    this.renderer.dispose();
  }

  private tick = (now: number) => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.tick);
    const dt = Math.min(0.1, Math.max(0.001, (now - this.lastTick) / 1000));
    this.lastTick = now;
    this.clock += dt;
    this.fps += (1 / dt - this.fps) * 0.05;

    /* adaptive DPR keeps frame rate silky smooth (~60fps) on mid-range & high-DPR phones */
    if (this.fps < 46 && this.dprCap > 1.25) {
      this.lowFpsSeconds += dt;
      if (this.lowFpsSeconds > 1.2) {
        this.dprCap = this.dprCap > 1.6 ? 1.5 : 1.25;
        this.lowFpsSeconds = 0;
      }
    } else {
      this.lowFpsSeconds = Math.max(0, this.lowFpsSeconds - dt * 0.5);
    }

    const { video } = this.options;
    const ready = video.readyState >= 2 && video.videoWidth > 0;
    if (ready) this.fitToVideo();

    /* run tracker & sync WebGL camera frame in exact lockstep whenever a fresh camera frame arrives */
    const newFrame = ready && (this.hasFreshVideoFrame || video.currentTime !== this.lastVideoTime);
    if (newFrame) {
      /* the picture's own timestamp; browsers without per-picture callbacks only offer "now" */
      if (this.hasFreshVideoFrame && this.pendingFrameTime > 0) this.frameTime = this.pendingFrameTime;
      else if (!this.videoFrameHandle) this.frameTime = now;
      this.hasFreshVideoFrame = false;
      this.lastVideoTime = video.currentTime;
      if (this.world && !this.latencyHinted) {
        /* starting guess for the camera delay; worldLock measures the real one as the phone is turned */
        this.world.setLatency(this.hasCaptureTime ? 15 : 75);
        this.latencyHinted = true;
      }
      /* upload the exact video frame we are tracking -> 0ms video-to-3D lag! */
      this.cameraBackdrop.uploadFrame();
      const t0 = performance.now();
      this.track(now, dt);
      this.trackMs += (performance.now() - t0 - this.trackMs) * 0.1;
    } else if (ready && !this.visualLockFresh && this.placed && !this.locked) {
      /* While looking away between 30fps video frames, keep updating gyro world lock at 60/120fps */
      this.holdInWorld(now);
    }

    const sinceSeen = now - this.lastSeen;
    const visuallySeen = sinceSeen < AR.holdAfterLoss * 1000;
    /* world lock: the scene keeps its place in the room for a while after the card leaves the picture */
    const worldHeld =
      !this.locked && this.placed && this.worldActive && sinceSeen < AR.world.holdSeconds * 1000;
    const seen = (this.locked && this.placed) || visuallySeen || worldHeld;

    if (this.locked && this.placed && !this.visualLockFresh) {
      /* While locked and pointed away from the QR/brackets, drive pose smoothly at 60fps from gyro + optical flow */
      if (this.inspect.computeLockedPose(false, this.targetPosition, this.targetRotation)) {
        const smooth = 1 - Math.exp(-dt * 20);
        this.anchor.position.lerp(this.targetPosition, smooth);
        this.anchor.quaternion.slerp(this.targetRotation, smooth);
      }
    } else if (this.worldActive && !this.locked) {
      /* world lock already placed the scene for exactly the camera picture on screen: nothing to smooth */
    } else if (seen && this.placed) {
      /* Snapchat-style dual-regime filter: soft dead-zone when steady, near-zero lag when moving */
      const speedPos = this.posVel.length();
      const posErr = this.anchor.position.distanceTo(this.targetPosition);
      const rotErr = 2 * Math.acos(Math.min(1, Math.abs(this.anchor.quaternion.dot(this.targetRotation))));

      const stillPos = speedPos < 0.045 && posErr < 0.0045;
      const stillRot = this.rotSpeed < 0.08 && rotErr < 0.006;

      const posCutoff = stillPos
        ? AR.filter.posMinCutoff * 0.55
        : AR.filter.posMinCutoff + AR.filter.posBeta * speedPos;
      const rotCutoff = stillRot
        ? AR.filter.rotMinCutoff * 0.55
        : AR.filter.rotMinCutoff + AR.filter.rotBeta * this.rotSpeed;

      const alphaPos = oneEuroAlpha(posCutoff, dt);
      const alphaRot = oneEuroAlpha(rotCutoff, dt);
      this.anchor.position.lerp(this.targetPosition, alphaPos);
      this.anchor.quaternion.slerp(this.targetRotation, alphaRot);
    }

    /* dynamically match WebGL PBR exposure to the real room's brightness so 3D models sit naturally in dim or bright rooms */
    const targetExposure = THREE.MathUtils.clamp(0.68 + this.ambientLight.luma * 0.44, 0.72, 1.14);
    this.renderer.toneMappingExposure += (targetExposure - this.renderer.toneMappingExposure) * (1 - Math.exp(-dt * 4));

    this.presence = seen
      ? Math.min(1, this.presence + dt / this.content.revealSeconds)
      : Math.max(0, this.presence - dt / 0.45);

    /* smooth ramp for ambient foreground snowfall while tracking */
    const snowTarget = seen ? Math.min(1, this.presence * 2.4) : 0;
    this.snowOpacity += (snowTarget - this.snowOpacity) * (1 - Math.exp(-dt * 6.5));

    if (this.presence === 0 && sinceSeen > 1200) {
      this.placed = false;
      this.hasFilterPrev = false;
      this.world?.reset();
      this.worldActive = false;
    }
    this.anchor.visible = this.presence > 0;

    const state: TrackingState = seen ? "tracking" : "searching";
    if (state !== this.state) {
      this.state = state;
      this.options.onTracking(state);
    }

    this.content.update(this.clock, dt, this.presence, this.aspect, this.ambientLight);
    this.anchor.updateMatrixWorld(true);

    if (ready) {
      this.renderFrame(dt);
    } else {
      this.renderer.setRenderTarget(null);
      this.renderer.clear();
    }

    if (this.options.debug) this.drawDebug(this.options.debug, seen);
  };

  /** Renders the frame-locked camera video, 3D Christmas scene, and foreground snowfall in one synced pass. */
  private renderFrame(dt: number) {
    const { canvas, video } = this.options;
    const cw = canvas.clientWidth, ch = canvas.clientHeight;
    if (cw === 0 || ch === 0) return;

    const canvasAspect = cw / ch;
    const videoAspect = video.videoWidth / Math.max(1, video.videoHeight);

    this.renderer.setRenderTarget(null);
    this.renderer.clear(true, true, false);

    /* 1. Draw the exact camera frame that was just tracked (0ms video-to-3D lag, exact object-fit: cover UVs) */
    if (this.cameraBackdrop.hasFrame()) {
      this.cameraBackdrop.updateCrop(videoAspect, canvasAspect);
      this.renderer.render(this.cameraBackdrop.scene, this.quadCamera);
      this.renderer.clearDepth();
    }

    /* 2. Draw the environment-lit 3D Christmas scene in lockstep over the tracked card frame */
    this.renderer.render(this.stage, this.camera);

    /* gentle ambient foreground snowfall tying background & card into one cohesive snow globe */
    if (this.snowOpacity > 0.01) {
      if (this.placed) {
        const halfH = this.aspect * 0.5;
        projectCorner(this.anchor, this.camera, -0.5, halfH, this.cardCornersUv[0]);
        projectCorner(this.anchor, this.camera, 0.5, halfH, this.cardCornersUv[1]);
        projectCorner(this.anchor, this.camera, 0.5, -halfH, this.cardCornersUv[2]);
        projectCorner(this.anchor, this.camera, -0.5, -halfH, this.cardCornersUv[3]);
      }
      this.fgSnow.update(
        this.clock,
        dt,
        this.snowOpacity,
        canvasAspect,
        this.cardCornersUv[0],
        this.cardCornersUv[1],
        this.cardCornersUv[2],
        this.cardCornersUv[3],
      );
      this.renderer.render(this.fgSnow.scene, this.quadCamera);
    }
  }

  /** Scale that makes the camera picture cover the canvas, as CSS object-fit: cover does. */
  private coverScale(): number {
    const { video, canvas } = this.options;
    return Math.max(canvas.clientWidth / video.videoWidth, canvas.clientHeight / video.videoHeight);
  }

  /** Focal length in camera-picture pixels, from the assumed field of view. */
  private focal(): number {
    const { video } = this.options;
    return Math.max(video.videoWidth, video.videoHeight) / 2 / Math.tan(THREE.MathUtils.degToRad(AR.cameraFov / 2));
  }

  /** Size of the downscaled copy of the picture the card is searched in, and its scale factor. */
  private searchSize(): { w: number; h: number; k: number } {
    const { video } = this.options;
    const k = AR.searchSize / Math.max(video.videoWidth, video.videoHeight);
    return { w: Math.round(video.videoWidth * k), h: Math.round(video.videoHeight * k), k };
  }

  /** Keeps the drawing surface and virtual lens matched to the camera picture. */
  private fitToVideo() {
    const { canvas } = this.options;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (w === 0 || h === 0) return;
    const ratio = Math.min(window.devicePixelRatio || 1, this.dprCap);
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      this.renderer.setPixelRatio(ratio);
      this.renderer.setSize(w, h, false);
    }
    const fov = THREE.MathUtils.radToDeg(2 * Math.atan(h / 2 / (this.focal() * this.coverScale())));
    if (Math.abs(fov - this.camera.fov) > 1e-4 || Math.abs(w / h - this.camera.aspect) > 1e-6) {
      this.camera.fov = fov;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
  }

  /** One pass of the tracker over the current camera picture. */
  private track(now: number, dt: number) {
    const { video } = this.options;
    const { w, h, k } = this.searchSize();
    if (this.searchCanvas.width !== w || this.searchCanvas.height !== h) {
      this.searchCanvas.width = w;
      this.searchCanvas.height = h;
    }
    this.searchCtx.drawImage(video, 0, 0, w, h);
    const frameRgba = this.searchCtx.getImageData(0, 0, w, h).data;
    const recent = now - this.lastSeen < 850 ? this.lastCorners : null;
    const found = this.detector.detect(
      frameRgba,
      w,
      h,
      this.focal() * k,
      recent,
      AR.card.aspect,
      this.locked,
    );
    if (this.locked) {
      this.inspect.updateFlowFrame(frameRgba, w, h, this.focal() * k, !found);
    }
    if (!found) {
      this.lastMode = "none";
      this.visualLockFresh = false;
      this.holdInWorld();
      return;
    }

    const { pose, light } = found;
    this.lastCorners = found.corners;
    this.lastAnchors = found.anchors;
    this.lastFiducials = found.fiducials ?? null;
    this.lastSeen = now;
    this.lastMode = found.mode;
    this.lastReproj = pose.reprojError;
    this.visualLockFresh = true;

    /* smoothly filter full real-time room environment estimate (white balance, exposure, ambient sky, light direction) */
    const envRate = 0.10;
    const dirRate = 0.04; /* steer key-light direction gently so shadows never jump */
    this.ambientLight.r += (light.r - this.ambientLight.r) * envRate;
    this.ambientLight.g += (light.g - this.ambientLight.g) * envRate;
    this.ambientLight.b += (light.b - this.ambientLight.b) * envRate;
    this.ambientLight.luma += (light.luma - this.ambientLight.luma) * envRate;
    this.ambientLight.illumR += (light.illumR - this.ambientLight.illumR) * envRate;
    this.ambientLight.illumG += (light.illumG - this.ambientLight.illumG) * envRate;
    this.ambientLight.illumB += (light.illumB - this.ambientLight.illumB) * envRate;
    this.ambientLight.roomR += (light.roomR - this.ambientLight.roomR) * envRate;
    this.ambientLight.roomG += (light.roomG - this.ambientLight.roomG) * envRate;
    this.ambientLight.roomB += (light.roomB - this.ambientLight.roomB) * envRate;
    this.ambientLight.roomLuma += (light.roomLuma - this.ambientLight.roomLuma) * envRate;
    this.ambientLight.lightDirX += (light.lightDirX - this.ambientLight.lightDirX) * dirRate;
    this.ambientLight.lightDirY += (light.lightDirY - this.ambientLight.lightDirY) * dirRate;
    this.ambientLight.directness += (light.directness - this.ambientLight.directness) * dirRate;

    /* tracker space: x right, y down, z forward; three.js: x right, y up, z towards viewer */
    this.visualPosition.set(pose.position[0], -pose.position[1], -pose.position[2]);
    this.visualRotation.setFromRotationMatrix(
      basis.makeBasis(
        axisX.set(pose.right[0], -pose.right[1], -pose.right[2]),
        axisY.set(pose.up[0], -pose.up[1], -pose.up[2]),
        axisZ.set(pose.normal[0], -pose.normal[1], -pose.normal[2]),
      ),
    );

    /* single-frame outlier damping: prevents rare 1-frame noise spikes from jolting the diorama */
    if (this.hasFilterPrev && this.placed) {
      const jumpPos = this.visualPosition.distanceTo(this.prevRawPos);
      const jumpRot = 2 * Math.acos(Math.min(1, Math.abs(this.visualRotation.dot(this.prevRawRot))));
      if (jumpPos > 0.16 && pose.reprojError > 2.2) {
        this.visualPosition.lerp(this.prevRawPos, 0.55);
      }
      if (jumpRot > 0.28 && pose.reprojError > 2.2) {
        this.visualRotation.slerp(this.prevRawRot, 0.55);
      }
    }

    if (this.locked) {
      this.inspect.syncFromVisual(this.visualPosition, this.visualRotation);
      this.inspect.computeLockedPose(true, this.targetPosition, this.targetRotation);
    } else {
      this.targetPosition.copy(this.visualPosition);
      this.targetRotation.copy(this.visualRotation);
    }

    /* update One-Euro derivative estimators */
    if (this.hasFilterPrev) {
      const invDt = 1 / Math.max(0.008, dt);
      deltaPos.subVectors(this.targetPosition, this.prevRawPos).multiplyScalar(invDt);
      const dAlpha = oneEuroAlpha(1.5, dt);
      this.posVel.lerp(deltaPos, dAlpha);

      const dot = Math.min(1, Math.abs(this.targetRotation.dot(this.prevRawRot)));
      const angVel = 2 * Math.acos(dot) * invDt;
      this.rotSpeed += (angVel - this.rotSpeed) * dAlpha;
    } else {
      this.posVel.set(0, 0, 0);
      this.rotSpeed = 0;
      this.hasFilterPrev = true;
    }
    this.prevRawPos.copy(this.targetPosition);
    this.prevRawRot.copy(this.targetRotation);

    if (!this.placed) {
      this.anchor.position.copy(this.targetPosition);
      this.anchor.quaternion.copy(this.targetRotation);
      this.aspect = AR.card.aspect;
      this.placed = true;
    }

    /* world lock: fuse this sighting with the gyroscope and draw the result on this very picture */
    this.worldActive = false;
    if (!this.locked && this.world && !this.world.degraded) {
      const frameDt = THREE.MathUtils.clamp((this.frameTime - this.lastWorldFrameTime) / 1000, 0.005, 0.1);
      this.lastWorldFrameTime = this.frameTime;
      const facing = Math.abs(pose.normal[2]);
      if (
        this.world.update(
          this.frameTime,
          frameDt,
          this.visualPosition,
          this.visualRotation,
          this.worldPosition,
          this.worldRotation,
          facing,
        )
      ) {
        this.anchor.position.copy(this.worldPosition);
        this.anchor.quaternion.copy(this.worldRotation);
        /* keep fallback targets synced so any handoff out of world lock has zero snap */
        this.targetPosition.copy(this.worldPosition);
        this.targetRotation.copy(this.worldRotation);
        this.worldActive = true;
      }
    }
  }

  /** The card is not in this picture: keep the scene where it was in the room, by gyroscope alone. */
  private holdInWorld(sampleTime = this.frameTime) {
    this.worldActive = false;
    if (this.locked || !this.placed || !this.world || this.world.degraded) return;
    if (this.world.predict(sampleTime, this.worldPosition, this.worldRotation)) {
      this.anchor.position.copy(this.worldPosition);
      this.anchor.quaternion.copy(this.worldRotation);
      this.targetPosition.copy(this.worldPosition);
      this.targetRotation.copy(this.worldRotation);
      this.worldActive = true;
    }
  }

  /** Outlines the card as the tracker sees it, with diagnostics. Shown with ?debug in the address. */
  private drawDebug(canvas: HTMLCanvasElement, seen: boolean) {
    const { video } = this.options;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const ratio = Math.min(window.devicePixelRatio || 1, this.dprCap);
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const corners = this.lastCorners;
    const anchors = this.lastAnchors;
    const fiducials = this.lastFiducials;
    if (corners && seen) {
      const s = this.coverScale(), { k } = this.searchSize();
      const toScreen = (c: { x: number; y: number }) => ({
        x: ((c.x + 0.5) / k - video.videoWidth / 2) * s + w / 2,
        y: ((c.y + 0.5) / k - video.videoHeight / 2) * s + h / 2,
      });
      const strokeColor =
        this.lastMode === "tracked" ? "#39ff88" : this.lastMode === "imagined" ? "#47e6ff" : "#ffe066";
      ctx.beginPath();
      const screenPts = corners.map(toScreen);
      screenPts.forEach((p, i) => {
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.closePath();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2;
      ctx.stroke();

      /* highlight the fold crease edge (TL->TR) in amber so plane orientation is obvious */
      ctx.beginPath();
      ctx.moveTo(screenPts[0].x, screenPts[0].y);
      ctx.lineTo(screenPts[1].x, screenPts[1].y);
      ctx.strokeStyle = "#ffb84d";
      ctx.lineWidth = 3;
      ctx.stroke();

      /* draw outer corner labels */
      screenPts.forEach((p, i) => {
        const a = anchors?.[i];
        const aColor = a?.status === "imagined" ? "#47e6ff" : "#39ff88";
        ctx.beginPath();
        ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
        ctx.strokeStyle = aColor;
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.fillStyle = aColor;
        ctx.fillText(`${["TL", "TR", "BR", "BL"][i]}${a?.status === "imagined" ? "*" : ""}`, p.x + 7, p.y - 5);
      });

      /* draw locked bold corner L-brackets (lime squares) and 3 QR finder centers (yellow rings) */
      if (fiducials?.brackets) {
        ctx.strokeStyle = "#a3ff12";
        ctx.lineWidth = 2;
        for (const bp of fiducials.brackets) {
          if (!bp) continue;
          const p = toScreen(bp);
          ctx.strokeRect(p.x - 5, p.y - 5, 10, 10);
        }
      }
      if (fiducials?.qrFinders) {
        ctx.strokeStyle = "#ffe066";
        ctx.lineWidth = 2;
        for (const qp of fiducials.qrFinders) {
          if (!qp) continue;
          const p = toScreen(qp);
          ctx.beginPath();
          ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
          ctx.stroke();
        }
      }

      /* draw active KLT optical-flow keypoints locked on the card */
      if (fiducials?.keypoints) {
        ctx.fillStyle = "#00f0ff";
        for (const kp of fiducials.keypoints) {
          const p = toScreen(kp);
          ctx.beginPath();
          ctx.arc(p.x, p.y, 2.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    const ver = fiducials?.verification;
    const lockLabel = this.locked
      ? this.visualLockFresh
        ? `LOCKED (visual · ${this.inspect.getZoom().toFixed(2)}x)`
        : `LOCKED (${this.inspect.hasGyroSignal() ? "gyro+flow" : "flow"} · ${this.inspect.getZoom().toFixed(2)}x)`
      : seen
        ? `TRACKING (${this.lastMode})`
        : "searching";
    const lines = [
      lockLabel,
      `camera ${video.videoWidth}×${video.videoHeight}`,
      `${Math.round(this.fps)} fps, tracker ${this.trackMs.toFixed(1)} ms`,
      seen && this.visualLockFresh ? `err ${this.lastReproj.toFixed(2)}px${ver ? ` · L:${ver.bracketCount}/4 KLT:${ver.kltInliers}` : ""}` : "",
      seen && this.visualLockFresh && ver ? `QR ${(ver.qrScore * 100).toFixed(0)}% · txt ${(ver.textScore * 100).toFixed(0)}% · border ${(ver.borderScore * 100).toFixed(0)}%` : "",
      !this.world || !this.gyro
        ? "world lock off (no motion sensor or ?classic)"
        : this.world.degraded
          ? "world lock off (gyro disagrees with camera)"
          : `world lock ${this.worldActive ? (this.visualLockFresh ? "on" : "holding") : "waiting"} · gyro ${Math.round(this.gyro.rateHz)}Hz · delay ${Math.round(this.world.latencyMs)}ms${this.hasCaptureTime ? " (capture)" : ""}`,
    ];
    ctx.font = "12px ui-monospace, monospace";
    ctx.textAlign = "right";
    lines.forEach((line, i) => {
      if (!line) return;
      ctx.fillStyle = "rgb(0 0 0 / 0.55)";
      const tw = ctx.measureText(line).width;
      ctx.fillRect(w - 12 - tw - 6, 14 + i * 18, tw + 12, 18);
      ctx.fillStyle = "#39ff88";
      ctx.fillText(line, w - 12, 27 + i * 18);
    });
    ctx.textAlign = "left";
  }
}

/* ---------- helpers ---------- */

function oneEuroAlpha(cutoffHz: number, dt: number): number {
  const tau = 1 / (2 * Math.PI * Math.max(0.1, cutoffHz));
  return 1 / (1 + tau / dt);
}

function projectCorner(anchor: THREE.Group, camera: THREE.Camera, x: number, y: number, out: THREE.Vector2) {
  cornerScratch.set(x, y, 0).applyMatrix4(anchor.matrixWorld).project(camera);
  out.set(cornerScratch.x * 0.5 + 0.5, cornerScratch.y * 0.5 + 0.5);
}

/**
 * Generates a soft, neutral-warm studio environment map procedurally so PBR models
 * get natural reflections without strong colour casts or extra asset fetches.
 */
function createFestiveEnvMap(renderer: THREE.WebGLRenderer): THREE.Texture {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const env = new THREE.Scene();
  env.background = new THREE.Color("#48474e");

  const panel = (color: string, pos: [number, number, number], scale: [number, number, number]) => {
    const geo = new THREE.PlaneGeometry(1, 1);
    const mat = new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide });
    const m = new THREE.Mesh(geo, mat);
    m.position.set(...pos);
    m.scale.set(...scale);
    m.lookAt(0, 0, 0);
    env.add(m);
    return { geo, mat };
  };

  const parts = [
    panel("#fffaf0", [0, 5, 2], [9, 9, 1]),       /* soft warm-white ceiling key */
    panel("#f0e6ec", [-5, 2, 1], [6, 5, 1]),      /* subtle blush left fill */
    panel("#f5efe4", [5, 2.5, 1], [6, 5, 1]),     /* subtle warm cream right fill */
    panel("#e4edf2", [2, 1, -5], [5, 4, 1]),      /* soft cool back highlight */
    panel("#edeae6", [0, -4, 2], [8, 8, 1]),      /* neutral card paper bounce from below */
    panel("#ffffff", [0, 2, 6], [7, 4, 1]),       /* clean front fill */
  ];

  const rt = pmrem.fromScene(env, 0.045);
  for (const p of parts) {
    p.geo.dispose();
    p.mat.dispose();
  }
  pmrem.dispose();
  return rt.texture;
}

/* ---------- frame-locked WebGL camera backdrop (0ms video-to-3D sync) ---------- */

type CameraBackdrop = {
  scene: THREE.Scene;
  uploadFrame(): void;
  hasFrame(): boolean;
  updateCrop(videoAspect: number, canvasAspect: number): void;
  dispose(): void;
};

function createCameraBackdrop(video: HTMLVideoElement): CameraBackdrop {
  /* VideoTexture sets isVideoTexture = true so WebGL2 uses texImage2D(video) instead of texStorage2D(0, 0) */
  const texture = new THREE.VideoTexture(video);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.generateMipmaps = false;
  /* NoColorSpace + toneMapped:false passes the camera's exact sRGB pixels straight through untouched */
  texture.colorSpace = THREE.NoColorSpace;

  const geo = new THREE.PlaneGeometry(2, 2);
  const mat = new THREE.ShaderMaterial({
    depthTest: false,
    depthWrite: false,
    toneMapped: false,
    uniforms: {
      uMap: { value: texture },
      uScale: { value: new THREE.Vector2(1, 1) },
    },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: `
      uniform sampler2D uMap;
      uniform vec2 uScale;
      varying vec2 vUv;
      void main() {
        vec2 uv = (vUv - 0.5) * uScale + 0.5;
        gl_FragColor = texture2D(uMap, uv);
      }
    `,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.add(mesh);

  let uploaded = false;
  return {
    scene,
    uploadFrame() {
      if (video.readyState >= video.HAVE_CURRENT_DATA && video.videoWidth > 0) {
        texture.needsUpdate = true;
        uploaded = true;
      }
    },
    hasFrame() {
      return uploaded && video.readyState >= video.HAVE_CURRENT_DATA && video.videoWidth > 0;
    },
    updateCrop(videoAspect: number, canvasAspect: number) {
      /* Exact CSS object-fit: cover UV scaling matching coverScale() & camera.fov */
      const scaleU = Math.min(1, canvasAspect / Math.max(1e-4, videoAspect));
      const scaleV = Math.min(1, videoAspect / Math.max(1e-4, canvasAspect));
      mat.uniforms.uScale.value.set(scaleU, scaleV);
    },
    dispose() {
      texture.dispose();
      geo.dispose();
      mat.dispose();
    },
  };
}

/* ---------- foreground screen-space atmospheric snow ---------- */

type ForegroundSnow = {
  scene: THREE.Scene;
  update(
    time: number,
    dt: number,
    opacity: number,
    aspect: number,
    c0: THREE.Vector2,
    c1: THREE.Vector2,
    c2: THREE.Vector2,
    c3: THREE.Vector2,
  ): void;
  dispose(): void;
};

function createForegroundSnow(): ForegroundSnow {
  const COUNT = 85;
  const pos = new Float32Array(COUNT * 3);
  const seed = new Float32Array(COUNT * 4); /* [size, speed, driftPhase, depth] */

  for (let i = 0; i < COUNT; i++) {
    pos[i * 3] = Math.random() * 2 - 1;
    pos[i * 3 + 1] = Math.random() * 2 - 1;
    pos[i * 3 + 2] = 0;
    const depth = Math.random(); /* 0 = far/small, 1 = near/soft bokeh */
    seed[i * 4] = 0.45 + depth * 1.45;
    seed[i * 4 + 1] = 0.07 + depth * 0.14;
    seed[i * 4 + 2] = Math.random() * Math.PI * 2;
    seed[i * 4 + 3] = depth;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("aSeed", new THREE.BufferAttribute(seed, 4));

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthTest: false,
    depthWrite: false,
    blending: THREE.NormalBlending,
    uniforms: {
      uOpacity: { value: 0 },
      uTime: { value: 0 },
      uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
      uAspect: { value: 1 },
      uC0: { value: new THREE.Vector2() },
      uC1: { value: new THREE.Vector2() },
      uC2: { value: new THREE.Vector2() },
      uC3: { value: new THREE.Vector2() },
    },
    vertexShader: `
      attribute vec4 aSeed;
      uniform float uTime;
      uniform float uPixelRatio;
      varying float vDepth;
      varying float vTwinkle;
      varying vec2 vScreenUv;
      void main() {
        vDepth = aSeed.w;
        vTwinkle = 0.72 + 0.28 * sin(uTime * 2.4 + aSeed.z * 3.0);
        vScreenUv = position.xy * 0.5 + 0.5;
        gl_Position = vec4(position.xy, 0.0, 1.0);
        gl_PointSize = (5.0 + aSeed.x * 9.5) * uPixelRatio;
      }
    `,
    fragmentShader: `
      uniform float uOpacity;
      uniform float uAspect;
      uniform vec2 uC0, uC1, uC2, uC3;
      varying float vDepth;
      varying float vTwinkle;
      varying vec2 vScreenUv;

      ${QUAD_SDF_GLSL}

      void main() {
        vec2 d = gl_PointCoord - 0.5;
        float r = length(d) * 2.0;
        if (r > 1.0) discard;
        /* soft fluffy snow bokeh: near flakes softer, distant flakes crisper */
        float softness = mix(0.25, 0.05, vDepth);
        float alpha = smoothstep(1.0, softness, r);
        alpha = pow(alpha, mix(1.3, 1.9, vDepth));

        /* gently thin snow right over the middle of the card so the written wish stays crisp */
        float sdf = quadSdf(vScreenUv, uC0, uC1, uC2, uC3, uAspect);
        float centerEase = mix(0.28, 1.0, smoothstep(-0.14, 0.03, sdf));

        /* whisper of icy-blue & warm-white shimmer */
        vec3 col = mix(vec3(0.95, 0.97, 1.0), vec3(1.0, 0.98, 0.96), vDepth);
        gl_FragColor = vec4(col, alpha * uOpacity * vTwinkle * centerEase * mix(0.45, 0.78, vDepth));
      }
    `,
  });

  const points = new THREE.Points(geo, mat);
  points.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.add(points);

  return {
    scene,
    update(time, dt, opacity, aspect, c0, c1, c2, c3) {
      mat.uniforms.uOpacity.value = opacity;
      mat.uniforms.uTime.value = time;
      mat.uniforms.uAspect.value = aspect;
      mat.uniforms.uC0.value.copy(c0);
      mat.uniforms.uC1.value.copy(c1);
      mat.uniforms.uC2.value.copy(c2);
      mat.uniforms.uC3.value.copy(c3);

      for (let i = 0; i < COUNT; i++) {
        const speed = seed[i * 4 + 1];
        const phase = seed[i * 4 + 2];
        pos[i * 3 + 1] -= speed * dt;
        pos[i * 3] += Math.sin(time * 0.9 + phase) * 0.045 * dt;
        if (pos[i * 3 + 1] < -1.08) {
          pos[i * 3 + 1] = 1.08;
          pos[i * 3] = Math.random() * 2 - 1;
        }
        if (pos[i * 3] > 1.08) pos[i * 3] = -1.08;
        if (pos[i * 3] < -1.08) pos[i * 3] = 1.08;
      }
      geo.attributes.position.needsUpdate = true;
    },
    dispose() {
      geo.dispose();
      mat.dispose();
    },
  };
}

/** Exact signed distance to a convex 2D quad in aspect-corrected screen space (negative inside, positive outside). */
const QUAD_SDF_GLSL = `
  float segDist(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
  }

  float quadSdf(vec2 uv, vec2 c0, vec2 c1, vec2 c2, vec2 c3, float aspect) {
    vec2 sc = vec2(aspect, 1.0);
    vec2 p = uv * sc;
    vec2 p0 = c0 * sc, p1 = c1 * sc, p2 = c2 * sc, p3 = c3 * sc;

    /* winding sign so outward normals always point away from the quad */
    float area2 = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x)
                + (p2.x - p0.x) * (p3.y - p0.y) - (p2.y - p0.y) * (p3.x - p0.x);
    float sgn = area2 >= 0.0 ? 1.0 : -1.0;

    vec2 e0 = p1 - p0, e1 = p2 - p1, e2 = p3 - p2, e3 = p0 - p3;
    vec2 n0 = normalize(vec2(e0.y, -e0.x) * sgn + vec2(1e-6));
    vec2 n1 = normalize(vec2(e1.y, -e1.x) * sgn + vec2(1e-6));
    vec2 n2 = normalize(vec2(e2.y, -e2.x) * sgn + vec2(1e-6));
    vec2 n3 = normalize(vec2(e3.y, -e3.x) * sgn + vec2(1e-6));

    float d0 = dot(p - p0, n0);
    float d1 = dot(p - p1, n1);
    float d2 = dot(p - p2, n2);
    float d3 = dot(p - p3, n3);
    float maxPlane = max(max(d0, d1), max(d2, d3));
    if (maxPlane <= 0.0) return maxPlane;
    return min(min(segDist(p, p0, p1), segDist(p, p1, p2)), min(segDist(p, p2, p3), segDist(p, p3, p0)));
  }
`;

/* scratch objects, reused every frame */
const basis = new THREE.Matrix4();
const axisX = new THREE.Vector3();
const axisY = new THREE.Vector3();
const axisZ = new THREE.Vector3();
const deltaPos = new THREE.Vector3();
const cornerScratch = new THREE.Vector3();
