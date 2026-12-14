import * as THREE from "three";

type DeviceOrientationWithPermission = typeof DeviceOrientationEvent & {
  requestPermission?: () => Promise<"granted" | "denied">;
};

/**
 * Keeps the 3D Christmas scene anchored in 3D space when the user taps "Lock", allowing them
 * to move closer to the postcard (making models larger) and point the camera around to inspect
 * any part of the diorama even when the QR code and 4 corner brackets leave the camera frame.
 *
 * Combines:
 * 1. DeviceOrientation gyroscope tracking (exact delta-quaternion look-around in 3D space).
 * 2. Gyro-derotated sparse ZNCC optical flow (estimates moving closer/further when QR is off-screen).
 * 3. Optional pinch-to-zoom multiplier for extra close-up inspection.
 */
export class LockedInspectController {
  private active = false;
  private gyroListening = false;
  private hasGyro = false;

  /* current & reference device camera orientations in Three.js world space */
  private readonly curGyro = new THREE.Quaternion();
  private readonly prevFlowGyro = new THREE.Quaternion();
  private hasPrevFlowGyro = false;

  /* anchor reference pose captured on the last visually tracked frame */
  private readonly refPos = new THREE.Vector3();
  private readonly refQuat = new THREE.Quaternion();
  private readonly refGyro = new THREE.Quaternion();
  private hasRef = false;
  private refHasGyro = false;

  /* depth scale (< 1 = moved closer so models appear larger) & subtle translation offset */
  private opticalDepthScale = 1.0;
  private userZoom = 1.0;
  private readonly panOffset = new THREE.Vector3();

  /* sparse optical flow previous downscaled frame (160x90 max) */
  private flowW = 0;
  private flowH = 0;
  private prevFlowGray = new Uint8Array(0);
  private curFlowGray = new Uint8Array(0);
  private hasPrevFlowFrame = false;

  private readonly onDeviceOrientation = (ev: DeviceOrientationEvent) => {
    if (ev.alpha === null || ev.beta === null || ev.gamma === null) return;
    const alpha = THREE.MathUtils.degToRad(ev.alpha);
    const beta = THREE.MathUtils.degToRad(ev.beta);
    const gamma = THREE.MathUtils.degToRad(ev.gamma);
    const screenAngle =
      typeof window !== "undefined"
        ? THREE.MathUtils.degToRad(
            (window.screen?.orientation?.angle ?? (window as unknown as { orientation?: number }).orientation ?? 0) as number,
          )
        : 0;

    /* Standard W3C DeviceOrientation -> Three.js back-camera quaternion */
    eulerScratch.set(beta, alpha, -gamma, "YXZ");
    rawGyroScratch.setFromEuler(eulerScratch);
    rawGyroScratch.multiply(Q_MINUS_HALF_PI_X);
    orientScratch.setFromAxisAngle(AXIS_Z, -screenAngle);
    rawGyroScratch.multiply(orientScratch);

    if (!this.hasGyro) {
      this.curGyro.copy(rawGyroScratch);
      this.hasGyro = true;
    } else {
      /* light slerp removes high-frequency IMU jitter with negligible lag */
      this.curGyro.slerp(rawGyroScratch, 0.55);
    }
  };

  /** Must be called inside a user tap handler (e.g. Lock button) so iOS grants gyroscope permission. */
  async start(initialPos: THREE.Vector3, initialQuat: THREE.Quaternion): Promise<boolean> {
    this.active = true;
    this.userZoom = 1.0;
    this.opticalDepthScale = 1.0;
    this.panOffset.set(0, 0, 0);
    this.hasPrevFlowFrame = false;
    this.hasPrevFlowGyro = false;

    let gyroOk = false;
    if (typeof window !== "undefined" && "DeviceOrientationEvent" in window) {
      const ctor = window.DeviceOrientationEvent as DeviceOrientationWithPermission;
      if (typeof ctor.requestPermission === "function") {
        try {
          const res = await ctor.requestPermission();
          gyroOk = res === "granted";
        } catch {
          gyroOk = false;
        }
      } else {
        gyroOk = true;
      }
      if (gyroOk && !this.gyroListening) {
        window.addEventListener("deviceorientation", this.onDeviceOrientation, true);
        this.gyroListening = true;
      }
    }

    this.syncFromVisual(initialPos, initialQuat);
    return gyroOk;
  }

  stop() {
    this.active = false;
    this.hasRef = false;
    this.hasPrevFlowFrame = false;
    this.hasPrevFlowGyro = false;
    this.userZoom = 1.0;
    this.opticalDepthScale = 1.0;
    this.panOffset.set(0, 0, 0);
    if (this.gyroListening && typeof window !== "undefined") {
      window.removeEventListener("deviceorientation", this.onDeviceOrientation, true);
      this.gyroListening = false;
    }
    this.hasGyro = false;
  }

  isActive(): boolean {
    return this.active;
  }

  hasGyroSignal(): boolean {
    return this.hasGyro;
  }

  getZoom(): number {
    return this.userZoom / Math.max(0.25, this.opticalDepthScale);
  }

  /** Adjust optional pinch-to-zoom multiplier (1.0 = natural physical scale, >1 = closer/larger). */
  setUserZoom(zoom: number) {
    this.userZoom = THREE.MathUtils.clamp(zoom, 0.65, 2.6);
  }

  getUserZoom(): number {
    return this.userZoom;
  }

  /** Called whenever visual card/QR tracking succeeds: re-anchors the locked reference smoothly. */
  syncFromVisual(pos: THREE.Vector3, quat: THREE.Quaternion) {
    this.refPos.copy(pos);
    this.refQuat.copy(quat);
    this.hasRef = true;
    if (this.hasGyro) {
      this.refGyro.copy(this.curGyro);
      this.refHasGyro = true;
    } else {
      this.refHasGyro = false;
    }
    /* smoothly relax optical-flow drift back to 1.0 when real visual tracking is locked */
    this.opticalDepthScale += (1.0 - this.opticalDepthScale) * 0.45;
    this.panOffset.multiplyScalar(0.5);
  }

  /**
   * Computes the current camera-space anchor pose when locked.
   * - If `visuallyLocked` is true: uses the live visual pose (scaled by optional pinch `userZoom`).
   * - If `visuallyLocked` is false (e.g. user moved super close or pointed away from the QR):
   *   rotates the anchored 3D scene via gyroscope + scales depth via optical flow so the user can
   *   point the camera freely around the models and move closer to see them larger!
   */
  computeLockedPose(visuallyLocked: boolean, outPos: THREE.Vector3, outQuat: THREE.Quaternion): boolean {
    if (!this.active || !this.hasRef) return false;

    if (visuallyLocked) {
      /* Apply optional user pinch zoom by bringing the card closer along the camera-to-card ray */
      outPos.copy(this.refPos).multiplyScalar(1 / this.userZoom);
      outQuat.copy(this.refQuat);
      return true;
    }

    /* Capture gyro baseline lazily if the first orientation event arrived slightly after Lock was tapped */
    if (this.hasGyro && !this.refHasGyro) {
      this.refGyro.copy(this.curGyro);
      this.refHasGyro = true;
    }

    const totalDepthScale = THREE.MathUtils.clamp(this.opticalDepthScale / this.userZoom, 0.24, 2.6);
    outPos.copy(this.refPos).multiplyScalar(totalDepthScale).add(this.panOffset);
    outQuat.copy(this.refQuat);

    if (this.hasGyro && this.refHasGyro) {
      /* Exact camera-space delta rotation: X_cam_now = (Q_now^-1 * Q_ref) * X_cam_ref */
      qRelScratch.copy(this.curGyro).invert().multiply(this.refGyro);
      outPos.applyQuaternion(qRelScratch);
      outQuat.premultiply(qRelScratch);
    }

    /* Keep anchor safely in front of near clip plane */
    if (outPos.z > -0.18 && outPos.length() < 0.25) {
      outPos.setLength(0.25);
    }
    return true;
  }

  /**
   * Updates sparse gyro-derotated optical flow from the current search RGBA buffer.
   * When `applyToDepth` is true (locked & visual tracker currently off the QR/brackets),
   * radial expansion/contraction of textured scene features updates `opticalDepthScale`
   * so physically moving the phone closer makes the locked 3D scene grow larger!
   */
  updateFlowFrame(rgba: Uint8ClampedArray, w: number, h: number, focal: number, applyToDepth: boolean) {
    if (!this.active) return;

    /* downsample 4x into ~160x90 grayscale buffer (<0.1ms) */
    const step = 4;
    const fw = Math.floor(w / step);
    const fh = Math.floor(h / step);
    if (fw < 24 || fh < 20) return;

    if (fw !== this.flowW || fh !== this.flowH) {
      this.flowW = fw;
      this.flowH = fh;
      this.prevFlowGray = new Uint8Array(fw * fh);
      this.curFlowGray = new Uint8Array(fw * fh);
      this.hasPrevFlowFrame = false;
    }

    const cur = this.curFlowGray;
    for (let y = 0; y < fh; y++) {
      const sy = y * step;
      const sRow = sy * w;
      const dRow = y * fw;
      for (let x = 0; x < fw; x++) {
        const p = (sRow + x * step) * 4;
        cur[dRow + x] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
      }
    }

    if (applyToDepth && this.hasPrevFlowFrame && this.hasRef) {
      const fFlow = focal / step;
      const cx = (fw - 1) * 0.5;
      const cy = (fh - 1) * 0.5;

      /* compute exact gyro rotation delta between previous and current flow frames */
      let useGyroDerot = false;
      if (this.hasGyro && this.hasPrevFlowGyro) {
        qStepScratch.copy(this.curGyro).invert().multiply(this.prevFlowGyro);
        useGyroDerot = true;
      }

      const prev = this.prevFlowGray;
      const rad = 3; /* 7x7 patch */
      const search = 6;
      const cols = 5, rows = 4;
      const matches: { x: number; y: number; dx: number; dy: number }[] = [];

      for (let gy = 0; gy < rows; gy++) {
        const py = Math.round(fh * (0.20 + (0.60 * gy) / (rows - 1)));
        for (let gx = 0; gx < cols; gx++) {
          const px = Math.round(fw * (0.18 + (0.64 * gx) / (cols - 1)));
          /* compute normalized 7x7 template in prev frame; skip flat/textureless paper patches */
          let sum = 0, sum2 = 0, k = 0;
          for (let dy = -rad; dy <= rad; dy++) {
            const r = (py + dy) * fw;
            for (let dx = -rad; dx <= rad; dx++) {
              const v = prev[r + px + dx];
              patchBuf[k++] = v;
              sum += v;
              sum2 += v * v;
            }
          }
          const n = k;
          const mean = sum / n;
          const varSum = sum2 - sum * mean;
          if (varSum < 480) continue; /* low texture variance */
          const invNorm = 1 / Math.sqrt(varSum);
          for (let i = 0; i < n; i++) patchBuf[i] = (patchBuf[i] - mean) * invNorm;

          /* predict pixel location after pure camera rotation */
          let predX = px, predY = py;
          if (useGyroDerot) {
            rayScratch.set((px - cx) / fFlow, -(py - cy) / fFlow, -1).applyQuaternion(qStepScratch);
            if (rayScratch.z < -0.1) {
              predX = cx + (rayScratch.x / -rayScratch.z) * fFlow;
              predY = cy - (rayScratch.y / -rayScratch.z) * fFlow;
            }
          }

          const bx = Math.round(predX), by = Math.round(predY);
          if (bx < rad + search || by < rad + search || bx >= fw - rad - search || by >= fh - rad - search) continue;

          let bestScore = -1, bestX = bx, bestY = by;
          for (let oy = -search; oy <= search; oy++) {
            for (let ox = -search; ox <= search; ox++) {
              const tx = bx + ox, ty = by + oy;
              let s = 0, s2 = 0, dot = 0, m = 0;
              for (let dy = -rad; dy <= rad; dy++) {
                const r = (ty + dy) * fw;
                for (let dx = -rad; dx <= rad; dx++) {
                  const v = cur[r + tx + dx];
                  s += v; s2 += v * v; dot += v * patchBuf[m++];
                }
              }
              const vs = s2 - (s * s) / n;
              if (vs < 350) continue;
              const score = dot / Math.sqrt(vs);
              if (score > bestScore) { bestScore = score; bestX = tx; bestY = ty; }
            }
          }
          if (bestScore > 0.76) {
            matches.push({ x: px, y: py, dx: bestX - predX, dy: bestY - predY });
          }
        }
      }

      if (matches.length >= 6) {
        /* median translation removes pure sideways pan before estimating radial zoom */
        const dxs = matches.map((m) => m.dx).sort((a, b) => a - b);
        const dys = matches.map((m) => m.dy).sort((a, b) => a - b);
        const mdx = dxs[dxs.length >> 1];
        const mdy = dys[dys.length >> 1];

        const radials: number[] = [];
        for (const m of matches) {
          const rx = m.x - cx, ry = m.y - cy;
          const r2 = rx * rx + ry * ry;
          if (r2 < 256) continue; /* skip points too close to optical center */
          const resX = m.dx - mdx, resY = m.dy - mdy;
          const radial = (resX * rx + resY * ry) / r2;
          if (Math.abs(radial) < 0.22) radials.push(radial);
        }

        if (radials.length >= 4) {
          radials.sort((a, b) => a - b);
          const medRad = radials[radials.length >> 1];
          /* dead-zone prevents micro-jitter drift when holding phone steady */
          if (Math.abs(medRad) > 0.009) {
            const clamped = THREE.MathUtils.clamp(medRad, -0.07, 0.07);
            this.opticalDepthScale = THREE.MathUtils.clamp(
              this.opticalDepthScale / (1 + clamped * 0.85),
              0.30,
              2.2,
            );
          }
        }
      }
    }

    /* swap buffers for next frame */
    const tmp = this.prevFlowGray;
    this.prevFlowGray = this.curFlowGray;
    this.curFlowGray = tmp;
    this.hasPrevFlowFrame = true;
    if (this.hasGyro) {
      this.prevFlowGyro.copy(this.curGyro);
      this.hasPrevFlowGyro = true;
    }
  }
}

/* scratch objects reused every frame */
const eulerScratch = new THREE.Euler();
const rawGyroScratch = new THREE.Quaternion();
const orientScratch = new THREE.Quaternion();
const qRelScratch = new THREE.Quaternion();
const qStepScratch = new THREE.Quaternion();
const rayScratch = new THREE.Vector3();
const Q_MINUS_HALF_PI_X = new THREE.Quaternion(-Math.SQRT1_2, 0, 0, Math.SQRT1_2);
const AXIS_Z = new THREE.Vector3(0, 0, 1);
const patchBuf = new Float32Array(49);
