import * as THREE from "three";
import { OrientationHistory } from "./worldLock";

/**
 * Listens to the phone's orientation sensor and keeps a short timestamped history of which way the
 * back camera is pointing, for worldLock.ts to look up the orientation at the instant of each
 * camera picture. Permission must already have been granted (see motionPermission.ts).
 */
export class GyroSource {
  readonly history = new OrientationHistory();
  private listening = false;

  private readonly onOrientation = (ev: DeviceOrientationEvent) => {
    if (ev.alpha === null || ev.beta === null || ev.gamma === null) return;
    const screenAngle = THREE.MathUtils.degToRad(
      (window.screen?.orientation?.angle ?? (window as unknown as { orientation?: number }).orientation ?? 0) as number,
    );
    /* standard W3C DeviceOrientation -> three.js back-camera quaternion (same as lockedInspect.ts) */
    euler.set(THREE.MathUtils.degToRad(ev.beta), THREE.MathUtils.degToRad(ev.alpha), -THREE.MathUtils.degToRad(ev.gamma), "YXZ");
    quat.setFromEuler(euler);
    quat.multiply(Q_MINUS_HALF_PI_X);
    quat.multiply(turn.setFromAxisAngle(AXIS_Z, -screenAngle));

    /* some browsers stamp events with wall-clock time: only trust stamps on the page's own clock */
    const now = performance.now();
    const stamp = ev.timeStamp > 0 && Math.abs(ev.timeStamp - now) < 1000 ? ev.timeStamp : now;
    this.history.push(stamp, quat);
  };

  start() {
    if (this.listening || typeof window === "undefined") return;
    window.addEventListener("deviceorientation", this.onOrientation, true);
    this.listening = true;
  }

  stop() {
    if (!this.listening) return;
    window.removeEventListener("deviceorientation", this.onOrientation, true);
    this.listening = false;
    this.history.clear();
  }

  /** Reports per second the sensor is delivering. Below ~25 it is too coarse to steady the scene. */
  get rateHz(): number {
    return this.history.rateHz;
  }
}

/* scratch objects, reused on every event */
const euler = new THREE.Euler();
const quat = new THREE.Quaternion();
const turn = new THREE.Quaternion();
const Q_MINUS_HALF_PI_X = new THREE.Quaternion(-Math.SQRT1_2, 0, 0, Math.SQRT1_2);
const AXIS_Z = new THREE.Vector3(0, 0, 1);
