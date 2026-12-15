import * as THREE from "three";

/**
 * World lock: keeps the card scene fixed in the room the way a native AR lens does.
 *
 * The card tracker alone gives one pose per camera picture, measured relative to the phone. Every
 * small turn of the hand moves that pose, so smoothing it enough to hide the measurement noise makes
 * the scene trail behind the picture. Here the same sightings are filtered in room coordinates
 * instead, where a card lying on a table does not move at all:
 *
 * - The gyroscope says how the phone is turned at the instant each camera picture was taken.
 * - "Where the card is in the room" = phone orientation x card pose seen by the camera. For a card at
 *   rest that value is constant, so it can be averaged heavily without adding any lag.
 * - The pose drawn for a picture is that steady room pose turned back by the phone's orientation at
 *   that picture's instant, so turning the phone is followed exactly, with no filter in the way.
 * - When the card leaves the picture the room pose is simply kept: the scene stays where it was while
 *   the phone turns, and is picked up again when the card returns.
 *
 * Camera pictures reach the page tens of milliseconds after they were taken, and that delay differs
 * from phone to phone. It is measured while running: the right delay is the one for which the card's
 * room orientation stays most constant while the phone is being turned.
 *
 * Pure maths on three.js vectors: no DOM, so it can be run in a simulation.
 */

const HISTORY = 256;

/** The phone camera's recent orientations (room <- camera), each with the time it was reported. */
export class OrientationHistory {
  private readonly times = new Float64Array(HISTORY);
  private readonly quats = new Float64Array(HISTORY * 4);
  private head = 0;
  private count = 0;
  private rate = 0;

  /** `time` in milliseconds on the performance.now() clock. Out-of-order reports are ignored. */
  push(time: number, quat: THREE.Quaternion) {
    if (this.count > 0) {
      const last = this.times[(this.head + HISTORY - 1) % HISTORY];
      const gap = time - last;
      if (gap <= 0) return;
      if (gap < 500) this.rate = this.rate === 0 ? 1000 / gap : this.rate + (1000 / gap - this.rate) * 0.05;
    }
    this.times[this.head] = time;
    this.quats[this.head * 4] = quat.x;
    this.quats[this.head * 4 + 1] = quat.y;
    this.quats[this.head * 4 + 2] = quat.z;
    this.quats[this.head * 4 + 3] = quat.w;
    this.head = (this.head + 1) % HISTORY;
    if (this.count < HISTORY) this.count++;
  }

  clear() {
    this.head = 0;
    this.count = 0;
    this.rate = 0;
  }

  /** Reports per second, averaged. 0 until two reports have arrived. */
  get rateHz(): number {
    return this.rate;
  }

  /** Time of the newest report, or -Infinity when there is none. */
  get latest(): number {
    return this.count === 0 ? -Infinity : this.times[(this.head + HISTORY - 1) % HISTORY];
  }

  /**
   * Orientation at `time`, blended between the two reports around it. False when the nearest report
   * is more than `maxGap` milliseconds away, which means the sensor is silent or too slow to trust.
   */
  sample(time: number, out: THREE.Quaternion, maxGap = 120): boolean {
    if (this.count === 0) return false;
    let newer = (this.head + HISTORY - 1) % HISTORY;
    if (time >= this.times[newer]) {
      if (time - this.times[newer] > maxGap) return false;
      this.read(newer, out);
      return true;
    }
    for (let i = 1; i < this.count; i++) {
      const older = (newer + HISTORY - 1) % HISTORY;
      if (this.times[older] <= time) {
        const span = this.times[newer] - this.times[older];
        if (span > maxGap * 2) return false;
        this.read(older, out);
        this.read(newer, sampleScratch);
        out.slerp(sampleScratch, span > 0 ? (time - this.times[older]) / span : 0);
        return true;
      }
      newer = older;
    }
    if (this.times[newer] - time > maxGap) return false;
    this.read(newer, out);
    return true;
  }

  private read(i: number, out: THREE.Quaternion) {
    out.set(this.quats[i * 4], this.quats[i * 4 + 1], this.quats[i * 4 + 2], this.quats[i * 4 + 3]);
  }
}

export type WorldLockOptions = {
  /** seconds over which the card's room orientation is averaged while it is at rest */
  rotSmoothing: number;
  /** One-Euro filter for the card's room position: cutoff at rest (Hz) and how fast it opens with speed */
  posMinCutoff: number;
  posBeta: number;
};

/* camera-picture delays that are tried against each other, in milliseconds */
const DELAY_MIN = -40;
const DELAY_STEP = 20;
const DELAY_COUNT = 16; /* -40 .. 260 ms */

/* a sighting this far from the running estimate is taken for a one-picture glitch unless it repeats */
const GLITCH_ANGLE = 0.18;
const GLITCH_POS = 0.16;
const GLITCH_FRAMES = 3;
/* a steady disagreement of this size (the card itself is being moved) makes the averaging 2x faster */
const FOLLOW_ANGLE = 0.025;

export class WorldLock {
  private readonly history: OrientationHistory;
  private readonly options: WorldLockOptions;

  /* the card in the room: orientation, and its centre relative to the camera along room axes */
  private readonly cardInRoom = new THREE.Quaternion();
  private readonly offsetInRoom = new THREE.Vector3();
  private readonly prevRawOffset = new THREE.Vector3();
  private readonly offsetVel = new THREE.Vector3();
  private readonly disagreement = new THREE.Vector3();
  private hasPose = false;
  private glitches = 0;
  private wasPredicting = false;
  private reentryRemaining = 0;

  /* how well the gyroscope and the camera agree, to notice a phone whose sensor cannot be trusted */
  private residualDeg = 0;
  private unhealthySeconds = 0;

  /* camera-picture delay measurement */
  private delayMs = 60;
  private readonly delayMean: THREE.Quaternion[] = [];
  private readonly delayHas = new Uint8Array(DELAY_COUNT);
  private readonly delayScore = new Float64Array(DELAY_COUNT);
  private delaySamples = 0;
  private lastCalibration = -Infinity;

  constructor(history: OrientationHistory, options: WorldLockOptions) {
    this.history = history;
    this.options = options;
    for (let i = 0; i < DELAY_COUNT; i++) this.delayMean.push(new THREE.Quaternion());
  }

  /** Forgets where the card is; the next sighting starts afresh. The measured delay is kept. */
  reset() {
    this.hasPose = false;
    this.glitches = 0;
    this.wasPredicting = false;
    this.reentryRemaining = 0;
    this.disagreement.set(0, 0, 0);
    this.offsetVel.set(0, 0, 0);
  }

  /** True once a sighting has been taken in, so the pose can be carried by the gyroscope alone. */
  get ready(): boolean {
    return this.hasPose;
  }

  /** Milliseconds between a camera picture's timestamp and the gyroscope report that matches it. */
  get latencyMs(): number {
    return this.delayMs;
  }

  /** Starting guess for the delay, before it has been measured. */
  setLatency(ms: number) {
    if (this.delaySamples === 0) this.delayMs = ms;
  }

  /** True when gyroscope and camera have disagreed for seconds on end: fall back to the camera alone. */
  get degraded(): boolean {
    return this.unhealthySeconds > 2.5;
  }

  /**
   * Takes in one sighting of the card and writes the pose to draw for that picture.
   * `frameTime` is the picture's timestamp (ms, performance.now() clock), `dt` the seconds since the
   * previous picture, `seenPos`/`seenQuat` the card relative to the camera as the tracker measured it,
   * and `facing` = |normal.z| in [0..1] (lower on grazing angles, where camera PnP is noisier than gyro).
   * Returns false, leaving the outputs untouched, when there is no gyroscope reading for that instant.
   */
  update(
    frameTime: number,
    dt: number,
    seenPos: THREE.Vector3,
    seenQuat: THREE.Quaternion,
    outPos: THREE.Vector3,
    outQuat: THREE.Quaternion,
    facing = 1,
  ): boolean {
    /* On steep grazing angles (<28° pitch) raw PnP pitch jitter would corrupt latency calibration */
    if (facing >= 0.45) this.calibrate(frameTime, dt, seenQuat);
    if (!this.history.sample(frameTime - this.delayMs, phone)) return false;

    measuredQuat.copy(phone).multiply(seenQuat);
    measuredPos.copy(seenPos).applyQuaternion(phone);

    if (!this.hasPose) {
      this.cardInRoom.copy(measuredQuat);
      this.offsetInRoom.copy(measuredPos);
      this.prevRawOffset.copy(measuredPos);
      this.hasPose = true;
      this.wasPredicting = false;
      this.reentryRemaining = 0;
    } else {
      if (this.wasPredicting) {
        /* Card just re-entered view after looking away: smoothly glide out any sideways-arm drift
           over ~240 ms instead of triggering a glitch freeze or a 1-frame velocity snap! */
        this.wasPredicting = false;
        this.reentryRemaining = 0.24;
        this.glitches = 0;
        this.offsetVel.set(0, 0, 0);
        this.prevRawOffset.copy(measuredPos);
      }

      /* On low grazing angles (|normal.z| < 0.52), camera pitch is much noisier than the phone's gyro:
         lean more heavily on the gyro to hold the card plane rock-solid and never blame the gyro for PnP jitter. */
      const grazingBoost = facing < 0.52 ? 1 + (0.52 - facing) * 4.5 : 1;

      /* rotation + position glitch check against running room estimate */
      delta.copy(this.cardInRoom).invert().multiply(measuredQuat);
      if (delta.w < 0) delta.set(-delta.x, -delta.y, -delta.z, -delta.w);
      const sinHalf = Math.hypot(delta.x, delta.y, delta.z);
      const angle = 2 * Math.atan2(sinHalf, delta.w);
      const posJump = measuredPos.distanceTo(this.offsetInRoom);

      if (this.reentryRemaining > 0) {
        this.reentryRemaining = Math.max(0, this.reentryRemaining - dt);
        /* On valid look-back re-entry (rotation agrees within ~26°), softly absorb any translation drift */
        if (angle < 0.45) {
          const glide = 1 - Math.exp(-dt / 0.11);
          this.cardInRoom.slerp(measuredQuat, glide);
          this.offsetInRoom.lerp(measuredPos, glide);
          this.prevRawOffset.copy(measuredPos);
          this.offsetVel.set(0, 0, 0);
        }
      } else {
        const isSpike = angle > GLITCH_ANGLE || posJump > GLITCH_POS;
        const glitch = isSpike && this.glitches < GLITCH_FRAMES;
        this.glitches = isSpike ? this.glitches + 1 : 0;

        if (!glitch) {
          const k = sinHalf > 1e-9 ? angle / sinHalf : 2;
          rotVec.set(delta.x * k, delta.y * k, delta.z * k);
          /* noise averages out of this; a card that is really being turned leaves a steady remainder */
          this.disagreement.lerp(rotVec, 1 - Math.exp(-dt / 0.14));
          const steady = this.disagreement.length() / FOLLOW_ANGLE;
          const smoothing = (this.options.rotSmoothing * grazingBoost) / (1 + steady * steady);
          this.cardInRoom.slerp(measuredQuat, 1 - Math.exp(-dt / Math.max(0.015, smoothing)));

          /* only evaluate gyro health on clear, non-grazing sightings where visual PnP is accurate */
          if (facing >= 0.48) {
            const angleDeg = THREE.MathUtils.radToDeg(angle);
            this.residualDeg += (angleDeg - this.residualDeg) * (1 - Math.exp(-dt / 1.0));
            this.unhealthySeconds = this.residualDeg > 6 ? this.unhealthySeconds + dt : Math.max(0, this.unhealthySeconds - dt);
          }

          /* position: One-Euro filter in room coordinates (skipped on glitch frames so depth never hops!) */
          rawVel.subVectors(measuredPos, this.prevRawOffset).multiplyScalar(1 / Math.max(0.008, dt));
          this.offsetVel.lerp(rawVel, oneEuroAlpha(1.5, dt));
          const posMin = this.options.posMinCutoff / Math.sqrt(grazingBoost);
          const cutoff = posMin + (this.options.posBeta / Math.sqrt(grazingBoost)) * this.offsetVel.length();
          this.offsetInRoom.lerp(measuredPos, oneEuroAlpha(cutoff, dt));
          this.prevRawOffset.copy(measuredPos);
        }
      }
    }

    this.write(outPos, outQuat);
    return true;
  }

  /**
   * The card is not in this picture: writes where the scene should be drawn if it has stayed put in
   * the room. Follows turns of the phone exactly; it cannot know if the phone has been carried sideways.
   */
  predict(frameTime: number, outPos: THREE.Vector3, outQuat: THREE.Quaternion): boolean {
    if (!this.hasPose) return false;
    if (!this.history.sample(frameTime - this.delayMs, phone)) return false;
    this.wasPredicting = true;
    this.write(outPos, outQuat);
    return true;
  }

  private write(outPos: THREE.Vector3, outQuat: THREE.Quaternion) {
    phoneInv.copy(phone).invert();
    outQuat.copy(phoneInv).multiply(this.cardInRoom);
    outPos.copy(this.offsetInRoom).applyQuaternion(phoneInv);
  }

  /**
   * Measures the camera-picture delay. For each candidate delay the card's room orientation is
   * computed with the gyroscope reading from that much earlier; with the right delay it holds still
   * while the phone turns, with a wrong one it swings by (turn rate x error). The steadiest wins.
   */
  private calibrate(frameTime: number, dt: number, seenQuat: THREE.Quaternion) {
    if (frameTime - this.lastCalibration > 400) this.delayHas.fill(0);
    this.lastCalibration = frameTime;

    /* only pictures taken while the phone is turning say anything about the delay */
    const at = frameTime - this.delayMs;
    if (!this.history.sample(at, calA) || !this.history.sample(at - 40, calB)) return;
    const turnRate = calA.angleTo(calB) / 0.04;
    const turning = turnRate > 0.5 && turnRate < 6;

    for (let i = 0; i < DELAY_COUNT; i++) {
      if (!this.history.sample(frameTime - (DELAY_MIN + i * DELAY_STEP), calA, 60)) {
        this.delayHas[i] = 0;
        continue;
      }
      calA.multiply(seenQuat);
      const mean = this.delayMean[i];
      if (!this.delayHas[i]) {
        mean.copy(calA);
        this.delayHas[i] = 1;
        continue;
      }
      if (turning) {
        const off = mean.angleTo(calA);
        this.delayScore[i] += (off * off - this.delayScore[i]) * 0.03;
      }
      mean.slerp(calA, 1 - Math.exp(-dt / 0.8));
    }
    if (!turning) return;
    this.delaySamples++;
    if (this.delaySamples < 20) return;

    let best = -1;
    let worst = 0;
    for (let i = 0; i < DELAY_COUNT; i++) {
      if (!this.delayHas[i]) continue;
      if (best === -1 || this.delayScore[i] < this.delayScore[best]) best = i;
      if (this.delayScore[i] > worst) worst = this.delayScore[i];
    }
    /* no clear winner (hardly any turning yet, or the card is being waved about): keep the current delay */
    if (best === -1 || this.delayScore[best] > worst * 0.6) return;

    let target = DELAY_MIN + best * DELAY_STEP;
    if (best > 0 && best < DELAY_COUNT - 1 && this.delayHas[best - 1] && this.delayHas[best + 1]) {
      /* the scores form a bowl around the true delay: read its lowest point between the candidates */
      const a = this.delayScore[best - 1], b = this.delayScore[best], c = this.delayScore[best + 1];
      const curve = a - 2 * b + c;
      if (curve > 1e-12) target += THREE.MathUtils.clamp((0.5 * (a - c)) / curve, -0.5, 0.5) * DELAY_STEP;
    }
    /* move there gently so the scene never hops */
    this.delayMs += THREE.MathUtils.clamp(target - this.delayMs, -3, 3);
  }
}

function oneEuroAlpha(cutoffHz: number, dt: number): number {
  const tau = 1 / (2 * Math.PI * Math.max(0.1, cutoffHz));
  return 1 / (1 + tau / dt);
}

/* scratch objects, reused on every call */
const sampleScratch = new THREE.Quaternion();
const phone = new THREE.Quaternion();
const phoneInv = new THREE.Quaternion();
const measuredQuat = new THREE.Quaternion();
const measuredPos = new THREE.Vector3();
const delta = new THREE.Quaternion();
const rotVec = new THREE.Vector3();
const rawVel = new THREE.Vector3();
const calA = new THREE.Quaternion();
const calB = new THREE.Quaternion();
