type OrientationEventWithPermission = typeof DeviceOrientationEvent & {
  requestPermission?: () => Promise<"granted" | "denied">;
};

/**
 * Asks for the phone's motion sensors, which keep the scene steady in the room. iPhones only show
 * their prompt when this is called straight from a tap, so call it first thing in the tap handler,
 * before anything is awaited. Android phones need no prompt. Resolves true when the sensors may be
 * used; never rejects. Kept free of three.js so it can load with the opening screen.
 */
export function requestMotionAccess(): Promise<boolean> {
  if (typeof window === "undefined" || !("DeviceOrientationEvent" in window)) return Promise.resolve(false);
  const ctor = window.DeviceOrientationEvent as OrientationEventWithPermission;
  if (typeof ctor.requestPermission !== "function") return Promise.resolve(true);
  return ctor.requestPermission().then(
    (answer) => answer === "granted",
    () => false,
  );
}
