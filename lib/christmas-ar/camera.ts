const PREFERRED_CONSTRAINTS: MediaStreamConstraints = {
  audio: false,
  video: {
    facingMode: { ideal: "environment" },
    width: { ideal: 1920 },
    height: { ideal: 1080 },
    /* Soft 30fps target opens the phone's default rear sensor pipeline immediately without
       forcing high-speed 60fps mode negotiation or failing on low-light/throttled sensors. */
    frameRate: { ideal: 30 },
  },
};

const FALLBACK_CONSTRAINTS: MediaStreamConstraints = {
  audio: false,
  video: {
    facingMode: { ideal: "environment" },
  },
};

const PLAY_TIMEOUT_MS = 4500;
const RETRY_DELAY_MS = 280;

export function stopStream(stream: MediaStream | null | undefined) {
  if (!stream) return;
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch {
      /* ignore already-stopped tracks */
    }
  }
}

function makeAbortError(): DOMException {
  return new DOMException("Camera request was cancelled", "AbortError");
}

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(makeAbortError());
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(makeAbortError());
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function getErrorName(error: unknown): string {
  return error instanceof DOMException || error instanceof Error ? error.name : "";
}

async function acquireStream(signal?: AbortSignal): Promise<MediaStream> {
  const attempts: { constraints: MediaStreamConstraints; pauseBeforeMs?: number }[] = [
    { constraints: PREFERRED_CONSTRAINTS },
    { constraints: FALLBACK_CONSTRAINTS, pauseBeforeMs: RETRY_DELAY_MS },
    { constraints: { audio: false, video: true } },
  ];

  let lastError: unknown;
  for (let i = 0; i < attempts.length; i++) {
    if (signal?.aborted) throw makeAbortError();
    const attempt = attempts[i];
    if (attempt.pauseBeforeMs) {
      await delay(attempt.pauseBeforeMs, signal);
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia(attempt.constraints);
      if (signal?.aborted) {
        stopStream(stream);
        throw makeAbortError();
      }
      return stream;
    } catch (error) {
      lastError = error;
      const name = getErrorName(error);
      /* Never retry permission or missing-device errors */
      if (name === "NotAllowedError" || name === "SecurityError" || name === "NotFoundError") {
        throw error;
      }
      /* Retry OverconstrainedError, NotReadableError, or transient AbortError with simpler constraints */
      const retryable = name === "OverconstrainedError" || name === "NotReadableError" || name === "AbortError";
      if (!retryable || i === attempts.length - 1) throw error;
    }
  }
  throw lastError;
}

async function playWithTimeout(video: HTMLVideoElement, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) throw makeAbortError();
  let timer = 0;
  let onAbort: (() => void) | null = null;
  try {
    await new Promise<void>((resolve, reject) => {
      onAbort = () => reject(makeAbortError());
      signal?.addEventListener("abort", onAbort, { once: true });
      timer = window.setTimeout(() => {
        reject(new DOMException("Camera playback timed out", "TimeoutError"));
      }, PLAY_TIMEOUT_MS);

      video.play().then(resolve, reject);
    });
  } finally {
    window.clearTimeout(timer);
    if (onAbort) signal?.removeEventListener("abort", onAbort);
  }
}

/**
 * Opens the back camera and starts it playing in `video`.
 * Supports cancellation via `signal` so overtaken starts never leak an active camera track,
 * and retries once if a previously suspended `<video>` pipeline stalls on `play()`.
 */
export async function openCamera(video: HTMLVideoElement, signal?: AbortSignal): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    /* browsers hide the camera API entirely on plain http */
    throw new DOMException("Camera access needs a secure (https) page", "SecurityError");
  }
  if (signal?.aborted) throw makeAbortError();

  /* Ensure any stale stream attached to this element is fully released before requesting a new one */
  closeCamera(video);

  const stream = await acquireStream(signal);
  if (signal?.aborted) {
    stopStream(stream);
    throw makeAbortError();
  }

  video.muted = true;
  video.playsInline = true;
  video.setAttribute("playsinline", "");
  video.setAttribute("webkit-playsinline", "");
  video.srcObject = stream;

  try {
    await playWithTimeout(video, signal);
  } catch (firstError) {
    const name = getErrorName(firstError);
    if (signal?.aborted || (name !== "AbortError" && name !== "TimeoutError")) {
      stopStream(stream);
      closeCamera(video);
      throw firstError;
    }
    /* One clean pipeline reset if a wedged media element stalled or aborted play() */
    try {
      video.pause();
      video.srcObject = null;
      await delay(80, signal);
      video.srcObject = stream;
      await playWithTimeout(video, signal);
    } catch (retryError) {
      stopStream(stream);
      closeCamera(video);
      throw retryError;
    }
  }

  if (signal?.aborted) {
    stopStream(stream);
    closeCamera(video);
    throw makeAbortError();
  }

  return stream;
}

export function closeCamera(video: HTMLVideoElement | null) {
  const stream = video?.srcObject;
  if (stream instanceof MediaStream) stopStream(stream);
  if (video) {
    try {
      video.pause();
    } catch {
      /* ignore */
    }
    video.srcObject = null;
  }
}
