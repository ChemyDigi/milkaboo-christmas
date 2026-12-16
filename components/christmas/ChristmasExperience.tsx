"use client";

import Image from "next/image";
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { AR } from "@/lib/christmas-ar/config";
import { closeCamera, openCamera, stopStream } from "@/lib/christmas-ar/camera";
import type { ArEngine, TrackingState } from "@/lib/christmas-ar/engine";

let engineModulePromise: Promise<typeof import("@/lib/christmas-ar/engine")> | null = null;
function loadEngineModule() {
  if (!engineModulePromise) {
    engineModulePromise = import("@/lib/christmas-ar/engine").catch((err) => {
      engineModulePromise = null;
      throw err;
    });
  }
  return engineModulePromise;
}

function warmupAr() {
  loadEngineModule()
    .then(({ preloadChristmasAssets }) => preloadChristmasAssets())
    .catch(() => {
      /* non-fatal: actual AR startup will retry and report any real failure */
    });
}

type Phase =
  | { name: "intro" }
  | { name: "starting" }
  | { name: "live" }
  | { name: "error"; title: string; detail: string };

/* Anything with a touchscreen. Deliberately generous: a touch laptop getting the camera view is
   harmless, a phone being told to "use your phone" is not. */
const PHONE_QUERY = "(any-pointer: coarse)";
const subscribePhone = (onChange: () => void) => {
  const query = window.matchMedia(PHONE_QUERY);
  query.addEventListener("change", onChange);
  return () => query.removeEventListener("change", onChange);
};
const isPhone = () => window.matchMedia(PHONE_QUERY).matches;
/* unknown on the server: render neither version until the browser can say */
const isPhoneOnServer = () => null;
const subscribeNoop = () => () => { };
const isPreview = () => new URLSearchParams(window.location.search).has("preview");
const isPreviewOnServer = () => false;

function explain(error: unknown): { title: string; detail: string } {
  const name = error instanceof DOMException || error instanceof Error ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return window.isSecureContext
      ? {
        title: "The camera is switched off",
        detail: "Allow camera access for this site in your browser settings, then try again.",
      }
      : {
        title: "This page needs a secure connection",
        detail: "The camera only works over https. Open the https address of this page and try again.",
      };
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return { title: "No camera found", detail: "This device does not seem to have a camera we can use." };
  }
  if (name === "NotReadableError" || name === "AbortError") {
    return { title: "The camera is busy", detail: "Close other apps that are using the camera, then try again." };
  }
  if (name === "TimeoutError") {
    return { title: "The camera took too long", detail: "Tap below to try opening the camera again." };
  }
  return { title: "That did not work", detail: "Something went wrong while starting the camera. Please try again." };
}

const MUSIC_SRC = "/soundeffects/starostin-happy-christmas-music-644899.mp3";
function isIosDevice(): boolean {
  if (typeof navigator === "undefined") return false;
  return (
    /iP(hone|ad|od)/i.test(navigator.userAgent) ||
    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1)
  );
}

/** The Christmas card experience: a greeting, then the camera with the scene growing out of the card's edges. */
export default function ChristmasExperience() {
  const phone = useSyncExternalStore(subscribePhone, isPhone, isPhoneOnServer);
  const preview = useSyncExternalStore(subscribeNoop, isPreview, isPreviewOnServer);
  const [phase, setPhase] = useState<Phase>({ name: "intro" });
  const [tracking, setTracking] = useState<TrackingState>("searching");
  const [debug, setDebug] = useState(false);
  const [flashing, setFlashing] = useState(false);
  const [captured, setCaptured] = useState<{ url: string; blob: Blob } | null>(null);
  const [savedNotice, setSavedNotice] = useState(false);
  const [fbGuide, setFbGuide] = useState<"closed" | "android" | "ios">("closed");
  const [scrolled, setScrolled] = useState(false);
  /* how many times the card has been found since the camera opened: the greeting is for the first */
  const [finds, setFinds] = useState(0);
  /* increments for each live camera session so every open gets a fresh WebGL canvas */
  const [liveSession, setLiveSession] = useState(0);
  const [engineReady, setEngineReady] = useState(false);

  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const previewCanvas = useRef<HTMLCanvasElement>(null);
  const debugCanvas = useRef<HTMLCanvasElement>(null);
  const groundRef = useRef<HTMLDivElement>(null);
  const engine = useRef<ArEngine | null>(null);
  const music = useRef<HTMLAudioElement | null>(null);
  const capturedUrl = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const phaseRef = useRef<Phase>(phase);
  const capturedRef = useRef(captured);
  /* bumps on every start and stop, so a start that finishes late can tell it has been overtaken */
  const run = useRef(0);

  useEffect(() => {
    phaseRef.current = phase;
  }, [phase]);

  useEffect(() => {
    capturedRef.current = captured;
  }, [captured]);

  /* Preload Three.js + GLB models in the background while the visitor reads the greeting card */
  useEffect(() => {
    if (!phone || preview) return;
    const win = window as Window & {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
      cancelIdleCallback?: (id: number) => void;
    };
    if (typeof win.requestIdleCallback === "function") {
      const idleId = win.requestIdleCallback(() => warmupAr(), { timeout: 900 });
      return () => win.cancelIdleCallback?.(idleId);
    }
    const timer = window.setTimeout(warmupAr, 450);
    return () => window.clearTimeout(timer);
  }, [phone, preview]);

  useEffect(() => {
    if (!preview || !previewCanvas.current) return;
    const canvasEl = previewCanvas.current;
    let cancelled = false;
    let handle: { dispose(): void } | null = null;
    import("@/lib/christmas-ar/preview")
      .then(({ mountChristmasPreview }) => (cancelled ? null : mountChristmasPreview(canvasEl)))
      .then((mounted) => {
        if (!mounted) return;
        if (cancelled) mounted.dispose();
        else handle = mounted;
      })
      .catch((err) => console.error("Christmas preview failed:", err));
    return () => {
      cancelled = true;
      handle?.dispose();
    };
  }, [preview]);

  const releaseLiveCamera = useCallback(() => {
    run.current++;
    abortRef.current?.abort();
    abortRef.current = null;
    engine.current?.dispose();
    engine.current = null;
    setEngineReady(false);
    setLiveSession(0);
    closeCamera(video.current);
  }, []);

  const stop = useCallback(() => {
    releaseLiveCamera();
    if (capturedUrl.current) {
      URL.revokeObjectURL(capturedUrl.current);
      capturedUrl.current = null;
    }
    setCaptured(null);
    setSavedNotice(false);
    setFbGuide("closed");
  }, [releaseLiveCamera]);

  const snapPhoto = useCallback(async () => {
    const eng = engine.current;
    if (!eng) return;
    setFlashing(true);
    window.setTimeout(() => setFlashing(false), 180);
    const blob = await eng.capturePhoto();
    if (!blob) return;
    if (capturedUrl.current) {
      URL.revokeObjectURL(capturedUrl.current);
      capturedUrl.current = null;
    }
    const url = URL.createObjectURL(blob);
    capturedUrl.current = url;
    setFbGuide("closed");
    setCaptured({ url, blob });
  }, []);

  const savePhoto = useCallback(() => {
    if (!captured) return;
    const link = document.createElement("a");
    link.href = captured.url;
    link.download = `milkaboo-christmas-${Date.now()}.jpg`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setSavedNotice(true);
    window.setTimeout(() => setSavedNotice(false), 2200);
  }, [captured]);

  const sharePhoto = useCallback(async () => {
    if (!captured) return;
    const file = new File([captured.blob], "milkaboo-christmas.jpg", { type: "image/jpeg" });
    if (typeof navigator !== "undefined" && navigator.canShare?.({ files: [file] })) {
      try {
        await navigator.share({
          files: [file],
          title: "Merry Christmas from Milka Boo",
        });
        return;
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
      }
    }
    savePhoto();
  }, [captured, savePhoto]);

  const commentOnFacebook = useCallback(async () => {
    if (!captured) return;
    if (isIosDevice()) {
      /* On iPhone, <a download> saves to Files instead of Photos; open the native share sheet for "Save Image". */
      setFbGuide("ios");
      const file = new File([captured.blob], "milkaboo-christmas.jpg", { type: "image/jpeg" });
      if (typeof navigator !== "undefined" && navigator.canShare?.({ files: [file] })) {
        try {
          await navigator.share({ files: [file], title: "Milka Boo Christmas AR" });
        } catch {
          /* user closed the share sheet — guide remains visible with fallback tip */
        }
      }
      return;
    }
    savePhoto();
    setFbGuide("android");
  }, [captured, savePhoto]);

  const start = useCallback(async () => {
    const videoEl = video.current;
    if (!videoEl) return;
    /* Pause greeting music synchronously so audio playback never contends with camera hardware startup */
    music.current?.pause();
    stop();
    const mine = run.current;
    const controller = new AbortController();
    abortRef.current = controller;
    const params = new URLSearchParams(window.location.search);
    /* add ?debug to the address to outline what the tracker sees */
    const wantDebug = params.has("debug");
    setDebug(wantDebug);
    setTracking("searching");
    setFinds(0);
    setPhase({ name: "starting" });
    /* Make sure 3D engine & GLB assets are warming up in parallel with the camera prompt */
    warmupAr();
    try {
      const stream = await openCamera(videoEl, controller.signal);
      if (mine !== run.current) {
        stopStream(stream);
        return;
      }
      /* the phone took the camera away (a call, another app): offer to start again */
      stream.getVideoTracks()[0]?.addEventListener("ended", () => {
        if (mine !== run.current) return;
        if (capturedRef.current) {
          releaseLiveCamera();
          return;
        }
        stop();
        setPhase({ name: "error", title: "The camera stopped", detail: "Tap below to open it again." });
      });
      /* Show the live camera feed immediately while ArEngine attaches on top */
      setLiveSession(mine);
      setPhase({ name: "live" });
    } catch (error) {
      if (mine !== run.current) return;
      stop();
      setPhase({ name: "error", ...explain(error) });
    }
  }, [releaseLiveCamera, stop]);

  const clearCapture = useCallback(() => {
    if (capturedUrl.current) {
      URL.revokeObjectURL(capturedUrl.current);
      capturedUrl.current = null;
    }
    setCaptured(null);
    setSavedNotice(false);
    setFbGuide("closed");
    if (engine.current) {
      engine.current.setPaused(false);
    } else {
      /* Camera was released while the visitor switched tabs/apps: reopen cleanly on Retake */
      void start();
    }
  }, [start]);

  /* Mount ArEngine onto the fresh live-session canvas without blocking camera reveal */
  useEffect(() => {
    if (liveSession === 0) return;
    const videoEl = video.current;
    const canvasEl = canvas.current;
    if (!videoEl || !canvasEl) return;

    const session = liveSession;
    const controller = new AbortController();
    let active = true;

    loadEngineModule()
      .then(({ ArEngine }) => {
        if (!active || session !== run.current) return null;
        return ArEngine.create({
          video: videoEl,
          canvas: canvasEl,
          signal: controller.signal,
          onTracking: (state) => {
            setTracking(state);
            if (state === "tracking") setFinds((n) => n + 1);
          },
          debug: debug ? debugCanvas.current : null,
        });
      })
      .then((made) => {
        if (!made) return;
        if (!active || session !== run.current) {
          made.dispose();
          return;
        }
        engine.current = made;
        setEngineReady(true);
      })
      .catch((error) => {
        if (!active || session !== run.current || controller.signal.aborted) return;
        stop();
        setPhase({ name: "error", ...explain(error) });
      });

    return () => {
      active = false;
      controller.abort();
      if (engine.current) {
        engine.current.dispose();
        engine.current = null;
      }
      setEngineReady(false);
    };
  }, [liveSession, debug, stop]);

  /* Always release camera & WebGL when backgrounding/switching tabs or entering BFCache so
     reopening the camera never stalls waiting on a lingering OS camera session. */
  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.visibilityState !== "hidden") return;
      const current = phaseRef.current.name;
      if (current !== "live" && current !== "starting") return;
      if (capturedRef.current) {
        releaseLiveCamera();
        return;
      }
      stop();
      setPhase({ name: "intro" });
    };

    const onPageHide = () => {
      stop();
      setPhase({ name: "intro" });
    };

    document.addEventListener("visibilitychange", onVisibilityChange);
    window.addEventListener("pagehide", onPageHide);
    return () => {
      document.removeEventListener("visibilitychange", onVisibilityChange);
      window.removeEventListener("pagehide", onPageHide);
    };
  }, [releaseLiveCamera, stop]);

  useEffect(() => stop, [stop]);

  /* Background music for the greeting. Modern browsers block audible autoplay before a user
     gesture, so we try immediately on load, unlock on the first tap/click/key anywhere, and
     show an honest "Tap for music" prompt on the speaker button while waiting. */
  const [muted, setMuted] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [autoplayBlocked, setAutoplayBlocked] = useState(false);
  const greeting = !preview && phase.name === "intro";
  useEffect(() => {
    const audio = new Audio(MUSIC_SRC);
    audio.loop = true;
    audio.volume = 0.28;
    audio.preload = "metadata";
    audio.setAttribute("playsinline", "");
    const onPlay = () => {
      setPlaying(true);
      setAutoplayBlocked(false);
    };
    const onPause = () => setPlaying(false);
    audio.addEventListener("play", onPlay);
    audio.addEventListener("pause", onPause);
    music.current = audio;
    return () => {
      audio.removeEventListener("play", onPlay);
      audio.removeEventListener("pause", onPause);
      audio.pause();
      music.current = null;
    };
  }, []);
  useEffect(() => {
    const audio = music.current;
    if (!audio) return;
    if (!greeting || muted) {
      audio.pause();
      return;
    }
    let cancelled = false;
    const events = ["click", "touchend", "pointerdown", "keydown"] as const;
    const detach = () => events.forEach((e) => window.removeEventListener(e, retry, true));
    const retry = (event: Event) => {
      if (event.target instanceof Element && event.target.closest(".xmas__sound, .xmas__cta")) return;
      audio.play().then(
        () => detach(),
        () => {},
      );
    };
    audio.play().catch(() => {
      if (cancelled) return;
      setAutoplayBlocked(true);
      events.forEach((e) => window.addEventListener(e, retry, { capture: true }));
    });
    return () => {
      cancelled = true;
      detach();
    };
  }, [greeting, muted]);

  const toggleMusic = useCallback(() => {
    const audio = music.current;
    if (!audio) return;
    if (!playing || muted) {
      setMuted(false);
      setAutoplayBlocked(false);
      audio.play().catch(() => setAutoplayBlocked(true));
    } else {
      setMuted(true);
      audio.pause();
    }
  }, [muted, playing]);

  const scrollToSteps = useCallback(() => {
    groundRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  const handlePanelScroll = useCallback((e: React.UIEvent<HTMLDivElement>) => {
    const past = e.currentTarget.scrollTop > 36;
    setScrolled((prev) => (prev === past ? prev : past));
  }, []);

  const musicToggle = greeting ? (
    <MusicToggle
      muted={muted || !playing}
      prompt={autoplayBlocked && !muted && !playing}
      onToggle={toggleMusic}
    />
  ) : null;

  if (preview) {
    return (
      <div className="xmas" data-phase="live">
        <canvas ref={previewCanvas} className="xmas__canvas" aria-label="3D Christmas card preview" />
        <div className="xmas__hud">
          <p className="xmas__hint" role="status">
            3D Scene Preview · Drag to rotate · Scroll to zoom
          </p>
        </div>
      </div>
    );
  }

  if (phone === null) return <div className="xmas" />;

  if (!phone) {
    return (
      <div className="xmas">
        {musicToggle}
        <div className="xmas__panel" onScroll={handlePanelScroll}>
          <div className="xmas__card">
            <div className="xmas__sky">
              <BrandMark />
              <MerryChristmas />
              <Scene />
            </div>
            <Dunes />
            <div ref={groundRef} className="xmas__ground">
              <MagicHeading />
              <Steps />
              <div className="xmas__action">
                <p className="xmas__phone-note">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <rect x="6.5" y="2.5" width="11" height="19" rx="2.6" />
                    <path d="M10.5 18.5h3" />
                  </svg>
                  <span>
                    <strong>Made for your phone.</strong> Scan the QR code on your Christmas card to open the AR filter.
                  </span>
                </p>
              </div>
              <MadeBy />
            </div>
          </div>
        </div>
        <ScrollDownButton hidden={scrolled} onClick={scrollToSteps} />
      </div>
    );
  }

  const live = phase.name === "live";
  const canShareFile =
    typeof navigator !== "undefined" &&
    typeof navigator.share === "function" &&
    typeof navigator.canShare === "function";

  return (
    <div
      className="xmas"
      data-phase={phase.name}
      data-tracking={live ? tracking : undefined}
    >
      <video ref={video} className="xmas__video" playsInline muted aria-hidden="true" />
      {liveSession > 0 && (
        <canvas key={liveSession} ref={canvas} className="xmas__canvas" aria-hidden="true" />
      )}
      <canvas ref={debugCanvas} className="xmas__canvas" hidden={!debug || liveSession === 0} aria-hidden="true" />

      {flashing && <div className="xmas__flash" aria-hidden="true" />}

      {live && !captured && (
        <div className="xmas__hud">
          <div className="xmas__reticle" aria-hidden="true">
            <span className="xmas__anchor xmas__anchor--tl" />
            <span className="xmas__anchor xmas__anchor--tr" />
            <span className="xmas__anchor xmas__anchor--br" />
            <span className="xmas__anchor xmas__anchor--bl" />
          </div>
          {!engineReady ? (
            <p className="xmas__hint xmas__hint--above-shutter" role="status">
              Loading Christmas magic…
            </p>
          ) : tracking === "searching" || tracking === "too-close" ? (
            <p className="xmas__hint xmas__hint--above-shutter" role="status">
              {tracking === "too-close"
                ? "Move the camera back to cover the whole card"
                : `Point at the QR side of ${AR.markerName}`}
            </p>
          ) : (
            finds === 1 && (
              <p className="xmas__hint xmas__hint--greeting" role="status">
                <span className="xmas__greeting font-jamoa">Merry Christmas from Milka Boo</span>
              </p>
            )
          )}
          <button
            type="button"
            className="xmas__shutter"
            aria-label="Capture photo"
            onClick={snapPhoto}
            disabled={!engineReady}
          >
            <span className="xmas__shutter-inner" />
          </button>
        </div>
      )}

      {live && captured && (
        <div className="xmas__capture-overlay" role="dialog" aria-modal="true" aria-label="Captured photo preview">
          <div className="xmas__capture-frame">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={captured.url} alt="Your Milka Boo Christmas AR photo" className="xmas__capture-img" />
          </div>
          {savedNotice && fbGuide === "closed" && (
            <p className="xmas__capture-toast" role="status">Photo saved!</p>
          )}
          {fbGuide !== "closed" ? (
            <div className="xmas__capture-fb-guide" role="status">
              <p className="xmas__capture-fb-title">
                {fbGuide === "android" ? "Photo saved to your gallery!" : "Save & comment on Facebook"}
              </p>
              <p className="xmas__capture-fb-desc">
                {fbGuide === "android"
                  ? "Open our Facebook post below, then tap the camera icon in the comments to attach your photo."
                  : "Tap Save Image (or press & hold the photo above), then open our Facebook post and attach it in the comments."}
              </p>
              <div className="xmas__capture-actions">
                <button
                  type="button"
                  className="xmas__capture-btn xmas__capture-btn--ghost"
                  onClick={() => setFbGuide("closed")}
                >
                  Back
                </button>
                {AR.facebookPostUrl.trim() ? (
                  <a
                    href={AR.facebookPostUrl.trim()}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="xmas__capture-btn xmas__capture-btn--facebook xmas__capture-btn--grow"
                  >
                    <FacebookIcon />
                    <span>Open Facebook Post</span>
                  </a>
                ) : (
                  <button
                    type="button"
                    className="xmas__capture-btn xmas__capture-btn--facebook xmas__capture-btn--grow"
                    disabled
                  >
                    <FacebookIcon />
                    <span>Facebook Post Coming Soon</span>
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div className="xmas__capture-controls">
              <button
                type="button"
                className="xmas__capture-btn xmas__capture-btn--facebook xmas__capture-btn--full"
                onClick={commentOnFacebook}
              >
                <FacebookIcon />
                <span>Save &amp; Comment on Facebook</span>
              </button>
              <div className="xmas__capture-actions">
                <button type="button" className="xmas__capture-btn xmas__capture-btn--ghost" onClick={clearCapture}>
                  Retake
                </button>
                <button type="button" className="xmas__capture-btn xmas__capture-btn--primary" onClick={savePhoto}>
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M12 3v12" />
                    <path d="m7 10 5 5 5-5" />
                    <path d="M5 20h14" />
                  </svg>
                  <span>Save</span>
                </button>
                {canShareFile && (
                  <button type="button" className="xmas__capture-btn xmas__capture-btn--accent" onClick={sharePhoto}>
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <path d="M4 12v7a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-7" />
                      <polyline points="16 6 12 2 8 6" />
                      <line x1="12" y1="2" x2="12" y2="15" />
                    </svg>
                    <span>Share</span>
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {!live && musicToggle}
      {!live && (
        <div className="xmas__panel" onScroll={handlePanelScroll}>
          <div className="xmas__card">
            <div className="xmas__sky">
              <BrandMark />
              {phase.name === "error" ? (
                <div className="xmas__trouble">
                  <h1 className="xmas__title">{phase.title}</h1>
                  <p className="xmas__lead" role="alert">{phase.detail}</p>
                </div>
              ) : (
                <MerryChristmas />
              )}
              <Scene />
            </div>
            <Dunes />
            <div ref={groundRef} className="xmas__ground">
              {phase.name === "error" ? (
                <div className="xmas__action">
                  <CameraButton phase={phase.name} onClick={start} />
                </div>
              ) : (
                <>
                  <MagicHeading />
                  <Steps />
                  <div className="xmas__action">
                    <CameraButton phase={phase.name} onClick={start} />
                    <p className="xmas__aim">Then point it at the QR side of your card.</p>
                  </div>
                  <p className="xmas__note">The camera picture stays on your phone. Nothing is recorded or uploaded.</p>
                </>
              )}
              <MadeBy />
            </div>
          </div>
        </div>
      )}
      {!live && phase.name !== "error" && <ScrollDownButton hidden={scrolled} onClick={scrollToSteps} />}
    </div>
  );
}

/* ---------- the campaign card, rebuilt as a page ----------
   Its front (logo, lettering, the cow among the pines) is the sky; its back (the four steps) is
   printed on the snow underneath. */

function BrandMark() {
  return (
    <div className="xmas__brand">
      <Image src="/images/logo.png" alt="Milka Boo" width={144} height={225} preload />
    </div>
  );
}

function MerryChristmas() {
  return (
    <h1 className="xmas__merry">
      <Image
        src="/images/christmas/merry-christmas.webp"
        alt="Merry Christmas"
        width={860}
        height={738}
        sizes="(min-width: 60rem) 34vw, 78vw"
        preload
      />
    </h1>
  );
}

/** The pines stand behind the dunes and the cow in front of them, so each is its own layer. */
function Scene() {
  return (
    <div className="xmas__scene">
      <Image
        className="xmas__pines xmas__pines--left"
        src="/images/christmas/pines-left.webp"
        alt=""
        width={836}
        height={1024}
        sizes="(min-width: 60rem) 20vw, 45vw"
      />
      <Image
        className="xmas__pines xmas__pines--right"
        src="/images/christmas/pines-right.webp"
        alt=""
        width={736}
        height={811}
        sizes="(min-width: 60rem) 16vw, 40vw"
      />
      <div className="xmas__cow">
        <Image
          src="/images/christmas/santa-cow.webp"
          alt="The Milka Boo cow in a purple Santa suit, waving"
          width={900}
          height={1251}
          sizes="(min-width: 60rem) 24vw, 66vw"
          preload
        />
      </div>
    </div>
  );
}

const DUNE_BACK = "M-60 74 C90 26 250 30 400 56 S660 86 820 52 S1090 20 1260 62";
const DUNE_MID = "M-60 104 C110 76 280 116 450 96 S720 64 900 94 S1130 116 1260 88";
const DUNE_FRONT = "M-60 146 C150 118 320 158 540 136 S880 108 1030 134 S1190 148 1260 130";
const DUNE_FILL = " V300 H-60 Z";

/** Three soft snow dunes in the card's violet; stretched to the page width, lit along each crest. */
function Dunes() {
  return (
    <svg className="xmas__dunes" viewBox="0 0 1200 240" preserveAspectRatio="none" aria-hidden="true">
      <defs>
        <linearGradient id="xmas-dune-back" gradientUnits="userSpaceOnUse" x1="0" y1="22" x2="0" y2="96">
          <stop offset="0" stopColor="#f6e6ff" />
          <stop offset="1" stopColor="#c88df5" />
        </linearGradient>
        <linearGradient id="xmas-dune-mid" gradientUnits="userSpaceOnUse" x1="0" y1="66" x2="0" y2="140">
          <stop offset="0" stopColor="#ebc8ff" />
          <stop offset="1" stopColor="#b56eec" />
        </linearGradient>
        <linearGradient id="xmas-dune-front" gradientUnits="userSpaceOnUse" x1="0" y1="110" x2="0" y2="196">
          <stop offset="0" stopColor="#dcaafb" />
          <stop offset="1" stopColor="#a252e0" />
        </linearGradient>
        <filter id="xmas-dune-soft" x="-5%" y="-40%" width="110%" height="180%">
          <feGaussianBlur stdDeviation="2.2" />
        </filter>
        <filter id="xmas-dune-mist" x="-5%" y="-200%" width="110%" height="500%">
          <feGaussianBlur stdDeviation="7" />
        </filter>
      </defs>
      <path d={DUNE_BACK} fill="none" stroke="#f3deff" strokeWidth="26" filter="url(#xmas-dune-mist)" />
      <path d={DUNE_BACK + DUNE_FILL} fill="url(#xmas-dune-back)" filter="url(#xmas-dune-soft)" />
      <path d={DUNE_MID} fill="none" stroke="#fff" strokeOpacity="0.8" strokeWidth="12" filter="url(#xmas-dune-mist)" />
      <path d={DUNE_MID + DUNE_FILL} fill="url(#xmas-dune-mid)" filter="url(#xmas-dune-soft)" />
      <path d={DUNE_FRONT} fill="none" stroke="#fff" strokeOpacity="0.65" strokeWidth="10" filter="url(#xmas-dune-mist)" />
      <path d={DUNE_FRONT + DUNE_FILL} fill="url(#xmas-dune-front)" filter="url(#xmas-dune-soft)" />
    </svg>
  );
}

function MagicHeading() {
  return (
    <h2 className="xmas__magic">
      <span className="xmas__magic-line">Let&rsquo;s Make Some</span>
      <span className="xmas__magic-script font-jamoa">Christmas Magic</span>
      <span className="xmas__magic-line">with Milka Boo!</span>
    </h2>
  );
}

/* word for word from the printed card */
const STEPS = [
  "Write your creative Christmas wish!",
  "Scan the QR code on the other side.",
  "Try our Christmas AR filter and snap a picture!",
  "Submit your picture and stand a chance to be one of our lucky winners!",
];

function Steps() {
  return (
    <ol className="xmas__steps">
      {STEPS.map((step) => (
        <li key={step}>{step}</li>
      ))}
    </ol>
  );
}

function ScrollDownButton({ hidden, onClick }: { hidden: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      className={hidden ? "xmas__scroll-cue xmas__scroll-cue--hidden" : "xmas__scroll-cue"}
      aria-hidden={hidden}
      tabIndex={hidden ? -1 : 0}
      onClick={onClick}
    >
      <span>Scroll down</span>
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="m6 9 6 6 6-6" />
      </svg>
    </button>
  );
}

function MusicToggle({ muted, prompt, onToggle }: { muted: boolean; prompt?: boolean; onToggle: () => void }) {
  return (
    <button
      type="button"
      className={prompt ? "xmas__sound xmas__sound--prompt" : "xmas__sound"}
      aria-pressed={!muted}
      aria-label={muted ? "Turn music on" : "Turn music off"}
      onClick={onToggle}
    >
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z" />
        {muted ? <path d="M16 9.5l5 5m0-5l-5 5" /> : <path d="M15.5 9a4.2 4.2 0 0 1 0 6M18 6.5a8 8 0 0 1 0 11" />}
      </svg>
      {prompt && <span className="xmas__sound-label">Tap for music</span>}
    </button>
  );
}

function MadeBy() {
  return (
    <p className="xmas__made">
      Made by <span aria-hidden="true">❤️</span> Alchemy
    </p>
  );
}

function FacebookIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M13.5 21v-7.6h2.6l.4-3h-3V8.5c0-.87.24-1.46 1.5-1.46h1.6V4.36c-.28-.04-1.23-.12-2.34-.12-2.31 0-3.9 1.41-3.9 4v2.16H7.75v3h2.61V21h3.14z" />
    </svg>
  );
}

function CameraButton({ phase, onClick }: { phase: Phase["name"]; onClick: () => void }) {
  return (
    <button type="button" className="xmas__cta" onClick={onClick} disabled={phase === "starting"}>
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M3.5 8.5a2 2 0 0 1 2-2h1.8l1.2-2h7l1.2 2h1.8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z" />
        <circle cx="12" cy="12.8" r="3.4" />
      </svg>
      {phase === "starting" ? "Opening the camera…" : phase === "error" ? "Try again" : "Open camera"}
    </button>
  );
}
