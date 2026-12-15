"use client";

import Image from "next/image";
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { AR } from "@/lib/christmas-ar/config";
import { closeCamera, openCamera } from "@/lib/christmas-ar/camera";
import { requestMotionAccess } from "@/lib/christmas-ar/motionPermission";
import type { ArEngine, TrackingState } from "@/lib/christmas-ar/engine";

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
const subscribeNoop = () => () => {};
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
  return { title: "That did not work", detail: "Something went wrong while starting the camera. Please try again." };
}

/** The Christmas card experience: a greeting, then the camera with the scene growing out of the card's edges. */
export default function ChristmasExperience() {
  const phone = useSyncExternalStore(subscribePhone, isPhone, isPhoneOnServer);
  const preview = useSyncExternalStore(subscribeNoop, isPreview, isPreviewOnServer);
  const [phase, setPhase] = useState<Phase>({ name: "intro" });
  const [tracking, setTracking] = useState<TrackingState>("searching");
  const [locked, setLocked] = useState(false);
  const [debug, setDebug] = useState(false);
  /* how many times the card has been found since the camera opened: the greeting is for the first */
  const [finds, setFinds] = useState(0);

  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const previewCanvas = useRef<HTMLCanvasElement>(null);
  const debugCanvas = useRef<HTMLCanvasElement>(null);
  const engine = useRef<ArEngine | null>(null);
  const pinchStart = useRef<{ dist: number; zoom: number } | null>(null);
  /* bumps on every start and stop, so a start that finishes late can tell it has been overtaken */
  const run = useRef(0);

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

  const stop = useCallback(() => {
    run.current++;
    engine.current?.dispose();
    engine.current = null;
    setLocked(false);
    closeCamera(video.current);
  }, []);

  const toggleLock = useCallback(async () => {
    const eng = engine.current;
    if (!eng) return;
    const next = !eng.isLocked();
    const result = await eng.setLocked(next);
    setLocked(result);
  }, []);

  const onTouchStart = useCallback((e: React.TouchEvent<HTMLDivElement>) => {
    const eng = engine.current;
    if (!eng || !eng.isLocked() || e.touches.length !== 2) return;
    const dx = e.touches[0].clientX - e.touches[1].clientX;
    const dy = e.touches[0].clientY - e.touches[1].clientY;
    pinchStart.current = { dist: Math.hypot(dx, dy), zoom: eng.getInspectZoom() };
  }, []);

  const onTouchMove = useCallback((e: React.TouchEvent<HTMLDivElement>) => {
    const eng = engine.current;
    const start = pinchStart.current;
    if (!eng || !eng.isLocked() || !start || e.touches.length !== 2) return;
    const dx = e.touches[0].clientX - e.touches[1].clientX;
    const dy = e.touches[0].clientY - e.touches[1].clientY;
    const dist = Math.hypot(dx, dy);
    if (start.dist > 10) {
      eng.setInspectZoom(start.zoom * (dist / start.dist));
    }
  }, []);

  const onTouchEnd = useCallback(() => {
    pinchStart.current = null;
  }, []);

  const start = useCallback(async () => {
    const videoEl = video.current;
    const canvasEl = canvas.current;
    if (!videoEl || !canvasEl) return;
    stop();
    const mine = run.current;
    const params = new URLSearchParams(window.location.search);
    /* Asked first, before anything is awaited: iPhones only show the motion prompt straight from a tap.
       The motion sensors hold the scene still in the room; add ?classic to the address to go without. */
    const motionAsked = params.has("classic") ? Promise.resolve(false) : requestMotionAccess();
    /* add ?debug to the address to outline what the tracker sees */
    const wantDebug = params.has("debug");
    setDebug(wantDebug);
    setTracking("searching");
    setFinds(0);
    setPhase({ name: "starting" });
    try {
      /* the 3D code is fetched while the visitor answers the camera prompt */
      const motion = await motionAsked;
      if (mine !== run.current) return;
      const [stream, { ArEngine }] = await Promise.all([openCamera(videoEl), import("@/lib/christmas-ar/engine")]);
      if (mine !== run.current) return;
      const made = await ArEngine.create({
        video: videoEl,
        canvas: canvasEl,
        onTracking: (state) => {
          setTracking(state);
          if (state === "tracking") setFinds((n) => n + 1);
        },
        debug: wantDebug ? debugCanvas.current : null,
        motion,
      });
      if (mine !== run.current) {
        made.dispose();
        return;
      }
      engine.current = made;
      /* the phone took the camera away (a call, another app): offer to start again */
      stream.getVideoTracks()[0]?.addEventListener("ended", () => {
        if (mine !== run.current) return;
        stop();
        setPhase({ name: "error", title: "The camera stopped", detail: "Tap below to open it again." });
      });
      setPhase({ name: "live" });
    } catch (error) {
      if (mine !== run.current) return;
      stop();
      setPhase({ name: "error", ...explain(error) });
    }
  }, [stop]);

  useEffect(() => stop, [stop]);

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
        <div className="xmas__panel">
          <div className="xmas__card">
            <div className="xmas__sky">
              <BrandMark />
              <MerryChristmas />
              <Scene />
            </div>
            <Dunes />
            <div className="xmas__ground">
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
              <MagicHeading />
              <Steps />
            </div>
          </div>
        </div>
      </div>
    );
  }

  const live = phase.name === "live";
  const showLockButton = live && (tracking === "tracking" || locked);
  return (
    <div
      className="xmas"
      data-phase={phase.name}
      data-tracking={live ? tracking : undefined}
      data-locked={locked ? "true" : undefined}
      onTouchStart={onTouchStart}
      onTouchMove={onTouchMove}
      onTouchEnd={onTouchEnd}
      onTouchCancel={onTouchEnd}
    >
      <video ref={video} className="xmas__video" playsInline muted autoPlay aria-hidden="true" />
      <canvas ref={canvas} className="xmas__canvas" aria-hidden="true" />
      <canvas ref={debugCanvas} className="xmas__canvas" hidden={!debug} aria-hidden="true" />

      {live && (
        <div className="xmas__hud">
          <div className="xmas__reticle" aria-hidden="true">
            <span className="xmas__anchor xmas__anchor--tl" />
            <span className="xmas__anchor xmas__anchor--tr" />
            <span className="xmas__anchor xmas__anchor--br" />
            <span className="xmas__anchor xmas__anchor--bl" />
          </div>
          {tracking === "searching" && !locked ? (
            <p className="xmas__hint" role="status">Point at the QR side of {AR.markerName}</p>
          ) : locked ? (
            <p key="locked-hint" className="xmas__hint xmas__hint--greeting" role="status">
              Scene locked · Move closer &amp; look around
            </p>
          ) : (
            finds === 1 && (
              <p className="xmas__hint xmas__hint--greeting" role="status">
                <span className="xmas__greeting font-jamoa">Merry Christmas from Milka Boo</span>
              </p>
            )
          )}
          {showLockButton && (
            <button
              type="button"
              className="xmas__lock"
              aria-pressed={locked}
              aria-label={locked ? "Unlock scene" : "Lock scene to inspect up close"}
              onClick={toggleLock}
            >
              <svg className="xmas__lock-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                {locked ? (
                  <>
                    <rect x="5" y="11" width="14" height="10" rx="2.5" />
                    <path d="M8 11V7a4 4 0 0 1 8 0v4" />
                  </>
                ) : (
                  <>
                    <rect x="5" y="11" width="14" height="10" rx="2.5" />
                    <path d="M8 11V7a4 4 0 0 1 7.6-1.6" />
                  </>
                )}
              </svg>
              <span>{locked ? "Locked" : "Lock"}</span>
            </button>
          )}
        </div>
      )}

      {!live && (
        <div className="xmas__panel">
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
            <div className="xmas__ground">
              <div className="xmas__action">
                <CameraButton phase={phase.name} onClick={start} />
                {phase.name !== "error" && (
                  <p className="xmas__aim">Then point it at the QR side of your card.</p>
                )}
              </div>
              {phase.name !== "error" && (
                <>
                  <MagicHeading />
                  <Steps />
                  <div className="xmas__again">
                    <CameraButton phase={phase.name} onClick={start} />
                  </div>
                  <p className="xmas__note">The camera picture stays on your phone. Nothing is recorded or uploaded.</p>
                  <p className="xmas__credits">
                    3D models adapted from{" "}
                    {AR.credits.map((credit, i) => (
                      <span key={credit.url}>
                        {i > 0 && " and "}
                        <a href={credit.url} target="_blank" rel="noreferrer">{credit.title}</a> by {credit.author}
                      </span>
                    ))}
                    , <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>.
                  </p>
                </>
              )}
            </div>
          </div>
        </div>
      )}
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
