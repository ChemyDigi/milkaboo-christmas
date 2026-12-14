"use client";

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { AR } from "@/lib/christmas-ar/config";
import { closeCamera, openCamera } from "@/lib/christmas-ar/camera";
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
  const [debug, setDebug] = useState(false);
  /* how many times the card has been found since the camera opened: the greeting is for the first */
  const [finds, setFinds] = useState(0);

  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const previewCanvas = useRef<HTMLCanvasElement>(null);
  const debugCanvas = useRef<HTMLCanvasElement>(null);
  const engine = useRef<ArEngine | null>(null);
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
    closeCamera(video.current);
  }, []);

  const start = useCallback(async () => {
    const videoEl = video.current;
    const canvasEl = canvas.current;
    if (!videoEl || !canvasEl) return;
    stop();
    const mine = run.current;
    /* add ?debug to the address to outline what the tracker sees */
    const wantDebug = new URLSearchParams(window.location.search).has("debug");
    setDebug(wantDebug);
    setTracking("searching");
    setFinds(0);
    setPhase({ name: "starting" });
    try {
      /* the 3D code is fetched while the visitor answers the camera prompt */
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
          <p className="xmas__eyebrow">Christmas at Milka Boo</p>
          <h1 className="xmas__title font-bherisi">Made for your phone</h1>
          <p className="xmas__lead">
            Scan the QR code on your Christmas card with your phone camera and watch the card come alive.
          </p>
        </div>
      </div>
    );
  }

  const live = phase.name === "live";
  return (
    <div className="xmas" data-phase={phase.name} data-tracking={live ? tracking : undefined}>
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
          {tracking === "searching" ? (
            <p className="xmas__hint" role="status">Point at the QR &amp; 4 corner marks on {AR.markerName}</p>
          ) : (
            finds === 1 && (
              <p className="xmas__hint xmas__hint--greeting" role="status">
                <span className="xmas__greeting font-jamoa">Merry Christmas from Milka Boo</span>
              </p>
            )
          )}
        </div>
      )}

      {!live && (
        <div className="xmas__panel">
          <div className="xmas__snow" aria-hidden="true" />
          {phase.name === "error" ? (
            <>
              <h1 className="xmas__title font-bherisi">{phase.title}</h1>
              <p className="xmas__lead" role="alert">{phase.detail}</p>
              <button type="button" className="button" onClick={start}>Try again</button>
            </>
          ) : (
            <>
              <p className="xmas__eyebrow">Christmas at Milka Boo</p>
              <h1 className="xmas__title font-bherisi">Merry Christmas</h1>
              <p className="xmas__lead">
                Your card is hiding a little surprise. Open the camera, point it at {AR.markerName}, and watch the edges.
              </p>
              <button type="button" className="button" onClick={start} disabled={phase.name === "starting"}>
                {phase.name === "starting" ? "Opening the camera…" : "Open camera"}
              </button>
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
      )}
    </div>
  );
}
