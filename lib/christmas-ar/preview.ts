import * as THREE from "three";
import { AR } from "./config";
import { createChristmasScene, type ChristmasScene } from "./scene";

export type PreviewHandle = {
  dispose(): void;
};

/**
 * Interactive 3D desktop/mobile preview of the Christmas card diorama on a simulated folded white card
 * (activated via `/christmas-campaign?preview`). Zero cost to normal AR sessions since it is lazy-loaded.
 */
export async function mountChristmasPreview(canvas: HTMLCanvasElement): Promise<PreviewHandle> {
  const content: ChristmasScene = await createChristmasScene();

  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    powerPreference: "high-performance",
  });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.setClearColor("#161d1c", 1);

  const stage = new THREE.Scene();

  /* soft neutral-warm studio environment map matching ArEngine */
  const pmrem = new THREE.PMREMGenerator(renderer);
  const env = new THREE.Scene();
  env.background = new THREE.Color("#48474e");
  const addPanel = (color: string, pos: [number, number, number], scale: [number, number, number]) => {
    const g = new THREE.PlaneGeometry(1, 1);
    const m = new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(g, m);
    mesh.position.set(...pos);
    mesh.scale.set(...scale);
    mesh.lookAt(0, 0, 0);
    env.add(mesh);
    return { g, m };
  };
  const panels = [
    addPanel("#fffaf0", [0, 5, 2], [9, 9, 1]),
    addPanel("#f0e6ec", [-5, 2, 1], [6, 5, 1]),
    addPanel("#f5efe4", [5, 2.5, 1], [6, 5, 1]),
    addPanel("#e4edf2", [2, 1, -5], [5, 4, 1]),
    addPanel("#edeae6", [0, -4, 2], [8, 8, 1]),
    addPanel("#ffffff", [0, 2, 6], [7, 4, 1]),
  ];
  const envRt = pmrem.fromScene(env, 0.045);
  stage.environment = envRt.texture;
  for (const p of panels) {
    p.g.dispose();
    p.m.dispose();
  }
  pmrem.dispose();

  const aspect = AR.card.aspect;
  const hz = aspect / 2;

  /* anchor rotates table coords back to standard Y-up world space so orbit math is intuitive */
  const anchor = new THREE.Group();
  anchor.rotation.x = -Math.PI / 2;
  anchor.add(content.root);
  stage.add(anchor);

  /* simulated symmetrical folded white Christmas card (flat bottom half + upright writing half) */
  const cardMat = new THREE.MeshStandardMaterial({
    color: "#f7f3ea",
    roughness: 0.92,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });
  const bottomGeo = new THREE.PlaneGeometry(1, aspect);
  const bottomCard = new THREE.Mesh(bottomGeo, cardMat);
  bottomCard.rotation.x = -Math.PI / 2;
  bottomCard.position.y = -0.0005;
  bottomCard.receiveShadow = true;
  stage.add(bottomCard);

  const backGeo = new THREE.PlaneGeometry(1, aspect);
  const backCard = new THREE.Mesh(backGeo, cardMat);
  backCard.position.set(0, hz, -hz);
  backCard.receiveShadow = true;
  stage.add(backCard);

  /* subtle dark studio tabletop under the card */
  const tableGeo = new THREE.PlaneGeometry(6, 6);
  const tableMat = new THREE.MeshStandardMaterial({ color: "#121717", roughness: 0.85, metalness: 0.05 });
  const tableMesh = new THREE.Mesh(tableGeo, tableMat);
  tableMesh.rotation.x = -Math.PI / 2;
  tableMesh.position.y = -0.004;
  stage.add(tableMesh);

  const camera = new THREE.PerspectiveCamera(36, 1, 0.05, 30);
  let yaw = 0;
  let pitch = 0.34;
  let dist = 1.62;
  const target = new THREE.Vector3(0, 0.24, -0.04);

  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  const onDown = (e: PointerEvent) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  };
  const onMove = (e: PointerEvent) => {
    if (!dragging) return;
    yaw -= (e.clientX - lastX) * 0.007;
    pitch = Math.max(0.08, Math.min(1.25, pitch + (e.clientY - lastY) * 0.006));
    lastX = e.clientX;
    lastY = e.clientY;
  };
  const onUp = () => {
    dragging = false;
  };
  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    dist = Math.max(0.75, Math.min(3.2, dist + e.deltaY * 0.0012));
  };

  canvas.style.pointerEvents = "auto";
  canvas.style.cursor = "grab";
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onUp);
  canvas.addEventListener("wheel", onWheel, { passive: false });

  let disposed = false;
  let raf = 0;
  let clock = 0;
  let presence = 0;
  let lastTick = performance.now();

  const tick = (now: number) => {
    if (disposed) return;
    raf = requestAnimationFrame(tick);
    const dt = Math.min(0.05, Math.max(0.001, (now - lastTick) / 1000));
    lastTick = now;
    clock += dt;
    presence = Math.min(1, presence + dt / content.revealSeconds);

    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w > 0 && h > 0) {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
        renderer.setPixelRatio(ratio);
        renderer.setSize(w, h, false);
      }
      if (Math.abs(camera.aspect - w / h) > 1e-4) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
      }
    }

    camera.position.set(
      target.x + Math.sin(yaw) * Math.cos(pitch) * dist,
      target.y + Math.sin(pitch) * dist,
      target.z + Math.cos(yaw) * Math.cos(pitch) * dist,
    );
    camera.lookAt(target);

    content.update(clock, dt, presence, aspect);
    renderer.render(stage, camera);
  };

  raf = requestAnimationFrame(tick);

  return {
    dispose() {
      disposed = true;
      cancelAnimationFrame(raf);
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointercancel", onUp);
      canvas.removeEventListener("wheel", onWheel);
      content.dispose();
      bottomGeo.dispose();
      backGeo.dispose();
      cardMat.dispose();
      tableGeo.dispose();
      tableMat.dispose();
      envRt.dispose();
      renderer.dispose();
    },
  };
}
