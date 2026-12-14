# Milka Boo Christmas card

The page behind the QR code on the Milka Boo Christmas card. It opens the phone camera, finds the
card by its four edges, and grows a small 3D Christmas scene out of the card.

This project was split out of the main website (`milkaboo-2.0`, branch `christmas-campaign`). The
page, the AR code and the models are the same files; only the surrounding site was left behind.

## Run it

```bash
npm install
npm run dev:https
```

The camera only works over https, so use `dev:https` and open the "Network" address it prints on
a phone on the same Wi-Fi. `npm run dev` is enough for the opening screen and the preview.

- `/` is the experience. The old address `/christmas-campaign` redirects to it.
- `/?preview` shows the 3D scene without a camera (drag to rotate).
- `/?debug` outlines what the card tracker sees, and shows whether the world lock is on.
- `/?classic` switches the world lock off, to compare the scene with and without it.

## World lock

When the phone reports motion (iPhones ask the visitor once, on the "Open camera" tap), each
sighting of the card is combined with the gyroscope so the scene is held still in the room rather
than smoothed relative to the phone: it follows turns of the phone without trailing, wobbles less,
and keeps its place for a few seconds when the card leaves the picture. It follows turning only; it
cannot tell that the phone has been carried sideways while the card is out of view. Without motion
sensors the older filter is used. Tunables are under `world` in `lib/christmas-ar/config.ts`.

## Where things live

- `app/page.tsx`, `app/christmas.css`: the page and its styles
- `app/layout.tsx`, `app/globals.css`: fonts, brand colours, the button and the logo in the corner
- `components/christmas/ChristmasExperience.tsx`: screens, camera permission, error messages, credits
- `lib/christmas-ar/config.ts`: everything worth tuning, and the model paths
- `lib/christmas-ar/cardTracker.ts`: finds the card's edges and works out its position
- `lib/christmas-ar/scene.ts`: the 3D scene
- `lib/christmas-ar/engine.ts`: camera frames in, rendered scene out
- `lib/christmas-ar/worldLock.ts`, `gyro.ts`, `motionPermission.ts`: the world lock and its sensor
- `lib/christmas-ar/preview.ts`: the `?preview` view
- `public/christmas/models/`: the 3D models

## Hosting

Any Next.js host works; on Vercel, import the repository and deploy with the defaults. The QR code
on the card should point at `https://<your-domain>/`.

## Credits

The Christmas pieces and the cups are adapted from models published under CC BY 4.0, which asks for
credit; the credit line is on the opening screen.

- Stylized Christmas Pack by willowboxart: https://sketchfab.com/3d-models/ea57b1cc9a1644229d2b1aef1901ca3a
- Boba Milk Tea Set by qanitaarif0207: https://sketchfab.com/3d-models/8af92804de1a4cf0bbad13d9d7a83cc9
