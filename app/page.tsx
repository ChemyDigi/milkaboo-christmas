import type { Metadata } from "next";
import ChristmasExperience from "@/components/christmas/ChristmasExperience";
import "./christmas.css";

export const metadata: Metadata = {
  title: "Merry Christmas | Milka Boo",
  description: "Point your phone at your Milka Boo Christmas card and watch it come alive.",
  /* reached from the QR code on the card, not from search */
  robots: { index: false },
};

export default function ChristmasCampaignPage() {
  return (
    <main>
      <ChristmasExperience />
    </main>
  );
}
