import type { Metadata, Viewport } from "next";
import { Lato, Tinos } from "next/font/google";
import localFont from "next/font/local";
import "./globals.css";
import Header from "@/components/Header";

const bherisi = localFont({
  src: "../public/fonts/Bherisi-Regular.ttf",
  variable: "--font-bherisi",
  display: "swap",
});

const jamoaScript = localFont({
  src: "../public/fonts/JamoaScript.ttf",
  variable: "--font-jamoa",
  display: "swap",
});

const lato = Lato({
  subsets: ["latin"],
  weight: ["300", "400", "700", "900"],
  variable: "--font-lato",
  display: "swap",
});

/* the serif of the printed Christmas card (its steps and "Let's Make Some…" lines are set in a Times) */
const tinos = Tinos({
  subsets: ["latin"],
  weight: ["400", "700"],
  style: ["normal", "italic"],
  variable: "--font-tinos",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Milka Boo",
  description: "Point your phone at your Milka Boo Christmas card and watch it come alive.",
  appleWebApp: {
    capable: true,
    title: "Milka Boo",
    statusBarStyle: "default",
  },
};

export const viewport: Viewport = {
  themeColor: "#ffffff",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${bherisi.variable} ${jamoaScript.variable} ${lato.variable} ${tinos.variable}`}>
      <body>
        <Header />
        {children}
      </body>
    </html>
  );
}
