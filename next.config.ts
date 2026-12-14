import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  experimental: {
    agentFeedback: true,
    agentUpgrade: "security",
  },
  /* lets a phone on the same Wi-Fi load the dev server (needed to test the camera pages on a real device) */
  allowedDevOrigins: ["192.168.*.*", "10.*.*.*", "172.*.*.*"],
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  /* the page used to live at /christmas-campaign inside the main website: old links still land here */
  async redirects() {
    return [
      {
        source: "/christmas-campaign",
        destination: "/",
        permanent: false,
      },
    ];
  },
};

export default nextConfig;
