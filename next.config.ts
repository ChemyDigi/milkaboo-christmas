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
  /* the card experience is the whole site: the bare address opens it too */
  async redirects() {
    return [
      {
        source: "/",
        destination: "/christmas-campaign",
        permanent: false,
      },
    ];
  },
};

export default nextConfig;
