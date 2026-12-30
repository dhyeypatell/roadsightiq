import type { NextConfig } from "next";

const config: NextConfig = {
  distDir: process.env.NEXT_DIST_DIR ?? ".next", // the browser tests build into their own folder
  poweredByHeader: false,
  reactStrictMode: true,
};

export default config;
