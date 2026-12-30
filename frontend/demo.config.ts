import { defineConfig, type PlaywrightTestConfig } from "@playwright/test";
import base from "./playwright.config";

// Records the portfolio demo with the real app: DEMO_CLIP=<clip.mp4> npm run demo
// Only the published baseline model and permitted pictures may appear, so the private weights and the
// Argoverse 2 recordings are hidden from this server. The saved test results stay visible.
type Server = Extract<PlaywrightTestConfig["webServer"], unknown[]>[number];
const [api, web] = base.webServer as Server[];
if (!api || !web) throw new Error("playwright.config.ts must define the API and the web server");
const hidden = { ROADSIGHTIQ_FINETUNED_RUN: "private", ROADSIGHTIQ_RESEARCH_DIR: "not-shown" };
const size = { width: 1280, height: 800 };

export default defineConfig({
  ...base,
  testDir: "demo",
  outputDir: "test-results/demo",
  timeout: 180_000,
  use: { ...base.use, viewport: size, video: { mode: "on", size } },
  webServer: [{ ...api, env: { ...api.env, ...hidden } }, web],
});
