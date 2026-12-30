import { defineConfig } from "@playwright/test";

// Uses the installed Chrome and the real API with real models. It has its own ports and build folder,
// so it does not disturb an app that is already running.
const API = "http://localhost:8100";
const WEB = "http://localhost:3100";
const next = "node --env-file=next.env node_modules/next/dist/bin/next";

export default defineConfig({
  testDir: "e2e",
  workers: 1,
  use: { baseURL: WEB, channel: "chrome" },
  webServer: [
    {
      command: "uv run --no-sync uvicorn backend.app.main:app --port 8100",
      cwd: "..",
      env: { ROADSIGHTIQ_ALLOWED_ORIGINS: JSON.stringify([WEB]) },
      url: `${API}/ready`,
    },
    {
      command: `${next} build && ${next} start -H localhost -p 3100`,
      env: { NEXT_PUBLIC_API_URL: API, NEXT_DIST_DIR: ".next-e2e" },
      url: WEB,
      timeout: 120_000,
    },
  ],
});
