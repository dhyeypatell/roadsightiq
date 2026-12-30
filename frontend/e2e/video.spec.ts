import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

// Without E2E_VIDEO the clip is synthetic: a still image that slides sideways.
let clip = process.env.E2E_VIDEO ?? "";

test.beforeAll(() => {
  if (clip) return;
  clip = "test-results/synthetic.mp4";
  const image = process.env.E2E_PHOTO ? ["--image", process.env.E2E_PHOTO] : [];
  const script = ["run", "--no-sync", "python", "-m", "scripts.make_clip", `frontend/${clip}`];
  execFileSync("uv", [...script, ...image], { cwd: ".." });
});

test("analyzes a clip, plays it and exports the same data", async ({ page }) => {
  test.setTimeout(90_000);
  await page.goto("/video");
  await page.getByLabel(/Choose a driving clip/).setInputFiles(clip);
  await page.getByRole("button", { name: "Analyze video" }).click();
  const position = page.getByTestId("position");
  await expect(position).toContainText("frame 1 of", { timeout: 60_000 });

  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export all results as JSON" }).click();
  const saved = JSON.parse(readFileSync(await (await download).path(), "utf8"));
  await page.getByLabel("Minimum confidence").fill("0.05");

  for (const index of [0, 1, Math.floor(saved.frames.length / 2)]) {
    await page.getByLabel("Position in the clip").fill(String(index));
    const frame = saved.frames[index];
    await expect(position).toHaveText(
      `${(frame.timestamp_ms / 1000).toFixed(1)} s · frame ${index + 1} of ${saved.frames.length}`,
    );
    const boxes = page.getByTestId("box");
    await expect(boxes).toHaveCount(frame.predictions.length);
    const picture = (await page.getByAltText("The chosen road scene").boundingBox())!;
    const sorted = [...frame.predictions].sort((a, b) => b.confidence - a.confidence);
    for (const [i, p] of sorted.slice(0, 10).entries()) {
      const drawn = (await boxes.nth(i).boundingBox())!;
      expect(Math.abs(drawn.x - (picture.x + p.box.x_min * picture.width))).toBeLessThan(1.5);
      if (p.track_id !== null) await expect(boxes.nth(i)).toContainText(`#${p.track_id}`);
    }
  }

  await page.getByLabel("Speed").selectOption("2");
  await page.getByLabel("Position in the clip").fill(String(saved.frames.length - 4));
  await page.getByRole("button", { name: "Play" }).click();
  await expect(position).toContainText(`frame ${saved.frames.length} of`, { timeout: 5000 });
});

test("refuses a file that only claims to be a video", async ({ page }) => {
  await page.goto("/video");
  const fake = { name: "clip.mp4", mimeType: "video/mp4", buffer: Buffer.from("not a video") };
  await page.getByLabel(/Choose a driving clip/).setInputFiles(fake);
  await page.getByRole("button", { name: "Analyze video" }).click();
  await expect(page.getByText("Upload a valid MP4 video.")).toBeVisible();
});

test("closing the tab deletes the results from the server", async ({ page, request }) => {
  await page.goto("/video");
  await page.getByLabel(/Choose a driving clip/).setInputFiles(clip);
  const reply = page.waitForResponse((r) => r.url().endsWith("/api/v1/videos"));
  await page.getByRole("button", { name: "Analyze video" }).click();
  const job = await (await reply).json();
  await expect(page.getByTestId("position")).toBeVisible({ timeout: 60_000 });
  await page.close({ runBeforeUnload: true });
  const url = `http://localhost:8100/api/v1/videos/${job.job_id}`;
  await expect.poll(async () => (await request.get(url)).status()).toBe(404);
});

test("report, review and exports agree with the saved results", async ({ page, context }) => {
  test.setTimeout(90_000);
  await page.goto("/video");
  await page.getByLabel(/Choose a driving clip/).setInputFiles(clip);
  await page.getByLabel(/Compare both models/).check();
  const reply = page.waitForResponse((r) => r.url().endsWith("/api/v1/videos"));
  await page.getByRole("button", { name: "Analyze video" }).click();
  const { job_id } = await (await reply).json();
  await expect(page.getByTestId("position")).toBeVisible({ timeout: 60_000 });
  const url = `http://localhost:8100/api/v1/videos/${job_id}`;
  const report = await (await page.request.get(`${url}/analysis`)).json();

  await page.getByRole("tab", { name: "Post-drive report" }).click();
  const first = report.composition[0];
  const seconds = (first.peak_evidence.timestamp_ms / 1000).toFixed(1);
  const row = page.getByRole("row", { name: new RegExp(`^${first.label.replace("_", " ")} `) }).first();
  await row.getByRole("button").first().click();
  await expect(page.getByTestId("position")).toContainText(
    `${seconds} s · frame ${first.peak_evidence.frame_index + 1} of`,
  );

  test.skip(report.review_candidates.length === 0, "this clip has nothing to review");
  await page.getByRole("tab", { name: "Playback" }).press("ArrowLeft"); // wraps to the last tab
  const candidate = report.review_candidates[0];
  await expect(page.getByTestId("box")).toHaveCount(
    candidate.predictions.filter((p: { frame_index: number }) => p.frame_index === candidate.evidence[0].frame_index)
      .length,
  );
  await page.getByRole("radio", { name: "Cannot tell" }).check();
  await page.getByRole("button", { name: "Save review" }).click();
  await expect(page.getByTestId("review-progress")).toContainText("1 of");

  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export reviews as JSON" }).click();
  const saved = JSON.parse(readFileSync(await (await download).path(), "utf8"));
  expect(saved.records[0].review.status).toBe("uncertain");
  expect(saved.records[0].candidate).toEqual(candidate);

  // A reviewed clip survives closing the tab, until it is deleted on purpose.
  await page.close({ runBeforeUnload: true });
  const again = await context.newPage();
  await again.goto("/video");
  await again.getByRole("button", { name: "Open it again" }).click();
  await again.getByRole("tab", { name: "Model review" }).click();
  await expect(again.getByTestId("review-progress")).toContainText("1 of");
  await again.getByRole("button", { name: "Delete this clip and its results" }).click();
  await expect.poll(async () => (await context.request.get(url)).status()).toBe(404);
});
