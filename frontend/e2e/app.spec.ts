import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

// Real API and real models. The first test uses the committed drawing, which has no correct answer,
// so the tests check that everything shown matches the API's reply. Accuracy is not checked here.
const DRAWING = "public/synthetic_scene.png";
const PHOTO = process.env.E2E_PHOTO ?? DRAWING; // set it to a private road photo for a fuller check

async function analyze(page: Page, button = "Analyze") {
  await page.goto("/");
  await page.getByLabel(/Choose a road photo/).setInputFiles(PHOTO);
  const reply = page.waitForResponse("**/api/v1/detections");
  await page.getByRole("button", { name: button }).click();
  return (await reply).json();
}

for (const viewport of [
  { width: 1280, height: 900 },
  { width: 390, height: 844 },
]) {
  test(`boxes line up with the picture at ${viewport.width} px`, async ({ page }) => {
    await page.setViewportSize(viewport);
    const reply = await analyze(page);
    await page.getByRole("slider").fill("0.05");
    const boxes = page.getByTestId("box");
    await expect(boxes).toHaveCount(reply.predictions.length);
    const picture = await page.getByRole("img").boundingBox();
    const sorted = [...reply.predictions].sort((a, b) => b.confidence - a.confidence);
    for (const [index, { box }] of sorted.slice(0, 20).entries()) {
      const drawn = await boxes.nth(index).boundingBox();
      expect(Math.abs(drawn!.x - (picture!.x + box.x_min * picture!.width))).toBeLessThan(1.5);
      expect(Math.abs(drawn!.y - (picture!.y + box.y_min * picture!.height))).toBeLessThan(1.5);
      // Borders give even the smallest box a size of 4 px.
      expect(Math.abs(drawn!.width - Math.max(4, (box.x_max - box.x_min) * picture!.width))).toBeLessThan(1.5);
    }
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    expect(overflow).toBeLessThanOrEqual(0);
  });
}

test("compares both models and exports what is shown", async ({ page }) => {
  await analyze(page, "Compare both models");
  await expect(page.getByRole("region", { name: /Baseline/ })).toBeVisible();
  await expect(page.getByRole("region", { name: /Fine-tuned/ })).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Shown detections" }).click();
  const saved = JSON.parse(readFileSync(await (await download).path(), "utf8"));
  const count = saved.results.flatMap((r: { predictions: unknown[] }) => r.predictions).length;
  expect(saved.selection).toBe("filtered");
  await expect(page.getByTestId("box")).toHaveCount(count);
});

test("works with the keyboard alone", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Use the synthetic test drawing" }).press("Enter");
  await expect(page.getByText("synthetic_scene.png")).toBeVisible();
  await page.getByRole("button", { name: "Analyze" }).press("Enter");
  await expect(page.getByText(/predicted objects? shown/)).toBeVisible();
  const slider = page.getByRole("slider");
  await slider.focus();
  await page.keyboard.press("ArrowRight");
  await expect(slider).toHaveValue("0.3");
});

test("evaluation page shows the saved report", async ({ page }) => {
  await page.goto("/evaluation");
  await expect(page.getByRole("heading", { name: "Accuracy by class" })).toBeVisible();
  const report = await (await page.request.get("http://localhost:8100/api/v1/evaluation")).json();
  const expected = report.finetuned.average_precision.map_50_95.toFixed(3);
  await expect(page.getByText(expected, { exact: true }).first()).toBeVisible();
  const tracking = report.tracking
    ? page.getByRole("cell", { name: report.tracking.chosen.all.idf1.toFixed(3) }).first()
    : page.getByText("Tracking has not been measured.");
  await expect(tracking).toBeVisible();
});
