import { expect, test } from "@playwright/test";

const API = "http://localhost:8100/api/v1/research/scenarios";

test("replays a recording and shows exactly the saved events", async ({ page }) => {
  const catalog = await (await page.request.get(API)).json();
  test.skip(catalog.scenarios.length === 0, "run ml.evaluate_research first");
  const summary = catalog.scenarios.find((s: { matched: number }) => s.matched > 0) ?? catalog.scenarios[0];
  const saved = await (await page.request.get(`${API}/${summary.scenario_id}`)).json();

  const problems: string[] = [];
  page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
  await page.goto("/research");
  const banner = page.getByText("OFFLINE SIMULATION / NOT FOR DRIVING");
  await expect(banner).toBeVisible();
  await page.getByLabel("Recording").selectOption(summary.scenario_id);
  await expect(page.getByRole("region", { name: summary.name })).toBeVisible();

  const timeline = page.getByTestId("timeline");
  await expect(timeline.getByRole("button", { name: /^Candidate/ })).toHaveCount(saved.candidates.length);
  await expect(timeline.getByRole("button", { name: /^Reference/ })).toHaveCount(saved.references.length);

  const first = saved.candidates[0];
  await timeline.getByRole("button", { name: /^Candidate 1:/ }).press("Enter");
  await expect(page.getByTestId("position")).toContainText(`frame ${first.start.frame_index + 1} of ${saved.frames.length}`);
  const card = page.getByTestId("event-card").filter({ hasText: `#${first.track_id}.` });
  await expect(card).toContainText("research only");
  const shown = saved.frames[first.start.frame_index].objects.filter((o: { track_id: number | null }) => o.track_id !== null);
  await expect(page.getByTestId("replay-box")).toHaveCount(shown.length);

  await page.setViewportSize({ width: 390, height: 844 });
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  // The banner stays visible however far the page is scrolled.
  await page.mouse.wheel(0, 3000);
  await expect(banner).toBeInViewport();
  expect(problems).toEqual([]);
});

test("an analyzed upload never offers events or distances", async ({ page }) => {
  await page.goto("/video");
  await expect(page.getByRole("heading", { name: "Video analysis" })).toBeVisible();
  await expect(page.getByText(/proximity|closing in|event candidate/i)).toHaveCount(0);
});
