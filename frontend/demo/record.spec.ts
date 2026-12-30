import { expect, test, type Page } from "@playwright/test";

const CLIP = process.env.DEMO_CLIP ?? "";

/** Show a caption at the bottom and leave time to read it. It is added by this script, not by the app. */
async function say(page: Page, text: string, seconds: number) {
  await page.evaluate((words) => {
    const id = "demo-caption";
    const bar = document.getElementById(id) ?? document.body.appendChild(document.createElement("div"));
    bar.id = id;
    bar.textContent = words;
    bar.style.cssText =
      "position:fixed;left:0;right:0;bottom:0;z-index:99;padding:14px 24px;background:#111827;color:#fff;" +
      "font:600 19px system-ui;text-align:center;pointer-events:none";
  }, text);
  await page.waitForTimeout(seconds * 1000);
}

const showHeading = (page: Page, name: string | RegExp) =>
  page
    .getByRole("heading", { name })
    .first()
    .evaluate((heading) => {
      const top = heading.getBoundingClientRect().top + window.scrollY - 90;
      window.scrollTo({ top, behavior: "smooth" });
    });

test("demo", async ({ page }) => {
  test.skip(!CLIP, "set DEMO_CLIP to a clip that may be published");

  await page.goto("/video");
  await say(page, "RoadSightIQ: offline analysis of recorded drives. A research prototype, not a safety system.", 5);
  await page.getByLabel(/Choose a driving clip/).setInputFiles(CLIP);
  await say(page, "Choose a short recorded clip. Everything runs on this computer.", 3.5);
  await page.getByRole("button", { name: "Analyze video" }).click();
  await expect(page.getByTestId("position")).toBeVisible({ timeout: 60_000 });
  await page.getByRole("button", { name: "Play" }).click();
  await page
    .getByAltText("The chosen road scene")
    .evaluate((image) => window.scrollBy(0, image.getBoundingClientRect().top - 24));
  await say(page, "YOLO26n finds road objects, and ByteTrack gives each one an ID (public baseline model shown).", 11);

  await page.getByRole("tab", { name: "Post-drive report" }).click();
  await say(page, "The report describes what the model output, not what was really on the road.", 5.5);
  await page.getByRole("button", { name: /^Open the frame at/ }).nth(1).click();
  await say(page, "Each finding links to a frame it came from.", 4.5);

  await page.getByRole("tab", { name: "Model review" }).click();
  await say(page, "Uncertain moments are listed for a person to check. Reviews never change the predictions.", 7);

  await page.goto("/evaluation");
  await say(page, "Tested once on 500 held-out images: fine-tuning raised mAP@50:95 from 0.176 to 0.246.", 7);
  await showHeading(page, "Accuracy by class");
  await say(page, "Results per class show the weak spots too, such as bicycles and motorcycles.", 6);

  await page.goto("/research");
  await say(page, "Research replay: can one camera judge distances? Tested on 24 recorded drives (pictures not shown: license).", 6);
  await showHeading(page, "How well did it work?");
  await say(page, "It found 8 of 14 'closing in' events and reported 7 false ones: not reliable enough to use.", 8);
  await showHeading(page, "Limits");
  await say(page, "The limits are part of the result. Code: AGPL-3.0. Clip: CC0, by Fernost on Wikimedia Commons, blurred.", 7);
});
