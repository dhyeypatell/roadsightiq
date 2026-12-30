import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { CountTimeline } from "@/components/CountTimeline";
import { VideoAnalysis } from "@/components/VideoAnalysis";
import type { VideoJob } from "@/types/api";
import { catalog, frames, job, report } from "./fixtures";

let requests: string[];
let statuses: VideoJob[]; // what the API reports, one after another
let picture: (index: number) => Promise<Response>;
let created: () => Response | Promise<Response>;

beforeEach(() => {
  requests = [];
  localStorage.clear();
  statuses = [job()];
  created = () => Response.json(job({ state: "queued", processed_frames: 0, summary: null }), { status: 202 });
  picture = (index) => Promise.resolve(new Response(new Blob([String(index)])));
  let urls = 0;
  URL.createObjectURL = vi.fn(() => `blob:${urls++}`);
  URL.revokeObjectURL = vi.fn();
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const path = url.replace(/^.*\/api\/v1/, "");
      requests.push(`${init.method ?? "GET"} ${path}`);
      if (path === "/models") return Response.json(catalog());
      if (path === "/videos") return created();
      if (init.method === "DELETE") return new Response(null, { status: 204 });
      if (path.endsWith("/cancel")) return Response.json(job({ state: "canceling", summary: null }));
      if (path.endsWith("/analysis")) return Response.json(report);
      if (init.method === "PATCH") {
        const update = JSON.parse(String(init.body));
        const candidate_id = path.split("/").at(-1);
        return Response.json({ candidate_id, ...update, reviewed_at: "2026-01-01T00:00:00Z" });
      }
      const image = path.match(/frames\/(\d+)\/image/);
      if (image) return picture(Number(image[1]));
      const page = path.match(/offset=(\d+)/);
      if (page) {
        const offset = Number(page[1]);
        // Two frames per page, to check that all pages are read.
        return Response.json({ job_id: "job1", offset, limit: 2, total: 3, frames: frames.slice(offset, offset + 2) });
      }
      return Response.json(statuses.length > 1 ? statuses.shift() : statuses[0]);
    }),
  );
});
afterEach(cleanup);

const click = (name: string) => userEvent.click(screen.getByRole("button", { name }));

async function start() {
  const view = render(<VideoAnalysis />);
  await screen.findByText("Fine-tuned on road scenes");
  const file = new File(["x"], "drive.mp4", { type: "video/mp4" });
  await userEvent.upload(screen.getByLabelText(/Choose a driving clip/), file);
  await click("Analyze video");
  return view;
}
const position = () => screen.getByTestId("position").textContent;

it("shows real progress, then steps through frames with their own boxes", async () => {
  statuses = [job({ state: "running", processed_frames: 1, summary: null }), job()];
  await start();
  await screen.findByText("1 of about 3 frames analyzed", undefined, { timeout: 2000 });
  await screen.findByTestId("position", undefined, { timeout: 2000 });
  expect(position()).toBe("0.0 s · frame 1 of 3");
  expect(screen.getByTestId("box").textContent).toContain("#10");
  screen.getByText("Track IDs observed");
  await click("Next");
  await waitFor(() => expect(position()).toBe("0.2 s · frame 2 of 3"));
  expect(screen.getByTestId("box").textContent).toContain("#11");
  fireEvent.change(screen.getByLabelText("Position in the clip"), { target: { value: "2" } });
  await waitFor(() => expect(position()).toBe("0.4 s · frame 3 of 3"));
  expect(screen.getByTestId("box").textContent).toContain("#12");
  expect(screen.getByRole("button", { name: "Next" })).toHaveProperty("disabled", true);
});

it("changes picture and boxes together, only when the picture has loaded", async () => {
  let finish: () => void = () => {};
  picture = (index) =>
    index === 1
      ? new Promise((resolve) => (finish = () => resolve(new Response(new Blob(["1"])))))
      : Promise.resolve(new Response(new Blob([String(index)])));
  await start();
  await screen.findByTestId("position", undefined, { timeout: 2000 });
  const before = screen.getByRole("img").getAttribute("src");
  await click("Next");
  expect(screen.getByTestId("box").textContent).toContain("#10");
  expect(screen.getByRole("img").getAttribute("src")).toBe(before);
  finish();
  await waitFor(() => expect(screen.getByTestId("box").textContent).toContain("#11"));
  expect(screen.getByRole("img").getAttribute("src")).not.toBe(before);
});

it("plays to the end and stops", async () => {
  await start();
  await screen.findByTestId("position", undefined, { timeout: 2000 });
  await click("Play");
  screen.getByRole("button", { name: "Pause" });
  await waitFor(() => expect(position()).toContain("frame 3 of 3"), { timeout: 2000 });
  screen.getByRole("button", { name: "Play" });
});

it("filters only what is shown, not the clip totals", async () => {
  await start();
  await screen.findByTestId("position", undefined, { timeout: 2000 });
  await userEvent.click(screen.getByRole("checkbox", { name: "car" }));
  expect(screen.queryByTestId("box")).toBeNull();
  screen.getByText(/does not mean the road is clear/);
  screen.getByText("IDs by class: car 2");
});

it("can cancel and keeps no results", async () => {
  statuses = [job({ state: "running", summary: null })];
  await start();
  await screen.findByText("Analyzing the video…", undefined, { timeout: 2000 });
  statuses = [job({ state: "canceled", processed_frames: 2, summary: null })];
  await click("Cancel");
  await screen.findByText(/Canceled after 2 frames/, undefined, { timeout: 2000 });
  expect(requests).toContain("POST /videos/job1/cancel");
  expect(screen.queryByTestId("position")).toBeNull();
});

it("shows why a clip failed or was refused", async () => {
  const error = { code: "timeout", message: "Processing took too long." };
  statuses = [job({ state: "failed", error, summary: null })];
  await start();
  await screen.findByText(/Processing took too long/, undefined, { timeout: 2000 });
  created = () =>
    Response.json({ request_id: "1", error: { code: "too_long", message: "At most 30 seconds." } }, { status: 413 });
  await click("Try again");
  await screen.findByText(/At most 30 seconds/);
});

it("shows incomplete data and an unknown length honestly", async () => {
  statuses = [
    job({ state: "running", expected_frames: null, summary: null }),
    job({ failed_frames: 4, warnings: ["4 damaged source frames were skipped."] }),
  ];
  await start();
  const bar = await screen.findByRole("progressbar", undefined, { timeout: 2000 });
  await screen.findByText("3 frames analyzed", undefined, { timeout: 2000 });
  expect(bar.hasAttribute("value")).toBe(false);
  await screen.findByText(/4 damaged source frames were skipped/, undefined, { timeout: 2000 });
});

it("deletes the clip from the server when leaving the page", async () => {
  const view = await start();
  await screen.findByTestId("position", undefined, { timeout: 2000 });
  view.unmount();
  await waitFor(() => expect(requests).toContain("DELETE /videos/job1"));
  await waitFor(() => expect(URL.revokeObjectURL).toHaveBeenCalledTimes(3));
});

it("discards a clip whose upload ends after leaving the page", async () => {
  const queued = created();
  let finish = () => {};
  created = () => new Promise((resolve) => (finish = () => resolve(queued)));
  const view = await start();
  view.unmount();
  finish();
  await waitFor(() => expect(requests).toContain("POST /videos/job1/cancel"));
});

const tab = (name: string) => userEvent.click(screen.getByRole("tab", { name }));

it("opens the exact frame that a report item refers to", async () => {
  await start();
  await screen.findByTestId("position", undefined, { timeout: 2000 });
  await tab("Post-drive report");
  screen.getByText(/Car: highest count 1/);
  await userEvent.click(screen.getAllByRole("button", { name: "Open the frame at 0.4 s" })[0]!);
  await waitFor(() => expect(position()).toBe("0.4 s · frame 3 of 3"));
  expect(screen.getByTestId("box").textContent).toContain("#12");
});

it("marks parts that were not analyzed", async () => {
  const [before, after] = [report.timeline[0]!, report.timeline[1]!];
  const gap = { before, after: { ...after, timestamp_ms: 1400 } };
  const view = render(
    <CountTimeline report={{ ...report, coverage: { ...report.coverage, gaps: [gap] } }} onOpen={() => {}} />,
  );
  expect(view.getAllByTestId("gap")).toHaveLength(1);
  view.getByText(/Gray areas were not analyzed/);
});

it("keeps the report the same when the display filters change", async () => {
  await start();
  await screen.findByTestId("position", undefined, { timeout: 2000 });
  await tab("Post-drive report");
  const before = screen.getByRole("tabpanel").textContent;
  await userEvent.click(screen.getByRole("checkbox", { name: "car" }));
  expect(screen.getByRole("tabpanel").textContent).toBe(before);
});

it("saves a review and then keeps the clip on the server", async () => {
  const view = await start();
  await screen.findByTestId("position", undefined, { timeout: 2000 });
  await tab("Model review");
  screen.getByText("0 of 2 reviewed");
  screen.getByText(/not checked, only one model was run/);
  expect((await screen.findByTestId("box")).textContent).toContain("#11");
  expect(screen.getByRole("button", { name: "Save review" })).toHaveProperty("disabled", true);
  await userEvent.click(screen.getByRole("radio", { name: "Prediction is wrong" }));
  await userEvent.type(screen.getByLabelText(/Private note/), "a shadow");
  await click("Save review");
  await screen.findByText("1 of 2 reviewed");
  expect(requests).toContain("PATCH /videos/job1/review/short_track-f1");
  view.unmount();
  expect(requests.filter((r) => r.startsWith("DELETE"))).toEqual([]);

  render(<VideoAnalysis />);
  await userEvent.click(await screen.findByRole("button", { name: "Open it again" }));
  await screen.findByTestId("position", undefined, { timeout: 2000 });
  await click("Delete this clip and its results");
  await waitFor(() => expect(requests).toContain("DELETE /videos/job1"));
  expect(localStorage.getItem("roadsightiq-reviewed-jobs")).toBe("[]");
});
