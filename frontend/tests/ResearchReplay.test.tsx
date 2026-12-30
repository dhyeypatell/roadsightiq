import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ResearchReplay } from "@/components/ResearchReplay";
import { rowsOf } from "@/lib/research";
import type { ResearchCatalog, ResearchMoment, ResearchReport, ResearchScenario } from "@/types/api";

// Made-up values that only exercise the page. They are not results.
const moment = (frame_index: number, distance_m = 20): ResearchMoment => ({
  frame_index,
  timestamp_ms: frame_index * 200,
  distance_m,
  closing_mps: 5,
});
const box = { x_min: 0.1, y_min: 0.1, x_max: 0.2, y_max: 0.2 };
const span = { start: moment(1), end: moment(2), evidence_frames: [1, 2] };

const scenario: ResearchScenario = {
  scenario_id: "s1",
  name: "Test drive 1",
  banner: "OFFLINE SIMULATION / NOT FOR DRIVING",
  research_version: "replay-v1",
  detector: "fake",
  depth_model: "fake",
  width: 100,
  height: 200,
  frames: [0, 1, 2, 3].map((i) => ({
    frame_index: i,
    timestamp_ms: i * 200,
    objects: [
      { track_id: 8, label: "person", confidence: 0.6, box, distance_m: null, unavailable_reason: "methods_disagree" },
      { track_id: 7, label: "car", confidence: 0.9, box, distance_m: 20, unavailable_reason: null },
      { track_id: null, label: "car", confidence: 0.3, box, distance_m: 5, unavailable_reason: null },
    ],
  })),
  candidates: [
    {
      ...span,
      source_kind: "predicted_candidate",
      label: "simulated_proximity_event",
      candidate_id: "candidate-1",
      track_id: 7,
      object_class: "car",
      estimate_kind: "camera_distance_estimate",
      matched_reference_id: null,
    },
  ],
  references: [
    {
      ...span,
      start: moment(2, 33),
      end: moment(3),
      source_kind: "reference_event",
      label: "reference_event",
      reference_id: "reference-1",
      object_group: "person",
      boxes: [{ frame_index: 2, box, distance_m: 33 }],
      missed_reason: "object not tracked",
    },
  ],
  limitations: ["Not for driving."],
};

const distance = { "20-40 m": { objects: 4, coverage: 0.5, median_abs_rel: 0.11, mean_abs_error_m: 3 } };
const score = {
  candidates: 5,
  reference: 7,
  matched: 3,
  missed: 4,
  false: 2,
  precision: 0.6,
  recall: 3 / 7,
  start_error_median_s: 0.2,
  drives_without_reference: 1,
  drives_without_reference_but_with_candidates: 0,
};
const evaluation: ResearchReport = {
  split: "test",
  date: "2026-01-01",
  detector: "fake",
  depth_model: "fake",
  drives: 2,
  frames: 8,
  distance: { reported: distance, flat_road: distance, combined: distance },
  order: { relative: { pairs: 10, accuracy: 0.9 } },
  events: { reported: score, flat_road: score, combined: score },
  interval_95: { precision: [0.3, 0.9], recall: [0.2, 0.7] },
  missed_because: { "object not tracked": 4 },
  median_ms: { detection: 10, depth: 50 },
};
let catalog: ResearchCatalog;
let requests: string[];

beforeEach(() => {
  requests = [];
  catalog = {
    banner: scenario.banner,
    event_definition: "A teaching definition, not a safety threshold.",
    scenarios: [
      { scenario_id: "s1", name: "Test drive 1", frames: 4, duration_ms: 600, candidates: 1, references: 1, matched: 0 },
    ],
    evaluation,
    limitations: ["Not for driving."],
    attribution: "Argoverse 2",
  };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}) => {
      requests.push(`${init.method ?? "GET"} ${url}`);
      if (url.endsWith("/image")) return new Response(new Blob(["x"]));
      return Response.json(url.endsWith("/s1") ? scenario : catalog);
    }),
  );
  URL.createObjectURL = vi.fn(() => "blob:picture");
  URL.revokeObjectURL = vi.fn();
});
afterEach(cleanup);

const position = () => screen.getByTestId("position").textContent;
async function open() {
  render(<ResearchReplay />);
  await screen.findByTestId("position");
}

it("always shows the banner, even before anything has loaded", async () => {
  render(<ResearchReplay />);
  expect(screen.getByRole("note").textContent).toBe("OFFLINE SIMULATION / NOT FOR DRIVING");
  await screen.findByTestId("position");
  expect(screen.getByRole("note").textContent).toBe("OFFLINE SIMULATION / NOT FOR DRIVING");
});

it("offers no upload, camera or sound and only reads", async () => {
  await open();
  expect(document.querySelector("input[type=file], video, audio")).toBeNull();
  expect(requests.every((r) => r.startsWith("GET "))).toBe(true);
});

it("shows a missing distance with its reason, never as a number, and leaves out untracked objects", async () => {
  await open();
  const rows = within(screen.getByRole("region", { name: "Tracked objects" })).getAllByRole("row").slice(1);
  expect(rows.map((r) => r.textContent)).toEqual([
    "car #720 m",
    "person #8Unavailable: the two methods disagree",
  ]);
});

it("says that no candidate does not mean nothing is near", async () => {
  await open();
  screen.getByText(/does not mean that nothing is near/);
  expect(screen.queryByTestId("event-card")).toBeNull();
});

it("jumps from a marker to its frame and keeps prediction and reference apart", async () => {
  await open();
  await userEvent.click(screen.getByRole("button", { name: /^Candidate 1: car #7/ }));
  await waitFor(() => expect(position()).toBe("0.2 s · frame 2 of 4"));
  expect(screen.getByTestId("event-card").textContent).toContain("Simulated proximity event, research only");
  expect(screen.queryByTestId("reference-box")).toBeNull();

  await userEvent.click(screen.getByRole("button", { name: /^Reference 1: person/ }));
  await waitFor(() => expect(position()).toBe("0.4 s · frame 3 of 4"));
  expect(screen.getByTestId("reference-box").textContent).toBe("reference 33 m");
  screen.getByText("Reference event, not a model prediction");
  screen.getByText(/false: no reference event matches/);
  screen.getByText(/missed: object not tracked/);
});

it("hides every reference value when the reference is switched off", async () => {
  await open();
  await userEvent.click(screen.getByRole("button", { name: /^Reference 1: person/ }));
  await waitFor(() => expect(position()).toContain("frame 3"));
  await userEvent.click(screen.getByRole("checkbox", { name: "Show reference events" }));
  expect(screen.queryByTestId("reference-box")).toBeNull();
  expect(screen.queryByTestId("reference-card")).toBeNull();
  expect(screen.queryByText(/Reference 1/)).toBeNull();
  expect(screen.queryByText(/no reference event matches/)).toBeNull();
});

it("reports misses and false candidates from the saved test", async () => {
  await open();
  const result = screen.getByRole("region", { name: "Test result" });
  expect(result.textContent).toContain("The camera found 3 of 7 reference events and missed 4.");
  expect(result.textContent).toContain("Another 2 of its 5 candidates matched no reference event.");
  expect(result.textContent).toContain("95% interval 20% to 70%");
});

it("works without recordings or a test result", async () => {
  catalog = { ...catalog, scenarios: [], evaluation: null };
  render(<ResearchReplay />);
  await screen.findByText("No recording has been prepared on this computer.");
  screen.getByText("The method has not been tested yet.");
});

it("puts overlapping events into separate rows", () => {
  const event = (from: number, to: number) => ({ start: moment(from), end: moment(to) });
  expect(rowsOf([event(0, 5), event(3, 4), event(6, 7), event(4, 9)])).toEqual([0, 1, 0, 2]);
  expect(rowsOf([])).toEqual([]);
});
