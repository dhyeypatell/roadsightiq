import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { EvaluationReport } from "@/components/EvaluationReport";
import type { EvaluationResponse, ModelReport } from "@/types/api";

// Made-up values for tests. They are not model results.
const report = (id: string, ap: number): ModelReport => ({
  model_id: id,
  model_version: `${id}-v1`,
  checkpoint_sha256: id,
  split: "holdout",
  split_sha256: "s",
  ground_truth_sha256: "g",
  date: "2026-01-02T00:00:00+00:00",
  code_revision: "c",
  hardware: "test machine",
  settings: {
    image_size: 960,
    ap_confidence_floor: 0.001,
    ap_max_detections_per_image: 100,
    operating_confidence: 0.25,
    operating_iou: 0.5,
  },
  average_precision: {
    images: 7,
    map_50_95: ap,
    map_50: ap,
    per_class: {
      car: { ap_50_95: ap, ap_50: 0.9, boxes: 5 },
      bus: { ap_50_95: null, ap_50: null, boxes: 0 },
    },
  },
  operating_point: { all: { precision: null, recall: 0.5, tp: 1, fp: 0, fn: 1 } },
  conditions: {
    weather: { foggy: { images: 1, map_50_95: null, map_50: null, note: "too few images" } },
  },
});

const data: EvaluationResponse = {
  baseline: report("baseline", 0.111),
  finetuned: report("finetuned", 0.222),
  difference: null,
  finetuned_errors: null,
  speed: [],
  tracking: null,
  limitations: ["A limitation."],
};

afterEach(cleanup);

it("shows measured values and says what was not measured", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => Response.json(data)));
  render(<EvaluationReport />);
  await screen.findByText("Accuracy by class");
  expect(screen.getAllByText("0.222").length).toBeGreaterThan(0);
  expect(screen.getAllByText("not measured")).toHaveLength(2);
  screen.getByText("too few images");
  screen.getByText("Speed has not been measured.");
  screen.getByText("A limitation.");
  expect(screen.queryByText(/Fine-tuning changed/)).toBeNull();
  await userEvent.click(screen.getByRole("button", { name: /AP@50 \(looser\)/ }));
  expect(screen.getAllByText("0.900")).toHaveLength(2);
});

it("explains a missing report", async () => {
  const body = { request_id: "1", error: { code: "no_evaluation", message: "No report yet." } };
  vi.stubGlobal("fetch", vi.fn(async () => Response.json(body, { status: 404 })));
  render(<EvaluationReport />);
  expect((await screen.findByRole("alert")).textContent).toContain("No report yet.");
});
