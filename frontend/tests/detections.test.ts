import { expect, it } from "vitest";
import { buildExport, countByLabel, visible } from "@/lib/detections";
import { predictions, result } from "./fixtures";

const none = new Set<string>();

it("keeps scores at or above the threshold, highest first", () => {
  const shown = visible(predictions, { confidence: 0.25, hidden: none });
  expect(shown.map((p) => p.confidence)).toEqual([0.9, 0.4, 0.25]);
});

it("applies the class filter and leaves the input unchanged", () => {
  const before = structuredClone(predictions);
  const shown = visible(predictions, { confidence: 0.05, hidden: new Set(["car"]) });
  expect(countByLabel(shown)).toEqual({ person: 1, traffic_light: 1 });
  expect(predictions).toEqual(before);
});

it("exports either every candidate or exactly what is shown", () => {
  const filters = { confidence: 0.3, hidden: new Set(["person"]) };
  const all = buildExport([result()], null);
  expect(all.selection).toBe("all_candidates");
  expect(all.results[0]?.predictions).toHaveLength(4);
  const filtered = buildExport([result()], filters);
  expect(filtered.filters).toEqual({ min_confidence: 0.3, hidden_classes: ["person"] });
  expect(filtered.results[0]?.predictions).toEqual(visible(predictions, filters));
});
