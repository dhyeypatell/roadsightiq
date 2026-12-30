import type { DetectionResponse, Prediction, TrackedPrediction } from "@/types/api";

export interface Filters {
  confidence: number;
  hidden: ReadonlySet<string>; // class labels switched off
}

// Chosen on the validation images in M2; see docs/experiments.md.
export const DEFAULT_CONFIDENCE = 0.25;

// One fixed color per class. Every box also carries its name, so color is never the only cue.
const COLORS: Record<string, string> = {
  car: "#257de0",
  truck: "#f47230",
  bus: "#00b894",
  person: "#f2a600",
  bicycle: "#ee7fac",
  motorcycle: "#008a17",
  traffic_light: "#6a4ce2",
};

export const colorOf = (label: string) => COLORS[label] ?? "#666666";
export const nameOf = (label: string) => label.replaceAll("_", " ");
export const trackOf = (p: Prediction | TrackedPrediction) =>
  "track_id" in p ? p.track_id : null;
export const percent = (value: number) => `${Math.round(value * 100)}%`;

/** The one place that decides what is visible, so boxes, counts, table and export always agree. */
export function visible<T extends Prediction>(predictions: T[], filters: Filters): T[] {
  return predictions
    .filter((p) => p.confidence >= filters.confidence && !filters.hidden.has(p.label))
    .sort((a, b) => b.confidence - a.confidence);
}

export function countByLabel(predictions: Prediction[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const { label } of predictions) counts[label] = (counts[label] ?? 0) + 1;
  return counts;
}

export function buildExport(results: DetectionResponse[], filters: Filters | null, now = new Date()) {
  return {
    exported_at: now.toISOString(),
    selection: filters ? "filtered" : "all_candidates",
    filters: filters && { min_confidence: filters.confidence, hidden_classes: [...filters.hidden].sort() },
    results: results.map((result) => ({
      ...result,
      predictions: filters ? visible(result.predictions, filters) : result.predictions,
    })),
  };
}

export function downloadJson(content: unknown, name: string) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(content, null, 2)], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
