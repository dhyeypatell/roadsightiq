"use client";

import { useState } from "react";
import { ClassSummary } from "@/components/ClassSummary";
import { DetectionTable } from "@/components/DetectionTable";
import { ImageOverlay } from "@/components/ImageOverlay";
import { MODEL_NAMES } from "@/components/ModelSelector";
import { countByLabel, visible, type Filters } from "@/lib/detections";
import type { DetectionResponse, Prediction } from "@/types/api";

export function ResultPanel({
  src,
  result,
  filters,
}: {
  src: string;
  result: DetectionResponse;
  filters: Filters;
}) {
  const [active, setActive] = useState<Prediction | null>(null);
  const name = MODEL_NAMES[result.model_id] ?? result.model_id;
  const shown = visible(result.predictions, filters);
  const { inference, server_total } = result.timing_ms;
  return (
    <section aria-label={name} className="panel min-w-0 space-y-3">
      <div>
        <h2 className="font-semibold">{name}</h2>
        <p className="text-sm text-muted">
          {result.model_version} · model {Math.round(inference)} ms · server total{" "}
          {Math.round(server_total)} ms · {result.image.width} × {result.image.height} px
        </p>
      </div>
      <ImageOverlay src={src} size={result.image} predictions={shown} active={active} />
      <ClassSummary counts={countByLabel(shown)} />
      {shown.length > 0 ? (
        <DetectionTable predictions={shown} size={result.image} onActive={setActive} />
      ) : (
        <p className="text-sm">
          {result.predictions.length > 0
            ? `All ${result.predictions.length} candidates are hidden by the current filters. Lower the confidence or turn classes back on.`
            : "The model returned no supported objects. That does not mean the road is clear."}
        </p>
      )}
    </section>
  );
}
