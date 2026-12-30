"use client";

import { useCallback, useMemo, useState } from "react";
import { ClassSummary } from "@/components/ClassSummary";
import { DetectionTable } from "@/components/DetectionTable";
import { ErrorMessage } from "@/components/ErrorMessage";
import { ImageOverlay } from "@/components/ImageOverlay";
import { PlayerControls } from "@/components/PlayerControls";
import { getFrameImage } from "@/lib/api";
import { countByLabel, visible, type Filters } from "@/lib/detections";
import { useFramePlayer } from "@/lib/useFramePlayer";
import type { FrameResult, Prediction } from "@/types/api";

const seconds = (frame: FrameResult) => `${(frame.timestamp_ms / 1000).toFixed(1)} s`;

export function VideoAnalysisPlayer({
  jobId,
  frames,
  filters,
  start = 0,
}: {
  jobId: string;
  frames: FrameResult[];
  filters: Filters;
  start?: number; // frame to open first
}) {
  const times = useMemo(() => frames.map((frame) => frame.timestamp_ms), [frames]);
  const getImage = useCallback((index: number) => getFrameImage(jobId, index), [jobId]);
  const player = useFramePlayer(times, getImage, start);
  const [active, setActive] = useState<Prediction | null>(null);
  const { shown, error, running } = player;
  const frame = shown && frames[shown.index];

  if (error && !shown) return <ErrorMessage message={error} onRetry={player.retry} />;
  if (!shown || !frame) return <p role="status">Loading the first frame…</p>;

  const predictions = visible(frame.predictions, filters);
  // A box of an earlier frame must not dim the ones shown now.
  const highlighted = predictions.find((p) => p === active) ?? null;
  return (
    <section aria-label="Analyzed frames" className="panel min-w-0 space-y-3">
      <ImageOverlay src={shown.url} size={frame} predictions={predictions} active={highlighted} />
      <PlayerControls player={player} position={seconds(frame)} />
      <ClassSummary counts={countByLabel(predictions)} live={!running} />
      {predictions.length > 0 ? (
        <DetectionTable predictions={predictions} size={frame} onActive={setActive} />
      ) : (
        <p className="text-sm">
          No predictions to show in this frame. That does not mean the road is clear.
        </p>
      )}
    </section>
  );
}
