"use client";

import { useState } from "react";
import { colorOf, nameOf } from "@/lib/detections";
import type { SceneReport } from "@/types/api";

const WIDTH = 1000;
const HEIGHT = 40;

/** One small chart per class, all with the same time axis and the same height per object. */
export function CountTimeline({ report, onOpen }: { report: SceneReport; onOpen: (index: number) => void }) {
  const { timeline, composition, coverage } = report;
  const [index, setIndex] = useState(0);
  const chosen = timeline[index];
  if (!chosen || composition.length === 0) return null;

  const start = coverage.first_ms;
  const steps = timeline.slice(1).map((f, i) => f.timestamp_ms - (timeline[i]?.timestamp_ms ?? 0));
  const step = [...steps].sort((a, b) => a - b)[Math.floor(steps.length / 2)] ?? 200;
  const span = coverage.last_ms - start + step;
  const x = (ms: number) => ((ms - start) / span) * WIDTH;
  const highest = Math.max(...composition.map((c) => c.peak_count));
  const afterGap = new Set(coverage.gaps.map((gap) => gap.after.frame_index));

  function pick(event: React.PointerEvent<HTMLDivElement>) {
    const area = event.currentTarget.getBoundingClientRect();
    const ms = start + ((event.clientX - area.left) / area.width) * span;
    let best = 0;
    timeline.forEach((f, i) => {
      if (f.timestamp_ms <= ms) best = i;
    });
    setIndex(best);
  }

  const counts = Object.entries(chosen.counts).map(([label, n]) => `${nameOf(label)} ${n}`);
  return (
    <figure className="space-y-2">
      <figcaption className="text-sm text-muted">
        Objects reported per frame. Every row uses the same scale, up to {highest}.
        {coverage.gaps.length > 0 && " Gray areas were not analyzed, so they are unknown."}
      </figcaption>
      <div className="grid grid-cols-[6.5rem_minmax(0,1fr)] gap-x-3">
        <div aria-hidden className="space-y-2 text-sm">
          {composition.map((c) => (
            <div key={c.label} className="flex h-10 flex-col justify-end leading-tight">
              <span>{nameOf(c.label)}</span>
              <span className="text-xs text-muted">max {c.peak_count}</span>
            </div>
          ))}
        </div>
        <div
          className="relative cursor-pointer space-y-2"
          onPointerMove={pick}
          onPointerDown={pick}
          onClick={() => onOpen(chosen.frame_index)}
        >
          {composition.map((c) => (
            <svg
              key={c.label}
              aria-hidden
              viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
              preserveAspectRatio="none"
              className="block h-10 w-full border-b border-axis"
            >
              {coverage.gaps.map((gap) => (
                <rect
                  key={gap.before.frame_index}
                  data-testid="gap"
                  x={x(gap.before.timestamp_ms + step)}
                  y={0}
                  width={x(gap.after.timestamp_ms) - x(gap.before.timestamp_ms + step)}
                  height={HEIGHT}
                  fill="var(--color-axis)"
                />
              ))}
              {timeline.map((f, i) => {
                const next = timeline[i + 1];
                const ends = next && !afterGap.has(next.frame_index) ? next.timestamp_ms : f.timestamp_ms + step;
                const tall = ((f.counts[c.label] ?? 0) / highest) * HEIGHT;
                return tall === 0 ? null : (
                  <rect
                    key={f.frame_index}
                    x={x(f.timestamp_ms)}
                    y={HEIGHT - tall}
                    width={x(ends) - x(f.timestamp_ms) + 0.3}
                    height={tall}
                    fill={colorOf(c.label)}
                  />
                );
              })}
            </svg>
          ))}
          <span
            aria-hidden
            className="pointer-events-none absolute inset-y-0 w-px bg-ink"
            style={{ left: `${x(chosen.timestamp_ms + step / 2) / (WIDTH / 100)}%` }}
          />
        </div>
        <span />
        <input
          type="range"
          aria-label="Time in the chart"
          aria-valuetext={`${(chosen.timestamp_ms / 1000).toFixed(1)} s: ${counts.join(", ") || "nothing reported"}`}
          min={0}
          max={timeline.length - 1}
          value={index}
          onChange={(event) => setIndex(Number(event.target.value))}
          className="mt-1 w-full accent-accent"
        />
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
        <p data-testid="chart-reading">
          <strong>{(chosen.timestamp_ms / 1000).toFixed(1)} s:</strong> {counts.join(", ") || "nothing reported"}
        </p>
        <button type="button" className="button" onClick={() => onOpen(chosen.frame_index)}>
          Open this frame
        </button>
      </div>
    </figure>
  );
}
