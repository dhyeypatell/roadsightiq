"use client";

import { useState } from "react";
import { colorOf, nameOf, trackOf } from "@/lib/detections";
import type { ImageSize, Prediction, TrackedPrediction } from "@/types/api";

/**
 * Draws boxes in percent of the picture, so they stay aligned at every display size.
 * The browser applies a photo's orientation tag like the API does. If the two ever disagree about
 * the picture's shape, the boxes are left out instead of being drawn in the wrong place.
 */
export function ImageOverlay({
  src,
  size,
  predictions,
  active,
}: {
  src: string;
  size: ImageSize | null;
  predictions: (Prediction | TrackedPrediction)[];
  active: Prediction | null;
}) {
  const [shown, setShown] = useState<ImageSize | null>(null);
  // Compare shapes, not sizes: previews of large videos are scaled down.
  const mismatch = Boolean(
    size && shown && Math.abs((size.width / size.height) * (shown.height / shown.width) - 1) > 0.02,
  );
  return (
    <div>
      <div className="relative overflow-hidden rounded-md bg-page">
        {/* A local blob URL: next/image cannot optimize it. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={src}
          alt="The chosen road scene"
          className="block h-auto w-full"
          onLoad={({ currentTarget: image }) =>
            setShown({ width: image.naturalWidth, height: image.naturalHeight })
          }
        />
        {!mismatch &&
          predictions.map((prediction, index) => {
            const { box, label, confidence } = prediction;
            const color = colorOf(label);
            const dimmed = active !== null && active !== prediction;
            return (
              <div
                key={index}
                data-testid="box"
                aria-hidden
                className="pointer-events-none absolute border-2"
                style={{
                  left: `${box.x_min * 100}%`,
                  top: `${box.y_min * 100}%`,
                  width: `${(box.x_max - box.x_min) * 100}%`,
                  height: `${(box.y_max - box.y_min) * 100}%`,
                  borderColor: color,
                  opacity: dimmed ? 0.2 : 1,
                  zIndex: active === prediction ? 1 : 0,
                }}
              >
                <span
                  className={`absolute left-[-2px] px-1 text-[11px] leading-4 whitespace-nowrap text-[#0b0b0b] ${box.y_min < 0.05 ? "top-0" : "bottom-full"}`}
                  style={{ background: `color-mix(in srgb, ${color} 45%, white)` }}
                >
                  {nameOf(label)}
                  {trackOf(prediction) !== null && ` #${trackOf(prediction)}`} {confidence.toFixed(2)}
                </span>
              </div>
            );
          })}
      </div>
      {mismatch && (
        <p role="alert" className="mt-2 text-sm">
          Boxes are hidden because the browser shows this picture in a different orientation than the
          one analyzed. The table is still correct.
        </p>
      )}
    </div>
  );
}
