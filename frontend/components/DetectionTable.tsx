import { colorOf, nameOf, trackOf } from "@/lib/detections";
import type { ImageSize, Prediction, TrackedPrediction } from "@/types/api";

export function DetectionTable({
  predictions,
  size,
  onActive,
}: {
  predictions: (Prediction | TrackedPrediction)[];
  size: ImageSize;
  onActive: (prediction: Prediction | null) => void;
}) {
  const pixels = (value: number, length: number) => Math.round(value * length);
  const tracked = predictions.some((p) => "track_id" in p);
  return (
    <div className="max-h-80 overflow-auto" tabIndex={0} role="region" aria-label="Detection table">
      <table className="table">
        <thead className="sticky top-0 bg-surface">
          <tr>
            <th scope="col">Class</th>
            {tracked && <th scope="col">Track ID</th>}
            <th scope="col">Confidence</th>
            <th scope="col">Position (px)</th>
            <th scope="col">Size (px)</th>
          </tr>
        </thead>
        <tbody>
          {predictions.map((p, index) => (
            <tr
              key={index}
              className="hover:bg-page"
              onMouseEnter={() => onActive(p)}
              onMouseLeave={() => onActive(null)}
            >
              <td>
                <span className="flex items-center gap-1.5">
                  <span aria-hidden className="size-2.5 rounded-sm" style={{ background: colorOf(p.label) }} />
                  {nameOf(p.label)}
                </span>
              </td>
              {tracked && <td>{trackOf(p) ?? "–"}</td>}
              <td>{p.confidence.toFixed(2)}</td>
              <td>
                {pixels(p.box.x_min, size.width)}, {pixels(p.box.y_min, size.height)}
              </td>
              <td>
                {pixels(p.box.x_max - p.box.x_min, size.width)} ×{" "}
                {pixels(p.box.y_max - p.box.y_min, size.height)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
