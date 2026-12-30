import { colorOf, nameOf } from "@/lib/detections";

/** Predicted objects per visible class. */
export function ClassSummary({
  counts,
  live = true,
}: {
  counts: Record<string, number>;
  live?: boolean; // announce changes to screen readers; off during playback
}) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const total = entries.reduce((sum, [, count]) => sum + count, 0);
  return (
    <div>
      <p className="text-sm font-medium" role={live ? "status" : undefined}>
        {total === 1 ? "1 predicted object shown" : `${total} predicted objects shown`}
      </p>
      <ul aria-label="Predicted objects per class" className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-sm">
        {entries.map(([label, count]) => (
          <li key={label} className="flex items-center gap-1.5">
            <span aria-hidden className="size-2.5 rounded-sm" style={{ background: colorOf(label) }} />
            {nameOf(label)} {count}
          </li>
        ))}
      </ul>
    </div>
  );
}
