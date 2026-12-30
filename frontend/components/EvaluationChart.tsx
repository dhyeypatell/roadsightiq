import { nameOf } from "@/lib/detections";

export interface Row {
  label: string;
  detail: string;
  baseline: number | null;
  finetuned: number | null;
}

const SERIES = [
  { key: "baseline", name: "Baseline", color: "var(--color-baseline)" },
  { key: "finetuned", name: "Fine-tuned", color: "var(--color-finetuned)" },
] as const;

/** Paired bars from a shared zero. Each bar is labeled with its value, so none needs a tooltip. */
export function EvaluationChart({ rows, title }: { rows: Row[]; title: string }) {
  const highest = Math.max(...rows.flatMap((r) => [r.baseline ?? 0, r.finetuned ?? 0]), 0.01);
  const limit = Math.ceil(highest * 10) / 10;
  return (
    <figure>
      <figcaption className="mb-3 flex flex-wrap justify-between gap-2 text-sm">
        <span className="font-medium">{title}</span>
        <span className="flex gap-4">
          {SERIES.map((s) => (
            <span key={s.key} className="flex items-center gap-1.5">
              <span aria-hidden className="size-2.5 rounded-sm" style={{ background: s.color }} />
              {s.name}
            </span>
          ))}
        </span>
      </figcaption>
      <ul className="space-y-3">
        {rows.map((row) => (
          <li key={row.label} className="grid grid-cols-[7.5rem_1fr] items-center gap-3 text-sm">
            <span>
              {nameOf(row.label)}
              <span className="block text-xs text-muted">{row.detail}</span>
            </span>
            <span className="space-y-0.5 border-l border-axis">
              {SERIES.map((s) => {
                const value = row[s.key];
                return (
                  <span key={s.key} className="flex h-3.5 items-center gap-2">
                    <span
                      aria-hidden
                      className="h-3 rounded-r"
                      style={{ width: `${((value ?? 0) / limit) * 85}%`, background: s.color }}
                    />
                    <span className="text-xs tabular-nums">
                      <span className="sr-only">{s.name}: </span>
                      {value === null ? "not measured" : value.toFixed(3)}
                    </span>
                  </span>
                );
              })}
            </span>
          </li>
        ))}
      </ul>
    </figure>
  );
}
