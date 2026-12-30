import { colorOf, nameOf, type Filters } from "@/lib/detections";
import type { ClassInfo } from "@/types/api";

export function FilterControls({
  classes,
  filters,
  onChange,
}: {
  classes: ClassInfo[];
  filters: Filters;
  onChange: (filters: Filters) => void;
}) {
  function toggle(label: string) {
    const hidden = new Set(filters.hidden);
    if (!hidden.delete(label)) hidden.add(label);
    onChange({ ...filters, hidden });
  }

  return (
    <>
      <div>
        <label htmlFor="confidence" className="flex justify-between text-sm font-medium">
          Minimum confidence <output htmlFor="confidence">{filters.confidence.toFixed(2)}</output>
        </label>
        <input
          id="confidence"
          type="range"
          min={0.05}
          max={0.95}
          step={0.05}
          value={filters.confidence}
          onChange={(event) => onChange({ ...filters, confidence: Number(event.target.value) })}
          className="w-full accent-accent"
        />
        <p className="text-xs text-muted">A model score, not the chance of being right.</p>
      </div>
      <fieldset>
        <legend className="mb-1 text-sm font-medium">Classes shown</legend>
        {classes.map(({ label }) => (
          <label key={label} className="flex items-center gap-2 py-0.5 text-sm">
            <input
              type="checkbox"
              className="accent-accent"
              checked={!filters.hidden.has(label)}
              onChange={() => toggle(label)}
            />
            <span aria-hidden className="size-2.5 rounded-sm" style={{ background: colorOf(label) }} />
            {nameOf(label)}
          </label>
        ))}
      </fieldset>
    </>
  );
}
