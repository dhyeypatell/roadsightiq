import { rowsOf, seconds } from "@/lib/research";
import type { EventCandidate, ReferenceEvent } from "@/types/api";

const ROW = 26; // pixels

function Lane({
  title,
  note,
  events,
  total,
  describe,
  className,
  onOpen,
}: {
  title: string;
  note: string;
  events: (EventCandidate | ReferenceEvent)[];
  total: number;
  describe: (index: number) => string;
  className: string;
  onOpen: (frame: number) => void;
}) {
  const rows = rowsOf(events);
  return (
    <div>
      <p className="text-sm">
        <span className="font-medium">{title}</span> <span className="text-muted">{note}</span>
      </p>
      <div
        className="relative mt-1 border-b border-axis bg-page"
        style={{ height: Math.max(1, ...rows.map((r) => r + 1)) * ROW }}
      >
        {events.map((event, i) => {
          const [from, to] = [event.start.frame_index, event.end.frame_index + 1];
          return (
            <button
              key={i}
              type="button"
              aria-label={`${describe(i)}, ${seconds(event.start.timestamp_ms)} to ${seconds(event.end.timestamp_ms)}. Open its first frame`}
              title={describe(i)}
              onClick={() => onOpen(event.start.frame_index)}
              className={`absolute h-[22px] min-w-3 cursor-pointer rounded border-2 ${className}`}
              style={{
                left: `${(from / total) * 100}%`,
                width: `${((to - from) / total) * 100}%`,
                top: rows[i]! * ROW + 2,
              }}
            />
          );
        })}
      </div>
    </div>
  );
}

export function ReplayTimeline({
  candidates,
  references,
  total,
  index,
  nameCandidate,
  nameReference,
  onOpen,
}: {
  candidates: EventCandidate[];
  references: ReferenceEvent[] | null; // null hides them
  total: number;
  index: number;
  nameCandidate: (i: number) => string;
  nameReference: (i: number) => string;
  onOpen: (frame: number) => void;
}) {
  return (
    <div className="relative space-y-3" data-testid="timeline">
      <Lane
        title="Simulated event candidates"
        note={candidates.length ? "from the camera estimates" : "none in this recording"}
        events={candidates}
        total={total}
        describe={nameCandidate}
        className="border-accent bg-[#cce3fd]"
        onOpen={onOpen}
      />
      {references && (
        <Lane
          title="Reference events"
          note={references.length ? "from the labels, not a model prediction" : "none in this recording"}
          events={references}
          total={total}
          describe={nameReference}
          className="border-dashed border-ink bg-surface"
          onOpen={onOpen}
        />
      )}
      <span
        aria-hidden
        className="pointer-events-none absolute inset-y-0 w-px bg-ink"
        style={{ left: `${((index + 0.5) / total) * 100}%` }}
      />
    </div>
  );
}
