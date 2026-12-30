import { nameOf } from "@/lib/detections";
import { meters } from "@/lib/research";
import type { BoundingBox, ReferenceBox, ResearchObject } from "@/types/api";

const place = (box: BoundingBox) => ({
  left: `${box.x_min * 100}%`,
  top: `${box.y_min * 100}%`,
  width: `${(box.x_max - box.x_min) * 100}%`,
  height: `${(box.y_max - box.y_min) * 100}%`,
});

/** Only objects of an event get a caption, because a caption on every box hides the picture. */
export function ReplayPicture({
  src,
  objects,
  inEvent,
  reference,
}: {
  src: string;
  objects: ResearchObject[];
  inEvent: ReadonlySet<number>;
  reference: ReferenceBox[];
}) {
  return (
    <div className="relative overflow-hidden rounded-md bg-page">
      {/* A local blob URL: next/image cannot optimize it. */}
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt="Recorded road scene" className="block h-auto w-full" />
      {objects.map((o) => {
        const marked = inEvent.has(o.track_id!);
        return (
          <div
            key={o.track_id}
            data-testid="replay-box"
            aria-hidden
            className={`pointer-events-none absolute ${marked ? "z-10 border-[3px] border-accent" : "border border-white/80 outline-1 outline-black/40"}`}
            style={place(o.box)}
          >
            {marked && (
              <span className="absolute bottom-full left-[-3px] bg-accent px-1 text-[11px] leading-4 whitespace-nowrap text-white">
                {nameOf(o.label)} #{o.track_id} {o.distance_m === null ? "distance unavailable" : meters(o.distance_m)}
              </span>
            )}
          </div>
        );
      })}
      {reference.map((r, i) => (
        <div
          key={i}
          data-testid="reference-box"
          aria-hidden
          className="pointer-events-none absolute border-2 border-dashed border-ink outline-1 outline-white/80"
          style={place(r.box)}
        >
          <span className="absolute top-full left-[-2px] bg-surface px-1 text-[11px] leading-4 whitespace-nowrap text-ink">
            reference {meters(r.distance_m)}
          </span>
        </div>
      ))}
    </div>
  );
}
