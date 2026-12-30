import type { EventCandidate, ReferenceEvent, ResearchFrame, ResearchObject } from "@/types/api";

const REASONS: Record<string, string> = {
  cut_off_by_picture: "its lower edge is outside the picture",
  above_horizon: "it does not appear to stand on the road",
  no_road_scale: "too little road was visible",
  methods_disagree: "the two methods disagree",
  too_far: "it is too far away",
};
export const reasonOf = (code: string | null) => (code ? (REASONS[code] ?? code) : "unknown");

export const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;
export const meters = (value: number) => `${value.toFixed(value < 10 ? 1 : 0)} m`;

type Span = Pick<EventCandidate | ReferenceEvent, "start" | "end">;

/** True from the first to the last frame of an event, including short interruptions. */
export const covers = (event: Span, frame: number) =>
  event.start.frame_index <= frame && frame <= event.end.frame_index;

/** Put events that overlap in time into separate rows, so that every marker can be clicked. */
export function rowsOf(events: Span[]): number[] {
  const ends: number[] = [];
  const order = events.map((_, i) => i).sort((a, b) => start(events[a]!) - start(events[b]!));
  const rows = new Array<number>(events.length).fill(0);
  for (const i of order) {
    const free = ends.findIndex((end) => end < start(events[i]!));
    const row = free < 0 ? ends.length : free;
    ends[row] = events[i]!.end.frame_index;
    rows[i] = row;
  }
  return rows;
}
const start = (event: Span) => event.start.frame_index;

/** Objects worth listing: tracked ones, nearest first, then those without a distance. */
export const listed = (frame: ResearchFrame): ResearchObject[] =>
  frame.objects
    .filter((o) => o.track_id !== null)
    .sort((a, b) => (a.distance_m ?? Infinity) - (b.distance_m ?? Infinity));
