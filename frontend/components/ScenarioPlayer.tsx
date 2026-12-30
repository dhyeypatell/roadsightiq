"use client";

import { useCallback, useMemo, useState } from "react";
import { ErrorMessage } from "@/components/ErrorMessage";
import { PlayerControls } from "@/components/PlayerControls";
import { ReplayPicture } from "@/components/ReplayPicture";
import { ReplayTimeline } from "@/components/ReplayTimeline";
import { getScenarioImage } from "@/lib/api";
import { nameOf } from "@/lib/detections";
import { covers, listed, meters, reasonOf, seconds } from "@/lib/research";
import { useFramePlayer } from "@/lib/useFramePlayer";
import type { ResearchScenario } from "@/types/api";

const GROUPS: Record<string, string> = { vehicle: "vehicle", person: "person", two_wheeler: "two-wheeler" };

export function ScenarioPlayer({ scenario }: { scenario: ResearchScenario }) {
  const { frames, candidates, references, scenario_id: id } = scenario;
  const times = useMemo(() => frames.map((f) => f.timestamp_ms), [frames]);
  const getImage = useCallback((index: number) => getScenarioImage(id, index), [id]);
  const player = useFramePlayer(times, getImage);
  const [withReference, setWithReference] = useState(true);
  const { shown, error } = player;
  const frame = shown && frames[shown.index];

  if (error && !shown) return <ErrorMessage message={error} onRetry={player.retry} />;
  if (!shown || !frame) return <p role="status">Loading the first frame…</p>;

  const objects = listed(frame);
  const active = candidates.filter((c) => covers(c, shown.index));
  const happening = references.filter((r) => covers(r, shown.index));
  const position = seconds(frame.timestamp_ms);
  const outcome = (i: number) => {
    const match = references.find((r) => r.reference_id === candidates[i]!.matched_reference_id);
    if (!match) return "false: no reference event matches";
    const late = (candidates[i]!.start.timestamp_ms - match.start.timestamp_ms) / 1000;
    if (Math.abs(late) < 0.05) return "matches a reference event";
    return `matches a reference event, started ${Math.abs(late).toFixed(1)} s ${late > 0 ? "later" : "earlier"}`;
  };
  const nameCandidate = (i: number) => `Candidate ${i + 1}: ${nameOf(candidates[i]!.object_class)} #${candidates[i]!.track_id}`;
  const nameReference = (i: number) => `Reference ${i + 1}: ${GROUPS[references[i]!.object_group] ?? references[i]!.object_group}`;

  return (
    <section aria-label={scenario.name} className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-[minmax(0,26rem)_minmax(0,1fr)]">
        <div className="panel min-w-0 space-y-3">
          <ReplayPicture
            src={shown.url}
            objects={objects}
            inEvent={new Set(active.map((c) => c.track_id))}
            reference={
              withReference ? happening.flatMap((r) => r.boxes.filter((b) => b.frame_index === shown.index)) : []
            }
          />
          <PlayerControls player={player} position={position} />
        </div>
        <div className="min-w-0 space-y-4">
          <section aria-label="Event candidates in this frame" className="panel space-y-2">
            <h2 className="font-semibold">Camera estimate at {position}</h2>
            {active.length === 0 ? (
              <p className="text-sm">
                No event candidate in this frame. That does not mean that nothing is near.
              </p>
            ) : (
              active.map((c) => (
                <div key={c.candidate_id} data-testid="event-card" className="border-l-4 border-accent pl-3 text-sm">
                  <p className="font-medium">Simulated proximity event, research only</p>
                  <p>
                    {nameOf(c.object_class)} #{c.track_id}. At {seconds(c.start.timestamp_ms)} it was estimated{" "}
                    {meters(c.start.distance_m)} away, with the distance shrinking by{" "}
                    {c.start.closing_mps.toFixed(1)} m each second.
                  </p>
                  <p className="text-muted">
                    Based on {c.evidence_frames.length} frames up to {seconds(c.end.timestamp_ms)}. It may be wrong.
                  </p>
                </div>
              ))
            )}
          </section>
          {withReference && (
            <section aria-label="Reference in this frame" className="rounded-lg border-2 border-dashed border-axis p-4 text-sm">
              <h2 className="text-base font-semibold">Reference event, not a model prediction</h2>
              {happening.length === 0 ? (
                <p>The labels contain no event in this frame.</p>
              ) : (
                happening.map((r) => (
                  <p key={r.reference_id} data-testid="reference-card">
                    {nameReference(references.indexOf(r))}. At {seconds(r.start.timestamp_ms)} it was{" "}
                    {meters(r.start.distance_m)} away, and the distance shrank by {r.start.closing_mps.toFixed(1)} m
                    each second.
                  </p>
                ))
              )}
            </section>
          )}
          <section aria-label="Tracked objects" className="panel">
            <div className="max-h-72 overflow-auto">
              <table className="table">
                <caption className="pb-1 text-left text-sm font-medium">Tracked objects, nearest first</caption>
                <thead>
                  <tr>
                    <th scope="col">Object</th>
                    <th scope="col">Estimated distance</th>
                  </tr>
                </thead>
                <tbody>
                  {objects.map((o) => (
                    <tr key={o.track_id}>
                      <th scope="row">
                        {nameOf(o.label)} #{o.track_id}
                      </th>
                      <td>
                        {o.distance_m === null ? (
                          <span className="text-muted">Unavailable: {reasonOf(o.unavailable_reason)}</span>
                        ) : (
                          meters(o.distance_m)
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {objects.length === 0 && <p className="pt-2 text-sm">No tracked object in this frame.</p>}
            </div>
          </section>
        </div>
      </div>
      <section aria-label="Event timeline" className="panel space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-semibold">Events over time</h2>
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              className="size-4 accent-accent"
              checked={withReference}
              onChange={(event) => setWithReference(event.target.checked)}
            />
            Show reference events
          </label>
        </div>
        <ReplayTimeline
          candidates={candidates}
          references={withReference ? references : null}
          total={frames.length}
          index={shown.index}
          nameCandidate={nameCandidate}
          nameReference={nameReference}
          onOpen={player.step}
        />
        {withReference && candidates.length + references.length > 0 && (
          <ul className="space-y-1 text-sm" aria-label="Comparison">
            {candidates.map((c, i) => (
              <li key={c.candidate_id}>
                <button type="button" className="cursor-pointer text-accent underline" onClick={() => player.step(c.start.frame_index)}>
                  {seconds(c.start.timestamp_ms)}
                </button>{" "}
                {nameCandidate(i)}, {outcome(i)}
              </li>
            ))}
            {references.map((r, i) =>
              r.missed_reason === null ? null : (
                <li key={r.reference_id}>
                  <button type="button" className="cursor-pointer text-accent underline" onClick={() => player.step(r.start.frame_index)}>
                    {seconds(r.start.timestamp_ms)}
                  </button>{" "}
                  {nameReference(i)}, missed: {r.missed_reason}
                </li>
              ),
            )}
          </ul>
        )}
      </section>
    </section>
  );
}
