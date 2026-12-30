import type { ReactNode } from "react";
import { CountTimeline } from "@/components/CountTimeline";
import { nameOf } from "@/lib/detections";
import type { Evidence, SceneReport } from "@/types/api";

const time = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

function Section({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  return (
    <section className="panel space-y-3">
      <div>
        <h2 className="font-semibold">{title}</h2>
        {note && <p className="text-sm text-muted">{note}</p>}
      </div>
      {children}
    </section>
  );
}

function FrameLinks({ evidence, onOpen }: { evidence: Evidence[]; onOpen: (index: number) => void }) {
  return evidence.map((e) => (
    <button
      key={e.frame_index}
      type="button"
      className="mr-2 cursor-pointer whitespace-nowrap text-accent underline"
      aria-label={`Open the frame at ${time(e.timestamp_ms)}`}
      onClick={() => onOpen(e.frame_index)}
    >
      {time(e.timestamp_ms)}
    </button>
  ));
}

export function PostDriveReport({ report, onOpen }: { report: SceneReport; onOpen: (index: number) => void }) {
  const { coverage, composition, observations, region_changes: changes, settings } = report;
  const span = Math.max(coverage.last_ms - coverage.first_ms, 1);
  const place = (ms: number) => ((ms - coverage.first_ms) / span) * 100;
  return (
    <div className="space-y-4">
      <Section
        title="Summary"
        note={`Counted from the saved results of ${report.model_version} at confidence ${settings.report_threshold} or higher. The filters on the left do not change it.`}
      >
        <ul className="space-y-1.5 text-sm">
          {report.summary.map(({ text, evidence }) => (
            <li key={text}>
              {text} <FrameLinks evidence={evidence} onOpen={onOpen} />
            </li>
          ))}
        </ul>
      </Section>

      {composition.length > 0 && (
        <Section title="Objects over time">
          <CountTimeline report={report} onOpen={onOpen} />
          <div className="overflow-x-auto">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Class</th>
                  <th scope="col">Frames with it</th>
                  <th scope="col">Average per frame</th>
                  <th scope="col">Highest count</th>
                  <th scope="col">First at</th>
                </tr>
              </thead>
              <tbody>
                {composition.map((c) => (
                  <tr key={c.label}>
                    <th scope="row">{nameOf(c.label)}</th>
                    <td>
                      {c.frames_with_class} of {coverage.processed_frames}
                    </td>
                    <td>{c.mean_per_frame.toFixed(2)}</td>
                    <td>{c.peak_count}</td>
                    <td>
                      <FrameLinks evidence={[c.peak_evidence]} onOpen={onOpen} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>
      )}

      <Section
        title="Tracked objects"
        note="When each ID was first and last reported. It was not necessarily visible in between, and one real object can have several IDs."
      >
        {observations.length === 0 ? (
          <p className="text-sm">No track was reported. That does not mean the road was empty.</p>
        ) : (
          <div className="max-h-96 overflow-auto">
            <table className="table">
              <thead className="sticky top-0 bg-surface">
                <tr>
                  <th scope="col">Track</th>
                  <th scope="col">Observed</th>
                  <th scope="col">Time in clip</th>
                  <th scope="col">Frames</th>
                  <th scope="col">Confidence (median, range)</th>
                  <th scope="col">Part of picture</th>
                  <th scope="col">Open</th>
                </tr>
              </thead>
              <tbody>
                {observations.map((t) => (
                  <tr key={t.track_id}>
                    <th scope="row" className="whitespace-nowrap">
                      {nameOf(t.label)} #{t.track_id}
                    </th>
                    <td className="whitespace-nowrap">
                      {time(t.first_observed_ms)} – {time(t.last_observed_ms)}
                    </td>
                    <td className="min-w-28">
                      <span aria-hidden className="relative block h-2 rounded bg-[#cce3fd]">
                        <span
                          className="absolute h-2 min-w-1 rounded bg-accent"
                          style={{
                            left: `${place(t.first_observed_ms) * 0.98}%`,
                            width: `${place(t.last_observed_ms) - place(t.first_observed_ms)}%`,
                          }}
                        />
                      </span>
                    </td>
                    <td>{t.observed_frames}</td>
                    <td className="whitespace-nowrap">
                      {t.confidence_median.toFixed(2)} ({t.confidence_min.toFixed(2)}–{t.confidence_max.toFixed(2)})
                    </td>
                    <td>{t.image_regions_observed.join(", ")}</td>
                    <td className="whitespace-nowrap">
                      <FrameLinks evidence={t.evidence} onOpen={onOpen} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {changes.length > 0 && (
          <details className="text-sm">
            <summary className="cursor-pointer font-medium">
              {changes.length} changes between left, center and right of the picture
            </summary>
            <p className="my-1 text-muted">The camera moves too, so this is not the object&apos;s own direction.</p>
            <ul className="max-h-60 space-y-1 overflow-auto">
              {changes.map((c) => (
                <li key={`${c.track_id}-${c.evidence[1]?.frame_index}`}>
                  {nameOf(c.label)} #{c.track_id}: {c.from_region} to {c.to_region}{" "}
                  <FrameLinks evidence={c.evidence} onOpen={onOpen} />
                </li>
              ))}
            </ul>
          </details>
        )}
      </Section>

      <Section title="Coverage and limits">
        <ul className="list-disc space-y-1 pl-5 text-sm">
          <li>
            {coverage.processed_frames} frames analyzed
            {coverage.expected_frames !== null && ` of about ${coverage.expected_frames} expected`}, at{" "}
            {coverage.sample_fps_effective ?? "an unknown number of"} per second. Nothing between them was seen.
          </li>
          <li>
            Damaged source frames: {coverage.failed_frames}. Gaps: {coverage.gaps.length}. Frames without a
            reported object: {coverage.frames_without_detections}.
          </li>
          {[...coverage.warnings, ...report.limitations].map((text) => (
            <li key={text}>{text}</li>
          ))}
        </ul>
      </Section>
    </div>
  );
}
