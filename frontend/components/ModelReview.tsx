"use client";

import { useEffect, useState } from "react";
import { ErrorMessage } from "@/components/ErrorMessage";
import { ImageOverlay } from "@/components/ImageOverlay";
import { getFrameImage, messageOf, saveReview } from "@/lib/api";
import type {
  FrameResult,
  Prediction,
  ReviewCandidate,
  ReviewRecord,
  ReviewRule,
  ReviewStatus,
  SceneReport,
  TrackedPrediction,
} from "@/types/api";

const RULES: Record<ReviewRule, string> = {
  low_confidence: "Low confidence",
  short_track: "Short track",
  broken_track: "Broken track",
  model_disagreement: "Models disagree",
};
const STATUSES: Record<ReviewStatus, string> = {
  unreviewed: "Not reviewed",
  manually_confirmed: "Prediction is right",
  manually_rejected: "Prediction is wrong",
  uncertain: "Cannot tell",
  needs_annotation: "Needs annotation",
};
/** For a broken track the question is whether the two IDs are right, not whether a box is. */
const labelOf = (status: ReviewStatus, rule: ReviewRule) => {
  if (rule === "broken_track" && status === "manually_confirmed") return "Two objects, IDs are right";
  if (rule === "broken_track" && status === "manually_rejected") return "One object with two IDs";
  return STATUSES[status];
};
const CHOICES = (Object.keys(STATUSES) as ReviewStatus[]).filter((s) => s !== "unreviewed");
const time = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

function EvidencePicture({
  jobId,
  frame,
  predictions,
}: {
  jobId: string;
  frame: FrameResult;
  predictions: (Prediction | TrackedPrediction)[];
}) {
  const [loaded, setLoaded] = useState<{ index: number; url: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const index = frame.frame_index;
  useEffect(() => {
    let url: string | null = null;
    let closed = false;
    getFrameImage(jobId, index).then(
      (blob) => {
        if (closed) return;
        url = URL.createObjectURL(blob);
        setLoaded({ index, url });
        setError(null);
      },
      (reason: unknown) => {
        if (!closed) setError(messageOf(reason));
      },
    );
    return () => {
      closed = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [jobId, index]);
  if (error) return <ErrorMessage message={error} />;
  // Boxes are shown only on the picture they belong to.
  if (loaded?.index !== index) return <p className="py-16 text-center text-sm">Loading the frame…</p>;
  return <ImageOverlay src={loaded.url} size={frame} predictions={predictions} active={null} />;
}

function ReviewForm({
  jobId,
  candidate,
  review,
  onSaved,
}: {
  jobId: string;
  candidate: ReviewCandidate;
  review: ReviewRecord;
  onSaved: (record: ReviewRecord) => void;
}) {
  const [status, setStatus] = useState(review.status);
  const [note, setNote] = useState(review.note ?? "");
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  async function save(event: React.FormEvent) {
    event.preventDefault();
    setSaving(true);
    setError(null);
    try {
      onSaved(await saveReview(jobId, candidate.candidate_id, { status, note: note || null }));
      setMessage("Saved.");
    } catch (reason) {
      setError(messageOf(reason));
    } finally {
      setSaving(false);
    }
  }

  return (
    <form onSubmit={save} className="space-y-3">
      <fieldset>
        <legend className="mb-1 text-sm font-medium">Your opinion</legend>
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm">
          {CHOICES.map((choice) => (
            <label key={choice} className="flex items-center gap-1.5">
              <input
                type="radio"
                name="status"
                className="accent-accent"
                checked={status === choice}
                onChange={() => {
                  setStatus(choice);
                  setMessage(null);
                }}
              />
              {labelOf(choice, candidate.rule)}
            </label>
          ))}
        </div>
      </fieldset>
      <label className="block text-sm font-medium">
        Private note (optional)
        <textarea
          className="mt-1 block w-full rounded-md border border-axis bg-surface p-2 font-normal"
          rows={2}
          maxLength={500}
          placeholder="Do not enter names, plates or other personal details."
          value={note}
          onChange={(event) => {
            setNote(event.target.value);
            setMessage(null);
          }}
        />
      </label>
      <div className="flex items-center gap-3">
        <button type="submit" className="button button-primary" disabled={saving || status === "unreviewed"}>
          Save review
        </button>
        <span role="status" className="text-sm">
          {message}
        </span>
      </div>
      {error && <ErrorMessage message={error} />}
    </form>
  );
}

export function ModelReview({
  report,
  frames,
  modelNames,
  onReviewed,
  onOpen,
}: {
  report: SceneReport;
  frames: FrameResult[];
  modelNames: Record<string, string>;
  onReviewed: (record: ReviewRecord) => void;
  onOpen: (index: number) => void;
}) {
  const [rule, setRule] = useState<ReviewRule | "all">("all");
  const [open, setOpen] = useState(false); // only the ones without a review
  const [selected, setSelected] = useState<string | null>(null);
  const [step, setStep] = useState(0);
  const [boxes, setBoxes] = useState("finding");

  const reviews = new Map(report.reviews.map((r) => [r.candidate_id, r]));
  const statusOf = (c: ReviewCandidate) => reviews.get(c.candidate_id)?.status ?? "unreviewed";
  const all = report.review_candidates;
  const listed = all.filter(
    (c) =>
      (rule === "all" || c.rule === rule) &&
      (!open || statusOf(c) === "unreviewed" || c.candidate_id === selected),
  );
  const candidate = listed.find((c) => c.candidate_id === selected) ?? listed[0];
  const done = all.filter((c) => statusOf(c) !== "unreviewed").length;
  const at = candidate?.evidence[Math.min(step, candidate.evidence.length - 1)];
  const frame = at && frames[at.frame_index];
  const threshold = report.settings.report_threshold;

  function shown(result: FrameResult): (Prediction | TrackedPrediction)[] {
    if (boxes === report.model_id) return result.predictions.filter((p) => p.confidence >= threshold);
    if (boxes === report.comparison_model_id)
      return (result.comparison ?? []).filter((p) => p.confidence >= threshold);
    return candidate?.predictions.filter((p) => p.frame_index === result.frame_index) ?? [];
  }

  function select(id: string) {
    setSelected(id);
    setStep(0);
  }

  const views = [
    ["finding", "This finding"],
    [report.model_id, `All from ${modelNames[report.model_id] ?? report.model_id}`],
    ...(report.comparison_model_id
      ? [[report.comparison_model_id, `All from ${modelNames[report.comparison_model_id] ?? "the other model"}`]]
      : []),
  ] as [string, string][];

  return (
    <div className="space-y-4">
      <section className="panel space-y-2 text-sm">
        <h2 className="text-base font-semibold">Moments worth checking</h2>
        <p>
          Fixed rules picked these moments because the model may be wrong. They are not confirmed errors and
          not hazards, and objects that no model reported are not listed. Your opinion is saved separately and
          changes no result.
        </p>
        <ul className="flex flex-wrap gap-x-6 gap-y-1 text-muted">
          {(Object.keys(RULES) as ReviewRule[]).map((name) => {
            const found = report.candidates_found[name];
            const listedNow = all.filter((c) => c.rule === name).length;
            return (
              <li key={name}>
                {RULES[name]}:{" "}
                {found === undefined
                  ? "not checked, only one model was run"
                  : found > listedNow
                    ? `${listedNow} of ${found} shown`
                    : found}
              </li>
            );
          })}
        </ul>
      </section>

      {all.length === 0 ? (
        <p className="panel text-sm">The rules found nothing to check. The model can still be wrong.</p>
      ) : (
        <div className="grid items-start gap-4 xl:grid-cols-[17rem_minmax(0,1fr)]">
          <section aria-label="Review list" className="panel space-y-3">
            <p className="text-sm font-medium" data-testid="review-progress">
              {done} of {all.length} reviewed
            </p>
            <label className="block text-sm">
              Reason
              <select
                className="mt-1 block w-full rounded-md border border-axis bg-surface px-2 py-1.5"
                value={rule}
                onChange={(event) => setRule(event.target.value as ReviewRule | "all")}
              >
                <option value="all">All</option>
                {(Object.keys(RULES) as ReviewRule[]).map((name) => (
                  <option key={name} value={name}>
                    {RULES[name]}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                className="accent-accent"
                checked={open}
                onChange={() => setOpen(!open)}
              />
              Only those not reviewed yet
            </label>
            <ul className="max-h-72 space-y-1 overflow-auto xl:max-h-[32rem]">
              {listed.map((c) => (
                <li key={c.candidate_id}>
                  <button
                    type="button"
                    aria-current={c === candidate}
                    onClick={() => select(c.candidate_id)}
                    className="w-full cursor-pointer rounded-md border border-line px-2 py-1.5 text-left text-sm hover:bg-page aria-[current=true]:border-accent aria-[current=true]:bg-[#edf5ff]"
                  >
                    <span className="flex justify-between gap-2">
                      <span className="font-medium">{RULES[c.rule]}</span>
                      <span className="tabular-nums">{time(c.evidence[0]?.timestamp_ms ?? 0)}</span>
                    </span>
                    <span className="text-muted">{labelOf(statusOf(c), c.rule)}</span>
                  </button>
                </li>
              ))}
            </ul>
            {listed.length === 0 && <p className="text-sm">Nothing matches this choice.</p>}
          </section>

          {candidate && frame && at && (
            <section aria-label="Selected moment" className="panel min-w-0 space-y-3">
              <p className="text-sm">
                <strong>{RULES[candidate.rule]}:</strong> {candidate.reason}
              </p>
              <EvidencePicture jobId={report.job_id} frame={frame} predictions={shown(frame)} />
              <div className="flex flex-wrap items-center gap-2 text-sm">
                {candidate.evidence.map((e, i) => (
                  <button
                    key={e.frame_index}
                    type="button"
                    aria-pressed={e === at}
                    className="button aria-pressed:border-accent aria-pressed:bg-[#edf5ff]"
                    onClick={() => setStep(i)}
                  >
                    {time(e.timestamp_ms)}
                  </button>
                ))}
                <button type="button" className="button" onClick={() => onOpen(at.frame_index)}>
                  Open in playback
                </button>
                <label className="ml-auto flex items-center gap-2">
                  Boxes
                  <select
                    className="rounded-md border border-axis bg-surface px-2 py-1.5"
                    value={boxes}
                    onChange={(event) => setBoxes(event.target.value)}
                  >
                    {views.map(([value, name]) => (
                      <option key={value} value={value}>
                        {name}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <ReviewForm
                key={candidate.candidate_id}
                jobId={report.job_id}
                candidate={candidate}
                review={reviews.get(candidate.candidate_id) ?? { candidate_id: candidate.candidate_id, status: "unreviewed", note: null, reviewed_at: null }}
                onSaved={onReviewed}
              />
            </section>
          )}
        </div>
      )}
    </div>
  );
}
