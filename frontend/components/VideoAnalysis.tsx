"use client";

import { useEffect, useRef, useState } from "react";
import { ErrorMessage } from "@/components/ErrorMessage";
import { FilterControls } from "@/components/FilterControls";
import { JobProgress } from "@/components/JobProgress";
import { ModelReview } from "@/components/ModelReview";
import { MODEL_NAMES, ModelSelector } from "@/components/ModelSelector";
import { PostDriveReport } from "@/components/PostDriveReport";
import { UploadPanel } from "@/components/UploadPanel";
import { VideoAnalysisPlayer } from "@/components/VideoAnalysisPlayer";
import {
  ApiError,
  cancelVideo,
  createVideo,
  deleteVideo,
  discardVideo,
  getAllFrames,
  getReport,
  getReviewExport,
  getVideo,
  getVideoExport,
  messageOf,
} from "@/lib/api";
import { DEFAULT_CONFIDENCE, downloadJson, nameOf, type Filters } from "@/lib/detections";
import { forgetJob, isReviewed, rememberJob, reviewedJobs } from "@/lib/reviewed";
import { useModels } from "@/lib/useModels";
import type { FrameResult, ReviewRecord, SceneReport, VideoJob } from "@/types/api";

const POLL_MS = 500;
const clock = (date: string | null) =>
  date ? new Date(date).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "it expires";
const TABS = { playback: "Playback", report: "Post-drive report", review: "Model review" };
type Tab = keyof typeof TABS;
const isActive = (job: VideoJob | null) =>
  job !== null && ["queued", "running", "canceling"].includes(job.state);

function Overview({ job }: { job: VideoJob }) {
  const facts: [string, string][] = [
    ["Track IDs observed", String(job.summary?.unique_observed_track_ids ?? 0)],
    ["Frames analyzed", `${job.processed_frames} at ${job.sample_fps_effective ?? "–"} per second`],
    ["Damaged source frames", String(job.failed_frames)],
    ["Processing time", `${((job.processing_ms ?? 0) / 1000).toFixed(1)} s`],
  ];
  const classes = Object.entries(job.summary?.track_ids_by_class ?? {});
  return (
    <section aria-label="Clip summary" className="panel space-y-3">
      <dl className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {facts.map(([term, value]) => (
          <div key={term}>
            <dt className="text-sm text-muted">{term}</dt>
            <dd className="font-semibold">{value}</dd>
          </div>
        ))}
      </dl>
      {classes.length > 0 && (
        <p className="text-sm">
          IDs by class: {classes.map(([label, count]) => `${nameOf(label)} ${count}`).join(", ")}
        </p>
      )}
      <p className="text-sm text-muted">
        These totals ignore the filters. An ID can be lost and given again as a new one, so they do not
        count real objects.
      </p>
      {job.warnings.map((warning) => (
        <p key={warning} role="note" className="rounded-md bg-[#fff6df] p-2 text-sm">
          <strong>Note:</strong> {warning}
        </p>
      ))}
    </section>
  );
}

export function VideoAnalysis() {
  const { catalog, error: catalogError, model, setModel, retry } = useModels();
  const [file, setFile] = useState<File | null>(null);
  const [fps, setFps] = useState(5);
  const [sending, setSending] = useState(false);
  const [job, setJob] = useState<VideoJob | null>(null);
  const [frames, setFrames] = useState<FrameResult[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);
  const [filters, setFilters] = useState<Filters>({
    confidence: DEFAULT_CONFIDENCE,
    hidden: new Set(),
  });
  const [compare, setCompare] = useState(false);
  const [report, setReport] = useState<SceneReport | null>(null);
  const [tab, setTab] = useState<Tab>("playback");
  const [target, setTarget] = useState({ frame: 0, visit: 0 }); // a new visit reopens the player
  const [saved, setSaved] = useState<VideoJob[]>([]);
  const current = useRef<VideoJob | null>(null);
  const left = useRef(false);
  useEffect(() => {
    current.current = job;
  }, [job]);
  // Clips with saved reviews stay on the server until they expire. Offer to reopen them.
  useEffect(() => {
    const controller = new AbortController();
    for (const id of reviewedJobs()) {
      getVideo(id, controller.signal).then(
        (found) => setSaved((others) => [...others.filter((o) => o.job_id !== id), found]),
        (reason: unknown) => {
          if (reason instanceof ApiError && reason.code === "unknown_job") forgetJob(id);
        },
      );
    }
    return () => controller.abort();
  }, []);

  // Leaving or closing the page removes a clip without reviews at once.
  useEffect(() => {
    left.current = false;
    const discard = () => {
      if (current.current && !isReviewed(current.current.job_id)) discardVideo(current.current);
    };
    // React does not clean up when the tab is closed. A "persisted" page may still come back.
    const closing = (event: PageTransitionEvent) => {
      if (!event.persisted) discard();
    };
    window.addEventListener("pagehide", closing);
    return () => {
      window.removeEventListener("pagehide", closing);
      left.current = true;
      discard();
    };
  }, []);

  // Ask again after each answer, so slow answers never pile up.
  useEffect(() => {
    if (!job || pollError) return;
    const controller = new AbortController();
    const fail = (reason: unknown) => {
      if (!controller.signal.aborted) setPollError(messageOf(reason));
    };
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (isActive(job)) {
      timer = setTimeout(() => {
        getVideo(job.job_id, controller.signal).then((next) => {
          if (!controller.signal.aborted) setJob(next);
        }, fail);
      }, POLL_MS);
    } else if (job.state === "completed" && !frames) {
      const { signal } = controller;
      Promise.all([getAllFrames(job.job_id, signal), getReport(job.job_id, signal)]).then(
        ([all, analysis]) => {
          if (signal.aborted) return;
          setReport(analysis);
          setFrames(all);
        },
        fail,
      );
    }
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [job, frames, pollError]);

  function clear() {
    if (job && isReviewed(job.job_id)) setSaved((others) => [...others, job]);
    else if (job) discardVideo(job);
    close();
  }

  function close() {
    setJob(null);
    setFrames(null);
    setReport(null);
    setTab("playback");
    setTarget({ frame: 0, visit: 0 });
    setError(null);
    setPollError(null);
  }

  async function start() {
    if (!file || !model) return;
    clear();
    setSending(true);
    try {
      const created = await createVideo(file, model, fps, compare && canCompare);
      if (left.current) discardVideo(created); // the page was left during the upload
      else setJob(created);
    } catch (reason) {
      setError(messageOf(reason));
    } finally {
      setSending(false);
    }
  }

  function reopen(old: VideoJob) {
    clear();
    setFile(null);
    setSaved((others) => others.filter((o) => o.job_id !== old.job_id));
    setJob(old);
  }

  async function remove(id: string) {
    await deleteVideo(id);
    forgetJob(id);
    close();
  }

  function openFrame(frame: number) {
    setTarget(({ visit }) => ({ frame, visit: visit + 1 }));
    setTab("playback");
  }

  function reviewed(record: ReviewRecord) {
    if (!report) return;
    rememberJob(report.job_id);
    const reviews = report.reviews.map((r) => (r.candidate_id === record.candidate_id ? record : r));
    setReport({ ...report, reviews });
  }

  async function attempt(action: () => Promise<void>) {
    try {
      await action();
    } catch (reason) {
      setError(messageOf(reason));
    }
  }

  const canCompare = (catalog?.models.filter((m) => m.ready).length ?? 0) > 1;
  const busy = sending || isActive(job);
  return (
    <div className="grid items-start gap-6 lg:grid-cols-[18rem_minmax(0,1fr)]">
      <div className="panel space-y-5">
        <fieldset disabled={busy} className="min-w-0">
          <legend className="sr-only">Video file</legend>
          <UploadPanel
            kind="video"
            name={file?.name ?? null}
            onSelect={(chosen) => {
              clear();
              setFile(chosen);
            }}
            onError={setError}
          />
        </fieldset>
        {catalogError && <ErrorMessage message={catalogError} onRetry={retry} />}
        {!catalog && !catalogError && <p className="text-sm text-muted">Loading models…</p>}
        {catalog && (
          <>
            <fieldset disabled={busy} className="min-w-0 space-y-5">
              <legend className="sr-only">Analysis settings</legend>
              <ModelSelector models={catalog.models} selected={model} onSelect={setModel} />
              <label className="flex items-center justify-between text-sm font-medium">
                Frames per second
                <select
                  className="rounded-md border border-axis bg-surface px-2 py-1.5"
                  value={fps}
                  onChange={(event) => setFps(Number(event.target.value))}
                >
                  {[1, 2, 3, 4, 5].map((value) => (
                    <option key={value}>{value}</option>
                  ))}
                </select>
              </label>
              <label className="flex items-start gap-2 text-sm">
                <input
                  type="checkbox"
                  className="mt-1 accent-accent"
                  checked={compare && canCompare}
                  disabled={!canCompare}
                  onChange={() => setCompare(!compare)}
                />
                <span>
                  Compare both models
                  <span className="block text-muted">Finds disagreements for the review. Takes longer.</span>
                </span>
              </label>
              <button
                type="button"
                className="button button-primary w-full"
                disabled={!file || !model}
                onClick={start}
              >
                Analyze video
              </button>
            </fieldset>
            <FilterControls classes={catalog.classes} filters={filters} onChange={setFilters} />
          </>
        )}
        {job?.state === "completed" && report && (
          <div className="space-y-2">
            <button
              type="button"
              className="button w-full"
              onClick={() =>
                attempt(async () => downloadJson(await getVideoExport(job.job_id), "video-analysis.json"))
              }
            >
              Export all results as JSON
            </button>
            <button
              type="button"
              className="button w-full"
              onClick={() => downloadJson(report, "post-drive-report.json")}
            >
              Export report as JSON
            </button>
            <button
              type="button"
              className="button w-full"
              onClick={() =>
                attempt(async () => downloadJson(await getReviewExport(job.job_id), "model-review.json"))
              }
            >
              Export reviews as JSON
            </button>
            <button type="button" className="button w-full" onClick={() => attempt(() => remove(job.job_id))}>
              Delete this clip and its results
            </button>
            <p className="text-xs text-muted">
              {report.reviews.some((r) => r.reviewed_at)
                ? `This clip has reviews, so it stays on this computer until ${clock(job.expires_at)} or until the server stops. Export what you want to keep.`
                : "The clip is deleted when you leave this page, unless you save a review."}
            </p>
          </div>
        )}
      </div>

      <div className="min-w-0 space-y-4">
        <h1 className="text-xl font-semibold">Video analysis</h1>
        {error && <ErrorMessage message={error} />}
        {pollError && <ErrorMessage message={pollError} onRetry={() => setPollError(null)} />}
        {sending && <p role="status">Uploading and checking the video…</p>}
        {!job &&
          !sending &&
          saved.map((old) => (
            <div key={old.job_id} className="panel flex flex-wrap items-center justify-between gap-3 text-sm">
              <p>
                You reviewed a clip analyzed at {clock(old.created_at)}. It is kept until {clock(old.expires_at)}.
              </p>
              <button type="button" className="button" onClick={() => reopen(old)}>
                Open it again
              </button>
            </div>
          ))}
        {!job && !sending && (
          <div className="panel py-16 text-center text-muted">
            Choose a recorded clip. Up to five frames per second are analyzed, and each tracked object gets
            an ID that is valid only within the clip.
          </div>
        )}
        {job && isActive(job) && (
          <JobProgress
            job={job}
            onCancel={() => attempt(async () => setJob(await cancelVideo(job.job_id)))}
          />
        )}
        {job?.state === "failed" && (
          <ErrorMessage message={job.error?.message ?? "The analysis failed."} onRetry={start} />
        )}
        {job?.state === "canceled" && (
          <p role="status" className="panel text-sm">
            Canceled after {job.processed_frames} frames. No results were kept.
          </p>
        )}
        {job?.state === "completed" && (
          <>
            <Overview job={job} />
            {frames && report ? (
              <>
                <div role="tablist" aria-label="Results" className="flex gap-1 border-b border-axis">
                  {(Object.keys(TABS) as Tab[]).map((name, i, names) => (
                    <button
                      key={name}
                      id={`tab-${name}`}
                      type="button"
                      role="tab"
                      aria-selected={tab === name}
                      aria-controls="tab-content"
                      tabIndex={tab === name ? 0 : -1}
                      className="cursor-pointer border-b-2 border-transparent px-3 py-2 text-sm font-medium text-muted aria-selected:border-accent aria-selected:text-ink"
                      onClick={() => setTab(name)}
                      onKeyDown={(event) => {
                        const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
                        const next = move && names[(i + move + names.length) % names.length];
                        if (!next) return;
                        setTab(next);
                        document.getElementById(`tab-${next}`)?.focus();
                      }}
                    >
                      {TABS[name]}
                    </button>
                  ))}
                </div>
                <div role="tabpanel" id="tab-content" aria-labelledby={`tab-${tab}`}>
                  {tab === "playback" && (
                    <VideoAnalysisPlayer
                      key={`${job.job_id}-${target.visit}`}
                      jobId={job.job_id}
                      frames={frames}
                      filters={filters}
                      start={target.frame}
                    />
                  )}
                  {tab === "report" && <PostDriveReport report={report} onOpen={openFrame} />}
                  {tab === "review" && (
                    <ModelReview
                      report={report}
                      frames={frames}
                      modelNames={MODEL_NAMES}
                      onReviewed={reviewed}
                      onOpen={openFrame}
                    />
                  )}
                </div>
              </>
            ) : (
              !pollError && <p role="status">Loading the results…</p>
            )}
          </>
        )}
      </div>
    </div>
  );
}
