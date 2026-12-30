import type { VideoJob } from "@/types/api";

const TEXT: Partial<Record<VideoJob["state"], string>> = {
  queued: "Waiting for another video to finish…",
  running: "Analyzing the video…",
  canceling: "Canceling…",
};

export function JobProgress({ job, onCancel }: { job: VideoJob; onCancel: () => void }) {
  const { processed_frames: done, expected_frames: expected, state } = job;
  return (
    <div className="panel space-y-3">
      <p role="status" className="text-sm font-medium">
        {TEXT[state]}
      </p>
      {/* Without a known length the bar shows activity, not an invented percentage. */}
      <progress
        aria-label="Analyzed frames"
        className="progress"
        max={expected ?? undefined}
        value={expected === null ? undefined : Math.min(done, expected)}
      />
      <p className="text-sm text-muted">
        {done} {expected === null ? "" : `of about ${expected} `}frames analyzed
      </p>
      <button type="button" className="button" onClick={onCancel} disabled={state === "canceling"}>
        Cancel
      </button>
    </div>
  );
}
