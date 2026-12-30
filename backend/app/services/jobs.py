"""Process clips one after another in the background and keep the results for a limited time.

Results live in memory and preview images on disk, so jobs do not survive a restart. All job
fields are read and written while holding one lock.
"""

import contextlib
import logging
import shutil
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, Any, Protocol

import numpy as np
from PIL import Image

from backend.app.config import Settings
from backend.app.errors import ApiError
from backend.app.schemas import (
    BoundingBox,
    ErrorDetail,
    FramePage,
    FrameResult,
    JobState,
    Prediction,
    ReviewEntry,
    ReviewExport,
    ReviewRecord,
    ReviewUpdate,
    SceneReport,
    TrackedPrediction,
    TrackerInfo,
    VideoExport,
    VideoInfo,
    VideoJob,
    VideoSummary,
)
from backend.app.services.detector import Detector, InferenceWorker
from backend.app.services.report import build_report
from backend.app.services.video_decoder import ClipInfo, DecodeStats, probe, sample
from ml.inference import Detection
from ml.tracking import ClipTracker, TrackingConfig, load_tracking_config

logger = logging.getLogger(__name__)

ACTIVE: tuple[JobState, ...] = ("queued", "running", "canceling")
PREVIEW_WIDTH = 1280
COPY_BYTES = 1 << 20


class Tracker(Protocol):
    def update(self, detections: list[Detection]) -> list[int | None]: ...


MakeTracker = Callable[[TrackingConfig, float, int, int], Tracker]


def bytetrack(config: TrackingConfig, fps: float, width: int, height: int) -> Tracker:
    return ClipTracker(config, fps, width, height)


class Canceled(Exception):
    pass


@dataclass
class Job:
    job_id: str
    folder: Path
    model_id: str
    detector: Detector
    clip: ClipInfo
    fps: float
    state: JobState = "queued"
    frames: list[FrameResult] = field(default_factory=list)
    processed: int = 0
    damaged: int = 0
    processing_ms: float | None = None
    warnings: list[str] = field(default_factory=list)
    error: ErrorDetail | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime | None = None
    other_id: str | None = None
    other: Detector | None = None  # the second model, if a comparison was requested
    report: SceneReport | None = None
    reviews: dict[str, ReviewRecord] = field(default_factory=dict)


def _summarize(frames: list[FrameResult]) -> VideoSummary:
    labels: dict[int, Counter[str]] = {}
    for frame in frames:
        for p in frame.predictions:
            if p.track_id is not None:
                labels.setdefault(p.track_id, Counter())[p.label] += 1
    by_class = Counter(counts.most_common(1)[0][0] for counts in labels.values())
    return VideoSummary(
        unique_observed_track_ids=len(labels), track_ids_by_class=dict(by_class.most_common())
    )


def _prediction(d: Detection) -> Prediction:
    box = BoundingBox(x_min=d.box[0], y_min=d.box[1], x_max=d.box[2], y_max=d.box[3])
    return Prediction(class_id=d.class_id, label=d.label, confidence=d.confidence, box=box)


def _save_preview(pixels: np.ndarray[Any, Any], path: Path) -> None:
    image = Image.fromarray(pixels[:, :, ::-1])  # built from pixels, so it holds no metadata
    image.thumbnail((PREVIEW_WIDTH, PREVIEW_WIDTH))
    image.save(path, "JPEG", quality=85)


class JobManager:
    def __init__(
        self, settings: Settings, worker: InferenceWorker, make_tracker: MakeTracker
    ) -> None:
        self._settings = settings
        self._worker = worker
        self._make_tracker = make_tracker
        self._tracking = load_tracking_config()
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(1, thread_name_prefix="video")
        self._stop = threading.Event()
        settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._cleaner = threading.Thread(target=self._clean_regularly, daemon=True)
        self._cleaner.start()

    # --- Called by the routes -------------------------------------------------------------------

    def create(
        self,
        upload: IO[bytes],
        model_id: str,
        detector: Detector,
        fps: float,
        other: tuple[str, Detector] | None = None,
    ) -> VideoJob:
        self.remove_expired()
        job_id = uuid.uuid4().hex
        folder = self._settings.jobs_dir / job_id  # the uploaded file name is never used
        self._check_capacity()
        folder.mkdir()
        try:
            self._copy(upload, folder / "input.mp4")
            clip = probe(folder / "input.mp4", self._settings)
            job = Job(job_id, folder, model_id, detector, clip, fps)
            if other:
                job.other_id, job.other = other
            with self._lock:
                self._require_queue_space()  # another upload may have taken the last place
                self._jobs[job_id] = job
                view = self._view(job)
                self._executor.submit(self._run, job)
            return view
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def get(self, job_id: str) -> VideoJob:
        self.remove_expired()
        with self._lock:
            return self._view(self._find(job_id))

    def page(self, job_id: str, offset: int, limit: int) -> FramePage:
        frames = self._completed(job_id).frames
        return FramePage(
            job_id=job_id,
            offset=offset,
            limit=limit,
            total=len(frames),
            frames=frames[offset : offset + limit],
        )

    def preview(self, job_id: str, index: int) -> bytes:
        job = self._completed(job_id)
        if not 0 <= index < len(job.frames):
            raise ApiError(404, "unknown_frame", "The clip has no analyzed frame with this number.")
        try:
            return (job.folder / f"{index:06d}.jpg").read_bytes()
        except OSError:
            raise ApiError(404, "expired", "This result is no longer available.") from None

    def export(self, job_id: str) -> VideoExport:
        job = self._completed(job_id)
        with self._lock:
            view = self._view(job)
        return VideoExport(exported_at=datetime.now(UTC), job=view, frames=job.frames)

    def analysis(self, job_id: str) -> SceneReport:
        job = self._completed(job_id)
        with self._lock:
            if job.report is None:
                job.report = build_report(self._view(job), job.frames)
            reviews = [
                job.reviews.get(c.candidate_id, ReviewRecord(candidate_id=c.candidate_id))
                for c in job.report.review_candidates
            ]
            return job.report.model_copy(update={"reviews": reviews})

    def review(self, job_id: str, candidate_id: str, update: ReviewUpdate) -> ReviewRecord:
        """Save a person's opinion. The predictions and the report stay as they are."""
        report = self.analysis(job_id)
        if all(c.candidate_id != candidate_id for c in report.review_candidates):
            raise ApiError(404, "unknown_candidate", "The report has no such review candidate.")
        record = ReviewRecord(
            candidate_id=candidate_id,
            status=update.status,
            note=(update.note or "").strip() or None,
            reviewed_at=datetime.now(UTC),
        )
        with self._lock:
            self._find(job_id).reviews[candidate_id] = record
        return record

    def export_reviews(self, job_id: str) -> ReviewExport:
        report = self.analysis(job_id)
        return ReviewExport(
            exported_at=datetime.now(UTC),
            job=self.get(job_id),
            analysis_version=report.analysis_version,
            settings=report.settings,
            records=[
                ReviewEntry(candidate=c, review=r)
                for c, r in zip(report.review_candidates, report.reviews, strict=True)
            ],
            limitations=report.limitations,
        )

    def cancel(self, job_id: str) -> VideoJob:
        with self._lock:
            job = self._find(job_id)
            if job.state == "queued":
                self._finish(job, "canceled")
            elif job.state == "running":
                job.state = "canceling"  # the job stops before its next frame
            elif job.state != "canceling":
                raise ApiError(409, "already_finished", f"The job is already {job.state}.")
            view = self._view(job)
        if view.state == "canceled":
            shutil.rmtree(job.folder, ignore_errors=True)
        return view

    def delete(self, job_id: str) -> None:
        with self._lock:
            job = self._find(job_id)
            if job.state in ACTIVE:
                raise ApiError(409, "still_active", "Cancel the job before deleting it.")
            del self._jobs[job_id]
        shutil.rmtree(job.folder, ignore_errors=True)

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            for job in self._jobs.values():
                if job.state in ACTIVE:
                    job.state = "canceling"
        self._executor.shutdown(cancel_futures=True)
        for job in self._jobs.values():
            shutil.rmtree(job.folder, ignore_errors=True)

    # --- Storage --------------------------------------------------------------------------------

    def remove_expired(self) -> None:
        now = datetime.now(UTC)
        with self._lock:
            old = [j for j in self._jobs.values() if j.expires_at and j.expires_at <= now]
            for job in old:
                del self._jobs[job.job_id]
        for job in old:
            shutil.rmtree(job.folder, ignore_errors=True)

    def _clean_regularly(self) -> None:
        while True:
            self.remove_expired()
            self._remove_leftovers()
            if self._stop.wait(60):
                return

    def _remove_leftovers(self) -> None:
        """Delete folders of a crashed server. Age decides: another server may be running."""
        with self._lock:
            known = set(self._jobs)
        settings = self._settings
        limit = time.time() - settings.video_ttl_seconds - settings.video_timeout_seconds
        for folder in self._settings.jobs_dir.iterdir():
            is_job = len(folder.name) == 32 and not set(folder.name) - set("0123456789abcdef")
            if is_job and folder.name not in known:
                with contextlib.suppress(OSError):
                    if folder.stat().st_mtime < limit:
                        shutil.rmtree(folder, ignore_errors=True)

    def _check_capacity(self) -> None:
        with self._lock:
            self._require_queue_space()
            # Failed and canceled jobs keep no files.
            stored = sum(j.state in (*ACTIVE, "completed") for j in self._jobs.values())
        size = 0
        for file in self._settings.jobs_dir.rglob("*"):
            with contextlib.suppress(OSError):  # it may be deleted at this moment
                size += file.stat().st_size
        if stored >= self._settings.max_stored_videos or size > self._settings.max_stored_bytes:
            raise ApiError(
                503, "storage_full", "Too many stored results. Delete one or wait until it expires."
            )

    def _require_queue_space(self) -> None:
        active = sum(job.state in ACTIVE for job in self._jobs.values())
        if active > self._settings.max_queued_videos:
            raise ApiError(503, "busy", "Too many videos are waiting. Try again later.", 10)

    def _copy(self, upload: IO[bytes], path: Path) -> None:
        size = 0
        with path.open("wb") as file:
            while chunk := upload.read(COPY_BYTES):
                size += len(chunk)
                if size > self._settings.max_video_bytes:
                    limit = self._settings.max_video_bytes / 1e6
                    raise ApiError(413, "too_large", f"The video must be at most {limit:g} MB.")
                file.write(chunk)
        if size == 0:
            raise ApiError(400, "empty_file", "The uploaded file is empty.")

    # --- Processing -----------------------------------------------------------------------------

    def _run(self, job: Job) -> None:
        with self._lock:
            if job.state != "queued":
                return
            self._set(job, "running")
        started = time.perf_counter()
        frames: list[FrameResult] = []
        stats = DecodeStats()
        outcome: JobState = "failed"
        error: ErrorDetail | None = None
        try:
            self._process(job, frames, stats, started)
            outcome = "completed"
        except Canceled:
            outcome = "canceled"
        except ApiError as problem:
            error = ErrorDetail(code=problem.code, message=str(problem.detail))
        except Exception:
            logger.exception("video job %s failed", job.job_id)
            error = ErrorDetail(code="internal_error", message="Unexpected server error.")
        with contextlib.suppress(OSError):
            (job.folder / "input.mp4").unlink()  # the clip is not needed any more
        with self._lock:
            if self._cancel_requested(job):  # requested during the last frame
                outcome, error = "canceled", None
            job.damaged = stats.damaged
            job.processing_ms = round((time.perf_counter() - started) * 1000, 1)
            if outcome == "completed":
                job.frames = frames
                job.warnings = self._warnings(job, stats)
            job.error = error
            self._finish(job, outcome)
        if outcome != "completed":
            shutil.rmtree(job.folder, ignore_errors=True)

    def _process(
        self, job: Job, frames: list[FrameResult], stats: DecodeStats, started: float
    ) -> None:
        width, height = job.clip.width, job.clip.height
        tracker = self._make_tracker(self._tracking, job.fps, width, height)
        samples = sample(job.folder / "input.mp4", job.fps, self._settings, stats)
        for index, item in enumerate(samples):
            with self._lock:
                if job.state == "canceling":
                    raise Canceled
            if time.perf_counter() - started > self._settings.video_timeout_seconds:
                raise ApiError(503, "timeout", "Processing took too long and was stopped.")
            pixels = item.pixels
            detections, inference_ms = self._worker.run_from_thread(
                lambda pixels=pixels: job.detector.detect(pixels)  # type: ignore[misc]
            )
            ids = tracker.update(detections)
            comparison = None
            if job.other is not None:
                second, _ = self._worker.run_from_thread(
                    lambda pixels=pixels, other=job.other: other.detect(pixels)  # type: ignore[misc]
                )
                comparison = [_prediction(d) for d in second]
            _save_preview(pixels, job.folder / f"{index:06d}.jpg")
            frames.append(
                FrameResult(
                    frame_index=index,
                    timestamp_ms=round(item.time * 1000, 1),
                    width=pixels.shape[1],
                    height=pixels.shape[0],
                    predictions=[
                        TrackedPrediction(**dict(_prediction(d)), track_id=track_id)
                        for d, track_id in zip(detections, ids, strict=True)
                    ],
                    inference_ms=round(inference_ms, 1),
                    comparison=comparison,
                )
            )
            with self._lock:
                job.processed = index + 1
                job.damaged = stats.damaged
        if not frames:
            raise ApiError(422, "corrupt_video", "No frame of the video could be decoded.")

    def _warnings(self, job: Job, stats: DecodeStats) -> list[str]:
        warnings = []
        if stats.damaged:
            warnings.append(f"{stats.damaged} damaged source frames were skipped.")
        if job.clip.duration is not None and job.clip.duration - stats.last_time > 1:
            warnings.append(
                f"The file declares {job.clip.duration:.1f} seconds, but only the first "
                f"{stats.last_time:.1f} could be read."
            )
        if job.clip.source_fps is not None and job.clip.source_fps < job.fps - 0.1:
            warnings.append(
                f"The video has only {job.clip.source_fps:.1f} frames per second, fewer than the "
                f"{job.fps:g} requested."
            )
        return warnings

    @staticmethod
    def _cancel_requested(job: Job) -> bool:
        return job.state == "canceling"

    @staticmethod
    def _set(job: Job, state: JobState) -> None:
        job.state = state

    def _finish(self, job: Job, state: JobState) -> None:
        job.state = state
        job.expires_at = datetime.now(UTC) + timedelta(seconds=self._settings.video_ttl_seconds)

    # --- Reading --------------------------------------------------------------------------------

    def _find(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise ApiError(404, "unknown_job", "This job does not exist or has expired.")
        return job

    def _completed(self, job_id: str) -> Job:
        self.remove_expired()
        with self._lock:
            job = self._find(job_id)
            if job.state != "completed":
                raise ApiError(409, "not_completed", f"The job is {job.state}, not completed.")
            return job

    def _view(self, job: Job) -> VideoJob:
        clip, spec = job.clip, job.detector.spec
        effective = None
        if len(job.frames) > 1:
            span = job.frames[-1].timestamp_ms - job.frames[0].timestamp_ms
            effective = round((len(job.frames) - 1) / span * 1000, 2)
        expected = None
        if clip.duration is not None:
            rate = min(job.fps, clip.source_fps or job.fps)
            expected = max(1, round(min(clip.duration, self._settings.max_video_seconds) * rate))
        return VideoJob(
            job_id=job.job_id,
            state=job.state,
            model_id=job.model_id,
            model_version=spec.model_version,
            candidate_threshold=spec.candidate_threshold,
            comparison_model_id=job.other_id,
            comparison_model_version=job.other.spec.model_version if job.other else None,
            video=VideoInfo(
                codec=clip.codec,
                width=clip.width,
                height=clip.height,
                duration_ms=round(clip.duration * 1000, 1) if clip.duration is not None else None,
                source_fps=round(clip.source_fps, 3) if clip.source_fps else None,
            ),
            tracker=TrackerInfo(name="ByteTrack", **asdict(self._tracking)),
            sample_fps_requested=job.fps,
            sample_fps_effective=effective,
            processed_frames=job.processed,
            expected_frames=expected,
            failed_frames=job.damaged,
            processing_ms=job.processing_ms,
            warnings=job.warnings,
            error=job.error,
            summary=_summarize(job.frames) if job.state == "completed" else None,
            created_at=job.created_at,
            expires_at=job.expires_at,
        )
