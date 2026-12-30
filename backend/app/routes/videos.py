"""Recorded clips. These routes are not "async", so file work happens in worker threads."""

from typing import Annotated, Any

from fastapi import APIRouter, Form, Query, Request, Response, UploadFile

from backend.app.schemas import (
    ErrorResponse,
    FramePage,
    ReviewExport,
    ReviewRecord,
    ReviewUpdate,
    SceneReport,
    VideoExport,
    VideoJob,
)
from backend.app.services.detector import BASELINE, FINETUNED, Registry
from backend.app.services.jobs import JobManager

router = APIRouter(prefix="/videos", tags=["videos"])


def errors(*codes: int) -> dict[int | str, dict[str, Any]]:
    return {code: {"model": ErrorResponse} for code in codes}


def _jobs(request: Request) -> JobManager:
    jobs: JobManager = request.app.state.jobs
    return jobs


@router.post("", status_code=202, responses=errors(400, 404, 413, 415, 422, 503))
def create(
    request: Request,
    video: UploadFile,
    model_id: Annotated[str, Form(max_length=64)],
    sample_fps: Annotated[float, Form(ge=1, le=5)] = 5,
    compare: Annotated[bool, Form(description="Also run the other model on every frame")] = False,
) -> VideoJob:
    """Check a recorded MP4 clip and queue it. Sound is never read."""
    registry: Registry = request.app.state.registry
    detector = registry.get(model_id)
    other = None
    if compare:
        other_id = BASELINE if model_id == FINETUNED else FINETUNED
        other = (other_id, registry.get(other_id))
    return _jobs(request).create(video.file, model_id, detector, sample_fps, other)


@router.get("/{job_id}", responses=errors(404))
def status(request: Request, job_id: str) -> VideoJob:
    return _jobs(request).get(job_id)


@router.get("/{job_id}/frames", responses=errors(404, 409))
def frames(
    request: Request,
    job_id: str,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> FramePage:
    return _jobs(request).page(job_id, offset, limit)


@router.get("/{job_id}/frames/{index}/image", responses=errors(404, 409))
def image(request: Request, job_id: str, index: int) -> Response:
    """The analyzed frame as a JPEG without metadata."""
    content = _jobs(request).preview(job_id, index)
    return Response(content, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/{job_id}/export", responses=errors(404, 409))
def export(request: Request, job_id: str) -> VideoExport:
    return _jobs(request).export(job_id)


@router.get("/{job_id}/analysis", responses=errors(404, 409))
def analysis(request: Request, job_id: str) -> SceneReport:
    """Report of a completed clip, counted from its saved predictions with fixed settings."""
    return _jobs(request).analysis(job_id)


@router.patch("/{job_id}/review/{candidate_id}", responses=errors(404, 409, 422))
def review(request: Request, job_id: str, candidate_id: str, update: ReviewUpdate) -> ReviewRecord:
    """Save a reviewer's status and private note. Predictions never change."""
    return _jobs(request).review(job_id, candidate_id, update)


@router.get("/{job_id}/review/export", responses=errors(404, 409))
def export_reviews(request: Request, job_id: str) -> ReviewExport:
    return _jobs(request).export_reviews(job_id)


@router.post("/{job_id}/cancel", responses=errors(404, 409))
def cancel(request: Request, job_id: str) -> VideoJob:
    return _jobs(request).cancel(job_id)


@router.delete("/{job_id}", status_code=204, responses=errors(404, 409))
def delete(request: Request, job_id: str) -> None:
    _jobs(request).delete(job_id)
