"""Combine the scene analytics and the review candidates into one versioned report."""

from collections.abc import Sequence

from backend.app.schemas import AnalysisSettings, FrameResult, SceneReport, VideoJob
from backend.app.services import review_candidates, scene_analytics

ANALYSIS_VERSION = "scene-v1"
LIMITATIONS = [
    "Describes what the model reported in the analyzed frames of one camera, not what was there.",
    "Track IDs can be lost, swapped or given twice, so they do not count real objects.",
    "Left, center and right are thirds of the picture. They are not lanes or distances.",
    "First and last observation are not the moments an object arrived or left.",
    "Review candidates are not confirmed errors and not hazards. Missed objects are not listed.",
    "A reviewer's status is an opinion, not verified ground truth.",
    "Offline research only. No driving advice.",
]


def build_report(
    job: VideoJob, frames: Sequence[FrameResult], settings: AnalysisSettings | None = None
) -> SceneReport:
    settings = settings or AnalysisSettings()
    cover = scene_analytics.coverage(job, frames, settings)
    timeline = scene_analytics.count_frames(frames, settings)
    classes = scene_analytics.composition(timeline)
    seen = scene_analytics.sightings(frames, settings)
    tracks = [scene_analytics.observe(track_id, items) for track_id, items in seen.items()]
    changes = [
        change
        for track in tracks
        for change in scene_analytics.region_changes(
            track.track_id, track.label, seen[track.track_id]
        )
    ]
    candidates, found = review_candidates.find(
        frames, job.model_id, job.comparison_model_id, settings
    )
    return SceneReport(
        job_id=job.job_id,
        model_id=job.model_id,
        model_version=job.model_version,
        comparison_model_id=job.comparison_model_id,
        analysis_version=ANALYSIS_VERSION,
        settings=settings,
        coverage=cover,
        summary=scene_analytics.summarize(cover, classes, tracks, settings),
        composition=classes,
        timeline=timeline,
        observations=tracks,
        region_changes=sorted(changes, key=lambda c: c.evidence[1].frame_index),
        review_candidates=candidates,
        candidates_found=found,
        reviews=[],
        limitations=LIMITATIONS,
    )
