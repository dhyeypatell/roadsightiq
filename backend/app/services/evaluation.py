"""Read the reports saved by the evaluation scripts. Nothing is computed or filled in here."""

import json
import logging
from pathlib import Path

from pydantic import BaseModel, ValidationError

from backend.app.config import Settings
from backend.app.errors import ApiError
from backend.app.schemas import (
    Difference,
    ErrorAnalysis,
    EvaluationResponse,
    ModelReport,
    SpeedReport,
    TrackingReport,
)

logger = logging.getLogger(__name__)

LIMITATIONS = [
    "Offline research results on held-out BDD100K images; not a measure of driving safety.",
    "The images are a subset with rare classes boosted, so other data will score differently.",
    "Bicycles, motorcycles and small condition groups have too few examples for firm conclusions.",
    "The interval covers the choice of test images, not differences between training runs.",
    "Tracking was scored on other data (Argoverse 2), whose 2D boxes are converted from 3D labels.",
]


def _read[T: BaseModel](folder: Path, name: str, schema: type[T]) -> T | None:
    try:
        content = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    return schema.model_validate(content)


def load_evaluation(settings: Settings) -> EvaluationResponse:
    folder = settings.reports_dir
    try:
        baseline = _read(folder, settings.baseline_report, ModelReport)
        finetuned = _read(folder, settings.finetuned_report, ModelReport)
        difference = _read(folder, settings.difference_report, Difference)
        errors = _read(folder, settings.errors_report, ErrorAnalysis)
        tracking = _read(folder, settings.tracking_report, TrackingReport)
        speed = [_read(folder, name, SpeedReport) for name in settings.speed_reports]
    except (ValueError, ValidationError):
        logger.exception("could not read the evaluation reports")
        raise ApiError(500, "invalid_report", "A saved evaluation report is damaged.") from None
    if baseline is None or finetuned is None:
        raise ApiError(404, "no_evaluation", "No evaluation report has been generated yet.")

    # Two scores are comparable only on the same images, labels and settings.
    if (
        baseline.ground_truth_sha256 != finetuned.ground_truth_sha256
        or baseline.split_sha256 != finetuned.split_sha256
        or baseline.settings != finetuned.settings
    ):
        raise ApiError(500, "invalid_report", "The saved reports are not comparable.")
    if difference and (difference.first, difference.second) != (
        settings.baseline_report,
        settings.finetuned_report,
    ):
        raise ApiError(500, "invalid_report", "The saved difference is for other reports.")
    if tracking and tracking.checkpoint_sha256 != finetuned.checkpoint_sha256:
        raise ApiError(500, "invalid_report", "The tracking report is for another model.")
    return EvaluationResponse(
        baseline=baseline,
        finetuned=finetuned,
        difference=difference,
        finetuned_errors=errors,
        speed=[report for report in speed if report is not None],
        tracking=tracking,
        limitations=LIMITATIONS,
    )
