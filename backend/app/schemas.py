"""Typed API responses. Fields that are not listed here are never sent."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

LIMITATIONS = "Educational offline detection; not a driving safety system."
NO_DETECTIONS = "Empty means no supported prediction was returned, not that a road is clear."


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    request_id: str
    error: ErrorDetail


class Health(BaseModel):
    status: str = "ok"


class Readiness(BaseModel):
    ready: bool
    models: dict[str, bool]


# --- Models -------------------------------------------------------------------------------------


class ClassInfo(BaseModel):
    class_id: int
    label: str


class ModelInfo(BaseModel):
    model_id: str
    model_version: str
    ready: bool
    unavailable_reason: str | None
    checkpoint_sha256: str | None
    image_size: int | None
    candidate_threshold: float | None
    max_detections: int | None


class ModelList(BaseModel):
    models: list[ModelInfo]
    classes: list[ClassInfo]
    device: str | None
    limitations: str = LIMITATIONS


# --- Detections ---------------------------------------------------------------------------------


class ImageSize(BaseModel):
    width: int
    height: int


class BoundingBox(BaseModel):
    """Corners as fractions of the oriented image: (0, 0) is the top left, (1, 1) bottom right."""

    x_min: float = Field(ge=0, le=1)
    y_min: float = Field(ge=0, le=1)
    x_max: float = Field(ge=0, le=1)
    y_max: float = Field(ge=0, le=1)


class Prediction(BaseModel):
    class_id: int
    label: str
    confidence: float = Field(description="Model score; not a calibrated probability")
    box: BoundingBox


class Timing(BaseModel):
    inference: float = Field(description="Network call only")
    server_total: float = Field(
        description="From the complete upload to the finished result, including any waiting"
    )


class DetectionResponse(BaseModel):
    request_id: str
    model_id: str
    model_version: str
    image: ImageSize = Field(description="Size after applying the photo's orientation tag")
    candidate_threshold: float
    predictions: list[Prediction] = Field(description=NO_DETECTIONS)
    timing_ms: Timing
    limitations: str = LIMITATIONS


# --- Video --------------------------------------------------------------------------------------


class TrackedPrediction(Prediction):
    track_id: int | None = Field(
        description="ID within this clip only. It can be lost or reassigned, and is null when the "
        "tracker has not confirmed the object"
    )


class FrameResult(BaseModel):
    frame_index: int = Field(description="Position among the analyzed frames, from 0")
    timestamp_ms: float = Field(description="Time in the clip, from the video's own timestamps")
    width: int
    height: int
    predictions: list[TrackedPrediction] = Field(description=NO_DETECTIONS)
    inference_ms: float
    comparison: list[Prediction] | None = Field(
        default=None, description="The other model's result on this frame; null if it was not run"
    )


class FramePage(BaseModel):
    job_id: str
    offset: int
    limit: int
    total: int
    frames: list[FrameResult]


class VideoInfo(BaseModel):
    codec: str
    width: int
    height: int
    duration_ms: float | None
    source_fps: float | None


class TrackerInfo(BaseModel):
    name: str
    high_threshold: float
    low_threshold: float
    new_track_threshold: float
    match_threshold: float
    lost_seconds: float
    duplicate_iou: float


class VideoSummary(BaseModel):
    unique_observed_track_ids: int = Field(
        description="Track IDs seen in this clip; not a count of real-world objects"
    )
    track_ids_by_class: dict[str, int] = Field(description="By each track's most frequent class")


JobState = Literal["queued", "running", "canceling", "completed", "failed", "canceled"]


class VideoJob(BaseModel):
    job_id: str
    state: JobState
    model_id: str
    model_version: str
    candidate_threshold: float
    comparison_model_id: str | None = Field(description="The other model, if it was also run")
    comparison_model_version: str | None
    video: VideoInfo
    tracker: TrackerInfo
    sample_fps_requested: float
    sample_fps_effective: float | None = Field(description="Measured from the analyzed frames")
    processed_frames: int
    expected_frames: int | None = Field(description="Estimated from the declared duration")
    failed_frames: int = Field(description="Damaged source frames that were skipped")
    processing_ms: float | None
    warnings: list[str]
    error: ErrorDetail | None
    summary: VideoSummary | None
    created_at: datetime
    expires_at: datetime | None
    limitations: str = LIMITATIONS


class VideoExport(BaseModel):
    exported_at: datetime
    job: VideoJob
    frames: list[FrameResult]


# --- Post-drive report and model review ---------------------------------------------------------

ImageRegion = Literal["left", "center", "right"]
ReviewRule = Literal["low_confidence", "short_track", "broken_track", "model_disagreement"]
ReviewStatus = Literal[
    "unreviewed", "needs_annotation", "manually_confirmed", "manually_rejected", "uncertain"
]


class AnalysisSettings(BaseModel):
    """Fixed settings of the report. Change `ANALYSIS_VERSION` together with any of them.

    The cutoffs were chosen on development drives; see scripts/check_review_rules.py.
    """

    report_threshold: float = 0.25
    gap_factor: float = 1.5  # a step longer than this many normal steps is a gap
    low_confidence_below: float = 0.35
    short_track_frames: int = 2
    broken_track_seconds: float = 1.5
    broken_track_distance: float = 1.0  # between the box centers, in box widths and heights
    broken_track_size_ratio: float = 2.0
    disagreement_confidence: float = 0.6
    disagreement_iou: float = 0.5
    max_per_rule: int = 20


class Evidence(BaseModel):
    frame_index: int
    timestamp_ms: float


class CoverageGap(BaseModel):
    before: Evidence
    after: Evidence


class Coverage(BaseModel):
    processed_frames: int
    expected_frames: int | None
    failed_frames: int
    first_ms: float
    last_ms: float
    sample_fps_effective: float | None
    frames_without_detections: int
    gaps: list[CoverageGap] = Field(description="What happened in a gap is unknown")
    warnings: list[str]


class ClassComposition(BaseModel):
    label: str
    detections: int = Field(description="Boxes over all frames; one object is counted repeatedly")
    frames_with_class: int
    mean_per_frame: float = Field(description="Over all analyzed frames, also empty ones")
    peak_count: int
    peak_evidence: Evidence


class FrameCounts(BaseModel):
    frame_index: int
    timestamp_ms: float
    counts: dict[str, int]


class TrackObservation(BaseModel):
    kind: Literal["track_observation"] = "track_observation"
    track_id: int
    label: str = Field(description="The most frequent class of the track")
    frames_by_label: dict[str, int]
    first_observed_ms: float
    last_observed_ms: float = Field(description="It was not necessarily visible all the time")
    observed_frames: int
    confidence_min: float
    confidence_median: float
    confidence_max: float
    image_regions_observed: list[ImageRegion] = Field(description="Thirds of the picture")
    evidence: list[Evidence]


class RegionChange(BaseModel):
    kind: Literal["region_change"] = "region_change"
    track_id: int
    label: str
    from_region: ImageRegion
    to_region: ImageRegion
    evidence: list[Evidence]


class Statement(BaseModel):
    text: str
    evidence: list[Evidence]


class CandidatePrediction(TrackedPrediction):
    frame_index: int
    model_id: str


class ReviewCandidate(BaseModel):
    candidate_id: str
    rule: ReviewRule
    reason: str
    evidence: list[Evidence]
    predictions: list[CandidatePrediction] = Field(description="Copied from the results, unchanged")


class ReviewUpdate(BaseModel):
    status: ReviewStatus
    note: str | None = Field(default=None, max_length=500)


class ReviewRecord(BaseModel):
    """A person's opinion. It is stored apart from the predictions and is not ground truth.

    Confirmed means that the model's output looks right, and rejected that it looks wrong. For a
    broken track, rejected means that both IDs belong to one object.
    """

    candidate_id: str
    status: ReviewStatus = "unreviewed"
    note: str | None = None
    reviewed_at: datetime | None = None


class SceneReport(BaseModel):
    job_id: str
    model_id: str
    model_version: str
    comparison_model_id: str | None
    analysis_version: str
    purpose: str = "post-drive review"
    settings: AnalysisSettings
    coverage: Coverage
    summary: list[Statement]
    composition: list[ClassComposition]
    timeline: list[FrameCounts]
    observations: list[TrackObservation]
    region_changes: list[RegionChange]
    review_candidates: list[ReviewCandidate]
    candidates_found: dict[str, int] = Field(
        description="Per rule, before the limit. A rule that was not run is absent"
    )
    reviews: list[ReviewRecord]
    limitations: list[str]


class ReviewEntry(BaseModel):
    candidate: ReviewCandidate
    review: ReviewRecord


class ReviewExport(BaseModel):
    exported_at: datetime
    job: VideoJob
    analysis_version: str
    settings: AnalysisSettings
    records: list[ReviewEntry]
    limitations: list[str]


# --- Evaluation: the subset of the saved reports that the page needs -----------------------------


class ClassAP(BaseModel):
    ap_50_95: float | None
    ap_50: float | None
    boxes: int


class OverallAP(BaseModel):
    images: int
    map_50_95: float | None
    map_50: float | None
    per_class: dict[str, ClassAP]


class ConditionAP(BaseModel):
    images: int
    map_50_95: float | None
    map_50: float | None = None
    note: str | None = None


class OperatingPoint(BaseModel):
    precision: float | None
    recall: float | None
    tp: int
    fp: int
    fn: int


class EvaluationSettings(BaseModel):
    image_size: int
    ap_confidence_floor: float
    ap_max_detections_per_image: int
    operating_confidence: float
    operating_iou: float


class ModelReport(BaseModel):
    model_id: str
    model_version: str
    checkpoint_sha256: str
    split: str
    split_sha256: str
    ground_truth_sha256: str
    date: str
    code_revision: str
    hardware: str
    settings: EvaluationSettings
    average_precision: OverallAP
    operating_point: dict[str, OperatingPoint]
    conditions: dict[str, dict[str, ConditionAP]]


class Difference(BaseModel):
    first: str
    second: str
    difference: float
    interval_95: tuple[float, float]
    resamples: int


class Percentiles(BaseModel):
    p50_ms: float
    p95_ms: float
    lowest_round_p50_ms: float
    highest_round_p50_ms: float


class ModelSpeed(BaseModel):
    checkpoint_sha256: str
    checkpoint_mb: float
    image_size: int
    model: Percentiles
    total: Percentiles


class SpeedReport(BaseModel):
    date: str
    code_revision: str
    device: str
    hardware: str
    batch: int
    images: int
    rounds: int
    models: dict[str, ModelSpeed]


class GroupRecall(BaseModel):
    objects: int
    recall: float


class ErrorAnalysis(BaseModel):
    confidence: float
    recall_by_size: dict[str, GroupRecall]
    recall_by_occlusion: dict[str, GroupRecall]
    recall_by_person_source: dict[str, GroupRecall]
    false_positive_causes: dict[str, int]
    class_confusions: dict[str, int]


class TrackingScores(BaseModel):
    idf1: float | None
    id_switches: int
    detection_recall: float | None
    detection_precision: float | None
    true_boxes: int
    true_objects: int


class TrackingResult(BaseModel):
    all: TrackingScores
    groups: dict[str, TrackingScores]


class TrackingInterval(BaseModel):
    idf1: tuple[float, float]
    idf1_gain: tuple[float, float]


class TrackingReport(BaseModel):
    split: str
    checkpoint_sha256: str
    date: str
    frames: int
    drives: int
    chosen: TrackingResult
    defaults: TrackingResult
    interval_95: TrackingInterval


class EvaluationResponse(BaseModel):
    baseline: ModelReport
    finetuned: ModelReport
    difference: Difference | None
    finetuned_errors: ErrorAnalysis | None
    speed: list[SpeedReport]
    tracking: TrackingReport | None = Field(description="Null if it was not measured")
    limitations: list[str]


# --- Research replay (M7) -----------------------------------------------------------------------
# Precomputed results for approved, recorded drives. No upload can produce any of these types.


class ResearchObject(BaseModel):
    track_id: int | None
    label: str
    confidence: float
    box: BoundingBox
    distance_m: float | None  # camera estimate; None comes with a reason, never as zero
    unavailable_reason: str | None


class ResearchFrame(BaseModel):
    frame_index: int
    timestamp_ms: float
    objects: list[ResearchObject]


class ResearchMoment(BaseModel):
    frame_index: int
    timestamp_ms: float
    distance_m: float
    closing_mps: float


class EventCandidate(BaseModel):
    """A camera-based prediction. It may be wrong."""

    source_kind: Literal["predicted_candidate"] = "predicted_candidate"
    label: Literal["simulated_proximity_event"] = "simulated_proximity_event"
    candidate_id: str
    track_id: int
    object_class: str
    start: ResearchMoment
    end: ResearchMoment
    evidence_frames: list[int]
    estimate_kind: Literal["camera_distance_estimate"] = "camera_distance_estimate"
    matched_reference_id: str | None


class ReferenceBox(BaseModel):
    frame_index: int
    box: BoundingBox
    distance_m: float


class ReferenceEvent(BaseModel):
    """An event from the labels of the dataset. It is not a model prediction."""

    source_kind: Literal["reference_event"] = "reference_event"
    label: Literal["reference_event"] = "reference_event"
    reference_id: str
    object_group: str
    start: ResearchMoment
    end: ResearchMoment
    evidence_frames: list[int]
    boxes: list[ReferenceBox]
    missed_reason: str | None  # None when a candidate matched it


class ScenarioSummary(BaseModel):
    scenario_id: str
    name: str
    frames: int
    duration_ms: float
    candidates: int
    references: int
    matched: int


class DistanceScore(BaseModel):
    objects: int
    coverage: float | None  # share of matched objects that got a distance
    median_abs_rel: float | None = None
    mean_abs_error_m: float | None = None


class EventScore(BaseModel):
    candidates: int
    reference: int
    matched: int
    missed: int
    false: int
    precision: float | None
    recall: float | None
    start_error_median_s: float | None
    drives_without_reference: int
    drives_without_reference_but_with_candidates: int


class ResearchInterval(BaseModel):
    precision: tuple[float, float]
    recall: tuple[float, float]


class OrderScore(BaseModel):
    pairs: int
    accuracy: float | None


class ResearchReport(BaseModel):
    """The saved one-time test, as written by ml.evaluate_research."""

    split: str
    date: str
    detector: str
    depth_model: str
    drives: int
    frames: int
    distance: dict[str, dict[str, DistanceScore]]
    order: dict[str, OrderScore]
    events: dict[str, EventScore]
    interval_95: ResearchInterval
    missed_because: dict[str, int]
    median_ms: dict[str, float]


class ResearchCatalog(BaseModel):
    banner: str
    event_definition: str
    scenarios: list[ScenarioSummary]
    evaluation: ResearchReport | None
    limitations: list[str]
    attribution: str


class ResearchScenario(BaseModel):
    scenario_id: str
    name: str
    banner: str
    research_version: str
    detector: str
    depth_model: str
    width: int
    height: int
    frames: list[ResearchFrame]
    candidates: list[EventCandidate]
    references: list[ReferenceEvent]
    limitations: list[str]
