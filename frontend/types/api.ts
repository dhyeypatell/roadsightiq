// The API responses. backend/tests/test_frontend_types.py checks that the field names match
// backend/app/schemas.py, so a change on one side only fails a test.

export interface ErrorDetail {
  code: string;
  message: string;
}

export interface ErrorResponse {
  request_id: string;
  error: ErrorDetail;
}

export interface ClassInfo {
  class_id: number;
  label: string;
}

export interface ModelInfo {
  model_id: string;
  model_version: string;
  ready: boolean;
  unavailable_reason: string | null;
  checkpoint_sha256: string | null;
  image_size: number | null;
  candidate_threshold: number | null;
  max_detections: number | null;
}

export interface ModelList {
  models: ModelInfo[];
  classes: ClassInfo[];
  device: string | null;
  limitations: string;
}

export interface ImageSize {
  width: number;
  height: number;
}

export interface BoundingBox {
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
}

export interface Prediction {
  class_id: number;
  label: string;
  confidence: number;
  box: BoundingBox;
}

export interface Timing {
  inference: number;
  server_total: number;
}

export interface DetectionResponse {
  request_id: string;
  model_id: string;
  model_version: string;
  image: ImageSize;
  candidate_threshold: number;
  predictions: Prediction[];
  timing_ms: Timing;
  limitations: string;
}

export interface TrackedPrediction extends Prediction {
  track_id: number | null;
}

export interface FrameResult {
  frame_index: number;
  timestamp_ms: number;
  width: number;
  height: number;
  predictions: TrackedPrediction[];
  inference_ms: number;
  comparison: Prediction[] | null;
}

export interface FramePage {
  job_id: string;
  offset: number;
  limit: number;
  total: number;
  frames: FrameResult[];
}

export interface VideoInfo {
  codec: string;
  width: number;
  height: number;
  duration_ms: number | null;
  source_fps: number | null;
}

export interface TrackerInfo {
  name: string;
  high_threshold: number;
  low_threshold: number;
  new_track_threshold: number;
  match_threshold: number;
  lost_seconds: number;
  duplicate_iou: number;
}

export interface VideoSummary {
  unique_observed_track_ids: number;
  track_ids_by_class: Record<string, number>;
}

export interface VideoJob {
  job_id: string;
  state: "queued" | "running" | "canceling" | "completed" | "failed" | "canceled";
  model_id: string;
  model_version: string;
  candidate_threshold: number;
  comparison_model_id: string | null;
  comparison_model_version: string | null;
  video: VideoInfo;
  tracker: TrackerInfo;
  sample_fps_requested: number;
  sample_fps_effective: number | null;
  processed_frames: number;
  expected_frames: number | null;
  failed_frames: number;
  processing_ms: number | null;
  warnings: string[];
  error: ErrorDetail | null;
  summary: VideoSummary | null;
  created_at: string;
  expires_at: string | null;
  limitations: string;
}

export interface VideoExport {
  exported_at: string;
  job: VideoJob;
  frames: FrameResult[];
}

export type ImageRegion = "left" | "center" | "right";
export type ReviewRule = "low_confidence" | "short_track" | "broken_track" | "model_disagreement";
export type ReviewStatus =
  | "unreviewed"
  | "needs_annotation"
  | "manually_confirmed"
  | "manually_rejected"
  | "uncertain";

export interface AnalysisSettings {
  report_threshold: number;
  gap_factor: number;
  low_confidence_below: number;
  short_track_frames: number;
  broken_track_seconds: number;
  broken_track_distance: number;
  broken_track_size_ratio: number;
  disagreement_confidence: number;
  disagreement_iou: number;
  max_per_rule: number;
}

export interface Evidence {
  frame_index: number;
  timestamp_ms: number;
}

export interface CoverageGap {
  before: Evidence;
  after: Evidence;
}

export interface Coverage {
  processed_frames: number;
  expected_frames: number | null;
  failed_frames: number;
  first_ms: number;
  last_ms: number;
  sample_fps_effective: number | null;
  frames_without_detections: number;
  gaps: CoverageGap[];
  warnings: string[];
}

export interface ClassComposition {
  label: string;
  detections: number;
  frames_with_class: number;
  mean_per_frame: number;
  peak_count: number;
  peak_evidence: Evidence;
}

export interface FrameCounts {
  frame_index: number;
  timestamp_ms: number;
  counts: Record<string, number>;
}

export interface TrackObservation {
  kind: "track_observation";
  track_id: number;
  label: string;
  frames_by_label: Record<string, number>;
  first_observed_ms: number;
  last_observed_ms: number;
  observed_frames: number;
  confidence_min: number;
  confidence_median: number;
  confidence_max: number;
  image_regions_observed: ImageRegion[];
  evidence: Evidence[];
}

export interface RegionChange {
  kind: "region_change";
  track_id: number;
  label: string;
  from_region: ImageRegion;
  to_region: ImageRegion;
  evidence: Evidence[];
}

export interface Statement {
  text: string;
  evidence: Evidence[];
}

export interface CandidatePrediction extends TrackedPrediction {
  frame_index: number;
  model_id: string;
}

export interface ReviewCandidate {
  candidate_id: string;
  rule: ReviewRule;
  reason: string;
  evidence: Evidence[];
  predictions: CandidatePrediction[];
}

export interface ReviewUpdate {
  status: ReviewStatus;
  note: string | null;
}

export interface ReviewRecord {
  candidate_id: string;
  status: ReviewStatus;
  note: string | null;
  reviewed_at: string | null;
}

export interface SceneReport {
  job_id: string;
  model_id: string;
  model_version: string;
  comparison_model_id: string | null;
  analysis_version: string;
  purpose: string;
  settings: AnalysisSettings;
  coverage: Coverage;
  summary: Statement[];
  composition: ClassComposition[];
  timeline: FrameCounts[];
  observations: TrackObservation[];
  region_changes: RegionChange[];
  review_candidates: ReviewCandidate[];
  candidates_found: Record<string, number>;
  reviews: ReviewRecord[];
  limitations: string[];
}

export interface ReviewEntry {
  candidate: ReviewCandidate;
  review: ReviewRecord;
}

export interface ReviewExport {
  exported_at: string;
  job: VideoJob;
  analysis_version: string;
  settings: AnalysisSettings;
  records: ReviewEntry[];
  limitations: string[];
}

export interface ClassAP {
  ap_50_95: number | null;
  ap_50: number | null;
  boxes: number;
}

export interface OverallAP {
  images: number;
  map_50_95: number | null;
  map_50: number | null;
  per_class: Record<string, ClassAP>;
}

export interface ConditionAP {
  images: number;
  map_50_95: number | null;
  map_50: number | null;
  note: string | null;
}

export interface OperatingPoint {
  precision: number | null;
  recall: number | null;
  tp: number;
  fp: number;
  fn: number;
}

export interface EvaluationSettings {
  image_size: number;
  ap_confidence_floor: number;
  ap_max_detections_per_image: number;
  operating_confidence: number;
  operating_iou: number;
}

export interface ModelReport {
  model_id: string;
  model_version: string;
  checkpoint_sha256: string;
  split: string;
  split_sha256: string;
  ground_truth_sha256: string;
  date: string;
  code_revision: string;
  hardware: string;
  settings: EvaluationSettings;
  average_precision: OverallAP;
  operating_point: Record<string, OperatingPoint>;
  conditions: Record<string, Record<string, ConditionAP>>;
}

export interface Difference {
  first: string;
  second: string;
  difference: number;
  interval_95: [number, number];
  resamples: number;
}

export interface Percentiles {
  p50_ms: number;
  p95_ms: number;
  lowest_round_p50_ms: number;
  highest_round_p50_ms: number;
}

export interface ModelSpeed {
  checkpoint_sha256: string;
  checkpoint_mb: number;
  image_size: number;
  model: Percentiles;
  total: Percentiles;
}

export interface SpeedReport {
  date: string;
  code_revision: string;
  device: string;
  hardware: string;
  batch: number;
  images: number;
  rounds: number;
  models: Record<string, ModelSpeed>;
}

export interface GroupRecall {
  objects: number;
  recall: number;
}

export interface ErrorAnalysis {
  confidence: number;
  recall_by_size: Record<string, GroupRecall>;
  recall_by_occlusion: Record<string, GroupRecall>;
  recall_by_person_source: Record<string, GroupRecall>;
  false_positive_causes: Record<string, number>;
  class_confusions: Record<string, number>;
}

export interface TrackingScores {
  idf1: number | null;
  id_switches: number;
  detection_recall: number | null;
  detection_precision: number | null;
  true_boxes: number;
  true_objects: number;
}

export interface TrackingResult {
  all: TrackingScores;
  groups: Record<string, TrackingScores>;
}

export interface TrackingInterval {
  idf1: [number, number];
  idf1_gain: [number, number];
}

export interface TrackingReport {
  split: string;
  checkpoint_sha256: string;
  date: string;
  frames: number;
  drives: number;
  chosen: TrackingResult;
  defaults: TrackingResult;
  interval_95: TrackingInterval;
}

export interface EvaluationResponse {
  baseline: ModelReport;
  finetuned: ModelReport;
  difference: Difference | null;
  finetuned_errors: ErrorAnalysis | null;
  speed: SpeedReport[];
  tracking: TrackingReport | null;
  limitations: string[];
}

// --- Research replay (M7): precomputed results for approved, recorded drives ---

export interface ResearchObject {
  track_id: number | null;
  label: string;
  confidence: number;
  box: BoundingBox;
  distance_m: number | null;
  unavailable_reason: string | null;
}

export interface ResearchFrame {
  frame_index: number;
  timestamp_ms: number;
  objects: ResearchObject[];
}

export interface ResearchMoment {
  frame_index: number;
  timestamp_ms: number;
  distance_m: number;
  closing_mps: number;
}

export interface EventCandidate {
  source_kind: "predicted_candidate";
  label: "simulated_proximity_event";
  candidate_id: string;
  track_id: number;
  object_class: string;
  start: ResearchMoment;
  end: ResearchMoment;
  evidence_frames: number[];
  estimate_kind: "camera_distance_estimate";
  matched_reference_id: string | null;
}

export interface ReferenceBox {
  frame_index: number;
  box: BoundingBox;
  distance_m: number;
}

export interface ReferenceEvent {
  source_kind: "reference_event";
  label: "reference_event";
  reference_id: string;
  object_group: string;
  start: ResearchMoment;
  end: ResearchMoment;
  evidence_frames: number[];
  boxes: ReferenceBox[];
  missed_reason: string | null;
}

export interface ScenarioSummary {
  scenario_id: string;
  name: string;
  frames: number;
  duration_ms: number;
  candidates: number;
  references: number;
  matched: number;
}

export interface DistanceScore {
  objects: number;
  coverage: number | null;
  median_abs_rel: number | null;
  mean_abs_error_m: number | null;
}

export interface EventScore {
  candidates: number;
  reference: number;
  matched: number;
  missed: number;
  false: number;
  precision: number | null;
  recall: number | null;
  start_error_median_s: number | null;
  drives_without_reference: number;
  drives_without_reference_but_with_candidates: number;
}

export interface ResearchInterval {
  precision: [number, number];
  recall: [number, number];
}

export interface OrderScore {
  pairs: number;
  accuracy: number | null;
}

export interface ResearchReport {
  split: string;
  date: string;
  detector: string;
  depth_model: string;
  drives: number;
  frames: number;
  distance: Record<string, Record<string, DistanceScore>>;
  order: Record<string, OrderScore>;
  events: Record<string, EventScore>;
  interval_95: ResearchInterval;
  missed_because: Record<string, number>;
  median_ms: Record<string, number>;
}

export interface ResearchCatalog {
  banner: string;
  event_definition: string;
  scenarios: ScenarioSummary[];
  evaluation: ResearchReport | null;
  limitations: string[];
  attribution: string;
}

export interface ResearchScenario {
  scenario_id: string;
  name: string;
  banner: string;
  research_version: string;
  detector: string;
  depth_model: string;
  width: number;
  height: number;
  frames: ResearchFrame[];
  candidates: EventCandidate[];
  references: ReferenceEvent[];
  limitations: string[];
}
