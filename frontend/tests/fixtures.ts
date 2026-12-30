import type { DetectionResponse, FrameResult, ModelList, Prediction, SceneReport, VideoJob } from "@/types/api";

// Made-up values for tests. They are not model results.
const box = { x_min: 0.1, y_min: 0.2, x_max: 0.5, y_max: 0.8 };

export const predictions: Prediction[] = [
  { class_id: 3, label: "person", confidence: 0.4, box },
  { class_id: 0, label: "car", confidence: 0.9, box },
  { class_id: 0, label: "car", confidence: 0.25, box },
  { class_id: 6, label: "traffic_light", confidence: 0.1, box },
];

export const result = (model_id = "finetuned", items = predictions): DetectionResponse => ({
  request_id: `request-${model_id}`,
  model_id,
  model_version: `${model_id}-v1`,
  image: { width: 1000, height: 500 },
  candidate_threshold: 0.05,
  predictions: items,
  timing_ms: { inference: 12.3, server_total: 20.1 },
  limitations: "test",
});

const model = (model_id: string, ready: boolean) => ({
  model_id,
  model_version: `${model_id}-v1`,
  ready,
  unavailable_reason: ready ? null : "Not installed.",
  checkpoint_sha256: null,
  image_size: 960,
  candidate_threshold: 0.05,
  max_detections: 300,
});

export const catalog = (finetunedReady = true): ModelList => ({
  models: [model("baseline", true), model("finetuned", finetunedReady)],
  classes: ["car", "truck", "bus", "person", "bicycle", "motorcycle", "traffic_light"].map(
    (label, class_id) => ({ class_id, label }),
  ),
  device: "cpu",
  limitations: "test",
});

export const job = (changes: Partial<VideoJob> = {}): VideoJob => ({
  job_id: "job1",
  state: "completed",
  model_id: "finetuned",
  model_version: "finetuned-v1",
  candidate_threshold: 0.05,
  comparison_model_id: null,
  comparison_model_version: null,
  video: { codec: "h264", width: 1000, height: 500, duration_ms: 600, source_fps: 10 },
  tracker: {
    name: "ByteTrack",
    high_threshold: 0.25,
    low_threshold: 0.1,
    new_track_threshold: 0.25,
    match_threshold: 0.8,
    lost_seconds: 1.5,
    duplicate_iou: 1,
  },
  sample_fps_requested: 5,
  sample_fps_effective: 5,
  processed_frames: 3,
  expected_frames: 3,
  failed_frames: 0,
  processing_ms: 1200,
  warnings: [],
  error: null,
  summary: { unique_observed_track_ids: 2, track_ids_by_class: { car: 2 } },
  created_at: "2026-01-01T00:00:00Z",
  expires_at: "2026-01-01T02:00:00Z",
  limitations: "test",
  ...changes,
});

// Frame n holds one car with track ID n + 10, so a mix-up between frames is visible.
export const frames: FrameResult[] = [0, 1, 2].map((index) => ({
  frame_index: index,
  timestamp_ms: index * 200,
  width: 1000,
  height: 500,
  predictions: [{ class_id: 0, label: "car", confidence: 0.9, box, track_id: index + 10 }],
  inference_ms: 5,
  comparison: null,
}));

const at = (frame_index: number) => ({ frame_index, timestamp_ms: frame_index * 200 });

export const report: SceneReport = {
  job_id: "job1",
  model_id: "finetuned",
  model_version: "finetuned-v1",
  comparison_model_id: null,
  analysis_version: "scene-v1",
  purpose: "post-drive review",
  settings: {
    report_threshold: 0.25,
    gap_factor: 1.5,
    low_confidence_below: 0.35,
    short_track_frames: 2,
    broken_track_seconds: 1.5,
    broken_track_distance: 1,
    broken_track_size_ratio: 2,
    disagreement_confidence: 0.6,
    disagreement_iou: 0.5,
    max_per_rule: 20,
  },
  coverage: {
    processed_frames: 3,
    expected_frames: 3,
    failed_frames: 0,
    first_ms: 0,
    last_ms: 400,
    sample_fps_effective: 5,
    frames_without_detections: 0,
    gaps: [],
    warnings: [],
  },
  summary: [{ text: "Car: highest count 1.", evidence: [at(2)] }],
  composition: [
    {
      label: "car",
      detections: 3,
      frames_with_class: 3,
      mean_per_frame: 1,
      peak_count: 1,
      peak_evidence: at(0),
    },
  ],
  timeline: [0, 1, 2].map((i) => ({ ...at(i), counts: { car: 1 } })),
  observations: [],
  region_changes: [],
  review_candidates: [1, 2].map((i) => ({
    candidate_id: `short_track-f${i}`,
    rule: "short_track",
    reason: `Car #${i + 10} was tracked in only 1 frame.`,
    evidence: [at(i)],
    predictions: frames[i]!.predictions.map((p) => ({ ...p, frame_index: i, model_id: "finetuned" })),
  })),
  candidates_found: { low_confidence: 0, short_track: 2, broken_track: 0 },
  reviews: [1, 2].map((i) => ({
    candidate_id: `short_track-f${i}`,
    status: "unreviewed",
    note: null,
    reviewed_at: null,
  })),
  limitations: ["Offline research only."],
};
