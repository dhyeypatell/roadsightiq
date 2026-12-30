# API

A local FastAPI service for offline image and clip analysis. Start it with
`uv run uvicorn backend.app.main:app --port 8000`. Interactive documentation is at `/docs`.

| Route | Purpose |
|---|---|
| `GET /health` | The process is running |
| `GET /ready` | 200 if the baseline model is loaded, otherwise 503 |
| `GET /api/v1/models` | Both models, their versions and whether they are available; the seven classes |
| `POST /api/v1/detections` | Detect objects in one image. Form fields: `image`, `model_id` (`baseline` or `finetuned`) |
| `POST /api/v1/videos` | Queue an MP4 clip. Form fields: `video`, `model_id`, `sample_fps` (1 to 5, default 5), `compare` (also run the other model, default false). Returns 202 |
| `GET /api/v1/videos/{id}` | State, progress and, when completed, a summary |
| `GET /api/v1/videos/{id}/frames?offset=0&limit=20` | Predictions and track IDs per analyzed frame, at most 50 at a time |
| `GET /api/v1/videos/{id}/frames/{index}/image` | The analyzed frame as a JPEG |
| `GET /api/v1/videos/{id}/export` | Job, settings and all frames as JSON |
| `GET /api/v1/videos/{id}/analysis` | Post-drive report and review candidates, with the reviews saved so far |
| `PATCH /api/v1/videos/{id}/review/{candidate_id}` | Save `{"status": ..., "note": ...}` for one candidate |
| `GET /api/v1/videos/{id}/review/export` | Candidates, original predictions and reviews as JSON |
| `GET /api/v1/research/scenarios` | Approved recordings, the event definition and the saved test result |
| `GET /api/v1/research/scenarios/{id}` | One recording: estimates, candidates and, separately, reference events |
| `GET /api/v1/research/scenarios/{id}/frames/{index}/image` | One frame of a recording as JPEG |
| `POST /api/v1/videos/{id}/cancel` | Stop before the next frame |
| `DELETE /api/v1/videos/{id}` | Delete a finished job |
| `GET /api/v1/evaluation` | The saved held-out comparison, or 404 if it has not been generated |

```
curl -F image=@photo.jpg -F model_id=baseline http://localhost:8000/api/v1/detections
```

## Reading a detection result

- `box` holds fractions of the image, from the top-left corner. Multiply x by the width and y by the height.
- `image` is the size **after** applying the photo's orientation tag. Boxes refer to that upright image.
- All candidates with a score of at least `candidate_threshold` (0.05) are returned, up to 300. Filter for
  display; 0.25 is the threshold chosen in `docs/experiments.md`.
- `timing_ms.inference` is the network alone. `server_total` starts when the upload is complete and includes
  waiting, decoding and converting the boxes.
- An empty list means that no supported prediction was returned, not that the road is clear.

## Reading a video result

- A job is `queued`, `running`, `canceling`, `completed`, `failed` or `canceled`. Frames and export are
  available only when it is `completed`.
- `timestamp_ms` comes from the video's own timestamps, starting at its first frame.
- Tracking settings are in `ml/configs/tracking.yaml`. A new track needs a confidence of 0.45.
- `track_id` is valid only within the clip. It is null when the tracker has not confirmed an object, which is
  normal for its first frame. IDs can be lost or reassigned.
- `failed_frames` counts damaged source frames that were skipped. `warnings` explains incomplete results.

**Report.** It counts only predictions at `settings.report_threshold` (0.25) or higher. Every item lists the
frames it comes from. `image_regions_observed` are thirds of the picture, not lanes. A gap is a part of the
clip that was not analyzed, so what happened there is unknown. `candidates_found` gives the number per rule
before the limit of 20; a rule that did not run is absent.

**Review.** `status` is `unreviewed`, `needs_annotation`, `manually_confirmed` (the output looks right),
`manually_rejected` (it looks wrong; for a broken track: both IDs are one object) or `uncertain`. The note has
at most 500 characters. Reviews are kept in memory with the clip and are lost when it expires or the server
stops, so export them. They are opinions, not ground truth.

**Clip limits:** MP4 with H.264 or H.265, 50 MB, 30 seconds, 1920 x 1080 (or portrait), 150 analyzed frames.
One clip runs and two can wait. Uploads are deleted after processing and results after 2 hours. Sound is
never read.

## Limits (configurable, see `backend/app/config.py`)

JPEG or PNG, 10 MB, 20 megapixels, each side between 16 and 10,000 pixels. One image is processed at a time
and up to three more wait. Uploads are not kept.

## Errors

Every error has the same shape. `request_id` is also in the `X-Request-ID` header and the server log.

```json
{"request_id": "...", "error": {"code": "unsupported_image", "message": "Upload a valid JPEG or PNG image."}}
```

| Status | Codes |
|---|---|
| 400 | `empty_file`, `bad_request` |
| 404 | `unknown_model`, `unknown_job`, `unknown_frame`, `unknown_candidate`, `unknown_scenario`, `no_recording`, `invalid_recording`, `expired`, `no_evaluation`, `not_found` |
| 409 | `not_completed`, `still_active`, `already_finished` |
| 413 | `too_large`, `too_many_pixels`, `too_long`, `too_many_frames` |
| 415 | `unsupported_image`, `unsupported_video`, `unsupported_codec` |
| 422 | `invalid_request`, `corrupt_image`, `corrupt_video`, `bad_timestamps`, `size_changes`, `too_small` |
| 503 | `busy` (with `Retry-After`), `storage_full`, `model_unavailable`; failed jobs can also report `timeout` |
| 500 | `internal_error`, `invalid_report` |

A request with an unexpected `Host` header gets a plain-text 400.
