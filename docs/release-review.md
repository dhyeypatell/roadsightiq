# Release review (M8)

What was checked before a first publication, with evidence. This is a project record, not a safety
certification and not legal advice.

## Checks that were run

| Check | Result |
|---|---|
| README setup in a new clone (Windows, packages partly from the local cache) | Worked; 205 Python tests passed, 1 skipped because the optional depth model was not downloaded |
| Interface in the same clone: install, lint, types, tests, build | Passed, 36 tests |
| The Python steps of the CI workflow on Ubuntu 24.04 (WSL), without the `ml` packages | Passed; 173 tests passed, 33 skipped |
| Browser tests with the real API and both models | 11 passed |
| 201 numbers in the tables of `experiments.md` against the saved reports | All match |
| Files and the whole development history searched for keys, passwords, personal paths, media, data and weights | None found; the only pictures were the two copies of the synthetic drawing. M8 adds the README picture |
| Known vulnerabilities, `npm audit` | None |
| Known vulnerabilities, `pip-audit` | One, in Pillow; see below. PyTorch and torchvision could not be checked, because their CUDA builds are not on PyPI |
| Terms of BDD100K, Argoverse 2, Ultralytics, Depth Anything V2 Small and the demo clip | Read again; no change since the first review |

No test set was scored again.

## Definition of done (from the project plan)

| Requirement | Status | Evidence |
|---|---|---|
| Fresh clone works with documented commands | Met on Windows | Table above. On Linux only the fast Python checks were run |
| Data and model licenses documented; preparation reproducible; splits audited | Met | `THIRD_PARTY_NOTICES.md`, `dataset-card.md`, `ml/configs/split_lock.json` |
| Baseline and fine-tuned models give real results | Met | `test_api_matches_the_evaluated_pipeline`. A clone has only the baseline |
| Held-out report with support counts and limits | Met | `experiments.md`, `model-card.md` |
| Upload, boxes, filters and export | Met | `e2e/app.spec.ts` |
| MP4 processing with real timestamps, track IDs and error handling | Met | `test_videos.py`, `test_video_decoder.py`, `e2e/video.spec.ts` |
| Honest tracking evaluation | Met | 19 labeled test drives, `experiments.md` |
| Report with evidence links | Met | `test_every_reference_points_to_a_real_frame_and_box` |
| Reproducible review candidates; predictions never change | Met | `test_ids_are_unique_and_repeatable`, `test_review_is_stored_apart_from_the_predictions` |
| Descriptive feedback only; no score or instruction | Met | `test_no_safety_or_driving_language` |
| Isolated research replay that abstains when unsure | Met | `test_research_routes_only_read`, `test_uploads_cannot_produce_events_or_distances` |
| Independent evaluation of distances and events | Met, with weak results | 8 of 14 events found, 7 false |
| No live camera, vehicle link, alert or notification | Met | Searched the interface for camera, sound, vibration and notification code: none |
| Tests for data, ML, media, API, interface and browser | Met | Table above |
| Documentation and safe demo media | Met | This folder; the demo video is not in this repository |
| No unsupported claims | Met | Distances are given with their errors and only for approved recordings |
| No unauthorized data, weights or private information; no paid services | Met as far as a search can show | History search above |

## Demo media

The source is a CC0 dashcam recording (see `THIRD_PARTY_NOTICES.md`). `scripts/make_demo_clip.py` cuts a
section without close pedestrians, shrinks it to 640 x 360, blurs plates and heads, and drops sound and
metadata. Samples of the result were viewed (2.5 per second, and 10 per second where cars pass close by): no plate could be read and no face recognized.
`frontend/demo.config.ts` records the app with the public baseline model only. It hides the fine-tuned weights
and the Argoverse 2 pictures.

```
uv run python -m scripts.make_demo_clip <recording.mp4> artifacts/demo/demo_clip.mp4 --start 8.5 --end 18.2
cd frontend
DEMO_CLIP=../artifacts/demo/demo_clip.mp4 npm run demo                 # Bash
$env:DEMO_CLIP = "../artifacts/demo/demo_clip.mp4"; npm run demo       # PowerShell
```

The video is written to `frontend/test-results/`.

The README picture is a separate screenshot of the same recording with the baseline model. It is not blurred, but
it was enlarged and checked: no plate can be read and no person recognized.

## Outstanding risks

| Risk | Effect | What to do |
|---|---|---|
| GitHub CI has never run | The interface steps have not been tried on Linux, so the first run may fail | Read the first run before sharing the link |
| License of weights trained on BDD100K is unresolved. Ultralytics says that open-sourcing includes model weights "where applicable" | The fine-tuned model cannot be published safely, and it is unclear whether its results may be shown without it | Keep the weights private; ask Ultralytics and UC Berkeley before publishing them or hosting the app |
| Pillow 13.0.0, CVE-2026-137940 (crash through `ImageMath` with a crafted TIFF); no fixed version yet | Not reachable here: the app accepts only JPEG and PNG, refuses 32-bit pictures and never uses `ImageMath` | Update Pillow when a fix is released |
| No login, rate limit or time limit per image | Unsafe on a network | Run it on one computer only |
| All three test sets are used up | Further tuning cannot be measured honestly with them | A new model or method needs new test data |
| Events rest on 14 examples, and each model was trained once | Wide uncertainty | Read results with their intervals |
| Scores come from a class-boosted subset and a few cities | Other places, cameras and weather may do worse | Test there before claiming anything |
