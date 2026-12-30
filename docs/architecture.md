# Architecture

This page describes the parts of the project and the reasons for the main decisions.

```text
ml/configs/baseline.yaml   pinned model: URL, size, SHA-256, inference settings
        |
ml/checkpoints.py          download, then verify size and hash before any load
        |
ml/inference.py            real YOLO run --> ml/taxonomy.py (COCO -> 7 classes)
                                         --> ml/geometry.py (box checks, IoU)
```

```text
data/raw archives --SHA-256 check--> ml/bdd.py (parse, map, clean labels)
                                          |
                                     ml/splits.py (seeded, group-disjoint) <--> split_lock.json
                                          |
                                     ml/prepare_dataset.py --> data/processed/bdd100k
                                          |                         |
                                     ml/audit_dataset.py       ml/evaluate.py + ml/metrics.py
```

```text
POST /api/v1/detections --> backend/app/main.py      request ID, host/origin checks, size limit
                                |
                            routes/detections.py     typed request and response
                                |
                            services/detector.py     bounded queue, one worker thread
                                |
                            services/images.py       check header, decode, orient, drop metadata
                                |
                            ml/inference.py          same code path as the evaluation
```

```text
POST /api/v1/videos --> services/video_decoder.py   check the MP4, then return a job ID at once
                                |
                        services/jobs.py            one video thread; at most two clips wait
                                |
        for each sampled frame: decode --> detect --> ml/tracking.py (ByteTrack) --> preview JPEG
                                |
                        results in memory, previews in artifacts/jobs, both deleted after 2 hours

GET .../analysis --> services/report.py --> scene_analytics.py     counts, track histories, gaps, sentences
                                        --> review_candidates.py   fixed rules that pick moments to check
PATCH .../review/{candidate} --> a separate record; predictions and report never change
```

```text
ml/evaluate_research.py (run by hand, approved Argoverse 2 drives only)
  pictures + calibration --> detector + tracker + ml/depth.py --> ml/spatial.py (distance or "unavailable")
                                                              --> ml/events.py  (candidates)
  labels + LiDAR ----------> ml/events.py (reference) --> compare --> artifacts/research, research_test.json
                                                                                  |
GET /api/v1/research/... --> services/research.py   reads those files; no model, no upload
```

```text
frontend/app (pages) --> components/ImageAnalysis.tsx   photo, model, filters and results
                                |
                         lib/detections.ts   visible(): one filter for boxes, counts, table and export
                         lib/api.ts          typed requests and readable errors
```

| Decision | Reason |
|---|---|
| Hash before load | A `.pt` file is a Python pickle, and unpickling can run code |
| Map classes by name | An index-based map breaks silently if a model orders its classes differently |
| Reject unknown dataset labels | Dropping them silently would teach the model that real objects are background |
| Turn off Ultralytics analytics, downloads and auto-install | They are on by default; results should depend only on the locked environment |
| Freeze split hashes in Git | Any later change to the splits is visible and stops the evaluation |
| Check data against the lock before evaluating | Edited or outdated data must stop the run, not produce a plausible score |
| Never replace a report without `--overwrite` | Reports are not in Git, so a lost one cannot be recovered |
| Keep scores down to 0.001 for AP | AP summarizes the whole precision-recall curve; a high cut-off would remove part of it |
| Decode and infer in one background thread | Both would block the event loop; one loaded model must not run in two threads |
| Refuse work when the queue is full (503) | A growing queue would use more and more memory and time out anyway |
| Read the image size before decoding | A tiny file can describe an enormous image |
| Serve both models at 960 pixels | It matches the held-out comparison, so the two models can be compared fairly |
| Keep a missing model visible as unavailable | The fine-tuned weights are private, so a fresh clone has only the baseline |
| Filter in the browser, not the API | The slider responds at once, and no detection is lost |
| Position boxes in percent | They stay aligned at every display size |
| Cancel the old request when a new photo is chosen | A late answer must never appear on the wrong photo |
| Hand-written TypeScript types, checked by a test | The generator tools do not support TypeScript 6 yet |
| Return a job ID instead of waiting | Long requests time out, and progress and cancel need a job to refer to |
| Send video frames to the image worker one at a time | The model stays single-threaded, and photos are still answered between frames |
| Take times from the file, never from frame number / fps | Phone videos often have an uneven frame rate |
| Allow only the MP4 reader and local files in FFmpeg | A disguised playlist could otherwise open other files or addresses |
| Track vehicles, people, two-wheelers and lights separately | A truck/car mix-up keeps its ID, but a rider's ID cannot jump to the motorcycle |
| Build the report from saved predictions with fixed settings | The same clip always gives the same report, and display filters cannot change it |
| Fill fixed sentences instead of generating text | Every statement can be traced to a count, and every finding to a frame |
| Keep reviews apart from predictions | A person's opinion must not turn into model output or ground truth |
| Precompute the research replay | The page cannot turn an upload or live picture into an event |
| Report a distance only if two methods agree | A missing answer is better than a confident wrong one |
| Keep a reviewed clip after leaving the page | Closing a tab must not destroy a person's work; it still expires after 2 hours |
| Change the picture and its boxes together after loading | Boxes must never appear on a different frame |
| Optional `ml` dependency group | CI and unit tests stay fast without the large PyTorch install |
