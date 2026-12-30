# Experiment log

All results come from real runs. Full reports are saved in `artifacts/evaluations/` (not in Git).

## E1: pretrained baseline on validation

**Question:** how well does YOLO26n, trained only on COCO, detect our seven classes in BDD100K scenes?

| Setting | Value |
|---|---|
| Model | `yolo26n-coco-v8.4.0`, SHA-256 `9b09cc8b...` |
| Data | `val`, 500 images, split hash `9d37dff2...` |
| Input / hardware | 640 px, RTX 5060 Laptop GPU |
| Software | torch 2.16.0+cu132, ultralytics 8.4.254, pycocotools 2.0.11 |
| Command | `uv run python -m ml.evaluate` |

| Class | AP@50:95 | AP@50 | Precision* | Recall* | True boxes |
|---|---:|---:|---:|---:|---:|
| car | 0.289 | 0.515 | 0.863 | 0.373 | 5,058 |
| truck | 0.216 | 0.292 | 0.411 | 0.309 | 217 |
| bus | 0.238 | 0.298 | 0.484 | 0.330 | 91 |
| person | 0.193 | 0.406 | 0.832 | 0.270 | 918 |
| bicycle | 0.066 | 0.202 | 0.778 | 0.080 | 87 |
| motorcycle | 0.063 | 0.117 | 0.562 | 0.097 | 93 |
| traffic_light | 0.041 | 0.122 | 0.523 | 0.069 | 1,492 |
| **mean / overall** | **0.158** | **0.279** | 0.802 | 0.296 | 7,956 |

\* At confidence 0.25 and IoU 0.5. This confidence was fixed in advance, not tuned.

| Time of day | Images | mAP@50:95 |
|---|---:|---:|
| daytime | 273 | 0.168 |
| night | 183 | 0.125 |
| dawn/dusk | 41 | 0.193 |

**Reading the results**
- The model misses far more than it invents: 5,603 missed boxes against 580 false positives.
- Traffic lights are weakest: about 93% were missed at this confidence.
- Night scored lower than daytime. The groups also differ in class mix, so darkness alone may not explain it.
- Dawn/dusk has only 41 images, with 3 bicycle and 6 motorcycle boxes, so its score is unreliable. Weather
  and scene groups have the same problem; they are in the JSON report but no conclusions are drawn.

**Evaluator cross-check.** Ultralytics' own validator gave mAP@50 of 0.279 (ours: 0.279) and mAP@50:95 of
0.166 (ours: 0.158) on the same images. It computes AP slightly differently and allows more detections per
image. Later comparisons must use `ml/evaluate.py` for both models.

**Repeat run.** After a code review added split, label and image checks, the run was repeated as
`baseline_val_recheck.json`. Every metric was identical, and no invalid boxes were dropped.

**Not measured here:** latency (see E2) and the held-out split, which no model has been run on.

## E2: fine-tuning YOLO26n on 3,000 road images

**Question:** does training on BDD100K road scenes improve on the COCO-only baseline (E1)?

| Setting | Value |
|---|---|
| Run | `yolo26n-640-e40`, checkpoint SHA-256 `25bea90f...` |
| Start | Pinned baseline; all 7 class rows kept by matching COCO names |
| Data | `train`, 3,000 images, split hash `f67f8721...` |
| Settings | `ml/configs/finetune.yaml`: 640 px, batch 16, AdamW, seed 20261225 |
| Cost | 40 epochs in 23.8 minutes, 2.6 GiB peak GPU memory |
| Selected epoch | Best validation mAP by Ultralytics (epoch 39); later gains were very small |
| Commands | `uv run python -m ml.train --name yolo26n-640-e40`, then `uv run python -m ml.evaluate --run yolo26n-640-e40` |

Both models were scored by `ml/evaluate.py` on the same 500 `val` images.

| Class | AP@50:95 before | after | Recall* before | after | Precision* before | after |
|---|---:|---:|---:|---:|---:|---:|
| car | 0.289 | 0.392 | 0.373 | 0.620 | 0.863 | 0.771 |
| truck | 0.216 | 0.272 | 0.309 | 0.401 | 0.411 | 0.554 |
| bus | 0.238 | 0.307 | 0.330 | 0.352 | 0.484 | 0.640 |
| person | 0.193 | 0.207 | 0.270 | 0.398 | 0.832 | 0.656 |
| bicycle | 0.066 | 0.094 | 0.080 | 0.172 | 0.778 | 0.600 |
| motorcycle | 0.063 | 0.090 | 0.097 | 0.194 | 0.562 | 0.643 |
| traffic_light | 0.041 | 0.120 | 0.069 | 0.381 | 0.523 | 0.620 |
| **mean / overall** | **0.158** | **0.212** | 0.296 | 0.531 | 0.802 | 0.728 |

\* At confidence 0.25 and IoU 0.5. Mean AP@50 rose from 0.279 to 0.388.

| Time of day | Images | mAP@50:95 before | after |
|---|---:|---:|---:|
| daytime | 273 | 0.168 | 0.217 |
| night | 183 | 0.125 | 0.193 |

**Reading the results**
- AP rose for every class. The model finds more objects but also invents more: false positives rose from
  580 to 1,580, and precision fell for car, person and bicycle.
- The gain for `person` is small, and almost half of all labeled objects are still missed.
- Snowy images (43) did not improve measurably: 0.219 to 0.221.
- **These are validation results, and validation was used to pick the epoch, so they are slightly
  optimistic.** The held-out comparison is the final answer and has not been run.

**Confidence threshold.** On `val`, 0.25 gave the best overall F1 (0.614) among steps of 0.05 from 0.05 to
0.90, so it stays the display threshold.

**Speed (60 images, batch 1, 6 alternating rounds).** "Total" includes reading and decoding the image.

| Device | Model | Network p50 / p95 (ms) | Range of round medians | Total p50 / p95 (ms) |
|---|---|---:|---:|---:|
| RTX 5060 Laptop | baseline | 20.6 / 38.3 | 18.7-34.5 | 30.0 / 50.7 |
| RTX 5060 Laptop | fine-tuned | 22.8 / 40.2 | 18.2-34.2 | 34.3 / 51.6 |
| Ryzen 7 260 CPU | baseline | 33.5 / 43.9 | 30.9-42.2 | 41.2 / 52.6 |
| Ryzen 7 260 CPU | fine-tuned | 31.9 / 38.7 | 31.4-33.3 | 39.1 / 46.5 |

The architecture is the same, and the differences are smaller than the spread between rounds, so no speed
difference is claimed. A first benchmark timed the models one after the other and wrongly suggested that
the fine-tuned model was much slower; it was replaced by alternating rounds. GPU timing varies a lot on
this laptop, and the cause was not found.

## E3: input size 960 instead of 640

**Question:** about half the labeled objects are small. Does a larger input help, and what does it cost?

Only `--imgsz 960` differs from E2. Run `yolo26n-960-e40`, checkpoint SHA-256 `f494f144...`: 40 epochs in
40.3 minutes, 6.2 GiB peak GPU memory, best epoch 30. The baseline was also scored at 960, because a
comparison is only fair when both models receive the same preprocessing.

| AP@50:95 on `val` | Baseline 640 | Baseline 960 | Fine-tuned 640 | Fine-tuned 960 |
|---|---:|---:|---:|---:|
| car | 0.289 | 0.334 | 0.392 | 0.437 |
| truck | 0.216 | 0.245 | 0.272 | 0.322 |
| bus | 0.238 | 0.287 | 0.307 | 0.325 |
| person | 0.193 | 0.247 | 0.207 | 0.264 |
| bicycle | 0.066 | 0.090 | 0.094 | 0.144 |
| motorcycle | 0.063 | 0.082 | 0.090 | 0.154 |
| traffic_light | 0.041 | 0.084 | 0.120 | 0.185 |
| **mean** | **0.158** | **0.196** | **0.212** | **0.262** |
| mean AP@50 | 0.279 | 0.344 | 0.388 | 0.481 |
| Precision / recall* | 0.802 / 0.296 | 0.799 / 0.360 | 0.728 / 0.531 | 0.754 / 0.610 |
| Day / night | 0.168 / 0.125 | 0.218 / 0.139 | 0.217 / 0.193 | 0.273 / 0.236 |

\* At confidence 0.25, which also gave the best F1 for both fine-tuned models.

| Speed, 50 images, 6 alternating rounds | GPU network p50 / p95 | CPU network p50 / p95 | CPU total p50 |
|---|---:|---:|---:|
| Baseline 640 | 12.2 / 23.9 ms | 23.8 / 28.6 ms | 29.5 ms |
| Fine-tuned 640 | 12.4 / 25.8 ms | 23.8 / 28.4 ms | 29.2 ms |
| Fine-tuned 960 | 12.7 / 21.2 ms | 39.2 / 45.9 ms | 46.3 ms |

**Reading the results**
- Input size and training each help. At 960, training adds 0.066 mAP (0.196 to 0.262); the often-quoted
  gap of 0.104 against the 640 baseline mixes both effects.
- `person` gains more from input size than from training: at 960, training adds only 0.017.
- On the 43 snowy images the fine-tuned model is *worse* than the 960 baseline (0.297 against 0.329).
  The group is too small to conclude much, but it is worth checking later.
- The baseline was timed at 960 later (reports `speed_960_cuda` and `speed_960_cpu`). Taking
  turns, both models were equally fast: median network time 9.6 and 9.4 ms on the GPU, 33.0 and 33.6 ms
  on the CPU. Times from different sessions should not be compared.
- 960 costs about 65% more network time on the CPU. On the GPU no difference was measurable.
- Each setting was trained once with one seed, so small differences could change in another run.

**Decision:** `yolo26n-960-e40` with confidence 0.25, chosen on `val` only.

## Final held-out comparison: plan written before running

- **Main comparison:** baseline at 960 against `yolo26n-960-e40` at 960, on the 500 `holdout` images.
- **For reference:** baseline at 640 and `yolo26n-640-e40` at 640.
- **Fixed in advance:** confidence 0.25, IoU 0.5, `ml/evaluate.py`, mAP@50:95 as the main measure.
- **Uncertainty:** 95% interval of the main mAP difference from resampling the images.
- Results are reported whatever they show. No model, threshold or setting changes afterwards.

## Final held-out comparison: results

Run once, as planned above, with no uncommitted code changes. 500 images, split hash `8fd19a18...`.

| AP@50:95 on `holdout` | Baseline 640 | **Baseline 960** | Fine-tuned 640 | **Fine-tuned 960** | True boxes |
|---|---:|---:|---:|---:|---:|
| car | 0.285 | 0.321 | 0.385 | 0.430 | 5,286 |
| truck | 0.198 | 0.202 | 0.246 | 0.286 | 204 |
| bus | 0.185 | 0.228 | 0.231 | 0.258 | 96 |
| person | 0.179 | 0.240 | 0.198 | 0.265 | 902 |
| bicycle | 0.048 | 0.058 | 0.061 | 0.077 | 82 |
| motorcycle | 0.121 | 0.100 | 0.178 | 0.210 | 69 |
| traffic_light | 0.050 | 0.081 | 0.137 | 0.199 | 1,474 |
| **mean** | 0.152 | **0.176** | 0.205 | **0.246** | 8,113 |
| mean AP@50 | 0.290 | 0.340 | 0.388 | 0.465 | |
| Precision / recall at 0.25 | 0.796 / 0.292 | 0.792 / 0.356 | 0.733 / 0.543 | 0.755 / 0.615 | |
| Day / night | 0.171 / 0.144 | 0.201 / 0.147 | 0.220 / 0.202 | 0.264 / 0.230 | |

**Main result:** at the same 960 input, fine-tuning raised mAP@50:95 by **0.071** (0.176 to 0.246). The 95%
interval from 1,000 image resamples is **0.056 to 0.084**. It covers the choice of images, not differences
between training seeds, because each model was trained once.

- AP rose for every class, but `bicycle` (82 boxes) and `motorcycle` (69) have too few examples for firm
  conclusions.
- Scores are a little below validation (0.246 against 0.262), as expected after choosing on validation.
- The snowy-image drop seen on `val` did not repeat: 0.173 to 0.222 on 42 held-out images.
- False positives rose from 757 to 1,620, and precision fell from 0.792 to 0.755.

**What the final model gets wrong** (confidence 0.25, IoU 0.5)

| Labeled objects | Count | Found |
|---|---:|---:|
| small (under 32x32 px) | 4,141 | 45% |
| medium | 2,802 | 73% |
| large | 1,170 | 91% |
| occluded / not occluded | 4,503 / 3,610 | 54% / 71% |
| pedestrians / riders | 814 / 88 | 51% / 39% |

| Cause of the 1,620 false positives | Count |
|---|---:|
| Box near a same-class object, but poorly placed | 900 |
| No labeled object there (some may be unlabeled real objects) | 512 |
| Wrong class, mostly car/truck/bus mix-ups | 168 |
| Second box on an object already found | 40 |

Four of the worst images were viewed. The misses were distant pedestrians along a pavement, parked bicycles
at night, small distant traffic lights, and dark parked cars at night. Where parked cars overlapped, one box
sometimes covered two of them.

**The held-out split is now used.** It must not guide any later model choice. A new training cycle needs a
new held-out set.

## M5: tracking on Argoverse 2

**Data.** 30 validation drives of about 16 seconds were drawn with a fixed seed: 10 to choose settings and 20
to test. The detector was never trained on this dataset. Labels come 10 times per second; every second one was
used, to match the app's 5 frames per second. Files were compared with the MD5 values the server lists.

**Labels.** Argoverse labels are 3D boxes, so `ml/argoverse.py` projects them onto the front camera picture.
The resulting 2D boxes are looser than hand-drawn ones. Labels were ignored if they were under 25 px tall, had
fewer than 5 LiDAR points or were less than 30% visible.

**Decisions made before the test drives were scored**
- The overlap needed for a match was lowered from 0.5 to 0.3 for people and two-wheelers, after viewing
  development pictures: the projected boxes were much wider than the person, or behind a moving one.
- The search range was widened, because the first best settings were at its edge.
- One test drive was removed. It passes within 5 m of a development drive's route, about an hour apart.
- The first test run stopped before giving any score, because one drive lacks a camera picture. That moment
  is now skipped.

**Settings.** 144 combinations were compared by IDF1 on the development drives. The best ones were nearly tied
(0.584 to 0.587), so the exact values matter little.

| Test result (19 drives, 1,498 frames) | Objects | IDF1, default to chosen | ID switches, default to chosen | Boxes found |
|---|---:|---:|---:|---:|
| Vehicles | 438 | 0.638 to 0.666 | 224 to 168 | 66% |
| People | 165 | 0.251 to 0.287 | 50 to 24 | 19% |
| Two-wheelers | 8 | 0.120 to 0.120 | 0 to 0 | 6% |
| **All** | 611 | 0.572 to **0.601** | 274 to **192** | 54% |

IDF1 is the share of boxes that carry the right identity over a whole drive. The 95% interval from resampling
whole drives is 0.535 to 0.658. The gain over the library defaults is 0.029 (0.016 to 0.042), and 15 of the 19
drives improved. Eight two-wheelers are too few for a conclusion.

**What limits the score.** Mostly missed objects, not mixed-up IDs: 74% of tracked boxes had the right identity,
but only 54% of labeled boxes were found. Predictions on real objects that Argoverse does not label, such as
cars far from the road, count as errors. On the demo clip the chosen settings gave 28 IDs instead of 42; that
clip has no labels, so this is an observation and not a score.

**The test drives are now used** and must not guide later tracker choices.

## M6: do the review rules find real problems?

The post-drive report lists moments where a person should check the model. `scripts/check_review_rules.py`
applied the rules to the 10 labeled Argoverse 2 development drives and compared each candidate with the labels.
The test drives were not read. "Unclear" means that the labels cannot decide, for example at hidden objects.

| Rule (chosen cutoffs) | Candidates | Really wrong | Fine | Unclear | Wrong, of those decided |
|---|---:|---:|---:|---:|---:|
| Low confidence: median below 0.35 | 478 | 342 | 89 | 47 | **79%** |
| *All reported objects, for comparison* | 1,604 | 792 | 628 | 184 | *56%* |
| Short track: at most 2 frames | 23 | 12 | 8 | 3 | 60% |
| *All tracks away from the clip's ends, for comparison* | 121 | 39 | 25 | 57 | *61%* |
| Broken track: next ID within 1.5 s and one box size | 9 | 2 | 1 | 6 | too few |

| Only one model reported it, at 0.60 or higher | Candidates | The other model missed it | False detection | Unclear |
|---|---:|---:|---:|---:|
| Fine-tuned only | 110 | 35 | 47 | 28 |
| Baseline only | 65 | 17 | 45 | 3 |

- **Low confidence is a useful signal; a short track is not.** The short-track rule is kept because the project plan
  suggests it and it lists few items, but it did no better than chance here.
- "Wrong" is overstated for every row. Argoverse does not label objects far from the road, and its converted
  boxes are loose, so some correct detections do not match a label.
- The cutoffs were chosen on these same drives, so expect somewhat lower values on other footage.
- This measures how useful the list is for a reviewer. It is not detection accuracy.

## M7: distance and "closing in" events from one camera

**Question.** Can one camera estimate distances well enough to notice objects the car is closing in on? The
method is described in [research-replay.md](research-replay.md).

**Data.** Argoverse 2 validation drives, front camera, 5 frames per second. Development: the 10 tracking
development drives. Test: 24 drives that were used for nothing before, drawn at random; drives within 50 m of a
development route were skipped. LiDAR and labels served only as reference.

**Order of work.** The event definition was fixed before any prediction. The method and its cutoffs were chosen on
the development drives (19 events) from 144 combinations by F1. With so few events, many combinations were equally
good. The settings were then frozen, and the test drives were scored once (`research_test.json`, 1,883 frames).

| True distance | Objects | Got a distance | Median error | Mean error |
|---|---:|---:|---:|---:|
| 0-10 m | 543 | 97% | 11.5% | 1.1 m |
| 10-20 m | 1,481 | 97% | 6.2% | 1.2 m |
| 20-40 m | 3,412 | 89% | 8.8% | 3.5 m |
| 40-60 m | 2,235 | 68% | 11.5% | 6.8 m |
| over 60 m | 2,455 | 24% | 32.1% | 25.7 m |

These are correctly detected objects only. The depth model alone picked the nearer of two objects in 95.8% of
31,608 pairs; the flat-road method did so in 97.5%. Compared with LiDAR in 382 pictures, the scaled depth model
had a mean error of 25.7% over all points up to 80 m, with 70% of the points within a factor of 1.25.

| Events in 24 test drives (14 reference events) | Found | Missed | False |
|---|---:|---:|---:|
| **Both methods agree (chosen)** | **8** | **6** | **7** |
| Flat road alone | 9 | 5 | 7 |
| Depth model scaled by the road | 9 | 5 | 15 |

- Recall 57% (95% interval 20 to 86%), precision 53% (21 to 80%), from drawing whole drives. Matched events
  started a median of 0.1 s late. In 4 of the 14 drives without a reference event there was a false candidate.
- **On development drives precision was 75%; on the test drives it was 53%.** Choosing among many combinations with
  few events makes development results look better than they are. That is why a separate test was needed.
- **The agreement check improved distances but not events.** It lowered the mean error at 20-40 m from 14.1% to
  11.3%, yet the flat road alone found one more event with the same number of false ones.
- **Why false?** All 7 were real vehicles, correctly detected. Their distance or closing speed was wrong: a
  one-pixel change of the lower edge matters more the farther away an object is. Closing speed had a median error
  of 1.2 m/s. One candidate claimed 28 m/s where the truth was 6 m/s.
- **Why missed?** Four objects had distances that did not meet the rule, one was not detected or matched and one was
  not tracked.
- Processing took about 56 ms per frame on the RTX 5060 Laptop GPU (detector 9 ms, depth model 47 ms).

**Conclusion.** One camera gives useful rough distances on flat roads, but speeds derived from them are too noisy
for dependable events. The test drives must not guide later changes.
