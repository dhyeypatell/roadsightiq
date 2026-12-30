# Model card: `yolo26n-960-e40`

| | |
|---|---|
| Task | 2D detection of car, truck, bus, person, bicycle, motorcycle and traffic light |
| Architecture | YOLO26n, 960-pixel input, 5.5 MB |
| Start | Ultralytics YOLO26n, pretrained on COCO (AGPL-3.0) |
| Training data | 3,000 BDD100K images with 2018 labels (`docs/dataset-card.md`) |
| Training | 40 epochs, AdamW, seed 20261225, RTX 5060 Laptop GPU, 40 minutes; epoch 30 kept |
| Checkpoint SHA-256 | `f494f14452720833befb85847376552a86cc6325fa9c39069a7931adefa63f90` |
| Confidence threshold | 0.25, chosen on validation |
| Availability | **Private.** Not published: the BDD100K and AGPL-3.0 terms are unresolved (`THIRD_PARTY_NOTICES.md`) |

## Held-out results (500 images, run once)

| | Baseline at 960 | This model |
|---|---:|---:|
| mAP@50:95 | 0.176 | **0.246** |
| mAP@50 | 0.340 | **0.465** |
| Recall at 0.25 | 0.356 | **0.615** |
| Precision at 0.25 | **0.792** | 0.755 |

The mAP difference is 0.071, with a 95% interval of 0.056 to 0.084 over image resampling. Per-class and
per-condition results are in `docs/experiments.md`.

**Speed** (batch 1, median network time): about 13 ms on the GPU and 39 ms on the CPU.

## Intended use

Offline research on recorded road images. **Not** for driving, driver assistance, alerts or any safety
decision.

## Known weaknesses

- It misses 39% of labeled objects, including 55% of small ones and about half of the pedestrians.
- It confuses cars, trucks and buses, and often places boxes loosely.
- Bicycles and motorcycles are weak and were tested on few examples.
- Night scenes score lower than daytime ones.
- Dataset images come from one collection of dashcam-style footage. Other places, cameras and weather are
  untested. COCO pretraining images were not checked for overlap with BDD100K.
- Confidence scores are not calibrated probabilities. No detections does not mean the road is clear.
