# RoadSightIQ

A vision-based road-scene perception prototype for **recorded** driving footage. It finds and tracks road
objects, writes a post-drive report whose findings link to the frames they come from, and tests how well a
single camera can judge distances.

> **Not a driving or safety system.**

![Video analysis page with labeled boxes and track IDs on a dashcam clip](docs/images/video-analysis.png)

*The baseline model (pretrained YOLO26n) running on a [CC0 dashcam recording](https://commons.wikimedia.org/wiki/File:Dashcam_Recording_(urban).ogv)
by Fernost.*

## What it does

| Page | What you can do |
|---|---|
| Image analysis | Detect seven classes in a photo, compare two models, filter and export |
| Video analysis | Track objects in an MP4 of up to 30 seconds, read the report, and review doubtful moments |
| Evaluation | See the saved test results, including the weak ones |
| Research replay | Replay approved recordings with estimated distances next to the measured truth |

## Results

Each test set was scored once, after all choices were made. Methods, intervals and failures are in the
[experiment log](docs/experiments.md).

| Question | Test data | Result |
|---|---|---|
| Does fine-tuning help detection? | 500 held-out BDD100K images | mAP@50:95 rose from 0.176 to **0.246** (gain 0.071, 95% interval 0.056 to 0.084) |
| How well are objects tracked? | 19 Argoverse 2 drives | IDF1 **0.601**: 0.666 for vehicles, but only 0.287 for people |
| Can one camera judge distance? | 24 other Argoverse 2 drives | Typical error of **6 to 12%** up to 60 m, when it gives an answer |
| Can it notice objects the car is closing in on? | The same 24 drives | **Not reliably:** 8 of 14 events found, 7 false ones |

The best model still misses 39% of labeled objects. See the [limitations](docs/limitations.md).

## How it works

A [FastAPI](https://fastapi.tiangolo.com/) service runs YOLO26n and ByteTrack locally, and a Next.js
interface shows the results. Nothing is sent to an outside service. The [architecture](docs/architecture.md)
page explains the parts and the reason for each decision.

The fine-tuned weights are not published, because the terms of the training data and of the model code do not
clearly fit together. A fresh clone runs the public baseline model.

## Setup

You need [uv](https://docs.astral.sh/uv/) and Git. uv can install Python 3.13 for you. On Windows the
lockfile installs CUDA builds of PyTorch (about 2.4 GB of packages in total); Linux gets CPU builds.

```
uv sync --all-groups
uv run python -m scripts.fetch_model
uv run python -m scripts.check_environment
uv run python -m scripts.smoke_inference
uv run pytest
```

For fast checks without PyTorch or the model, run `uv sync --group api` and then `uv run --no-sync pytest`.

## Run the app

You also need Node.js 24.15 or newer. Install the interface once (about 150 MB):

```
cd frontend
npm ci
npm run build
```

Then use two terminals:

```
uv run uvicorn backend.app.main:app --port 8000     # in the project folder
npm run start                                       # in frontend/
```

Open http://localhost:3000. In a fresh clone the Evaluation and Research replay pages are empty, because
reports and recordings are not in Git.

The API can also be tried at http://localhost:8000/docs. That page loads its scripts from a public CDN; the API
itself makes no outside requests. Settings are listed in `.env.example`.

## Dataset (optional)

BDD100K is not included. Read its terms in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), then place the
two archives named in `ml/configs/dataset.yaml` under `data/raw/bdd100k/archives/`. The
[dataset card](docs/dataset-card.md) lists their source file names and hashes.

```
uv run python -m ml.prepare_dataset
uv run python -m ml.audit_dataset
uv run python -m ml.evaluate
uv run python -m ml.train --name my-run --imgsz 960
uv run python -m ml.evaluate --run my-run
```

## Milestones

The project was built in nine steps. The docs and code comments refer to them as M0 to M8.

| Step | What was added |
|---|---|
| M0 | Setup: pinned environment, license review, verified pretrained model |
| M1 | Dataset: audited BDD100K subset with frozen splits, and the baseline score |
| M2 | Fine-tuning, and one final comparison on held-out images |
| M3 | Local API for image detection |
| M4 | Web interface for image analysis and evaluation |
| M5 | Video analysis and object tracking, tested on Argoverse 2 |
| M6 | Post-drive report, review of doubtful moments, and exports |
| M7 | Research replay: distances and "closing in" events from one camera |
| M8 | Final checks, documentation and demo |

## Documentation

[Architecture](docs/architecture.md) · [Environment](docs/environment.md) ·
[Dataset card](docs/dataset-card.md) · [API](docs/api.md) · [Experiments](docs/experiments.md) · [Model card](docs/model-card.md) ·
[Research replay](docs/research-replay.md) · [Limitations](docs/limitations.md) ·
[Release review and open risks](docs/release-review.md) ·
[Third-party notices](THIRD_PARTY_NOTICES.md)

## License

[AGPL-3.0](LICENSE). Datasets and model weights are not included and have their own terms.
