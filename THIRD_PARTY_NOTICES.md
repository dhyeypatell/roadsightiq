# Third-party notices and license review

Terms were checked at their sources in December 2026. This is a
project record, not legal advice. Nothing listed here is redistributed in this repository, except one
frame of the CC0 dashcam recording, shown in the README picture.

## Used in M0

| Component | License | How it is used |
|---|---|---|
| Ultralytics 8.4.254 | AGPL-3.0 | Installed dependency |
| YOLO26n COCO checkpoint (assets release v8.4.0) | AGPL-3.0 | Downloaded locally, hash-verified, ignored by Git |
| `bus.jpg` sample from the Ultralytics package | Distributed in the AGPL-3.0 package; no separate photo credit was found | Read from the installed package by the smoke test; not copied here |
| PyTorch, torchvision | BSD-style (PyTorch wheels bundle components under other permissive licenses) | Installed dependency |
| OpenCV | Apache-2.0 | Installed dependency |
| NumPy, Pillow, PyYAML, pycocotools | BSD-3-Clause and others, MIT-CMU, MIT, FreeBSD | Installed dependency |

Added later: FastAPI, Pydantic, Uvicorn and their dependencies (M3); Next.js, React, Tailwind CSS and test
tools, mostly MIT (M4); PyAV 19.1.0, BSD-3-Clause, whose wheels bundle FFmpeg and the GPL encoders x264 and
x265, `lap` 0.5.14, BSD-2-Clause, and PyArrow 27.0.0, Apache-2.0 (M5);
Transformers 5.27.1 and its helper packages, mostly Apache-2.0 and MIT (M7).

On Windows, uv also installs NVIDIA's CUDA libraries, which are proprietary and come from NVIDIA's own packages.
`certifi`, `pathspec` and some npm build tools are MPL-2.0, `sharp` (used by Next.js) includes LGPL-3.0 libvips,
and `caniuse-lite` data is CC BY 4.0. Users install all of these from their original sources.

**Why this project is AGPL-3.0.** [Ultralytics' terms](https://www.ultralytics.com/license) say that
using its code, models or fine-tuned models requires either open-sourcing the entire project under
AGPL-3.0 or buying an Enterprise License. This project takes the AGPL-3.0 route. If a modified
version is offered to users over a network, AGPL section 13 also requires offering them its source.

## Datasets and candidate models

| Item | Terms | Project decision |
|---|---|---|
| [BDD100K data](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst) | Copyright 2018 The Regents of the University of California. Use, copying, modification and distribution for educational, research and not-for-profit purposes, with the notice retained. Commercial rights only for BDD and BAIR Commons members. The toolkit's BSD license does not cover the data. | Images and 2018 labels in local use since M1; not redistributed |
| [Dashcam Recording (urban)](https://commons.wikimedia.org/wiki/File:Dashcam_Recording_(urban).ogv) by Fernost | CC0 1.0 as stated on Wikimedia Commons | Source of the picture in the README, and of the demo clip, which is shrunk with plates and heads blurred (`docs/release-review.md`) |
| [Argoverse 2 Sensor Dataset](https://www.argoverse.org/av2.html), © 2021 Argo AI, LLC | [CC BY-NC-SA 4.0](https://www.argoverse.org/about.html#terms-of-use). Non-commercial; do not combine with other data to identify people | Front-camera frames, labels and calibration of 54 validation drives, and some LiDAR sweeps of 34 of them, used only to choose and test tracker settings (M5) and distance estimates (M7). The replay page shows small copies of the frames on this computer only. Nothing is trained on it or redistributed |
| [KITTI](https://www.cvlibs.net/datasets/kitti/) | CC BY-NC-SA 3.0 | Not used; Argoverse 2 took its place |
| [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2) | Apache-2.0 | Used since M7 for relative depth. Downloaded locally from [Hugging Face](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), hash-verified, ignored by Git |
| Depth Anything V2 Metric Outdoor Small | No license in its model metadata; fine-tuned on Virtual KITTI 2, which is non-commercial | Do not use until clarified |

## Unresolved: weights trained on BDD100K

AGPL-3.0 does not allow adding restrictions on recipients, while the BDD100K grant is limited to
educational, research and not-for-profit purposes. Whether those limits carry over to trained
weights is unclear. Until this is resolved, **do not publish BDD100K-trained weights**. Code,
configuration, hashes and genuine metrics can still be shared.
