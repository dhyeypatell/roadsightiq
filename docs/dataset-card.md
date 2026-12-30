# Dataset card: BDD100K subset

Private, local use only. No images, labels or manifests are committed; see `THIRD_PARTY_NOTICES.md`.

| Split | Purpose | Source | Images | Boxes |
|---|---|---|---:|---:|
| train | Fine-tuning (M2) | official train | 3,000 | 46,062 |
| val | Tuning and baseline check | official train | 500 | 7,956 |
| holdout | One final comparison (M2) | official val | 500 | 8,113 |

`holdout` is this project's own split. Its results are not official BDD100K test results.

## Source files and integrity

| File | Bytes | SHA-256 (pinned in `ml/configs/dataset.yaml`) |
|---|---:|---|
| `bdd100k_images_100k.zip` | 5,669,071,832 | `afd149eadb49657ef5ad7bb6e9d77cc8b7927a576ee2b475b720028274e02784` |
| `bdd100k_labels.zip` (2018) | 189,638,612 | `7f1f9043c70a6ff0788a323cfb914aeced109a37b7150740d670a347c881394a` |

Both came from Berkeley's file server over plain HTTP, which cannot detect tampering.

**The image archive does not match its published MD5.** Published: `5a0359c86a0b8713adab1eee9a3041cb`.
Found: `c7a1d4db9af5a4691d5f6fee2a62e132`. The server's file is dated 2025, so it may have been
repackaged; this is not confirmed. It was accepted because:

- all 100,000 images pass their internal CRC check;
- all 100,000 match the [Zenodo copy](https://zenodo.org/records/7332349) in CRC-32 and size;
- all 10,000 official-val images match a [Hugging Face copy](https://huggingface.co/datasets/dgural/bdd100k)
  by cryptographic hash.

Neither copy is an official host, and CRC-32 does not resist deliberate tampering.

**Label cross-check.** No published checksum was found for the label archive, so every label was compared
with the separate 2018 label files in the Zenodo copy (downloaded over HTTPS). All 79,863 images present in
both have identical categories, boxes, flags and conditions, apart from zero-area boxes, which this
project removes. This includes the whole held-out split. Six of our images (five train, one val) are not
in the Zenodo label files; their labels were viewed and look normal.

## Why the 2018 labels

The server's `bdd100k_det_20_labels.zip` contains 2,000 images and no labels, and its MD5 does not match.
BDD100K calls the 2018 labels deprecated because the 2020 release had extra quality checks. Expect
some label errors, and do not compare these scores with published 2020-label results.

## Class mapping (`ml/taxonomy.py`)

| Source name | Project class |
|---|---|
| car, truck, bus | car, truck, bus |
| person, rider | person |
| bike | bicycle |
| motor | motorcycle |
| traffic light | traffic_light |
| train, traffic sign | excluded |

A full scan of all 100,000 label files found only these ten box categories. An unknown name stops the
conversion. In the labels inspected by eye, vans are marked `car`. A COCO-trained model may call some of
them `truck`, which counts against the baseline.

## Label policy

- Boxes are clipped to 1280x720. Zero-area boxes and exact duplicates are removed and counted.
- Occluded, truncated and small boxes are kept, with their flags, and count in evaluation.
- The 2018 labels have no crowd or ignore flag. A correct detection of an unlabeled object therefore
  counts as a false positive.

## Split method and leakage prevention

- Selection uses seed 20261225 and only the labels. `ml/configs/split_lock.json` freezes the result, and
  preparation stops if it changes.
- Images that share an ID prefix may come from the same drive, so each prefix is used at most once.
- Rare classes are boosted: at least 60 images per class in val and holdout, and 300 in train. Class
  frequencies are therefore **not** those of BDD100K, and scores do not predict full-dataset scores.
- `dataset.yaml`, which training reads, does not list the held-out split. `ml/evaluate.py` cannot select it.

## Class support (images / boxes)

| Class | train | val | holdout |
|---|---:|---:|---:|
| car | 2,962 / 30,266 | 496 / 5,058 | 496 / 5,286 |
| truck | 805 / 1,278 | 138 / 217 | 133 / 204 |
| bus | 406 / 511 | 76 / 91 | 68 / 96 |
| person | 1,153 / 4,760 | 208 / 918 | 208 / 902 |
| bicycle | 300 / 562 | 60 / 87 | 60 / 82 |
| motorcycle | 300 / 366 | 60 / 93 | 60 / 69 |
| traffic_light | 1,727 / 8,319 | 283 / 1,492 | 312 / 1,474 |

About half of all boxes are small (under 32x32 pixels) and more than half are marked occluded.
Foggy, tunnel, parking-lot and gas-station images are too few for separate conclusions.

## Audit (`uv run python -m ml.audit_dataset`)

No corrupt images, invalid labels, exact duplicates across splits or shared ID prefixes were found. Six
cross-split pairs had similar image fingerprints. All six were viewed and show different scenes; two of
them include a held-out image, which was viewed only for this check.
