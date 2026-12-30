"""Download the front-camera frames, labels and calibration of a fixed set of Argoverse 2 drives.

Usage: uv run python -m ml.prepare_argoverse [--limit N]

The drives are drawn at random with a fixed seed and written to a manifest. Every file is compared
with the MD5 the server lists for it. No LiDAR data is downloaded.
"""

import argparse
import hashlib
import json
import random
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ml.argoverse import nearest, read_rows, sweep_times
from ml.checkpoints import REPO_ROOT

CONFIG = REPO_ROOT / "ml" / "configs" / "argoverse.yaml"
DATA = REPO_ROOT / "data" / "raw" / "argoverse2"
MANIFEST = REPO_ROOT / "ml" / "configs" / "argoverse_drives.json"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
TABLES = (
    "annotations.feather",
    "city_SE3_egovehicle.feather",
    "calibration/egovehicle_SE3_sensor.feather",
    "calibration/intrinsics.feather",
)


def listing(bucket: str, prefix: str, folders: bool = False) -> Iterator[tuple[str, str]]:
    """Yield (key, MD5) for files, or (prefix, "") for folders."""
    token = ""
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if folders:
            query["delimiter"] = "/"
        if token:
            query["continuation-token"] = token
        with urllib.request.urlopen(f"{bucket}/?{urllib.parse.urlencode(query)}", timeout=30) as r:
            tree = ET.fromstring(r.read())
        if folders:
            for item in tree.iter(f"{NS}CommonPrefixes"):
                yield item.findtext(f"{NS}Prefix", ""), ""
        else:
            for item in tree.iter(f"{NS}Contents"):
                yield item.findtext(f"{NS}Key", ""), item.findtext(f"{NS}ETag", "").strip('"')
        token = tree.findtext(f"{NS}NextContinuationToken", "")
        if not token:
            return


def fetch(bucket: str, key: str, md5: str, target: Path) -> int:
    """Download one file unless a correct copy exists. Returns the bytes received."""
    if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == md5:
        return 0
    with urllib.request.urlopen(f"{bucket}/{urllib.parse.quote(key)}", timeout=60) as response:
        data: bytes = response.read()
    if hashlib.md5(data).hexdigest() != md5:
        raise ValueError(f"Checksum mismatch: {key}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(data)
    partial.replace(target)
    return len(data)


def choose(drives: list[str], config: dict[str, Any]) -> dict[str, list[str]]:
    """Draw separate development and test drives. The rest stay unused, for example for M7."""
    dev, test = config["tracking_dev"], config["tracking_test"]
    drawn = random.Random(config["seed"]).sample(sorted(drives), dev + test)
    return {"tracking_dev": drawn[:dev], "tracking_test": drawn[dev:]}


def fetch_drive(config: dict[str, Any], drive: str, pool: ThreadPoolExecutor) -> int:
    bucket, prefix = config["bucket"], f"{config['prefix']}{drive}/"
    root = DATA / drive
    camera = f"sensors/cameras/{config['camera']}/"
    known = dict(listing(bucket, prefix + "calibration/"))
    for name in TABLES[:2]:
        known.update(listing(bucket, prefix + name))
    received = sum(fetch(bucket, prefix + t, known[prefix + t], root / t) for t in TABLES)
    pictures = sorted(listing(bucket, prefix + camera))
    times = np.array([int(Path(key).stem) for key, _ in pictures])
    sweeps = sweep_times(read_rows(root / TABLES[0]), config["labels_per_frame"])
    wanted = [pictures[i] for i in sorted({nearest(times, sweep) for sweep in sweeps})]
    jobs = [pool.submit(fetch, bucket, k, md5, root / camera / Path(k).name) for k, md5 in wanted]
    return received + sum(job.result() for job in jobs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="only the first N development drives")
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if not MANIFEST.exists():
        folders = listing(config["bucket"], config["prefix"], folders=True)
        chosen = choose([Path(p).name for p, _ in folders], config)
        MANIFEST.write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8", newline="\n")
    chosen = json.loads(MANIFEST.read_text(encoding="utf-8"))
    drives = (chosen["tracking_dev"] + chosen["tracking_test"])[: args.limit]
    with ThreadPoolExecutor(8) as pool:
        for number, drive in enumerate(drives, 1):
            size = fetch_drive(config, drive, pool)
            print(f"{number}/{len(drives)} {drive}: {size / 1e6:.1f} MB received", flush=True)


if __name__ == "__main__":
    main()
