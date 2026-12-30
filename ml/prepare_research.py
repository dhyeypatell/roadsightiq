"""Choose and download the M7 drives: pictures, labels and one LiDAR sweep per second.

Usage: uv run python -m ml.prepare_research [--limit N]

The tracking development drives are used for development again. The test drives are new: they were
used for nothing before, and none comes near a development route.
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ml.argoverse import nearest, read_rows, sweep_times
from ml.checkpoints import REPO_ROOT
from ml.prepare_argoverse import CONFIG, DATA, MANIFEST, fetch, fetch_drive, listing

RESEARCH_CONFIG = REPO_ROOT / "ml" / "configs" / "research.yaml"
RESEARCH_MANIFEST = REPO_ROOT / "ml" / "configs" / "research_drives.json"
POSES = "city_SE3_egovehicle.feather"


def city(config: dict[str, Any], drive: str) -> str:
    """The three-letter city code in the name of the drive's map file."""
    names = [Path(k).name for k, _ in listing(config["bucket"], f"{config['prefix']}{drive}/map/")]
    return next(n.split("____")[1][:3] for n in names if "____" in n)


def route(config: dict[str, Any], drive: str) -> Any:
    """Positions of the car, in meters, twice per second or so."""
    target = DATA / drive / POSES
    key = f"{config['prefix']}{drive}/{POSES}"
    fetch(config["bucket"], key, dict(listing(config["bucket"], key))[key], target)
    rows = read_rows(target)
    return np.array([[r["tx_m"], r["ty_m"]] for r in rows[:: max(1, len(rows) // 32)]])


def too_close(a: Any, b: Any, limit: float) -> bool:
    return bool(np.linalg.norm(a[:, None] - b[None], axis=2).min() < limit)


def choose_test(
    config: dict[str, Any], research: dict[str, Any], used: set[str], dev: list[str]
) -> list[str]:
    """Take drives in a fixed random order and skip those near a development route."""
    folders = listing(config["bucket"], config["prefix"], folders=True)
    order = sorted({Path(p).name for p, _ in folders} - used)
    random.Random(research["seed"]).shuffle(order)
    known = [(city(config, d), route(config, d)) for d in dev]
    chosen: list[str] = []
    for drive in order:
        place, path = city(config, drive), route(config, drive)
        limit = research["min_route_distance_m"]
        if any(place == c and too_close(path, other, limit) for c, other in known):
            print(f"skipped {drive}: near a development route")
            continue
        chosen.append(drive)
        if len(chosen) == research["test_drives"]:
            return chosen
    raise ValueError("Not enough independent drives")


def fetch_lidar(
    config: dict[str, Any], research: dict[str, Any], drive: str, pool: ThreadPoolExecutor
) -> int:
    folder = f"{config['prefix']}{drive}/sensors/lidar/"
    files = sorted(listing(config["bucket"], folder))
    times = np.array([int(Path(key).stem) for key, _ in files])
    step = config["labels_per_frame"] * round(5 * research["lidar_seconds"])
    sweeps = sweep_times(read_rows(DATA / drive / "annotations.feather"), step)
    wanted = [files[nearest(times, sweep)] for sweep in sweeps]
    target = DATA / drive / "sensors" / "lidar"
    jobs = [
        pool.submit(fetch, config["bucket"], key, md5, target / Path(key).name)
        for key, md5 in wanted
    ]
    return sum(job.result() for job in jobs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="only the first N drives")
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    research = yaml.safe_load(RESEARCH_CONFIG.read_text(encoding="utf-8"))
    earlier = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not RESEARCH_MANIFEST.exists():
        dev = earlier["tracking_dev"]
        used = {drive for drives in earlier.values() for drive in drives}
        chosen = {"dev": dev, "test": choose_test(config, research, used, dev)}
        text = json.dumps(chosen, indent=2) + "\n"
        RESEARCH_MANIFEST.write_text(text, encoding="utf-8", newline="\n")
    chosen = json.loads(RESEARCH_MANIFEST.read_text(encoding="utf-8"))
    drives = (chosen["dev"] + chosen["test"])[: args.limit]
    with ThreadPoolExecutor(8) as pool:
        for number, drive in enumerate(drives, 1):
            size = fetch_drive(config, drive, pool) + fetch_lidar(config, research, drive, pool)
            print(f"{number}/{len(drives)} {drive}: {size / 1e6:.1f} MB received", flush=True)


if __name__ == "__main__":
    main()
