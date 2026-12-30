"""Deterministic, group-disjoint split selection with a minimum image count per class."""

import hashlib
import random
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ml.bdd import LabeledImage
from ml.taxonomy import PROJECT_CLASSES


@dataclass(frozen=True)
class SplitRequest:
    official_split: str
    images: int
    min_images_per_class: int


def _take(
    image: LabeledImage, chosen: list[LabeledImage], counts: Counter[int], used: set[str]
) -> None:
    used.add(image.group)
    chosen.append(image)
    counts.update({box.class_id for box in image.boxes})


def select_splits(
    pool: Iterable[LabeledImage], requests: Mapping[str, SplitRequest], seed: int
) -> dict[str, list[LabeledImage]]:
    """Pick images in request order, using each source group at most once overall."""
    by_official: dict[str, list[LabeledImage]] = {}
    for image in sorted(pool, key=lambda item: item.image_id):
        by_official.setdefault(image.official_split, []).append(image)

    used_groups: set[str] = set()
    result: dict[str, list[LabeledImage]] = {}
    for split, request in requests.items():
        candidates = list(by_official.get(request.official_split, []))
        random.Random(f"{seed}:{split}").shuffle(candidates)
        frequency = Counter(c for image in candidates for c in {b.class_id for b in image.boxes})
        chosen: list[LabeledImage] = []
        counts: Counter[int] = Counter()

        # Rarest class first: those images usually contain common classes as well.
        for class_id in sorted(range(len(PROJECT_CLASSES)), key=lambda c: (frequency[c], c)):
            for image in candidates:
                if counts[class_id] >= request.min_images_per_class:
                    break
                if image.group not in used_groups and any(
                    box.class_id == class_id for box in image.boxes
                ):
                    _take(image, chosen, counts, used_groups)
            if counts[class_id] < request.min_images_per_class:
                raise ValueError(f"{split}: too few images contain {PROJECT_CLASSES[class_id]}")
        if len(chosen) > request.images:
            raise ValueError(f"{split}: class minimums need more than {request.images} images")
        for image in candidates:
            if len(chosen) == request.images:
                break
            if image.group not in used_groups:
                _take(image, chosen, counts, used_groups)
        if len(chosen) != request.images:
            raise ValueError(f"{split}: only {len(chosen)} images are available")
        result[split] = sorted(chosen, key=lambda item: item.image_id)
    return result


def split_digest(images: Iterable[LabeledImage]) -> str:
    """Hash the image IDs and converted labels, so a change to either is detected."""
    digest = hashlib.sha256()
    for image in images:
        digest.update(f"{image.image_id}\n".encode())
        for box in image.boxes:
            digest.update(f"{box.class_id} {box.box}\n".encode())
    return digest.hexdigest()
