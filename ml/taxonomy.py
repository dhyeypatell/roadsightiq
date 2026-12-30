"""The fixed seven-class project taxonomy and its source-dataset mappings."""

from types import MappingProxyType

PROJECT_CLASSES: tuple[str, ...] = (
    "car",
    "truck",
    "bus",
    "person",
    "bicycle",
    "motorcycle",
    "traffic_light",
)

PROJECT_ID = MappingProxyType({name: index for index, name in enumerate(PROJECT_CLASSES)})

# COCO name -> project name. Keyed by name, not index, so that a checkpoint with a
# different class order cannot be mapped incorrectly without anyone noticing.
COCO_TO_PROJECT = MappingProxyType(
    {
        "car": "car",
        "truck": "truck",
        "bus": "bus",
        "person": "person",
        "bicycle": "bicycle",
        "motorcycle": "motorcycle",
        "traffic light": "traffic_light",
    }
)

# BDD100K name -> project name. "bike", "motor" and "person" are names from the 2018
# labels. Reading a label file with any other name fails, so no category is dropped unnoticed.
BDD_TO_PROJECT = MappingProxyType(
    {
        "car": "car",
        "truck": "truck",
        "bus": "bus",
        "pedestrian": "person",
        "person": "person",
        "rider": "person",
        "bicycle": "bicycle",
        "bike": "bicycle",
        "motorcycle": "motorcycle",
        "motor": "motorcycle",
        "traffic light": "traffic_light",
    }
)
BDD_EXCLUDED = frozenset({"train", "traffic sign"})


class UnknownCategoryError(ValueError):
    """A source label is neither mapped nor deliberately excluded."""


def coco_index_to_project_id(names: dict[int, str]) -> dict[int, int]:
    """Map a COCO model's class indices to project IDs; unsupported classes are omitted."""
    missing = COCO_TO_PROJECT.keys() - set(names.values())
    if missing:
        raise UnknownCategoryError(f"Model lacks expected classes: {sorted(missing)}")
    return {
        index: PROJECT_ID[COCO_TO_PROJECT[name]]
        for index, name in names.items()
        if name in COCO_TO_PROJECT
    }


def bdd_category_to_project_id(category: str) -> int | None:
    """Return the project ID, or None for a deliberately excluded category.

    Unknown names raise an error: dropping them silently would turn labeled objects
    into false "background" during training and evaluation.
    """
    if category in BDD_EXCLUDED:
        return None
    try:
        return PROJECT_ID[BDD_TO_PROJECT[category]]
    except KeyError:
        raise UnknownCategoryError(f"Unmapped BDD100K category: {category!r}") from None
