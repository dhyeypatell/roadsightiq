import pytest

from ml.taxonomy import (
    BDD_TO_PROJECT,
    COCO_TO_PROJECT,
    PROJECT_CLASSES,
    PROJECT_ID,
    UnknownCategoryError,
    bdd_category_to_project_id,
    coco_index_to_project_id,
)


def test_project_ids_match_spec() -> None:
    assert dict(PROJECT_ID) == {
        "car": 0,
        "truck": 1,
        "bus": 2,
        "person": 3,
        "bicycle": 4,
        "motorcycle": 5,
        "traffic_light": 6,
    }


def test_both_sources_cover_every_project_class() -> None:
    assert set(COCO_TO_PROJECT.values()) == set(PROJECT_CLASSES)
    assert set(BDD_TO_PROJECT.values()) == set(PROJECT_CLASSES)


def test_coco_mapping_uses_names_and_omits_unsupported_classes() -> None:
    shuffled = dict(enumerate(["zebra", *reversed(COCO_TO_PROJECT)]))
    mapping = coco_index_to_project_id(shuffled)
    assert 0 not in mapping
    for index, project_id in mapping.items():
        assert COCO_TO_PROJECT[shuffled[index]] == PROJECT_CLASSES[project_id]


def test_coco_mapping_rejects_a_model_without_our_classes() -> None:
    with pytest.raises(UnknownCategoryError):
        coco_index_to_project_id({0: "car"})


@pytest.mark.parametrize("category", ["pedestrian", "rider"])
def test_bdd_people_merge_into_person(category: str) -> None:
    assert bdd_category_to_project_id(category) == PROJECT_ID["person"]


@pytest.mark.parametrize("category", ["train", "traffic sign"])
def test_bdd_excluded_categories(category: str) -> None:
    assert bdd_category_to_project_id(category) is None


def test_bdd_unknown_category_is_an_error() -> None:
    with pytest.raises(UnknownCategoryError, match="spaceship"):
        bdd_category_to_project_id("spaceship")
