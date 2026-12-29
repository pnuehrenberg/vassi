"""The error of a label that is no category names the argument and the categories."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from tests._columns import build_dyad_annotations
from tests.containers.conftest import (
    make_annotated_two_group_keypoint_dataset,
    make_raw_dyad_group,
    make_trajectory_with_annotation,
    make_two_group_annotations,
    make_two_group_keypoint_dataset,
)
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import CategoryConfig, extract_observations
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.group import AnnotatedGroup
from vassi.containers.individual import Individual
from vassi.containers.sampling import Sampler
from vassi.containers.scoping import interaction_scope

CONFIG = CategoryConfig(["bg", "a", "b"], "bg")


def _annotated() -> AnnotatedDataset:
    return make_annotated_two_group_keypoint_dataset(CONFIG)


def _predicted() -> AnnotatedPredictedDataset:
    annotated = _annotated()
    proba = np.full((annotated.num_samples, 3), 1 / 3)
    return annotated.with_predictions(proba, category_config=CONFIG).discretize()


def _annotated_dyads() -> AnnotatedGroup:
    annotations = build_dyad_annotations([(1, 2, 2, 5, "a")], CONFIG.categories)
    return make_raw_dyad_group().with_annotations(annotations, category_config=CONFIG)


def _tracked() -> Individual:
    codes = [0, 1, 2]
    track = make_trajectory_with_annotation([1.0, 2.0, 3.0], codes, CONFIG.categories)
    return Individual(track)


#: Calls with the label "typo", by the name of the argument and the method.
CALLS: dict[str, Callable[[], object]] = {
    "categories, counts": lambda: _annotated().num_samples_by_category(
        categories=["typo"]
    ),
    "categories, predicted counts": lambda: (
        _predicted().num_samples_by_predicted_category(categories=["typo"])
    ),
    "categories, interval counts": lambda: _annotated().num_intervals_by_category(
        categories=["typo"]
    ),
    "categories, predicted interval counts": lambda: (
        _predicted().num_intervals_by_predicted_category(categories=["typo"])
    ),
    "categories, score": lambda: _predicted().f1_score_timestamps(categories=["typo"]),
    "categories, split": lambda: _annotated().split(0.5, categories=["typo"]),
    "categories, k_fold": lambda: _annotated().k_fold(2, categories=["typo"]),
    "ignore": lambda: _predicted().f1_score_timestamps(ignore=["typo"]),
    "thresholds": lambda: _predicted().discretize({"typo": 0.5}),
    "max_gap": lambda: _predicted().clean_predictions(
        max_gap={"typo": 1}, priority=None
    ),
    "min_duration": lambda: _predicted().clean_predictions(min_duration={"typo": 1}),
    "exclude": lambda: extract_observations(
        _tracked(), column="annotation", exclude=["typo"]
    ),
    "category_sizes": lambda: Sampler(_annotated()).subsample_indices_by_categories(
        {"typo": 1}, background="bg"
    ),
    "category": lambda: Sampler(_annotated_dyads()).where(
        category=interaction_scope.AnyDyad("typo"), keypoint_key="keypoints"
    ),
    "background": lambda: CategoryConfig(["bg", "a", "b"], "typo"),
    "background, pair": lambda: _tracked().with_annotations(
        make_two_group_annotations(),
        category_config=(CategoricalDType(CONFIG.categories), "typo"),
    ),
}


@pytest.mark.parametrize("case", CALLS)
def test_a_label_that_is_no_category(case: str) -> None:
    argument = case.split(",")[0]
    message = f"^{argument}: 'typo' is no category; the categories are 'bg', 'a', 'b'$"
    with pytest.raises(ValueError, match=message):
        _ = CALLS[case]()


def test_a_label_that_is_no_category_of_one_target() -> None:
    dataset = make_two_group_keypoint_dataset().with_annotations(
        {"first": make_two_group_annotations()}, category_config={"first": CONFIG}
    )
    message = "^target \"first\": categories: 'typo' is no category; "
    with pytest.raises(ValueError, match=message):
        _ = dataset.split(0.5, categories={"first": ["typo"]})
