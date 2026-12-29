"""Integer arguments that must not be negative name themselves in the error."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from tests.containers.conftest import (
    make_annotated_two_group_keypoint_dataset,
    make_two_group_annotations,
    make_two_group_keypoint_dataset,
)
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.group import AnnotatedGroup, AnnotatedPredictedGroup
from vassi.containers.multi_target import MultiTargetDataset
from vassi.containers.protocols import SamplingFn, ensure_valid_classifier
from vassi.containers.sampling import KernelExtractor, Sampler

CONFIG = CategoryConfig(["bg", "a", "b"], "bg")


def _annotated() -> AnnotatedDataset:
    return make_annotated_two_group_keypoint_dataset(CONFIG)


def _targets() -> MultiTargetDataset:
    return make_two_group_keypoint_dataset().with_annotations(
        {"first": make_two_group_annotations()}, category_config={"first": CONFIG}
    )


def _predicted() -> AnnotatedPredictedDataset:
    annotated = _annotated()
    proba = np.full((annotated.num_samples, 3), 1 / 3)
    return annotated.with_predictions(proba, category_config=CONFIG)


def _predicted_group() -> AnnotatedPredictedGroup:
    return _predicted().get(0)


#: Calls with -1, by the name of the argument and the kind of the receiver.
CALLS: dict[str, Callable[[], object]] = {
    "size": lambda: make_two_group_keypoint_dataset().split(-1),
    "size, annotated": lambda: _annotated().split(-1),
    "size, targets": lambda: _targets().split(-1),
    "size, numpy": lambda: _annotated().split(cast(int, cast(object, np.int64(-1)))),
    "k": lambda: make_two_group_keypoint_dataset().k_fold(-1),
    "k, annotated": lambda: _annotated().k_fold(-1),
    "k, targets": lambda: _targets().k_fold(-1),
    "random_state": lambda: _annotated().split(0.5, random_state=-1),
    "random_state, folds": lambda: _targets().k_fold(2, random_state=-1),
    "random_state, sampler": lambda: Sampler(_annotated(), random_state=-1),
    "window_size": lambda: _predicted().smooth(-1, "mean"),
    "window_size, group": lambda: _predicted_group().smooth(-1, "mean"),
    "window_size, individual": lambda: _predicted_group().get(0).smooth(-1, "mean"),
}


@pytest.mark.parametrize("case", CALLS)
def test_a_negative_integer_names_its_argument(case: str) -> None:
    argument = case.split(",")[0]
    with pytest.raises(ValueError, match=f"^{argument} must not be negative, got -1$"):
        _ = CALLS[case]()


def test_a_negative_number_of_folds_is_refused_before_the_first_draw(
    keypoint_extractor_and_sampling_fn: tuple[
        KernelExtractor, SamplingFn[AnnotatedDataset, KernelExtractor, CategoryConfig]
    ],
) -> None:
    extractor, sampling_fn = keypoint_extractor_and_sampling_fn
    model = ensure_valid_classifier(DecisionTreeClassifier())
    with pytest.raises(ValueError, match="^k must not be negative, got -2$"):
        _ = _annotated().k_fold_predict(-2, model, extractor, sampling_fn)


def test_negative_sizes_of_a_draw_are_refused(
    annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup,
) -> None:
    group = annotated_three_actor_dyad_group_with_keypoints
    sampler = Sampler(group, random_state=0)
    category = group.category_config.categories[0]
    draws: dict[str, Callable[[], object]] = {
        "size must not be negative, got -3": lambda: sampler.subsample_indices(-3),
        "min_per_stratum must not be negative, got -3": lambda: (
            sampler.subsample_indices(5, min_per_stratum=-3)
        ),
        "random_state must not be negative, got -3": lambda: sampler.subsample_indices(
            5, random_state=-3
        ),
        rf"category_sizes\['{category}'\] must not be negative, got -3": lambda: (
            sampler.subsample_indices_by_categories({category: -3}, background=category)
        ),
        r"size_per_rank\[1\] must not be negative, got -3": lambda: (
            sampler.subsample_foreground_with_other({1: -3}, keypoint_key="keypoints")
        ),
    }
    for message, draw in draws.items():
        with pytest.raises(ValueError, match=f"^{message}$"):
            _ = draw()


def test_a_negative_number_of_neighbors_is_refused(
    annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup,
) -> None:
    group = annotated_three_actor_dyad_group_with_keypoints
    with pytest.raises(ValueError, match="^k must not be negative, got -1$"):
        _ = group.distance_matrix("keypoints").nearest(-1)


def test_seeds_up_to_the_largest_unsigned_integer_are_accepted() -> None:
    dataset = make_two_group_keypoint_dataset()
    train, _ = dataset.split(2, random_state=2**64 - 1)
    assert len(train.actors) == 2
    for seed in (2**64, 2**200):
        expected = f"^random_state must be at most {2**64 - 1}, got {seed}$"
        with pytest.raises(OverflowError, match=expected):
            _ = dataset.split(2, random_state=seed)


def test_a_numpy_integer_is_a_seed() -> None:
    dataset = make_two_group_keypoint_dataset()
    seed = cast(int, cast(object, np.int64(7)))
    train, _ = dataset.split(2, random_state=seed)
    assert train.actors == dataset.split(2, random_state=7)[0].actors


@pytest.mark.parametrize("flag", [True, np.True_, "3"])
def test_a_size_is_a_number(
    annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup, flag: object
) -> None:
    sampler = Sampler(annotated_three_actor_dyad_group_with_keypoints, random_state=0)
    size = cast(int, flag)
    draws: dict[str, Callable[[], object]] = {
        "size": lambda: sampler.subsample_indices(size),
        r"category_sizes\['a'\]": lambda: sampler.subsample_indices_by_categories(
            {"a": size}
        ),
    }
    for argument, draw in draws.items():
        expected = (
            rf"^{argument} must be an int or a float, got {re.escape(repr(flag))}$"
        )
        with pytest.raises(TypeError, match=expected):
            _ = draw()
    with pytest.raises(TypeError, match="^random_state must be an int, None or a "):
        _ = sampler.subsample_indices(1, random_state=size)


def test_a_rank_is_an_integer(
    annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup,
) -> None:
    sampler = Sampler(annotated_three_actor_dyad_group_with_keypoints, random_state=0)
    for key in (True, "1", 0.5):
        sizes = cast("dict[int | tuple[int, ...], int | float]", {key: 1})
        expected = f"^size_per_rank: {key!r} is neither a rank nor a tuple of ranks$"
        with pytest.raises(TypeError, match=expected):
            _ = sampler.subsample_foreground_with_other(sizes, keypoint_key="keypoints")
    rank = cast(int, cast(object, np.int64(0)))
    drawn, _, _ = sampler.subsample_foreground_with_other(
        {rank: 2}, keypoint_key="keypoints"
    )
    assert len(drawn) == 2
