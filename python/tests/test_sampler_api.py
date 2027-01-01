"""Exercise the Sampler surface from the vassi namespace.

Covers the pinned / excluded override sets, the pure ``where`` filter and its
composition with ``subsample_indices_from`` / ``sample_from``, the
``subsample_foreground_with_other`` draw, and ``sample_from`` itself.

Most cases run against the two-individual cage doc fixtures. The foreground
draw needs an actor active toward a recipient other than the focal one, which
two-individual cages cannot express, so those tests use a small synthetic
three-actor dyad dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from example_rats import RATS, SESSIONS

from tests._rats_fixtures import ETHOGRAM, dyad_intervals, write_rats
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, Dataset
from vassi.containers.sampling import Sampler
from vassi.containers.scoping import interaction_scope
from vassi.doc_fixtures.containers import (
    annotated_dataset_two_cages,
    keypoint_kernel_extractor,
    sampler_over_annotated_dataset,
)


def _annotate_three_actor(dataset: Dataset) -> AnnotatedDataset:
    observations = dyad_intervals(
        [
            (5, 12, session, actor, RATS[(index + 1) % len(RATS)], ETHOGRAM[index + 1])
            for session in SESSIONS
            for index, actor in enumerate(RATS)
        ]
    )
    config = CategoryConfig(ETHOGRAM, background="background")
    return dataset.with_annotations(observations, category_config=config)


@pytest.fixture
def three_actor_annotated(tmp_path: Path) -> AnnotatedDataset:
    """A synthetic three-rat dyad dataset with foreground-but-not-toward-this
    negatives, the structure ``subsample_foreground_with_other`` surfaces."""
    path = tmp_path / "three_actor.arrow"
    write_rats(path, n_timestamps=40)
    dataset = Dataset.from_file(path, element_type="dyad")
    return _annotate_three_actor(dataset)


def test_pinned_property_and_additive_with_pinned() -> None:
    sampler = sampler_over_annotated_dataset()
    assert sampler.pinned.dtype == np.uint64
    assert sampler.pinned.tolist() == []
    pinned = sampler.with_pinned(np.array([0, 1], dtype=np.uint64)).with_pinned(
        np.array([1, 2], dtype=np.uint64)
    )
    # The merge is additive and deduped: a second with_pinned accumulates.
    assert pinned.pinned.tolist() == [0, 1, 2]
    # The receiver is untouched (sampler is immutable).
    assert sampler.pinned.tolist() == []


def test_with_excluded_additive_and_standing() -> None:
    sampler = sampler_over_annotated_dataset()
    excluded = sampler.with_excluded(np.array([0, 1], dtype=np.uint64)).with_excluded(
        np.array([1, 2], dtype=np.uint64)
    )
    assert excluded.excluded.tolist() == [0, 1, 2]
    # Standing: a draw on the returned sampler never returns a force-excluded row
    # and keeps the standing exclusions in the next sampler.
    drawn, after = excluded.subsample_indices(8, random_state=0)
    assert set(drawn.tolist()).isdisjoint({0, 1, 2})
    assert {0, 1, 2}.issubset(set(after.excluded.tolist()))


def test_with_pinned_rejects_already_excluded() -> None:
    sampler = sampler_over_annotated_dataset().with_excluded(
        np.array([3], dtype=np.uint64)
    )
    with pytest.raises(ValueError):
        _ = sampler.with_pinned(np.array([3], dtype=np.uint64))


def test_with_excluded_rejects_already_pinned() -> None:
    sampler = sampler_over_annotated_dataset().with_pinned(
        np.array([3], dtype=np.uint64)
    )
    with pytest.raises(ValueError):
        _ = sampler.with_excluded(np.array([3], dtype=np.uint64))


def test_where_returns_two_tuple_and_is_a_pure_filter() -> None:
    sampler = sampler_over_annotated_dataset()
    result = sampler.where(
        category=interaction_scope.AnyDyad("approach"),
        neighbor_rank=[0],
        keypoint_key="keypoints",
    )
    assert len(result) == 2
    indices, dm = result
    assert indices.dtype == np.uint64
    assert isinstance(dm, dict)
    # Pure filter: no draw, no exclusion mutation, repeatable.
    assert sampler.excluded.tolist() == []
    again, _ = sampler.where(
        category=interaction_scope.AnyDyad("approach"),
        neighbor_rank=[0],
        keypoint_key="keypoints",
    )
    assert np.array_equal(indices, again)
    assert sampler.excluded.tolist() == []


def test_where_then_subsample_indices_from_replaces_sized_filter() -> None:
    sampler = sampler_over_annotated_dataset()
    pool, _ = sampler.where(
        category=interaction_scope.AnyDyad("approach"),
        neighbor_rank=[0],
        keypoint_key="keypoints",
    )
    drawn, after = sampler.subsample_indices_from(pool, 4, random_state=0)
    assert drawn.dtype == np.uint64
    assert drawn.shape == (4,)
    # the draw stays within the filtered pool and carries its picks forward.
    assert set(drawn.tolist()).issubset(set(pool.tolist()))
    assert set(drawn.tolist()) == set(after.excluded.tolist())


def test_where_then_sample_from_extracts_a_matrix() -> None:
    sampler = sampler_over_annotated_dataset()
    extractor = keypoint_kernel_extractor()
    pool, _ = sampler.where(
        category=interaction_scope.AnyDyad("approach"),
        neighbor_rank=[0],
        keypoint_key="keypoints",
    )
    matrix, _ = sampler.sample_from(pool, 4, extractor, random_state=0)
    assert matrix.dtype == np.float64
    assert matrix.shape == (4, extractor.num_features)


def test_sample_from_smoke() -> None:
    sampler = Sampler(annotated_dataset_two_cages(), random_state=0)
    extractor = keypoint_kernel_extractor()
    pool = np.arange(0, 32, dtype=np.uint64)
    matrix, after = sampler.sample_from(pool, 8, extractor, random_state=0)
    assert matrix.shape == (8, extractor.num_features)
    # the returned sampler carries the picked rows in its exclusion set.
    assert after.excluded.size == 8


def test_sample_from_full_pool_extracts_exactly_that_set() -> None:
    sampler = Sampler(annotated_dataset_two_cages(), random_state=0)
    extractor = keypoint_kernel_extractor()
    order = np.arange(0, 6, dtype=np.uint64)
    matrix, after = sampler.sample_from(order, len(order), extractor, random_state=0)
    # size equals the pool length, so every row comes back: the negative-row
    # extraction idiom from the worked prompt.
    assert matrix.shape == (len(order), extractor.num_features)
    # Drawing the full pool at its own length extracts exactly that set: the
    # returned sampler carries every pool index in its (initially empty)
    # exclusion set, so the extracted index set equals the pool.
    assert set(after.excluded.tolist()) == set(order.tolist())


def test_subsample_foreground_with_other_smoke_and_determinism(
    three_actor_annotated: AnnotatedDataset,
) -> None:
    sampler = three_actor_annotated.sampler(random_state=0)
    indices, dm, after = sampler.subsample_foreground_with_other(
        {0: 3, 1: 3}, keypoint_key="keypoints", random_state=0
    )
    assert indices.dtype == np.uint64
    assert indices.size > 0
    assert isinstance(dm, dict)
    # the draw carries its picks in the returned sampler's exclusion set.
    assert set(indices.tolist()) == set(after.excluded.tolist())
    # same seed, same draw.
    again, _, _ = sampler.subsample_foreground_with_other(
        {0: 3, 1: 3}, keypoint_key="keypoints", random_state=0
    )
    assert np.array_equal(indices, again)
