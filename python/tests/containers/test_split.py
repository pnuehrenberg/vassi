"""Splits without ``group_by``: the share of each group and the seed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.containers.conftest import make_categorical_annotations, make_track_dataset
from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.tabular_intervals import QuantizedIntervalTable

type _Actors = list[tuple[int, int]]

CONFIG = CategoryConfig(["none", "chase"], "none")
SEEDS = range(21)

#: The train actors of splits without ties for the seeds 0, 7 and 20, with the
#: number of actors in each group and in the train side. A study that is run again
#: with the same seed has to get the same sides.
SIDES: list[tuple[list[int], int, dict[int, _Actors]]] = [
    (
        [3, 5, 7],
        6,
        {
            0: [(0, 0), (1, 1), (1, 3), (2, 2), (2, 4), (2, 5)],
            7: [(0, 2), (1, 2), (1, 4), (2, 0), (2, 4), (2, 5)],
            20: [(0, 2), (1, 0), (1, 1), (2, 1), (2, 5), (2, 6)],
        },
    ),
    # Both groups of four are rounded down.
    (
        [4, 4, 3],
        6,
        {
            0: [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)],
            7: [(0, 1), (0, 2), (1, 0), (1, 1), (2, 1), (2, 2)],
            20: [(0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 2)],
        },
    ),
]
#: The same for a split of the groups of 3, 5 and 7 actors, in which both sides
#: need an actor that chases.
CHASERS: _Actors = [(0, 0), (1, 0), (1, 3), (2, 1), (2, 5)]
SIDES_WITH_CHASERS: dict[int, _Actors] = {
    0: [(0, 1), (1, 0), (1, 4), (2, 0), (2, 2), (2, 6)],
    7: [(0, 2), (1, 0), (1, 3), (2, 1), (2, 3), (2, 5)],
    20: [(0, 1), (1, 1), (1, 2), (2, 0), (2, 3), (2, 5)],
}


def _dataset(group_sizes: list[int]) -> Dataset:
    tracks = [
        (group, actor, [0.0, 1.0, 2.0])
        for group, size in enumerate(group_sizes)
        for actor in range(size)
    ]
    return make_track_dataset(tracks, "individual")


def _chases(actors: _Actors) -> QuantizedIntervalTable:
    n = len(actors)
    table = make_categorical_annotations(
        [0] * n, [1] * n, ["chase"] * n, CONFIG.categories
    )
    groups, ids = np.array(actors, dtype=np.int64).T
    return table.with_column("group", groups.copy()).with_column("actor", ids.copy())


@pytest.mark.parametrize(("group_sizes", "size", "sides"), SIDES)
def test_a_seed_gives_the_recorded_split(
    group_sizes: list[int], size: int, sides: dict[int, _Actors]
) -> None:
    dataset = _dataset(group_sizes)
    several = dataset.with_annotations(
        {"first": _chases([(0, 0)]), "second": _chases([(1, 0)])},
        category_config={"first": CONFIG, "second": CONFIG},
    )
    for seed, train_actors in sides.items():
        train, test = dataset.split(size, random_state=seed)
        assert train.actors == set(train_actors)
        assert test.actors == dataset.actors - train.actors
        train, _ = several.split(size, categories={}, random_state=seed)
        assert train.actors == set(train_actors)


def test_a_seed_gives_the_recorded_split_with_required_categories() -> None:
    annotated = _dataset([3, 5, 7]).with_annotations(
        _chases(CHASERS), category_config=CONFIG
    )
    for seed, train_actors in SIDES_WITH_CHASERS.items():
        train, _ = annotated.split(6, random_state=seed)
        assert train.actors == set(train_actors)


def test_the_seed_chooses_between_groups_with_a_single_actor() -> None:
    dataset = _dataset([1] * 8)
    annotated = dataset.with_annotations(
        _chases([(0, 0), (3, 0)]), category_config=CONFIG
    )
    several = dataset.with_annotations(
        {"first": _chases([(0, 0)]), "second": _chases([(1, 0)])},
        category_config={"first": CONFIG, "second": CONFIG},
    )
    sides = [dataset.split(4, random_state=seed)[0].actors for seed in SEEDS]
    assert all(len(side) == 4 for side in sides)
    assert len({frozenset(side) for side in sides}) > 10
    # Each group is on both sides for some seed.
    assert set.union(*sides) == dataset.actors
    assert set.intersection(*sides) == set()

    for seed, side in zip(SEEDS, sides, strict=True):
        assert dataset.split(4, random_state=seed)[0].actors == side
        train, _ = annotated.split(4, categories=[], random_state=seed)
        assert train.actors == side
        train, _ = several.split(4, categories={}, random_state=seed)
        assert train.actors == side


def test_the_seed_chooses_the_groups_that_are_rounded_up() -> None:
    dataset = _dataset([3, 3, 3, 3])
    rounded_up: set[frozenset[int | str]] = set()
    for seed in SEEDS:
        train, _ = dataset.split(6, random_state=seed)
        groups = [group for group, _ in train.actors]
        counts = {group: groups.count(group) for group in range(4)}
        assert sorted(counts.values()) == [1, 1, 2, 2]
        rounded_up.add(frozenset(g for g, count in counts.items() if count == 2))
    assert len(rounded_up) > 3


def test_required_categories_leave_the_other_groups_to_the_seed() -> None:
    dataset = _dataset([1] * 8)
    annotated = dataset.with_annotations(
        _chases([(0, 0), (3, 0)]), category_config=CONFIG
    )
    sides = [annotated.split(4, random_state=seed)[0].actors for seed in SEEDS]
    for side in sides:
        assert len(side) == 4
        assert len(side & {(0, 0), (3, 0)}) == 1
    others = dataset.actors - {(0, 0), (3, 0)}
    assert set.union(*sides) >= others
    assert not set.intersection(*sides) & others
