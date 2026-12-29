"""Selections of dyads by the actor and the recipient."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import combinations
from typing import Literal, cast

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from tests._columns import build_dyad_annotations, make_keypoint_track
from vassi.containers import CategoryConfig
from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
)
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.sampling import KernelExtractor, NeighborExtractor
from vassi.containers.scoping import selection_scope
from vassi.postural_features.common import distance
from vassi.postural_features.expressions.temporal import Point
from vassi.tabular_intervals import QuantizedIntervalTable

type _Key = tuple[int | str, int | str | tuple[int | str, int | str]]
type _Gaps = Literal["background", "unlabeled"]
type _Labeled = AnnotatedDataset | MultiTargetDataset
type _Predicted = AnnotatedPredictedDataset | PredictedMultiTargetDataset

GROUPS = range(3)
FLIES = range(4)
INDIVIDUALS = [(group, fly) for group in GROUPS for fly in FLIES]
N_TIMESTAMPS = 20
CONFIGS = {
    name: CategoryConfig(["apart", name], "apart") for name in ("contact", "groom")
}


def _flies(element_type: Literal["individual", "dyad"]) -> Dataset:
    """Flies at random positions."""
    rng = np.random.default_rng(0)
    timestamps = np.arange(N_TIMESTAMPS, dtype=np.float64)
    return Dataset.from_trajectories(
        {
            group: {
                fly: make_keypoint_track(
                    timestamps, {"keypoints": rng.random((N_TIMESTAMPS, 1, 2))}
                )
                for fly in FLIES
            }
            for group in GROUPS
        },
        group_dtype=int,
        actor_dtype=int,
        element_type=element_type,
    )


def _mutual(name: str) -> QuantizedIntervalTable:
    """Random labels, the same in both directions of a dyad."""
    rng = np.random.default_rng(list(CONFIGS).index(name))
    rows: list[tuple[int | str, int | str, int, int, str]] = []
    groups: list[int | str] = []
    for group in GROUPS:
        for a, b in combinations(FLIES, 2):
            for t in np.flatnonzero(rng.random(N_TIMESTAMPS) < 0.5).tolist():
                rows += [(a, b, t, t, name), (b, a, t, t, name)]
                groups += [group, group]
    return build_dyad_annotations(rows, CONFIGS[name].categories, group_values=groups)


def _one(gaps: _Gaps = "background") -> AnnotatedDataset:
    return _flies("dyad").with_annotations(
        _mutual("contact"), category_config=CONFIGS["contact"], gaps=gaps
    )


def _several(gaps: _Gaps = "background") -> MultiTargetDataset:
    tables = {name: _mutual(name) for name in CONFIGS}
    return _flies("dyad").with_annotations(tables, category_config=CONFIGS, gaps=gaps)


def _distance() -> KernelExtractor:
    gap = distance(Point("actor", 1), Point("recipient", 1), cross=False)
    return KernelExtractor(
        gap.compile(),
        {"keypoints": "actor"},
        recipient_sources={"keypoints": "recipient"},
    )


def _keys(dataset: Dataset) -> list[_Key]:
    return [key for key, _, _ in dataset.element_ranges()]


def _intervals(table: QuantizedIntervalTable) -> list[tuple[_Key, int, int, int]]:
    """The dyad, the bounds and the category of each interval."""
    names = ("group", "actor", "recipient", "category")
    columns = [np.asarray(table.column(name)).tolist() for name in names]
    return [
        ((group, (actor, recipient)), start, stop, category)
        for group, actor, recipient, category, start, stop in zip(
            *columns, table.start.tolist(), table.stop.tolist(), strict=True
        )
    ]


def _by_target(dataset: _Predicted) -> list[AnnotatedPredictedDataset]:
    if isinstance(dataset, AnnotatedPredictedDataset):
        return [dataset]
    return [dataset.target(name) for name in CONFIGS]


every_target = pytest.mark.parametrize("several", [False, True], ids=["one", "several"])


@every_target
@pytest.mark.parametrize("discard", [False, True])
@pytest.mark.parametrize("gaps", ["background", "unlabeled"])
def test_both_individuals_of_a_dyad_count(
    several: bool, discard: bool, gaps: _Gaps
) -> None:
    labeled = _several(gaps) if several else _one(gaps)
    rng = np.random.default_rng(0)
    proba = rng.dirichlet(np.ones(2), labeled.num_samples)
    if isinstance(labeled, MultiTargetDataset):
        whole = labeled.with_predictions(
            dict.fromkeys(CONFIGS, proba), category_config=CONFIGS
        ).discretize()
    else:
        whole = labeled.with_predictions(
            proba, category_config=CONFIGS["contact"]
        ).discretize()
    neighbors = NeighborExtractor(_distance(), keypoint_key="keypoints", k=2)
    for _ in range(5):
        given = {INDIVIDUALS[i] for i in rng.permutation(len(INDIVIDUALS))[:6]}
        keys: list[_Key] = []
        rows: list[int] = []
        for key, first, last in _by_target(whole)[0].element_ranges():
            group, dyad = key
            assert isinstance(dyad, tuple)
            if all(((group, fly) in given) != discard for fly in dyad):
                keys.append(key)
                rows += range(first, last)
        selected = whole.with_selection(given, discard=discard, include_recipients=True)
        assert type(selected) is type(whole)
        for part, target in zip(_by_target(selected), _by_target(whole), strict=True):
            assert _keys(part) == keys
            np.testing.assert_array_equal(part.y, target.y[rows])
            np.testing.assert_array_equal(part.y_proba, target.y_proba[rows])
            for table, table_of_target in [
                (part.annotations, target.annotations),
                (part.predictions, target.predictions),
            ]:
                intervals = _intervals(table_of_target)
                assert _intervals(table) == [i for i in intervals if i[0] in keys]
            np.testing.assert_array_equal(
                part.sampler().sample(1.0, neighbors)[0],
                target.sampler().sample(1.0, neighbors)[0][rows],
            )


def test_only_the_actor_counts_by_default() -> None:
    labeled = _one()
    for discard in (False, True):
        expected = [
            (group, dyad)
            for group, dyad in _keys(labeled)
            if isinstance(dyad, tuple) and (dyad[0] == 0) != discard
        ]
        default = labeled.with_selection([0], discard=discard)
        assert _keys(default) == expected
        actors = labeled.with_selection([0], discard=discard, include_recipients=False)
        assert _keys(actors) == expected


def test_every_form_of_an_entry_names_recipients() -> None:
    labeled = _one()
    expected = [(0, (0, 1)), (0, (1, 0))]
    entries: list[list[object]] = [
        [(0, 0), (0, 1)],
        [selection_scope.SpecificActor(0, 0), (0, 1)],
        [selection_scope.Group({0: [0, 1]})],
    ]
    for actors in entries:
        selected = labeled.with_selection(
            cast("Iterable[tuple[int, int]]", actors), include_recipients=True
        )
        assert _keys(selected) == expected
    by_id = labeled.with_selection(
        [selection_scope.Actor(0), 1], include_recipients=True
    )
    assert _keys(by_id) == [
        (group, dyad) for group in GROUPS for dyad in ((0, 1), (1, 0))
    ]


def test_an_individual_that_is_only_a_recipient_can_be_named() -> None:
    focal = _one().with_selection([(0, 0), (1, 0)])
    without = focal.with_selection([1], discard=True, include_recipients=True)
    assert _keys(without) == [(g, (0, other)) for g in (0, 1) for other in (2, 3)]
    pair = focal.with_selection([(0, 0), (0, 1)], include_recipients=True)
    assert _keys(pair) == [(0, (0, 1))]
    with pytest.raises(KeyError, match="actor 1 not found in group 0"):
        _ = focal.with_selection([(0, 1)])


@every_target
def test_a_selection_without_dyads_is_an_error(several: bool) -> None:
    labeled = _several() if several else _one()
    with pytest.raises(ValueError, match="^the given actors do not include both "):
        _ = labeled.with_selection([(0, 0), (1, 1)], include_recipients=True)
    with pytest.raises(ValueError, match="^every dyad has one of the given actors as"):
        _ = labeled.with_selection([0, 1, 2], discard=True, include_recipients=True)
    with pytest.raises(KeyError, match="actor 9 not found in group 0"):
        _ = labeled.with_selection([(0, 9)], include_recipients=True)


@pytest.mark.parametrize("discard", [False, True])
def test_individuals_do_not_have_recipients(discard: bool) -> None:
    individuals = _flies("individual")
    several = individuals.with_annotations(
        {}, category_config=CONFIGS, gaps="unlabeled"
    )
    message = (
        "^include_recipients=True reads recipients, which a dataset of individuals"
        " does not have$"
    )
    for dataset in (individuals, several):
        for actors in ([0], [9]):
            with pytest.raises(ValueError, match=message):
                _ = dataset.with_selection(
                    actors, discard=discard, include_recipients=True
                )


def _accuracy(labeled: _Labeled, include_recipients: bool) -> list[float]:
    """The share of correct labels in a cross-prediction, for each target."""

    def draw(
        train: _Labeled, extractor: KernelExtractor, *, random_state: int
    ) -> object:
        if include_recipients:
            train = train.with_selection(train.actors, include_recipients=True)
        if isinstance(train, MultiTargetDataset):
            sizes = {name: {"apart": 1.0, name: 1.0} for name in CONFIGS}
            return train.sample_by_categories(
                sizes, extractor, random_state=random_state
            )
        drawn, _ = train.sampler(random_state=random_state).sample_by_categories(
            {"apart": 1.0, "contact": 1.0}, extractor, background="apart"
        )
        return drawn

    predict = cast("Callable[..., _Predicted]", labeled.k_fold_predict)
    predicted = predict(
        4,
        DecisionTreeClassifier(),
        _distance(),
        draw,
        balance_sample_weights=False,
        random_state=0,
    ).discretize()
    return [
        float(np.mean(target.y_pred == target.y)) for target in _by_target(predicted)
    ]


@every_target
def test_random_mutual_labels_score_at_chance_without_their_mirrored_rows(
    several: bool,
) -> None:
    labeled = _several() if several else _one()
    assert all(share > 0.9 for share in _accuracy(labeled, include_recipients=False))
    assert all(share < 0.6 for share in _accuracy(labeled, include_recipients=True))
