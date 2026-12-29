"""Training both classifiers for several targets on partly scored groups."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, NamedTuple, Self, override

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.tree import DecisionTreeClassifier

from tests._rats_fixtures import (
    SCORED_CONFIGS,
    actor_keypoint_extractor,
    partly_scored_rats,
)
from vassi.containers import CategoryConfig
from vassi.containers.multi_target import MultiTargetDataset
from vassi.containers.protocols import (
    Classifier,
    MultiTargetClassifier,
    ensure_valid_classifier,
)
from vassi.containers.sampling import KernelExtractor
from vassi.containers.scoring import compute_balanced_weights
from vassi.optimization import OneClassifierPerTarget, SharedTreesClassifier

type Features = npt.NDArray[np.float64]
type Labels = npt.NDArray[np.uint8 | np.float32]


class Draw(NamedTuple):
    actors: set[tuple[int | str, int | str]]
    features: Features
    labels: Labels


class DrawRecorder:
    """Draws every row of a behavior and 300 others, and keeps what it drew."""

    def __init__(self) -> None:
        self.draws: list[Draw] = []

    def __call__(
        self,
        dataset: MultiTargetDataset,
        extractor: KernelExtractor,
        /,
        *,
        random_state: int | None,
    ) -> tuple[Features, Labels, Mapping[str, CategoryConfig]]:
        features, labels, configs = dataset.sample_by_categories(
            {name: {name: 1.0, "none": 300} for name in SCORED_CONFIGS},
            extractor,
            random_state=random_state,
        )
        self.draws.append(Draw(dataset.actors, features, labels))
        return features, labels, configs


def _tree() -> Classifier:
    # The draw of features at each split makes the fit depend on the seed.
    return ensure_valid_classifier(DecisionTreeClassifier(max_depth=3, max_features=9))


def _per_target() -> MultiTargetClassifier:
    return OneClassifierPerTarget(_tree())


def _shared_trees() -> MultiTargetClassifier:
    return SharedTreesClassifier(n_estimators=10, max_depth=3, n_jobs=1)


@pytest.fixture
def labeled(tmp_path: Path) -> MultiTargetDataset:
    return partly_scored_rats(tmp_path)


@pytest.mark.parametrize("model", [_per_target(), _shared_trees()])
def test_learns_every_target_from_partly_scored_groups(
    labeled: MultiTargetDataset, model: MultiTargetClassifier
) -> None:
    in_session_01 = np.arange(labeled.num_samples) < labeled.num_samples // 2
    np.testing.assert_array_equal(labeled.labeled[:, 1], in_session_01)
    assert labeled.labeled[:, 0].all()

    draw = DrawRecorder()
    predicted = labeled.k_fold_predict(
        2, model, actor_keypoint_extractor(), draw, random_state=0
    )
    assert all(np.isnan(drawn.labels[:, 1]).any() for drawn in draw.draws)
    scores = predicted.discretize().f1_score_timestamps()
    assert list(scores) == list(SCORED_CONFIGS)
    for score in scores.values():
        assert (score > 0.8).all()


def test_one_classifier_per_target_equals_runs_of_one_target(
    labeled: MultiTargetDataset,
) -> None:
    seeds: list[int] = []

    class Recorded(OneClassifierPerTarget):
        supports_unlabeled: ClassVar[bool] = True

        @override
        def fit(
            self,
            X: Features,
            y: Labels,
            *,
            sample_weight: Features | None = None,
        ) -> Self:
            assert self.random_state is not None
            seeds.append(self.random_state)
            return super().fit(X, y, sample_weight=sample_weight)

    extractor, draw = actor_keypoint_extractor(), DrawRecorder()
    predicted = labeled.k_fold_predict(
        2, Recorded(_tree()), extractor, draw, random_state=0
    )
    folds = labeled.k_fold(2, random_state=0)
    assert len(set(seeds)) == len(folds)
    for (train, test), drawn, seed in zip(folds, draw.draws, seeds, strict=True):
        assert drawn.actors == train.actors
        of_fold = predicted.with_selection(test.actors)
        for column, (name, config) in enumerate(SCORED_CONFIGS.items()):
            rows = ~np.isnan(drawn.labels[:, column])
            codes = drawn.labels[rows, column].astype(np.int64)
            single = (
                _tree()
                .set_params(random_state=seed)
                .fit(
                    drawn.features[rows],
                    codes,
                    sample_weight=compute_balanced_weights(codes, n_categories=2),
                )
            )
            alone = test.target(name).predict(single, extractor, category_config=config)
            np.testing.assert_array_equal(of_fold.target(name).y_proba, alone.y_proba)


def test_a_loop_over_the_folds_equals_the_cross_prediction(
    labeled: MultiTargetDataset,
) -> None:
    # Without draws of rows and features, the trees do not depend on the seed.
    model = SharedTreesClassifier(n_estimators=10, max_depth=3, n_jobs=1)
    extractor, draw = actor_keypoint_extractor(), DrawRecorder()
    expected = labeled.k_fold_predict(2, model, extractor, draw, random_state=0)

    y_proba = {name: np.zeros((labeled.num_samples, 2)) for name in SCORED_CONFIGS}
    rows = {
        key: slice(start, stop)
        for key, start, stop in labeled.target("contact").element_ranges()
    }
    folds = labeled.k_fold(2, random_state=0)
    for (_, test), (_, X, y) in zip(folds, draw.draws, strict=True):
        weights = compute_balanced_weights(y, n_categories=[2, 2])
        fitted = model.fit(X, y, sample_weight=weights)
        of_fold = test.predict(fitted, extractor, category_config=SCORED_CONFIGS)
        for key, start, stop in test.target("contact").element_ranges():
            for name in SCORED_CONFIGS:
                y_proba[name][rows[key]] = of_fold.target(name).y_proba[start:stop]
    predicted = labeled.with_predictions(y_proba, category_config=SCORED_CONFIGS)
    for name in SCORED_CONFIGS:
        np.testing.assert_array_equal(
            predicted.target(name).y_proba, expected.target(name).y_proba
        )


def test_a_sampling_function_can_label_unlabeled_cells(
    labeled: MultiTargetDataset,
) -> None:
    n_labels: list[int] = []

    def weigh(
        labels: npt.NDArray[np.uint8], /, *, category_config: CategoryConfig
    ) -> Features:
        if category_config == SCORED_CONFIGS["contact"]:
            n_labels.append(labels.size)
        return np.ones(labels.size)

    class Filling(DrawRecorder):
        @override
        def __call__(
            self,
            dataset: MultiTargetDataset,
            extractor: KernelExtractor,
            /,
            *,
            random_state: int | None,
        ) -> tuple[Features, Labels, Mapping[str, CategoryConfig]]:
            features, labels, configs = super().__call__(
                dataset, extractor, random_state=random_state
            )
            return features, np.nan_to_num(labels), configs

    draw = Filling()
    _ = labeled.k_fold_predict(
        2,
        _shared_trees(),
        actor_keypoint_extractor(),
        draw,
        balance_sample_weights=weigh,
        random_state=0,
    )
    # the draws had unlabeled contacts, and every row was trained on
    assert all(np.isnan(drawn.labels[:, 1]).any() for drawn in draw.draws)
    assert n_labels == [len(drawn.labels) for drawn in draw.draws]
