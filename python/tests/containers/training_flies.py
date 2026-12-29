"""Flies in two groups that walk and chase, and training on rows drawn from them."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal, NamedTuple, Self

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.base import BaseEstimator

from tests._columns import build_dyad_annotations, make_quantized_with_keypoints
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, Dataset
from vassi.containers.multi_target import MultiTargetDataset
from vassi.containers.protocols import Classifier, ensure_valid_classifier
from vassi.containers.sampling import KernelExtractor
from vassi.postural_features.expressions.temporal import Point
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView

type Flies = AnnotatedDataset | MultiTargetDataset
type Categories = Iterable[str] | Mapping[str, Iterable[str]]
type _Array = npt.NDArray[np.float64]

GROUPS = range(2)
FLIES = range(4)
ACTORS = [(group, fly) for group in GROUPS for fly in FLIES]
CONFIGS = {name: CategoryConfig(["none", name], "none") for name in ("walk", "chase")}
EXTRACTOR = KernelExtractor(
    Point("actor", 1).flatten().compile(), {"keypoints": "actor"}
)


def _track(group: int, fly: int) -> QuantizedTrajectoryView:
    """Six positions that no other fly has, close to those of the same timestamp."""
    offset = 0.1 * ACTORS.index((group, fly))
    positions = [(t + offset, 0.0) for t in range(6)]
    return make_quantized_with_keypoints([float(t) for t in range(6)], positions)


@dataclass(frozen=True)
class Case:
    """Eight flies in two groups that all walk. Some of them chase."""

    element_type: Literal["individual", "dyad"]
    several: bool

    def dataset(
        self,
        chasers: list[tuple[int, int]],
        walkers: list[tuple[int, int]] = ACTORS,
    ) -> Flies:
        trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {
            group: {fly: _track(group, fly) for fly in FLIES} for group in GROUPS
        }
        dataset = Dataset.from_trajectories(
            trajectories,
            group_dtype=int,
            actor_dtype=int,
            element_type=self.element_type,
        )

        def table(name: str, actors: list[tuple[int, int]]) -> QuantizedIntervalTable:
            annotations = build_dyad_annotations(
                [(fly, (fly + 1) % len(FLIES), 1, 2, name) for _, fly in actors],
                CONFIGS[name].categories,
                group_values=[group for group, _ in actors],
            )
            if self.element_type == "dyad":
                return annotations
            return annotations.select_metadata_columns(["category", "group", "actor"])

        if not self.several:
            return dataset.with_annotations(
                table("chase", chasers), category_config=CONFIGS["chase"]
            )
        tables = {"walk": table("walk", walkers), "chase": table("chase", chasers)}
        return dataset.with_annotations(tables, category_config=CONFIGS)

    @property
    def without_chase(self) -> list[Categories]:
        """Values of ``categories`` that do not require chasing."""
        if self.several:
            return [{}, {"chase": []}, {"chase": ["none"]}, {"walk": ["walk"]}]
        return [[], ["none"]]


every_case = pytest.mark.parametrize(
    "case",
    [
        Case(element_type, several)
        for element_type in ("individual", "dyad")
        for several in (False, True)
    ],
    ids=lambda case: f"{case.element_type}-{'several' if case.several else 'one'}",
)


def draw_half(
    train: Flies,
    extractor: KernelExtractor,
    /,
    *,
    random_state: int | None,
    undrawn: Collection[str] = (),
) -> object:
    """Draw half of the rows of every category, as a sampling function.

    ``undrawn`` names categories that the labels and configurations leave out.
    """
    if isinstance(train, MultiTargetDataset):
        sizes = {name: {"none": 0.5, name: 0.5} for name in train.category_configs}
        features, labels, configs = train.sample_by_categories(
            sizes, extractor, random_state=random_state
        )
        for column, name in enumerate(configs):
            if name in undrawn:
                labels[:, column] = 0
                configs[name] = CategoryConfig(["none"], "none")
        return features, labels, configs
    drawn, _ = train.sampler(random_state=random_state).sample_by_categories(
        {name: 0.5 for name in ("none", "chase") if name not in undrawn},
        extractor,
        background="none",
    )
    return drawn


class Fit(NamedTuple):
    """The seed of a classifier and the arguments of its ``fit``."""

    random_state: int | None
    X: _Array
    y: _Array
    sample_weight: _Array | None


def recording_classifier() -> tuple[Classifier, list[Fit]]:
    """A classifier for one or several targets, and the fits of all its copies."""
    fits: list[Fit] = []

    class Recording(BaseEstimator):
        supports_unlabeled: ClassVar[bool] = True

        # Absent until `fit`.
        classes_: _Array | list[_Array]  # pyright: ignore[reportUninitializedInstanceVariable]

        def __init__(self, random_state: int | None = None) -> None:
            self.random_state: int | None = random_state

        def fit(
            self, X: _Array, y: _Array, *, sample_weight: _Array | None = None
        ) -> Self:
            fits.append(Fit(self.random_state, X, y, sample_weight))
            several = y.ndim == 2
            self.classes_ = (
                [np.unique(column) for column in y.T] if several else np.unique(y)
            )
            return self

        def predict_proba(self, X: _Array) -> _Array | list[_Array]:
            def uniform(categories: _Array) -> _Array:
                return np.full((len(X), len(categories)), 1 / len(categories))

            if isinstance(self.classes_, list):
                return [uniform(categories) for categories in self.classes_]
            return uniform(self.classes_)

    return ensure_valid_classifier(Recording()), fits
