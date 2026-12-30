"""Shared fixtures for the optimization test suite.

A dataset is built with ``Schema``, ``DataStore`` and ``TimestampedView``, then
``Dataset.from_trajectories``, then ``with_annotations``.

Module name starts with ``_`` so pytest does not auto-collect it. Other
test modules import via ``from tests._optimization_fixtures import ...``.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Self, final, override

import numpy as np
import numpy.typing as npt
import optuna
import pytest
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from tests._columns import (
    build_dyad_annotations,
    encode_categorical_buffer,
    identity_column,
    make_keypoint_track,
    make_quantized_with_keypoints,
)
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
from vassi.containers.protocols import Classifier, MultiTargetSamplingFn
from vassi.containers.sampling import BaseExtractor, KernelExtractor
from vassi.containers.scoping import grouping_scope
from vassi.optimization.classifiers import OneClassifierPerTarget
from vassi.optimization.comparison import SettingsComparison, compare_settings
from vassi.optimization.experiment import (
    ExtractorFactory,
    KFoldExperiment,
    RunResult,
    SamplingFn,
    SamplingFnFactory,
)
from vassi.optimization.helpers import PostprocessingFn, without_postprocessing
from vassi.optimization.metrics import (
    Level,
    LevelMetrics,
    MetricsCollector,
    MetricsTree,
    Scores,
    Stage,
    StageCallback,
    metrics_from_user_attr,
)
from vassi.optimization.params import ParameterSpace
from vassi.optimization.pipeline import (
    PARAM_DEFAULTS,
    ParamsCategoryOutput,
    ParamsPipeline,
    ParamsSmoothing,
)
from vassi.optimization.scoring import ScoringFn, macro_f1_all_levels
from vassi.postural_features.common import distance
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.kernel import Kernel
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView

# Dimensions for tiny_annotated_dataset (constants kept in one place):
_T_TIMESTEPS = 240
_FG_INTERVAL_LEN = 12
_N_FG_INTERVALS_PER_GROUP = 8


def open_journal(path: Path) -> JournalStorage:
    """Open a journal with only Optuna, and with a lock that is not a symbolic link."""
    lock = JournalFileOpenLock(str(path))
    return JournalStorage(JournalFileBackend(str(path), lock_obj=lock))


def _dataset_with_foreground(foreground: list[str], *, seed: int) -> AnnotatedDataset:
    """Dyads of random walks, whose intervals alternate between the categories."""
    rng = np.random.default_rng(seed)
    timestamps = [float(i) for i in range(_T_TIMESTEPS)]

    def walk() -> npt.NDArray[np.float64]:
        return rng.standard_normal((_T_TIMESTEPS, 2)).cumsum(axis=0)

    def make_traj() -> QuantizedTrajectoryView:
        keypoints = np.stack([walk(), walk()], axis=1)
        return make_keypoint_track(timestamps, {"keypoints": keypoints})

    trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {
        g: {0: make_traj(), 1: make_traj()} for g in range(3)
    }
    dataset = Dataset.from_trajectories(
        trajectories,
        group_dtype=int,
        actor_dtype=int,
        element_type="dyad",
    )

    spacing = _T_TIMESTEPS // (_N_FG_INTERVALS_PER_GROUP + 1)
    rows: list[tuple[int | str, int | str, int, int, str]] = []
    groups: list[int | str] = []
    for g in range(3):
        for i in range(_N_FG_INTERVALS_PER_GROUP):
            start = (i + 1) * spacing
            stop = min(start + _FG_INTERVAL_LEN, _T_TIMESTEPS - 1)
            label = foreground[i % len(foreground)]
            for actor, recipient in ((0, 1), (1, 0)):
                rows.append((actor, recipient, start, stop, label))
                groups.append(g)
    categories = ["background", *foreground]
    annotations = build_dyad_annotations(rows, categories, group_values=groups)
    return dataset.with_annotations(
        annotations, category_config=CategoryConfig(categories, "background")
    )


def tiny_annotated_dataset(seed: int = 0) -> AnnotatedDataset:
    """Programmatically constructed 2-category dyad dataset.

    Dimensions: 3 groups x 2 actors x ``_T_TIMESTEPS`` timesteps x 2
    keypoints x 2 dims (x, y). Categories: ``["background", "a"]`` with
    "a" as foreground. Each group has ``_N_FG_INTERVALS_PER_GROUP``
    foreground intervals of length ``_FG_INTERVAL_LEN``, evenly spaced
    over the timeline.

    Coordinates are drawn from ``np.random.default_rng(seed)``,
    deterministic.
    """
    return _dataset_with_foreground(["a"], seed=seed)


def three_category_annotated_dataset(seed: int = 0) -> AnnotatedDataset:
    """Programmatically constructed 3-category dyad dataset.

    Same shape as :func:`tiny_annotated_dataset` (3 groups x 2 actors x
    ``_T_TIMESTEPS`` timesteps x 2 keypoints x 2 dims), with categories
    ``["background", "a", "b"]`` and both ``"a"`` and ``"b"`` as
    foreground. Each group's ``_N_FG_INTERVALS_PER_GROUP`` foreground
    intervals alternate between the two, so every group carries both and
    a per-group fold split leaves each fold's test partition covering
    the full category set.

    Three categories are the minimum that lets a sampled configuration
    omit a foreground category while still retaining a background and a
    foreground. That omission is what makes a sampled configuration a
    strict subsequence of this one, so the two disagree on the position
    of every category after the omitted one.

    Coordinates are drawn from ``np.random.default_rng(seed)``,
    deterministic.
    """
    return _dataset_with_foreground(["a", "b"], seed=seed)


RARE_ACTORS: Final[tuple[tuple[int, int], ...]] = ((0, 0), (1, 1))
"""The actors of :func:`rare_category_dataset` that show ``"b"``."""


def rare_category_dataset() -> AnnotatedDataset:
    """The dyads of :func:`tiny_annotated_dataset`, with ``"b"`` for two actors.

    All actors show ``"a"``. Three folds cannot all have ``"b"``.
    """
    dataset = tiny_annotated_dataset(seed=0)
    actors = [(group, actor) for group in range(3) for actor in range(2)]
    labels: list[tuple[int, int, int, str]] = [
        (group, actor, start, label)
        for group, actor in actors
        for start, label in ((30, "a"), (90, "b"), (150, "a"))
        if label == "a" or (group, actor) in RARE_ACTORS
    ]
    annotations = build_dyad_annotations(
        [(actor, 1 - actor, start, start + 20, a) for _, actor, start, a in labels],
        ["background", "a", "b"],
        group_values=[group for group, *_ in labels],
    )
    return dataset.with_annotations(
        annotations,
        category_config=CategoryConfig(["background", "a", "b"], "background"),
    )


def rare_category_targets() -> MultiTargetDataset:
    """:func:`rare_category_dataset` as ``"state"``, and a target ``"contact"``."""
    labeled = rare_category_dataset()
    return labeled.with_annotations(
        {"state": labeled.annotations, "contact": contact_annotations("touch")},
        category_config={
            "state": labeled.category_config,
            "contact": CategoryConfig(["apart", "touch"], "apart"),
        },
    )


def sample_without_b(
    dataset: AnnotatedDataset,
    extractor: BaseExtractor,
    *,
    random_state: int | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8], CategoryConfig]:
    (X, y, config), _ = dataset.sampler(random_state=random_state).sample_by_categories(
        {"background": 20, "a": 20}, extractor, background="background"
    )
    return X, y, config


def by_group() -> grouping_scope.Group:
    """One block per group. The two actors that show ``"b"`` are in different blocks."""
    return grouping_scope.Group({0: "x", 1: "y", 2: "z"})


def sparsely_labeled_result() -> AnnotatedPredictedDataset:
    """Predictions that are right on every labeled timestamp.

    Every dyad is annotated none, approach, undefined, approach for two
    timestamps each. The prediction configuration omits ``"undefined"``, and
    ``"approach"`` is predicted on the undefined timestamps.
    """
    intervals = [
        (1, 2, "none"),
        (3, 4, "approach"),
        (5, 6, "undefined"),
        (7, 8, "approach"),
    ]
    rows: list[tuple[int | str, int | str, int, int, str]] = []
    groups: list[int | str] = []
    for group in (0, 1):
        for actor, recipient in ((0, 1), (1, 0)):
            for start, stop, label in intervals:
                rows.append((actor, recipient, start, stop, label))
                groups.append(group)
    categories = ["undefined", "none", "approach"]
    trajectory = make_quantized_with_keypoints(
        [float(t) for t in range(1, 9)], [(0.0, 0.0), (1.0, 1.0)] * 8, n_keypoints=2
    )
    dataset = Dataset.from_trajectories(
        {group: {0: trajectory, 1: trajectory} for group in (0, 1)},
        group_dtype=int,
        actor_dtype=int,
        element_type="dyad",
    )
    annotated = dataset.with_annotations(
        build_dyad_annotations(rows, categories, group_values=groups),
        category_config=CategoryConfig(categories, background="undefined"),
    )
    none_code = categories.index("none")
    predicted = (np.asarray(annotated.y) != none_code).astype(np.intp)
    return annotated.with_predictions(
        np.eye(2)[predicted],
        category_config=CategoryConfig(["none", "approach"], background="none"),
    ).discretize()


def contact_annotations(category: str) -> QuantizedIntervalTable:
    """Two intervals per dyad of :func:`three_category_annotated_dataset`.

    ``category`` is their label, and the other category is ``"apart"``.
    """
    rows: list[tuple[int | str, int | str, int, int, str]] = [
        (actor, recipient, start, start + 40, category)
        for _ in range(3)
        for actor, recipient in ((0, 1), (1, 0))
        for start in (30, 150)
    ]
    groups: list[int | str] = [group for group in range(3) for _ in range(4)]
    return build_dyad_annotations(rows, ["apart", category], group_values=groups)


def two_target_dataset() -> MultiTargetDataset:
    """The dyads of :func:`three_category_annotated_dataset` with a second target.

    ``"state"`` has its three categories. ``"contact"`` has two, one of them with
    a slash in its name.
    """
    labeled = three_category_annotated_dataset(seed=0)
    return labeled.with_annotations(
        {
            "state": labeled.annotations,
            "contact": contact_annotations("near/touch"),
        },
        category_config={
            "state": labeled.category_config,
            "contact": CategoryConfig(["apart", "near/touch"], "apart"),
        },
    )


def two_target_result() -> PredictedMultiTargetDataset:
    """Random predictions for :func:`two_target_dataset`.

    The columns of ``"contact"`` have another order than its annotations.
    """
    dataset = two_target_dataset()
    generator = np.random.default_rng(0)
    return dataset.with_predictions(
        {
            "state": generator.dirichlet(np.ones(3), dataset.num_samples),
            "contact": generator.dirichlet([1, 3], dataset.num_samples),
        },
        category_config={
            "state": dataset.category_configs["state"],
            "contact": CategoryConfig(["near/touch", "apart"], "apart"),
        },
    ).discretize()


def direct_scores(
    result: AnnotatedPredictedDataset, *, ignore: Iterable[str] | None = None
) -> dict[Level, npt.NDArray[np.float64]]:
    """F1 per category at every level, from the dataset's own methods."""
    return {
        "timestamp": result.f1_score_timestamps(ignore=ignore),
        "annotation": result.f1_score_annotations(ignore=ignore),
        "prediction": result.f1_score_predictions(ignore=ignore),
    }


def tiny_kernel() -> Kernel:
    """Minimal 2-feature Kernel using the high-level ``distance`` helper.

    Declares two distinct kernel sources (``"actor_pose"`` and
    ``"recipient_pose"``), each a 2-slot ``Point`` mirroring the
    ``(2, 2)``-shape ``"keypoints"`` trajectory column. Element-wise
    distance with ``cross=False`` between the two slot pairs produces
    2 distance features.
    """
    actor_pose = Point("actor_pose", 2)
    recipient_pose = Point("recipient_pose", 2)
    return distance(
        actor_pose.select([0, 1]),
        recipient_pose.select([0, 1]),
        cross=False,
    ).compile()


def tiny_kernel_extractor() -> KernelExtractor:
    """KernelExtractor wrapping ``tiny_kernel()`` for dyad sampling.

    Maps the dataset's ``"keypoints"`` trajectory column to the kernel's
    ``"actor_pose"`` input on the actor side and to ``"recipient_pose"``
    on the recipient side.
    """
    return KernelExtractor(
        tiny_kernel(),
        actor_sources={"keypoints": "actor_pose"},
        recipient_sources={"keypoints": "recipient_pose"},
    )


def tiny_classifier_inputs(
    n: int = 32, seed: int = 0
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """``(X, y, sample_weight)`` for fit/predict round-trip tests."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 4))
    y = (rng.uniform(size=n) > 0.5).astype(np.int64)
    weights = np.ones(n, dtype=np.float64)
    return X, y, weights


class StubClassifier:
    """Classifier-conforming stub.

    Learns class-conditional means + isotropic covariance during fit;
    predicts via -squared-Euclidean-distance + small Gaussian noise to
    softmax. Designed so fit + predict_proba on
    ``tiny_annotated_dataset`` has signal (best macro-F1 > 0.5 in
    integration tests). ``random_state`` seeds the noise, so it is the
    one parameter that changes what this classifier predicts.

    Conforms to the Classifier Protocol
    (``vassi.containers.protocols.Classifier``): fit, predict_proba,
    get_params, set_params, with ``random_state`` among the parameters
    ``get_params`` reports and ``set_params`` applies. Cross-validation
    rebuilds this classifier once per fold through ``sklearn.base.clone``
    and then hands the copy that fold's seed, so a fold whose seed did
    not land would draw the same noise as every other fold.
    ``set_params`` rejects any keyword it does not recognize rather than
    dropping it, which is what makes such a fold visible.
    """

    def __init__(self, random_state: int = 0) -> None:
        # Named and stored exactly as the constructor takes it:
        # ``sklearn.base.clone`` rebuilds the fold's copy by feeding
        # ``get_params`` back through the constructor and then checks that
        # each value it passed in is the identical object coming out.
        self.random_state: int = random_state
        self._means: npt.NDArray[np.float64] | None = None
        # `classes_` is what Rust's PyClassifier::check_fitted looks for via
        # hasattr; present-and-non-empty signals the model is fitted. Set
        # in fit() below; declared here so static type-check sees it.
        self.classes_: npt.NDArray[np.uint8] = np.array([], dtype=np.uint8)

    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.int64],
        *,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        n_classes = int(y.max()) + 1 if y.size > 0 else 2
        means = np.zeros((n_classes, X.shape[1]), dtype=np.float64)
        weights = (
            sample_weight
            if sample_weight is not None
            else np.ones(y.size, dtype=np.float64)
        )
        for c in range(n_classes):
            mask = y == c
            if mask.any():
                w = weights[mask]
                means[c] = (X[mask] * w[:, None]).sum(axis=0) / max(w.sum(), 1e-12)
        self._means = means
        # sklearn convention: classes_ is the array of unique class labels
        # encountered during fit. The bindings check `hasattr(model, "classes_")`
        # before they call predict_proba, and raise an error without it.
        self.classes_ = np.unique(y).astype(np.uint8)
        return self

    def predict_proba(
        self,
        X: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        if self._means is None:
            raise RuntimeError("StubClassifier.predict_proba called before fit")
        diffs = X[:, None, :] - self._means[None, :, :]
        sq = np.einsum("nkf,nkf->nk", diffs, diffs)
        rng = np.random.default_rng(self.random_state)
        noise = rng.standard_normal(sq.shape) * 0.01
        logits = -sq + noise
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep
        return {"random_state": self.random_state}

    def set_params(self, **kwargs: object) -> Self:
        unknown = sorted(set(kwargs) - {"random_state"})
        if unknown:
            names = ", ".join(unknown)
            raise ValueError(f"StubClassifier has no parameter(s) {names}")
        if "random_state" in kwargs:
            seed_val = kwargs["random_state"]
            if not isinstance(seed_val, int):
                msg = f"random_state must be int, got {type(seed_val).__name__}"
                raise TypeError(msg)
            self.random_state = seed_val
        return self


# Helpers used by the integration tests


class PerTargetStub(OneClassifierPerTarget):
    """One :class:`StubClassifier` per target, created without an argument."""

    def __init__(
        self, classifier: Classifier | None = None, *, random_state: int | None = None
    ) -> None:
        super().__init__(classifier or StubClassifier(), random_state=random_state)


def tiny_dataset_factory() -> AnnotatedDataset:
    """Top-level, serializable dataset factory for spawn-based workers.

    ``run_optuna_hyperparameter_search`` materializes the dataset once
    per rank/worker via this callable. Spawned workers receive it
    through the executor's queue, so it must be a top-level def (not a
    lambda or closure). Uses ``seed=0`` so every worker constructs the
    same dataset.
    """
    return tiny_annotated_dataset(seed=0)


def no_dataset() -> AnnotatedDataset:
    """A dataset factory for calls that must not load the dataset."""
    pytest.fail("the dataset was loaded")


def tiny_factory(params: ParamsPipeline) -> KernelExtractor:
    """ExtractorFactory that returns the standard tiny_kernel_extractor.

    Ignores params (the tiny fixture's kernel doesn't have search-space
    dimensions). Used by integration tests in
    test_optimization_search_*.py and the MPI runner.

    Parameter is named ``params`` (not ``_params``) to match the
    ``ExtractorFactory`` Protocol signature; basedpyright otherwise
    flags the call site with a name mismatch.
    """
    del params  # kernel is fixed for the fixture
    return tiny_kernel_extractor()


def tiny_sampling_fn(
    dataset: AnnotatedDataset,
    extractor: BaseExtractor,
    *,
    random_state: int | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.uint8],
    "CategoryConfig",
]:
    """SamplingFunction that draws balanced samples by category.

    Accepts ``random_state`` (forwarded by ``k_fold_predict``) but ignores it:
    this fixture is used where determinism is not asserted. For seed-sensitive
    tests use ``seeded_sample`` / ``SeededSamplerFactory``. Caps each category
    at 40 samples (or its actual count).
    """
    del random_state
    sampler = dataset.sampler()
    counts = dataset.num_samples_by_category()
    (X, y, cfg), _ = sampler.sample_by_categories(
        {c: min(40, n) for c, n in counts.items()},
        extractor,
        background="background",
        min_per_stratum=1,
    )
    return X, y, cfg


def seeded_sample(
    dataset: AnnotatedDataset,
    extractor: BaseExtractor,
    *,
    random_state: int | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.uint8],
    "CategoryConfig",
]:
    """SamplingFunction variant that respects ``random_state``.

    Constructs ``dataset.sampler(random_state=random_state)`` so the
    draw is deterministic given a fixed int seed. Used by end-to-end
    determinism tests that pin "two ``run()`` calls with the same trial
    seed produce identical scores".
    """
    sampler = dataset.sampler(random_state=random_state)
    counts = dataset.num_samples_by_category()
    # Cap mirrors ``tiny_sampling_fn`` so seeded vs unseeded sample
    # sizes match, so tests that swap between the two see only the
    # seed-induced variation, not a sample-budget difference.
    (X, y, cfg), _ = sampler.sample_by_categories(
        {c: min(40, n) for c, n in counts.items()},
        extractor,
        background="background",
        min_per_stratum=1,
    )
    return X, y, cfg


def seeded_sample_of_targets(
    dataset: MultiTargetDataset,
    extractor: BaseExtractor,
    /,
    *,
    random_state: int | None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.uint8 | np.float32],
    Mapping[str, CategoryConfig],
]:
    """:func:`seeded_sample` for several targets, with 20 rows per category."""
    sizes = {
        name: dict.fromkeys(config.categories, 20)
        for name, config in dataset.category_configs.items()
    }
    return dataset.sample_by_categories(sizes, extractor, random_state=random_state)


def recording_sample_of_targets(
    train_sides: list[frozenset[tuple[int | str, int | str]]],
) -> MultiTargetSamplingFn[MultiTargetDataset, BaseExtractor, CategoryConfig]:
    """:func:`seeded_sample_of_targets`, which adds the train actors to a list."""

    def recorded(
        dataset: MultiTargetDataset,
        extractor: BaseExtractor,
        /,
        *,
        random_state: int | None,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.uint8 | np.float32],
        Mapping[str, CategoryConfig],
    ]:
        train_sides.append(frozenset(dataset.actors))
        return seeded_sample_of_targets(dataset, extractor, random_state=random_state)

    return recorded


@dataclass(frozen=True)
class SeededSamplerFactory:
    """SamplingFnFactory returning the seed-respecting ``seeded_sample``.

    Module-scope frozen dataclass so spawn-method workers can serialize it.
    The returned ``SamplingFn`` receives its per-fold ``random_state`` from
    ``Dataset.k_fold_predict``, so two ``run()`` calls with the same trial seed
    produce identical draws.
    """

    def __call__(self, params: ParamsPipeline) -> SamplingFn:
        del params
        return seeded_sample


class IntParams(ParamsPipeline):
    """Tiny ParamsPipeline subclass with two boolean knobs.

    Module-scope so spawn-based workers can resolve it by qualname.
    Used by the linear, local-parallel, MPI, and summarize integration
    tests.
    """

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        _ = space.suggest_bool("balance_sample_weights")
        _ = space.suggest_bool("use_sliding_window_features")


class ContinuousParams(ParamsPipeline):
    """:class:`IntParams` plus one continuous dimension.

    ``IntParams``' two booleans span four points, so two searches that
    sample independently land on the same parameters often enough that
    agreement between them carries no information. A float drawn
    uniformly from a real interval repeats with probability on the order
    of ``2**-53``, which is what lets a test read disagreement between
    two runs as evidence about the sampler rather than as luck.

    Module-scope for the same reason as :class:`IntParams`: it travels
    to spawned workers inside the frozen experiment specification, which
    resolves it by qualified name.
    """

    weight: float

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        _ = space.suggest_bool("balance_sample_weights")
        _ = space.suggest_bool("use_sliding_window_features")
        _ = space.suggest_float("weight", 0.0, 1.0)


class WindowParams(ParamsPipeline):
    """A window size within the bounds ``PARAM_DEFAULTS`` holds when sampled."""

    window_size: int

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        bounds = PARAM_DEFAULTS.aggregator.window_size
        space.assign("balance_sample_weights", True)
        space.assign("use_sliding_window_features", False)
        _ = space.suggest_int("window_size", bounds.min, bounds.max, step=bounds.step)


OPTIMUM_PARAMS: Final[dict[str, bool]] = {
    "balance_sample_weights": True,
    "use_sliding_window_features": False,
}
"""The single point in ``IntParams``' space where the objective reaches 1.0."""


PLAIN_PARAMS: Final[IntParams] = IntParams(
    balance_sample_weights=True,
    use_sliding_window_features=False,
)
"""``IntParams`` with no postprocessing configured.

``params_category_output`` is left at its ``None`` default, so
``default_category_postprocessing`` applies neither smoothing nor
thresholding and all three of its stages carry the same dataset. The
degenerate case, and a real one: it is what a pipeline that searches no
postprocessing knobs produces.
"""


POSTPROCESSING_PARAMS: Final[IntParams] = IntParams(
    balance_sample_weights=True,
    use_sliding_window_features=False,
    params_category_output={
        "a": ParamsCategoryOutput(
            use_quantile_range_filter=False,
            use_smoothing=True,
            use_thresholding=True,
            params_smoothing=ParamsSmoothing(sliding_metric="mean", window_size=9),
            threshold=0.35,
        )
    },
)
"""``IntParams`` carrying smoothing and thresholding on the ``"a"`` category.

The counterpart to :data:`PLAIN_PARAMS`, and the one a test needs to see
a wrong payload: under it ``default_category_postprocessing``'s ``raw``,
``smoothed`` and ``thresholded`` stages carry three numerically distinct
datasets, so a stage that reports a neighbor's dataset is visible. Only
``"a"`` is configured because it is the sole foreground category of
:func:`tiny_annotated_dataset`.
"""


@final
class ConstantClassifier:
    """Emits a fixed probability field. Ignores its features; learns nothing.

    Conforms to the Classifier Protocol so the search machinery accepts it,
    while contributing nothing to the objective, which is decided entirely by
    ``objective_postprocessing``.

    It takes and reports a ``random_state`` like any other classifier, so it
    passes ``ensure_valid_classifier``, but nothing it does consumes one: its
    output is the same field whatever seed a fold hands it.
    """

    def __init__(self, random_state: int = 0) -> None:
        self.random_state: int = random_state
        self.classes_: npt.NDArray[np.uint8] = np.array([], dtype=np.uint8)

    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.int64],
        *,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        del X, sample_weight
        self.classes_ = np.unique(y).astype(np.uint8)
        return self

    def predict_proba(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        out = np.zeros((X.shape[0], 2), dtype=np.float64)
        out[:, 0] = 1.0
        return out

    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep
        return {"random_state": self.random_state}

    def set_params(self, **kwargs: object) -> Self:
        unknown = sorted(set(kwargs) - {"random_state"})
        if unknown:
            names = ", ".join(unknown)
            raise ValueError(f"ConstantClassifier has no parameter(s) {names}")
        if "random_state" in kwargs:
            value = kwargs["random_state"]
            if not isinstance(value, int):
                msg = f"random_state must be int, got {type(value).__name__}"
                raise TypeError(msg)
            self.random_state = value
        return self


def constant_scorer(result: AnnotatedPredictedDataset) -> float:
    """A scorer that returns a bare float and reports no diagnostics."""
    del result
    return 0.5


def objective_postprocessing(
    result: AnnotatedPredictedDataset,
    *,
    params: ParamsPipeline,
    on_stage: StageCallback | None = None,
) -> AnnotatedPredictedDataset:
    """A closed-form objective, with no learning anywhere in it.

    The postprocessing hook is the only one that receives ``params``, so it
    is where a parameter-dependent objective has to live. At
    ``OPTIMUM_PARAMS`` it rebuilds the predictions from the ground-truth
    annotations, scoring exactly 1.0; anywhere else it emits all-background.
    The objective therefore takes two values and its argmax is known on
    paper, so a test can assert the search finds it.

    Accepts ``on_stage`` so it conforms to
    :class:`~vassi.optimization.PostprocessingFn`. It smooths nothing and
    thresholds nothing, so the one stage it produces is ``raw``, the same
    name ``without_postprocessing`` gives the identical operation.
    """
    matches = (
        params.balance_sample_weights == OPTIMUM_PARAMS["balance_sample_weights"]
        and params.use_sliding_window_features
        == OPTIMUM_PARAMS["use_sliding_window_features"]
    )
    codes = result.y.astype(np.uint8)
    proba = np.zeros((codes.shape[0], 2), dtype=np.float64)
    if matches:
        proba[np.arange(codes.shape[0]), codes] = 1.0
    else:
        proba[:, 0] = 1.0
    rebuilt = result.with_predictions(proba, category_config=result.category_config)
    out = rebuilt.discretize()
    if on_stage is not None:
        on_stage("raw", out)
    return out


_SEED_STAGE: Final[Stage] = "raw"
_SEED_LEVEL: Final[Level] = "timestamp"


@final
@dataclass(frozen=True)
class SeedRecordingCollector:
    """A collector that reports the trial's seed instead of its scores.

    ``KFoldExperiment`` hands its collector the ``random_state`` the
    trial ran under, and the tree the collector returns is what
    ``run_optuna_hyperparameter_search`` writes to
    ``trial.user_attrs["metrics"]``. That is the only per-trial channel
    that survives both a spawned worker and the journal, so a test that
    needs to see the seed a worker derived reads it back from there.

    The seed travels as ``macro_all`` because every leaf of the tree is
    a float. A seed below ``2**32`` is exact in float64, so the value
    round-trips through the journal's JSON without loss; a wider seed
    would not, which is one more consumer of the capped range
    :func:`vassi.optimization.distributed.per_trial_seed` returns.

    Module-scope and frozen so a spawned worker can deserialize it by
    qualified name, as :class:`~vassi.optimization.MetricsCollector`
    requires of any custom collector.
    """

    def __call__(
        self,
        stages: Mapping[Stage, AnnotatedPredictedDataset],
        /,
        *,
        k: int | None = None,
        random_state: int | None = None,
        categories: list[str] | Mapping[str, Iterable[str]] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
    ) -> MetricsTree[Stage]:
        del stages, k, categories, group_by
        if random_state is None:
            msg = "SeedRecordingCollector records a seed and was given none"
            raise ValueError(msg)
        return {
            _SEED_STAGE: {
                _SEED_LEVEL: LevelMetrics(
                    overall=Scores(macro_all=float(random_state), macro_foreground=0.0)
                )
            }
        }


def recorded_trial_seed(trial: optuna.trial.FrozenTrial) -> int:
    """Read back what :class:`SeedRecordingCollector` stamped on one trial.

    Raises:
        KeyError: If the trial carries no recorded seed, which means the
            collector never reached it.
    """
    tree = metrics_from_user_attr(trial.user_attrs.get("metrics"))
    return int(tree[_SEED_STAGE][_SEED_LEVEL].overall.macro_all)


def recorded_trial_seeds(study: optuna.Study) -> dict[int, int]:
    """The seed each trial of a study ran under, keyed by trial number."""
    return {trial.number: recorded_trial_seed(trial) for trial in study.trials}


ANIMALS: Final[dict[tuple[int, int], str]] = {
    (0, 0): "first",
    (1, 1): "first",
    (1, 0): "second",
    (2, 1): "second",
    (2, 0): "third",
    (0, 1): "third",
}
"""The animal behind every actor of :func:`tiny_annotated_dataset`.

Each of the three is tracked in two groups. Two folds of three actors divide at
least one animal.
"""


def by_animal() -> grouping_scope.Actor:
    return grouping_scope.Actor(ANIMALS)


type Actors = tuple[tuple[int | str, int | str], ...]


@final
@dataclass(frozen=True)
class FoldRecordingSampler:
    """A factory of :func:`seeded_sample` that writes the train actors of each fold.

    One file per fold, because the folds of a search can run in several
    processes.
    """

    directory: Path

    def __call__(self, params: ParamsPipeline) -> SamplingFn:
        del params
        return self._sample

    def _sample(
        self,
        dataset: AnnotatedDataset,
        extractor: BaseExtractor,
        *,
        random_state: int | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8], CategoryConfig]:
        path = self.directory / f"{uuid.uuid4().hex}.json"
        _ = path.write_text(json.dumps(sorted(dataset.actors, key=repr)))
        return seeded_sample(dataset, extractor, random_state=random_state)

    def recorded(self) -> list[Actors]:
        """The train actors of every fold, sorted."""
        folds = [json.loads(path.read_text()) for path in self.directory.iterdir()]
        return sorted(tuple((group, actor) for group, actor in fold) for fold in folds)


def train_actors(
    seeds: Iterable[int], *, k: int, group_by: grouping_scope.Actor | None
) -> list[Actors]:
    """The train actors of every fold that ``k_fold`` gives for the seeds, sorted."""
    dataset = tiny_dataset_factory()
    return sorted(
        tuple(sorted(train.actors, key=repr))
        for seed in seeds
        for train, _ in dataset.k_fold(k, group_by=group_by, random_state=seed)
    )


def folds_as_blocks(
    dataset: AnnotatedDataset | MultiTargetDataset,
    k: int,
    *,
    random_state: int,
    group_by: grouping_scope.Actor | None = None,
) -> grouping_scope.Actor:
    """The test side of every fold of ``k_fold`` as one block."""
    folds = dataset.k_fold(k, group_by=group_by, random_state=random_state)
    return grouping_scope.Actor(
        {actor: fold for fold, (_, test) in enumerate(folds) for actor in test.actors}
    )


def repeat_trial(
    trial: optuna.trial.FrozenTrial,
    params_cls: type[ParamsPipeline],
    scoring_function: ScoringFn,
    *,
    postprocessing_function: PostprocessingFn = without_postprocessing,
    postprocessing_options: Sequence[Mapping[str, object]] | None = None,
    metrics_collector: MetricsCollector | None = None,
    group_by: grouping_scope.Actor | None = None,
) -> RunResult:
    """Run a trial again as an experiment with the seed that the trial records.

    The search used two folds of :func:`tiny_dataset_factory`,
    :func:`tiny_factory`, :class:`StubClassifier` and
    :class:`SeededSamplerFactory`.
    """
    return KFoldExperiment(
        params=params_cls.init_from(trial),
        dataset=tiny_dataset_factory(),
        extractor_factory=tiny_factory,
        classifier_cls=StubClassifier,
        k=2,
        sampling_function_factory=SeededSamplerFactory(),
        scoring_function=scoring_function,
        postprocessing_function=postprocessing_function,
        postprocessing_options=postprocessing_options,
        metrics_collector=metrics_collector,
        group_by=group_by,
        random_state=trial.user_attrs["random_state"],
    ).run()


def label_by_weight(
    result: AnnotatedPredictedDataset,
    *,
    params: ParamsPipeline,
    on_stage: StageCallback | None = None,
    factor: float = 1.0,
) -> AnnotatedPredictedDataset:
    """Discretize with a threshold that depends on a :class:`ContinuousParams`."""
    assert isinstance(params, ContinuousParams)
    labeled = result.discretize({"background": factor * params.weight})
    if on_stage is not None:
        on_stage("thresholded", labeled)
    return labeled


WEIGHTS: Final[Mapping[str, float]] = {"present": 0.9, "lower": 0.6}
FACTORS: Final[Sequence[Mapping[str, object]]] = [
    {"factor": factor} for factor in (1.0, 0.8, 1.1)
]


def params_with_weight(weight: float) -> ContinuousParams:
    return ContinuousParams(
        balance_sample_weights=True, use_sliding_window_features=False, weight=weight
    )


def compare_weights(
    weights: Mapping[str, float] = WEIGHTS,
    *,
    seeds: Iterable[int] = (3, 4, 5),
    dataset: AnnotatedDataset | Callable[[], AnnotatedDataset] = tiny_dataset_factory,
    extractor_factory: ExtractorFactory = tiny_factory,
    classifier_cls: type[Classifier] = StubClassifier,
    k: int = 2,
    sampling_function_factory: SamplingFnFactory | None = None,
    scoring_function: ScoringFn = macro_f1_all_levels,
    postprocessing_function: PostprocessingFn = label_by_weight,
    postprocessing_options: Sequence[Mapping[str, object]] | None = FACTORS,
    n_jobs: int = 1,
    threads_per_worker: int | None = None,
    storage_path: Path | str | None = None,
    metrics_collector: MetricsCollector | None = None,
    group_by: grouping_scope.Group | None = None,
    categories: list[str] | None = None,
) -> SettingsComparison:
    """Compare :class:`ContinuousParams` that differ in their weight."""
    return compare_settings(
        {name: params_with_weight(weight) for name, weight in weights.items()},
        dataset,
        extractor_factory,
        classifier_cls,
        seeds=seeds,
        k=k,
        sampling_function_factory=sampling_function_factory or SeededSamplerFactory(),
        scoring_function=scoring_function,
        postprocessing_function=postprocessing_function,
        postprocessing_options=postprocessing_options,
        n_jobs=n_jobs,
        threads_per_worker=threads_per_worker,
        storage_path=storage_path,
        metrics_collector=metrics_collector,
        group_by=group_by,
        categories=categories,
    )


@final
@dataclass(frozen=True)
class RankOfTwo:
    """Stands in for ``Environment`` so one rank's path runs in-process.

    ``run_optuna_hyperparameter_search`` reads exactly ``size``,
    ``rank``, ``is_root``, ``bcast`` and ``barrier`` from its
    environment, and with a single process actually running, the last
    two are an identity and a no-op. Substituting this drives the
    journal-backed path that a rank with ``n_jobs == 1`` takes, without
    an ``mpiexec`` launch. Launching for real is
    ``test_optimization_search_mpi.py``'s job; what is pinned here is
    what one rank does, not what two ranks do together.
    """

    size: int = 2
    rank: int = 0

    @property
    def is_root(self) -> bool:
        return self.rank == 0

    def bcast[T](self, value: T) -> T:
        return value

    def barrier(self) -> None:
        return None


def without_entry(journal: Path, entry: str) -> None:
    """Delete an entry of ``user_attrs`` from a journal with one study or one trial."""
    lines = journal.read_text().splitlines(keepends=True)
    kept = [line for line in lines if f'"user_attr":{{"{entry}"' not in line]
    assert len(kept) == len(lines) - 1
    _ = journal.write_text("".join(kept))


def crowded_individuals() -> Dataset:
    """Four groups of three animals that jump to a random place every ten timestamps.

    Both keypoints of an animal are at the same place.
    """
    n_stretches, length = 12, 10
    generator = np.random.default_rng(0)

    def track() -> QuantizedTrajectoryView:
        places = generator.uniform(0, 10, (n_stretches, 1, 2))
        points = np.tile(np.repeat(places, length, axis=0), (1, 2, 1))
        return make_keypoint_track(
            np.arange(len(points), dtype=float), {"keypoints": points}
        )

    return Dataset.from_trajectories(
        {group: {animal: track() for animal in range(3)} for group in range(4)},
        group_dtype=int,
        actor_dtype=int,
        element_type="individual",
    )


def close_to(
    dataset: Dataset, category: str, position: int, distance: float
) -> QuantizedIntervalTable:
    """Label where the neighbor at a position of the ranking is closer than a distance.

    ``position`` is 0 for the nearest neighbor. The other category is
    ``"background"``.
    """
    rows = [
        (group, animal, t, "background" if apart >= distance else category)
        for group, matrix in dataset.distance_matrix("keypoints").items()
        for animal, i in matrix.individuals.items()
        for t, apart in enumerate(matrix.nearest(position + 1)[0][:, i, position])
    ]
    return label_timestamps(rows, ["background", category])


def label_timestamps(
    rows: Iterable[tuple[int | str, int | str, int, str]], categories: list[str]
) -> QuantizedIntervalTable:
    """The intervals of rows with a group, an animal, a timestamp and a category."""
    groups, animals, timestamps, labels = zip(*rows, strict=True)
    times = np.array(timestamps, dtype=np.int64)
    column = encode_categorical_buffer(list(labels), categories)
    return (
        QuantizedIntervalTable(times, times)
        .with_column("group", identity_column(list(groups)))
        .with_column("actor", identity_column(list(animals)))
        .with_column("category", column.into_column())
    )
