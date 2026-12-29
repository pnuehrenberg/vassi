"""Unit tests for vassi.optimization.experiment."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from typing import final, override

import numpy as np
import numpy.typing as npt
import pytest

from tests._optimization_fixtures import (
    PLAIN_PARAMS,
    POSTPROCESSING_PARAMS,
    SeededSamplerFactory,
    StubClassifier,
    seeded_sample,
    tiny_annotated_dataset,
    tiny_factory,
    tiny_kernel,
    tiny_kernel_extractor,
    tiny_sampling_fn,
)
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.containers.scoping import grouping_scope
from vassi.optimization.experiment import (
    KFoldExperiment,
    RunResult,
    as_factory,
    with_aggregator,
)
from vassi.optimization.helpers import (
    accepts_on_stage,
    default_category_postprocessing,
    without_postprocessing,
)
from vassi.optimization.metrics import (
    LEVELS,
    Level,
    MetricsCollector,
    MetricsSpec,
    MetricsTree,
    Scores,
    Stage,
)
from vassi.optimization.params import ParameterSpace
from vassi.optimization.pipeline import (
    ParamsFeatureAggregator,
    ParamsPipeline,
    ParamsWeighting,
)
from vassi.optimization.scoring import (
    ScoringFn,
    macro_f1_all_levels,
    macro_f1_foreground_all_levels,
)
from vassi.postural_features.window import WindowedKernel


class _TinyParams(ParamsPipeline):
    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        _ = space.suggest_bool("balance_sample_weights")
        _ = space.suggest_bool("use_sliding_window_features")


_EXPERIMENT_K = 2
"""The fold count every ``_build_experiment`` instance uses.

``KFoldExperiment`` exposes no fold count, so a test that needs to know
how many folds ran reads this rather than the instance.
"""

_EXPERIMENT_SEED = 0
"""The seed every ``_build_experiment`` instance uses.

``KFoldExperiment`` exposes no seed either, and a test that re-derives
the run's fold split has to pass the same one.
"""


def discretize_only(
    result: AnnotatedPredictedDataset,
    *,
    params: ParamsPipeline,
    thresholds: Mapping[str, float] | None = None,
) -> AnnotatedPredictedDataset:
    """A postprocessing function that does not accept ``on_stage``."""
    del params
    return result.discretize(thresholds)


@final
class DiscretizeOnly:
    def __call__(
        self, result: AnnotatedPredictedDataset, *, params: ParamsPipeline
    ) -> AnnotatedPredictedDataset:
        return discretize_only(result, params=params)


def pass_keywords_on(
    result: AnnotatedPredictedDataset, **keywords: object
) -> AnnotatedPredictedDataset:
    return without_postprocessing(result, **keywords)  # pyright: ignore[reportArgumentType]


def undeclared_per_fold_collector(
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
    """A collector that collects per fold without declaring that it does.

    Conforms to :class:`~vassi.optimization.MetricsCollector` and carries
    no readable flag, which is the shape a caller's own collector has.
    """
    return MetricsSpec(per_fold=True)(
        stages,
        k=k,
        random_state=random_state,
        categories=categories,
        group_by=group_by,
    )


def _build_experiment(
    *,
    params: ParamsPipeline = PLAIN_PARAMS,
    scoring_function: ScoringFn = macro_f1_foreground_all_levels,
    postprocessing_function: Callable[
        ..., AnnotatedPredictedDataset
    ] = without_postprocessing,
    metrics_collector: MetricsCollector | None = None,
    group_by: grouping_scope.Actor | None = None,
    random_state: int | None = _EXPERIMENT_SEED,
) -> KFoldExperiment:
    """A ``KFoldExperiment`` over the tiny fixture, seeded and reproducible.

    The sampler is the seed-respecting one, so the whole run is a pure
    function of ``random_state`` and a test can reconstruct it from the
    outside. ``as_factory(tiny_sampling_fn)`` would not be: that sampler
    ignores the seed it is handed and draws from system entropy.
    """
    return KFoldExperiment(
        params=params,
        dataset=tiny_annotated_dataset(seed=0),
        extractor_factory=tiny_factory,
        classifier_cls=StubClassifier,
        k=_EXPERIMENT_K,
        sampling_function_factory=SeededSamplerFactory(),
        scoring_function=scoring_function,
        postprocessing_function=postprocessing_function,
        metrics_collector=metrics_collector,
        group_by=group_by,
        random_state=random_state,
    )


def _rerun_outside_the_experiment(
    *, group_by: grouping_scope.Actor | None = None
) -> AnnotatedPredictedDataset:
    """The cross-validation ``_build_experiment`` runs, reconstructed outside it."""
    return tiny_annotated_dataset(seed=0).k_fold_predict(
        _EXPERIMENT_K,
        StubClassifier(),
        tiny_kernel_extractor(),
        seeded_sample,
        group_by=group_by,
        balance_sample_weights=PLAIN_PARAMS.balance_sample_weights,
        random_state=_EXPERIMENT_SEED,
    )


# == with_aggregator ==


def test_with_aggregator_returns_base_when_disabled() -> None:
    base = tiny_kernel()
    params = _TinyParams(
        balance_sample_weights=True,
        use_sliding_window_features=False,
    )
    result = with_aggregator(base, params)
    assert result is base


def test_with_aggregator_returns_base_when_aggregator_none() -> None:
    base = tiny_kernel()
    params = _TinyParams(
        balance_sample_weights=True,
        use_sliding_window_features=True,
        params_feature_aggregator=None,
    )
    result = with_aggregator(base, params)
    assert result is base


def test_with_aggregator_returns_windowed_when_enabled() -> None:
    base = tiny_kernel()
    agg = ParamsFeatureAggregator(
        aggregator_preset="mean", window_size=11, num_slices_per_window=3
    )
    params = _TinyParams(
        balance_sample_weights=True,
        use_sliding_window_features=True,
        params_feature_aggregator=agg,
    )
    result = with_aggregator(base, params)
    assert isinstance(result, WindowedKernel)


def test_with_aggregator_lists_the_presets_for_an_unknown_name() -> None:
    agg = ParamsFeatureAggregator(
        aggregator_preset="mode",  # pyright: ignore[reportArgumentType]
        window_size=11,
        num_slices_per_window=3,
    )
    params = _TinyParams(
        balance_sample_weights=True,
        use_sliding_window_features=True,
        params_feature_aggregator=agg,
    )
    with pytest.raises(KeyError, match="no preset 'mode'; the presets are 'mean', "):
        _ = with_aggregator(tiny_kernel(), params)


# == KFoldExperiment ==


def test_kfold_experiment_runs_and_returns_float() -> None:
    ds = tiny_annotated_dataset(seed=0)
    params = _TinyParams(
        balance_sample_weights=True,
        use_sliding_window_features=False,
    )
    exp = KFoldExperiment(
        params=params,
        dataset=ds,
        extractor_factory=tiny_factory,
        classifier_cls=StubClassifier,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
    )
    result = exp.run()
    assert isinstance(result, RunResult)
    assert isinstance(result.score, float)


def test_kfold_experiment_no_classifier_params() -> None:
    """When params.params_classifier is None, classifier instantiated with no kwargs."""
    ds = tiny_annotated_dataset(seed=0)
    params = _TinyParams(
        balance_sample_weights=True,
        use_sliding_window_features=False,
    )
    assert params.params_classifier is None
    exp = KFoldExperiment(
        params=params,
        dataset=ds,
        extractor_factory=tiny_factory,
        classifier_cls=StubClassifier,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
    )
    _ = exp.run()


def test_kfold_experiment_accepts_generator_random_state() -> None:
    """Constructor accepts ``np.random.Generator`` and normalizes to int.

    Two independently-constructed Generators with the same seed normalize to
    the same int (via ``to_int_seed``), so the per-fold seed ``k_fold_predict``
    forwards is identical and the runs score identically.
    """
    ds = tiny_annotated_dataset(seed=0)
    params = _TinyParams(
        balance_sample_weights=True,
        use_sliding_window_features=False,
    )
    factory = SeededSamplerFactory()
    exp_a = KFoldExperiment(
        params=params,
        dataset=ds,
        extractor_factory=tiny_factory,
        classifier_cls=StubClassifier,
        k=2,
        sampling_function_factory=factory,
        scoring_function=macro_f1_foreground_all_levels,
        random_state=np.random.default_rng(123),
    )
    exp_b = KFoldExperiment(
        params=params,
        dataset=ds,
        extractor_factory=tiny_factory,
        classifier_cls=StubClassifier,
        k=2,
        sampling_function_factory=factory,
        scoring_function=macro_f1_foreground_all_levels,
        random_state=np.random.default_rng(123),
    )
    assert exp_a.run() == exp_b.run()  # RunResult compares structurally


def test_kfold_experiment_rejects_an_out_of_range_int_seed() -> None:
    """The int path normalizes like the Generator path rather than bypassing it.

    ``per_trial_seed`` returns inside ``[0, 2**32)``, so no seed the
    framework produces needs the wider range, and one from outside it
    would otherwise reach ``k_fold_predict`` unchecked. The constructor
    is where it is caught, before any fitting is paid for.
    """
    with pytest.raises(ValueError, match=r"\[0, 2\*\*32\)"):
        _ = _build_experiment(random_state=2**40)


def test_kfold_experiment_run_is_deterministic_with_seeded_sampler() -> None:
    """End-to-end determinism: same trial seed -> same score.

    ``SeededSamplerFactory`` returns the seed-respecting ``seeded_sample``;
    ``k_fold_predict`` forwards the per-fold seed into it, so two runs with the
    same trial seed produce identical draws and identical scores. Catches
    seed-corruption bugs (truncation, XOR, double-derivation).
    """
    ds = tiny_annotated_dataset(seed=0)
    params = _TinyParams(
        balance_sample_weights=True,
        use_sliding_window_features=False,
    )
    factory = SeededSamplerFactory()
    exp = KFoldExperiment(
        params=params,
        dataset=ds,
        extractor_factory=tiny_factory,
        classifier_cls=StubClassifier,
        k=2,
        sampling_function_factory=factory,
        scoring_function=macro_f1_foreground_all_levels,
        random_state=42,
    )
    result_a = exp.run()
    result_b = exp.run()
    assert result_a.score == result_b.score


def test_kfold_experiment_failing_classifier_propagates() -> None:
    ds = tiny_annotated_dataset(seed=0)
    params = _TinyParams(
        balance_sample_weights=True,
        use_sliding_window_features=False,
    )

    class _BadClf(StubClassifier):
        @override
        def fit(
            self,
            X: npt.NDArray[np.float64],
            y: npt.NDArray[np.int64],
            *,
            sample_weight: npt.NDArray[np.float64] | None = None,
        ) -> "_BadClf":
            del X, y, sample_weight
            raise RuntimeError("classifier exploded")

    exp = KFoldExperiment(
        params=params,
        dataset=ds,
        extractor_factory=tiny_factory,
        classifier_cls=_BadClf,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
    )
    with pytest.raises(RuntimeError, match="classifier exploded"):
        _ = exp.run()


def test_run_returns_a_result_carrying_the_score() -> None:
    exp = _build_experiment()
    result = exp.run()
    assert isinstance(result, RunResult)
    assert isinstance(result.score, float)


def test_no_collector_means_no_metrics() -> None:
    """The default path does no diagnostic work at all."""
    exp = _build_experiment()
    assert exp.run().metrics == {}


def test_a_collector_populates_the_tree() -> None:
    """Three stages requires the postprocessing function that fires three."""
    exp = _build_experiment(
        metrics_collector=MetricsSpec(stages=True),
        postprocessing_function=default_category_postprocessing,
    )
    tree = exp.run().metrics
    assert set(tree) == {"raw", "smoothed", "thresholded"}


def test_the_default_postprocessing_reports_one_stage() -> None:
    """without_postprocessing fires only ``raw``; the tree follows it."""
    exp = _build_experiment(metrics_collector=MetricsSpec(stages=True))
    assert set(exp.run().metrics) == {"raw"}


@pytest.mark.parametrize(
    "group_by",
    [None, grouping_scope.Actor({0: "left", 1: "right"})],
    ids=["ungrouped", "grouped"],
)
def test_the_collector_receives_the_fold_configuration(
    group_by: grouping_scope.Actor | None,
) -> None:
    """The per-fold entries must describe the split the run actually fit.

    Re-derives the run outside the experiment and scores each of its test
    partitions through the same public collector, so a ``k``, a
    ``random_state`` or a ``group_by`` that reaches the collector altered
    describes a different partition than the one that produced the
    predictions, and fails here. Asserting only the fold count would
    accept that. The grouped case is the one a collector re-deriving the
    split without the grouping passes the count of and fails the scores
    of.
    """
    exp = _build_experiment(
        metrics_collector=MetricsSpec(per_fold=True), group_by=group_by
    )
    levels = exp.run().metrics["raw"]
    assert all(len(levels[level].per_fold) == _EXPERIMENT_K for level in LEVELS)

    final = without_postprocessing(_rerun_outside_the_experiment(group_by=group_by))
    score_partition = MetricsSpec()
    expected: dict[Level, list[Scores]] = {level: [] for level in LEVELS}
    for _, test in final.k_fold(
        _EXPERIMENT_K, group_by=group_by, random_state=_EXPERIMENT_SEED
    ):
        partition = final.with_selection(sorted(test.actors, key=repr))
        staged: Mapping[Stage, AnnotatedPredictedDataset] = {"raw": partition}
        scored = score_partition(staged)["raw"]
        for level in LEVELS:
            expected[level].append(scored[level].overall)

    for level in LEVELS:
        assert levels[level].per_fold == tuple(expected[level])


def test_a_per_fold_spec_is_rejected_before_any_fitting() -> None:
    """A run seeded from system entropy has no reproducible fold split.

    The constructor holds the collector, ``k`` and ``random_state``
    together, so a declared per-fold collector that cannot work with the
    given seed is rejected there rather than after the whole
    cross-validation has been fit.
    """
    with pytest.raises(ValueError, match="random_state is None, but metrics per fold"):
        _ = _build_experiment(
            metrics_collector=MetricsSpec(per_fold=True), random_state=None
        )


def test_a_custom_per_fold_collector_fails_in_the_test_run() -> None:
    """The constructor cannot tell that this collector needs a seed."""
    exp = _build_experiment(
        metrics_collector=undeclared_per_fold_collector, random_state=None
    )
    with pytest.raises(
        ValueError, match="random_state is None, but metrics per fold"
    ) as raised:
        _ = exp.run()
    assert "metrics_collector 'undeclared_per_fold_collector'" in "".join(
        raised.value.__notes__
    )


@pytest.mark.parametrize(
    "params",
    [PLAIN_PARAMS, POSTPROCESSING_PARAMS],
    ids=["stages-coincide", "stages-diverge"],
)
def test_the_objective_matches_the_diagnostics_for_a_builtin_scorer(
    params: ParamsPipeline,
) -> None:
    """macro_f1_all_levels is the mean of macro_all over the three levels.

    Run twice: once where the three stages carry the same dataset, and
    once where smoothing and thresholding pull them apart. Only the
    second says the ``thresholded`` cell describes the dataset the scorer
    was handed rather than an earlier one that happens to match.
    """
    exp = _build_experiment(
        params=params,
        scoring_function=macro_f1_all_levels,
        metrics_collector=MetricsSpec(),
        postprocessing_function=default_category_postprocessing,
    )
    outcome = exp.run()
    thresholded = outcome.metrics["thresholded"]
    expected = sum(thresholded[level].overall.macro_all for level in LEVELS) / len(
        LEVELS
    )
    assert outcome.score == pytest.approx(expected)


@pytest.mark.parametrize(
    ("postprocess", "stage"),
    [
        (discretize_only, "thresholded"),
        (partial(discretize_only, thresholds={}), "thresholded"),
        (DiscretizeOnly(), "thresholded"),
        (without_postprocessing, "raw"),
        (partial(without_postprocessing), "raw"),
        (pass_keywords_on, "raw"),
    ],
)
def test_the_stage_depends_on_whether_a_function_accepts_on_stage(
    postprocess: Callable[..., AnnotatedPredictedDataset], stage: Stage
) -> None:
    """All of the functions return the same labels."""
    outcome = _build_experiment(
        postprocessing_function=postprocess, metrics_collector=MetricsSpec(stages=True)
    ).run()
    expected = _build_experiment(metrics_collector=MetricsSpec()).run()
    assert outcome.score == expected.score
    assert outcome.metrics == {stage: expected.metrics["raw"]}


def test_a_compiled_function_without_a_signature_does_not_accept_on_stage() -> None:
    assert not accepts_on_stage(min)


def test_a_function_without_on_stage_runs_without_a_collector() -> None:
    outcome = _build_experiment(postprocessing_function=discretize_only).run()
    assert outcome == _build_experiment().run()


class _RecordingWeighting(ParamsWeighting):
    """A weighting parameter set that records the folds it weights.

    ``KFoldExperiment`` does not expose the arguments it forwards, so the
    parameter set records each call it receives.
    """

    calls: list[int] = dataclasses.field(default_factory=list)

    @override
    def __call__(
        self,
        labels: npt.NDArray[np.uint8],
        /,
        *,
        category_config: CategoryConfig,
    ) -> npt.NDArray[np.float64]:
        self.calls.append(labels.size)
        return super().__call__(labels, category_config=category_config)


def test_kfold_experiment_forwards_the_weighting_parameter_set() -> None:
    """The cross-validation calls the parameter set once per fold.

    A run that dropped the argument weights by the default flag instead,
    and the recorder stays empty.
    """
    weighting = _RecordingWeighting(balance_exponent=0.5)
    exp = _build_experiment(
        params=_TinyParams(
            balance_sample_weights=weighting,
            use_sliding_window_features=False,
        )
    )
    _ = exp.run()
    assert len(weighting.calls) == _EXPERIMENT_K


@pytest.mark.parametrize("flag", [True, False])
def test_kfold_experiment_runs_under_either_flag(flag: bool) -> None:
    """``balance_sample_weights`` accepts both bools."""
    exp = _build_experiment(
        params=_TinyParams(
            balance_sample_weights=flag,
            use_sliding_window_features=False,
        )
    )
    assert isinstance(exp.run().score, float)


def test_kfold_experiment_forwards_the_grouping() -> None:
    """The cross-validation splits by the blocks the grouping names.

    Scores the same grouped cross-validation outside the experiment and
    compares against it. The second assertion separates that from the
    ungrouped score, which is what a run that dropped the argument
    returns.
    """
    grouping = grouping_scope.Actor({0: "left", 1: "right"})

    def reference(group_by: grouping_scope.Actor | None) -> float:
        predicted = _rerun_outside_the_experiment(group_by=group_by)
        return macro_f1_foreground_all_levels(without_postprocessing(predicted))

    grouped = _build_experiment(group_by=grouping).run().score
    assert grouped == pytest.approx(reference(grouping))
    assert grouped != pytest.approx(reference(None))
