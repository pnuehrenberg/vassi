"""Unit tests for vassi.optimization.helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple, assert_type

import numpy as np
import numpy.typing as npt
import optuna
import pytest

from tests._optimization_fixtures import (
    PLAIN_PARAMS,
    POSTPROCESSING_PARAMS,
    StubClassifier,
    seeded_sample,
    tiny_annotated_dataset,
    tiny_kernel_extractor,
)
from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.containers.multi_target import PredictedMultiTargetDataset
from vassi.doc_fixtures.containers import predicted_multi_target_dataset_two_cages
from vassi.optimization.helpers import (
    category_sampling_fractions,
    default_category_postprocessing,
    make_category_smoother,
    without_postprocessing,
)
from vassi.optimization.metrics import STAGES, Stage
from vassi.optimization.params import ParameterSpace
from vassi.optimization.pipeline import (
    PARAM_DEFAULTS,
    ParamsCategoryOutput,
    ParamsPipeline,
    ParamsQuantileRangeFilter,
)


def test_category_sampling_fractions_clamps_max_fraction_above_one() -> None:
    """``max_fraction[cat] > 1.0`` must clamp to ``defaults.max``.

    The canonical caller pattern is ``{cat: max_count / available[cat]}``
    to drop fractions above the capped count. For categories with
    ``available < max_count`` the ratio exceeds 1.0, and
    ``Sampler.sample_by_categories`` rejects a fraction above 1.0.
    """
    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=0),
        direction="maximize",
    )
    captured: list[dict[str, float]] = []
    defaults = PARAM_DEFAULTS.sampling.fraction

    def objective(trial: optuna.trial.Trial) -> float:
        space = ParameterSpace(source=trial)
        fractions = category_sampling_fractions(
            space,
            ["high_avail", "low_avail"],
            # high_avail emulates "available > max_count" (clamp < 1.0)
            # low_avail emulates "available < max_count" (clamp would
            # exceed 1.0 if the helper didn't defensively cap)
            max_fraction={"high_avail": 0.4, "low_avail": 3.5},
        )
        captured.append(fractions)
        return 0.0

    study.optimize(objective, n_trials=10)

    assert all(defaults.min <= f["high_avail"] <= 0.4 for f in captured), (
        f"high_avail fractions outside [min, 0.4]: "
        f"{[f['high_avail'] for f in captured]}"
    )
    assert all(defaults.min <= f["low_avail"] <= defaults.max for f in captured), (
        f"low_avail fractions outside [min, defaults.max]: "
        f"{[f['low_avail'] for f in captured]}"
    )


def test_category_sampling_fractions_no_max_fraction_uses_defaults() -> None:
    """Without ``max_fraction``, bounds default to PARAM_DEFAULTS.sampling.fraction."""
    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=0),
        direction="maximize",
    )
    captured: list[float] = []
    defaults = PARAM_DEFAULTS.sampling.fraction

    def objective(trial: optuna.trial.Trial) -> float:
        space = ParameterSpace(source=trial)
        fractions = category_sampling_fractions(space, ["a"])
        captured.append(fractions["a"])
        return 0.0

    study.optimize(objective, n_trials=10)
    assert all(defaults.min <= v <= defaults.max for v in captured)


def test_category_sampling_fractions_partial_max_fraction_falls_back() -> None:
    """Categories absent from ``max_fraction`` fall back to defaults.max."""
    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=0),
        direction="maximize",
    )
    captured: list[dict[str, float]] = []
    defaults = PARAM_DEFAULTS.sampling.fraction

    def objective(trial: optuna.trial.Trial) -> float:
        space = ParameterSpace(source=trial)
        fractions = category_sampling_fractions(
            space,
            ["clamped", "uncapped"],
            max_fraction={"clamped": 0.3},
        )
        captured.append(fractions)
        return 0.0

    study.optimize(objective, n_trials=10)
    assert all(defaults.min <= f["clamped"] <= 0.3 for f in captured)
    assert all(defaults.min <= f["uncapped"] <= defaults.max for f in captured)


def _quantile_clip_smoother(
    *,
    window_size_lower: int,
    window_size_upper: int,
    lower: float,
    upper: float,
) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
    """A smoother running the quantile clip and nothing else."""
    smoother = make_category_smoother(
        ParamsCategoryOutput(
            use_quantile_range_filter=True,
            use_smoothing=False,
            use_thresholding=False,
            params_quantile_range_filter=ParamsQuantileRangeFilter(
                window_size_lower=window_size_lower,
                window_size_upper=window_size_upper,
                lower=lower,
                upper=upper,
            ),
        )
    )
    assert smoother is not None
    return smoother


def _crossed_band_probabilities() -> npt.NDArray[np.float64]:
    """A trace whose three bursts each land in one crossed-band position.

    Every burst spans three timestamps on a flat 0.1 background and the
    bursts sit far enough apart that the nine-timestamp window centered on
    one never reaches another. At each burst center the three-timestamp
    lower series takes the burst level, 0.9, while the nine-timestamp
    upper series stays at the background, 0.1, so the two bounds cross.
    The center's own value then decides its position: 0.95 sits above both
    bounds, 0.5 between them, and 0.05 below both.
    """
    probs = np.full(40, 0.1)
    probs[7:10] = (0.9, 0.95, 0.9)
    probs[19:22] = (0.9, 0.5, 0.92)
    probs[31:34] = (0.9, 0.05, 0.92)
    return probs


def _crossed_band_output() -> npt.NDArray[np.float64]:
    """The crossed-band trace after a clip whose bounds cross."""
    return _quantile_clip_smoother(
        window_size_lower=3,
        window_size_upper=9,
        lower=0.5,
        upper=0.55,
    )(_crossed_band_probabilities())


def test_crossed_band_clamps_a_value_above_both_bounds_to_the_greater_bound() -> None:
    """A value over a crossed band lands on the greater of the two bounds.

    Ordering the two levels does not order the two series: each is taken
    over its own window, so the series at ``lower`` can run above the
    series at ``upper``. Where it does, the pair still spans a range, and
    a value over that range belongs at its top, 0.9 here. A clip that
    reads ``upper`` as the ceiling regardless drops the value to 0.1, the
    background the wide window measures, flattening a burst to background
    level.
    """
    assert _crossed_band_output()[8] == 0.9


def test_crossed_band_leaves_a_value_between_the_bounds_untouched() -> None:
    """A value inside the range a crossed band spans is left where it is."""
    assert _crossed_band_output()[20] == 0.5


def test_crossed_band_clamps_a_value_below_both_bounds_to_the_lesser_bound() -> None:
    """A value under the range a crossed band spans rises to its floor."""
    assert _crossed_band_output()[32] == 0.1


def test_ordered_band_clips_to_the_range_its_two_series_span() -> None:
    """Two series taken over one window stay ordered, and clip as they read.

    The lower bound is the rolling median and the upper bound the rolling
    maximum, both over three timestamps, so the value at each timestamp
    rises to its median where it sits below it and is left alone
    otherwise.
    """
    smoother = _quantile_clip_smoother(
        window_size_lower=3,
        window_size_upper=3,
        lower=0.5,
        upper=1.0,
    )
    clipped = smoother(np.array([0.1, 0.9, 0.2, 0.8, 0.3]))
    assert np.array_equal(clipped, np.array([0.5, 0.9, 0.8, 0.8, 0.55]))


def _predicted() -> AnnotatedPredictedDataset:
    """One k-fold prediction over the tiny fixture, before postprocessing."""
    dataset = tiny_annotated_dataset(seed=0)
    return dataset.k_fold_predict(
        3, StubClassifier(), tiny_kernel_extractor(), seeded_sample, random_state=0
    )


class _StageScores(NamedTuple):
    """One postprocessing run, reduced to timestamp-level F1 arrays.

    ``stages`` is what the callback saw; ``expected`` is the dataset each
    stage has to carry, one entry per stage. ``raw`` and ``smoothed`` are
    rebuilt independently, by composing the same public pieces
    ``default_category_postprocessing`` composes. ``thresholded`` is the
    value the function returned, which is the contract for its last
    stage.
    """

    stages: dict[Stage, npt.NDArray[np.float64]]
    expected: dict[Stage, npt.NDArray[np.float64]]


def _smoothed_outside(
    source: AnnotatedPredictedDataset, params: ParamsPipeline
) -> AnnotatedPredictedDataset:
    """The ``smoothed`` stage's dataset, built without the function under test.

    ``make_category_smoother`` and ``smooth_with`` are both public, so the
    stage that sits between two others can be pinned to a value of its
    own rather than only to being unequal to its neighbors. Params that
    configure no smoother leave the source untouched, matching what
    ``default_category_postprocessing`` does with an empty smoother set.
    """
    smoothers = {
        category: smoother
        for category, params_category in (params.params_category_output or {}).items()
        if (smoother := make_category_smoother(params_category)) is not None
    }
    return source.smooth_with(smoothers) if smoothers else source


def _timestamp_scores(params: ParamsPipeline) -> _StageScores:
    """Run ``default_category_postprocessing`` and score every stage twice.

    Once as the callback received it, and once as an independent
    reconstruction, so the two can be compared entry by entry.
    """
    captured: dict[Stage, AnnotatedPredictedDataset] = {}

    def capture(stage: Stage, result: AnnotatedPredictedDataset, /) -> None:
        captured[stage] = result

    source = _predicted()
    returned = default_category_postprocessing(source, params=params, on_stage=capture)
    return _StageScores(
        stages={stage: r.f1_score_timestamps() for stage, r in captured.items()},
        expected={
            "raw": source.discretize().f1_score_timestamps(),
            "smoothed": _smoothed_outside(source, params)
            .discretize()
            .f1_score_timestamps(),
            "thresholded": returned.f1_score_timestamps(),
        },
    )


def test_default_postprocessing_fires_three_stages_in_order() -> None:
    seen: list[Stage] = []

    def capture(stage: Stage, result: AnnotatedPredictedDataset, /) -> None:
        del result
        seen.append(stage)

    _ = default_category_postprocessing(
        _predicted(), params=PLAIN_PARAMS, on_stage=capture
    )
    assert seen == ["raw", "smoothed", "thresholded"]


def test_stages_fire_even_with_no_smoothers_configured() -> None:
    """A varying stage set would make trials incomparable."""
    stages = _timestamp_scores(PLAIN_PARAMS).stages
    assert set(stages) == {"raw", "smoothed", "thresholded"}
    assert np.array_equal(stages["raw"], stages["smoothed"])


def test_each_stage_reports_the_dataset_it_names() -> None:
    """Every stage must carry its own result, not another stage's.

    Each of the three is pinned to a value of its own, so a stage that
    reports any other dataset fails, not only one that reports a
    neighbor's. Inequality between neighbors is the weaker statement and
    is kept alongside: it says the stages are distinct at all, which is
    the precondition that makes the whole test able to see anything.
    Without smoothing and thresholding configured the three coincide and
    none of this is visible, which is what
    ``test_stages_fire_even_with_no_smoothers_configured`` pins.
    """
    run = _timestamp_scores(POSTPROCESSING_PARAMS)
    stages = run.stages
    for stage in STAGES:
        assert np.array_equal(stages[stage], run.expected[stage]), (
            f"{stage} reports {stages[stage]}, not its own {run.expected[stage]}"
        )
    assert not np.array_equal(stages["raw"], stages["smoothed"]), (
        f"raw and smoothed do not diverge: {stages['raw']}"
    )
    assert not np.array_equal(stages["smoothed"], stages["thresholded"]), (
        f"smoothed and thresholded do not diverge: {stages['smoothed']}"
    )


def test_a_callback_does_not_change_the_result() -> None:
    def ignore(stage: Stage, result: AnnotatedPredictedDataset, /) -> None:
        del stage, result

    source = _predicted()
    with_callback = default_category_postprocessing(
        source, params=POSTPROCESSING_PARAMS, on_stage=ignore
    )
    without = default_category_postprocessing(source, params=POSTPROCESSING_PARAMS)
    assert np.array_equal(
        with_callback.f1_score_timestamps(), without.f1_score_timestamps()
    )


def test_without_postprocessing_fires_only_raw() -> None:
    seen: list[Stage] = []

    def capture(stage: Stage, result: AnnotatedPredictedDataset, /) -> None:
        del result
        seen.append(stage)

    _ = without_postprocessing(_predicted(), on_stage=capture)
    assert seen == ["raw"]


def test_without_postprocessing_discretizes_every_target() -> None:
    reported: dict[Stage, PredictedMultiTargetDataset] = {}

    def capture(stage: Stage, result: PredictedMultiTargetDataset, /) -> None:
        reported[stage] = result

    source = predicted_multi_target_dataset_two_cages()
    out = without_postprocessing(source, params=PLAIN_PARAMS, on_stage=capture)
    _ = assert_type(out, PredictedMultiTargetDataset)
    assert list(reported) == ["raw"]
    expected = source.discretize().f1_score_timestamps()
    for result in (out, reported["raw"]):
        scores = result.f1_score_timestamps()
        assert list(scores) == list(expected)
        for name, of_target in scores.items():
            np.testing.assert_array_equal(of_target, expected[name])


@pytest.mark.parametrize("params", [PLAIN_PARAMS, POSTPROCESSING_PARAMS])
def test_default_postprocessing_refuses_several_targets(params: ParamsPipeline) -> None:
    source = predicted_multi_target_dataset_two_cages()
    with pytest.raises(TypeError, match="one target.*map_targets"):
        _ = default_category_postprocessing(
            source,  # pyright: ignore[reportArgumentType]
            params=params,
        )
