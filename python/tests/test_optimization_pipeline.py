"""Unit tests for vassi.optimization.pipeline."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable
from typing import override

import numpy as np
import optuna
import pytest

from tests._optimization_fixtures import (
    StubClassifier,
    tiny_annotated_dataset,
    tiny_kernel_extractor,
    tiny_sampling_fn,
)
from vassi.containers import CategoryConfig
from vassi.containers.protocols import ensure_valid_classifier
from vassi.containers.scoring import compute_balanced_weights
from vassi.optimization.helpers import without_postprocessing
from vassi.optimization.params import ParameterSpace, Params
from vassi.optimization.pipeline import (
    PARAM_DEFAULTS,
    ParamsCategoryOutput,
    ParamsCategorySampling,
    ParamsFeatureAggregator,
    ParamsPipeline,
    ParamsQuantileRangeFilter,
    ParamsSmoothing,
    ParamsWeighting,
)


def test_params_feature_aggregator_round_trip() -> None:
    src: dict[str, object] = {
        "aggregator_preset": "mean",
        "window_size": 21,
        "num_slices_per_window": 3,
    }
    p = ParamsFeatureAggregator.init_from(src)
    assert p.aggregator_preset == "mean"
    assert p.window_size == 21
    assert p.num_slices_per_window == 3
    assert p.to_dict() == src


def test_params_quantile_range_filter_round_trip() -> None:
    src: dict[str, object] = {
        "window_size_lower": 5,
        "window_size_upper": 15,
        "lower": 0.1,
        "upper": 0.5,
    }
    p = ParamsQuantileRangeFilter.init_from(src)
    assert p.to_dict() == src


def test_params_quantile_range_filter_replays_integer_quantiles() -> None:
    """A hand-written summary carrying ``lower: 0`` replays."""
    src: dict[str, object] = {
        "window_size_lower": 5,
        "window_size_upper": 15,
        "lower": 0,
        "upper": 1,
    }
    p = ParamsQuantileRangeFilter.init_from(src)
    assert p.lower == 0


_QRF_BRANCH = "use_quantile_range_filter-True"


def _quantile_source(lower: float, upper: float) -> dict[str, object]:
    """One quantile-range parameter set, shaped as a replayed summary."""
    return {
        "window_size_lower": 11,
        "window_size_upper": 31,
        "lower": lower,
        "upper": upper,
    }


def _nested_quantile_source(lower: float, upper: float) -> dict[str, object]:
    """The same parameter set, shaped as a ParamsCategoryOutput sub-space."""
    return {
        "use_quantile_range_filter": True,
        f"{_QRF_BRANCH}-window_size_lower": 11,
        f"{_QRF_BRANCH}-window_size_upper": 31,
        f"{_QRF_BRANCH}-lower": lower,
        f"{_QRF_BRANCH}-upper": upper,
        f"{_QRF_BRANCH}-use_smoothing": False,
        f"{_QRF_BRANCH}-use_smoothing-False-use_thresholding": False,
    }


def _quantile_construction_init_from(lower: float, upper: float) -> object:
    return ParamsQuantileRangeFilter.init_from(_quantile_source(lower, upper))


def _quantile_construction_constructor(lower: float, upper: float) -> object:
    return ParamsQuantileRangeFilter(
        window_size_lower=11,
        window_size_upper=31,
        lower=lower,
        upper=upper,
    )


def _quantile_construction_replace(lower: float, upper: float) -> object:
    ordered = ParamsQuantileRangeFilter(
        window_size_lower=11,
        window_size_upper=31,
        lower=0.1,
        upper=0.9,
    )
    return dataclasses.replace(ordered, lower=lower, upper=upper)


def _quantile_construction_nested_subspace(lower: float, upper: float) -> object:
    return ParamsCategoryOutput.init_from(_nested_quantile_source(lower, upper))


_QUANTILE_CONSTRUCTIONS = [
    pytest.param(_quantile_construction_init_from, id="init_from"),
    pytest.param(_quantile_construction_constructor, id="constructor"),
    pytest.param(_quantile_construction_replace, id="replace"),
    pytest.param(_quantile_construction_nested_subspace, id="nested_subspace"),
]


@pytest.mark.parametrize("construct", _QUANTILE_CONSTRUCTIONS)
def test_params_quantile_range_filter_rejects_unordered_quantiles(
    construct: Callable[[float, float], object],
) -> None:
    """A lower level above the upper one is rejected in every construction."""
    with pytest.raises(ValueError, match=r"lower=0\.9 and upper=0\.1$"):
        _ = construct(0.9, 0.1)


@pytest.mark.parametrize("construct", _QUANTILE_CONSTRUCTIONS)
@pytest.mark.parametrize(
    "lower,upper,offender",
    [
        pytest.param(0.1, 1.5, "got upper=1.5", id="above_one"),
        pytest.param(-0.5, 0.9, "got lower=-0.5", id="below_zero"),
        pytest.param(float("nan"), 0.9, "got lower=nan", id="nan_lower"),
        pytest.param(0.1, float("nan"), "got upper=nan", id="nan_upper"),
        pytest.param(1.5, 0.1, "got lower=1.5", id="above_one_and_crossed"),
    ],
)
def test_params_quantile_range_filter_rejects_out_of_range_quantiles(
    construct: Callable[[float, float], object],
    lower: float,
    upper: float,
    offender: str,
) -> None:
    """A level outside ``[0.0, 1.0]`` is rejected in every construction.

    Every comparison against a ``nan`` level is ``False``, so the ordering
    check passes one through; the range check is what names it.
    """
    message = f"must be a quantile level in [0.0, 1.0], {offender}"
    with pytest.raises(ValueError, match=re.escape(message) + "$"):
        _ = construct(lower, upper)


def test_params_quantile_range_filter_allows_both_endpoints() -> None:
    """Both ends of the sampled range are quantile levels a search produces."""
    quantile = PARAM_DEFAULTS.postprocess.qrf_quantile
    params = ParamsQuantileRangeFilter(
        window_size_lower=11,
        window_size_upper=31,
        lower=quantile.min,
        upper=quantile.max,
    )
    assert params.lower == 0.0
    assert params.upper == 1.0


def test_params_quantile_range_filter_allows_equal_quantiles() -> None:
    """Two levels at one quantile construct, the pair being ordered."""
    src: dict[str, object] = {
        "window_size_lower": 11,
        "window_size_upper": 31,
        "lower": 0.5,
        "upper": 0.5,
    }
    p = ParamsQuantileRangeFilter.init_from(src)
    assert p.lower == 0.5
    assert p.upper == 0.5


def test_params_smoothing_round_trip() -> None:
    src: dict[str, object] = {"sliding_metric": "median", "window_size": 11}
    p = ParamsSmoothing.init_from(src)
    assert p.to_dict() == src


@pytest.mark.parametrize(
    "use_qrf,use_smooth,use_thresh",
    [(a, b, c) for a in (False, True) for b in (False, True) for c in (False, True)],
)
def test_params_category_output_all_combinations(
    use_qrf: bool, use_smooth: bool, use_thresh: bool
) -> None:
    src: dict[str, object] = {"use_quantile_range_filter": use_qrf}
    qrf_branch = f"use_quantile_range_filter-{use_qrf}"
    if use_qrf:
        src[f"{qrf_branch}-window_size_lower"] = 3
        src[f"{qrf_branch}-window_size_upper"] = 9
        src[f"{qrf_branch}-lower"] = 0.0
        src[f"{qrf_branch}-upper"] = 1.0
    src[f"{qrf_branch}-use_smoothing"] = use_smooth
    smooth_branch = f"{qrf_branch}-use_smoothing-{use_smooth}"
    if use_smooth:
        src[f"{smooth_branch}-sliding_metric"] = "mean"
        src[f"{smooth_branch}-window_size"] = 5
    src[f"{smooth_branch}-use_thresholding"] = use_thresh
    if use_thresh:
        src[f"{smooth_branch}-use_thresholding-True-threshold"] = 0.5

    p = ParamsCategoryOutput.init_from(src)
    assert p.use_quantile_range_filter is use_qrf
    assert p.use_smoothing is use_smooth
    assert p.use_thresholding is use_thresh
    if use_qrf:
        assert p.params_quantile_range_filter is not None
    else:
        assert p.params_quantile_range_filter is None


@pytest.mark.parametrize(
    "construct,message",
    [
        pytest.param(
            lambda: ParamsCategoryOutput(
                use_quantile_range_filter=True,
                use_smoothing=False,
                use_thresholding=False,
            ),
            (
                "use_quantile_range_filter is True and"
                " params_quantile_range_filter is None. Set"
                " params_quantile_range_filter, or set"
                " use_quantile_range_filter to False"
            ),
            id="quantile_range_filter",
        ),
        pytest.param(
            lambda: ParamsCategoryOutput(
                use_quantile_range_filter=False,
                use_smoothing=True,
                use_thresholding=False,
            ),
            (
                "use_smoothing is True and params_smoothing is None. Set"
                " params_smoothing, or set use_smoothing to False"
            ),
            id="smoothing",
        ),
        pytest.param(
            lambda: ParamsCategoryOutput(
                use_quantile_range_filter=False,
                use_smoothing=False,
                use_thresholding=True,
            ),
            (
                "use_thresholding is True and threshold is None. Set threshold,"
                " or set use_thresholding to False"
            ),
            id="thresholding",
        ),
    ],
)
def test_params_category_output_rejects_switch_without_parameters(
    construct: Callable[[], ParamsCategoryOutput], message: str
) -> None:
    """A stage switched on with no parameters is rejected at construction."""
    with pytest.raises(ValueError, match=re.escape(message)):
        _ = construct()


def _category_output_source(threshold: float, prefix: str = "") -> dict[str, object]:
    """One thresholding parameter set, shaped as a replayed summary."""
    smooth_branch = f"{prefix}use_quantile_range_filter-False-use_smoothing-False"
    return {
        f"{prefix}use_quantile_range_filter": False,
        f"{prefix}use_quantile_range_filter-False-use_smoothing": False,
        f"{smooth_branch}-use_thresholding": True,
        f"{smooth_branch}-use_thresholding-True-threshold": threshold,
    }


def _threshold_construction_init_from(threshold: float) -> object:
    return ParamsCategoryOutput.init_from(_category_output_source(threshold))


def _threshold_construction_constructor(threshold: float) -> object:
    return ParamsCategoryOutput(
        use_quantile_range_filter=False,
        use_smoothing=False,
        use_thresholding=True,
        threshold=threshold,
    )


def _threshold_construction_replace(threshold: float) -> object:
    finite = ParamsCategoryOutput(
        use_quantile_range_filter=False,
        use_smoothing=False,
        use_thresholding=True,
        threshold=0.5,
    )
    return dataclasses.replace(finite, threshold=threshold)


class _CategoryOutputPipeline(ParamsPipeline):
    """Pipeline whose define assigns one per-category output set."""

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        _ = space.suggest_bool("balance_sample_weights")
        _ = space.suggest_bool("use_sliding_window_features")
        space.assign(
            "params_category_output",
            {
                "approach": ParamsCategoryOutput.init_from(
                    space.subspace("category-approach")
                )
            },
        )


def _threshold_construction_pipeline_mapping(threshold: float) -> object:
    src: dict[str, object] = {
        "balance_sample_weights": True,
        "use_sliding_window_features": False,
    }
    src.update(_category_output_source(threshold, prefix="category-approach-"))
    return _CategoryOutputPipeline.init_from(src)


_THRESHOLD_CONSTRUCTIONS = [
    pytest.param(_threshold_construction_init_from, id="init_from"),
    pytest.param(_threshold_construction_constructor, id="constructor"),
    pytest.param(_threshold_construction_replace, id="replace"),
    pytest.param(_threshold_construction_pipeline_mapping, id="pipeline_mapping"),
]


@pytest.mark.parametrize("construct", _THRESHOLD_CONSTRUCTIONS)
@pytest.mark.parametrize(
    "threshold,offender",
    [
        pytest.param(float("nan"), "got threshold=nan", id="nan"),
        pytest.param(float("inf"), "got threshold=inf", id="infinity"),
        pytest.param(float("-inf"), "got threshold=-inf", id="negative_infinity"),
    ],
)
def test_params_category_output_rejects_non_finite_threshold(
    construct: Callable[[float], object], threshold: float, offender: str
) -> None:
    """A non-finite threshold is rejected in every construction."""
    message = f"threshold must be finite, {offender}"
    with pytest.raises(ValueError, match=re.escape(message) + "$"):
        _ = construct(threshold)


@pytest.mark.parametrize("construct", _THRESHOLD_CONSTRUCTIONS)
@pytest.mark.parametrize("threshold", [0.0, 1.0, 5.0, -3.0])
def test_params_category_output_allows_any_finite_threshold(
    construct: Callable[[float], object], threshold: float
) -> None:
    """A finite threshold outside ``[0.0, 1.0]`` stays legal.

    Discretizing defines both ends: above 1 masks the category on every
    timestamp, and at or below 0 keeps it on every one.
    """
    assert construct(threshold) is not None


def test_params_category_output_rejects_non_finite_threshold_with_switch_off() -> None:
    """A retained threshold is held to the contract with its switch off.

    A parameter set carrying a disabled stage's settings is one a later run
    turns back on, so the value it would run with is checked when it lands.
    """
    with pytest.raises(ValueError, match=re.escape("threshold must be finite")):
        _ = ParamsCategoryOutput(
            use_quantile_range_filter=False,
            use_smoothing=False,
            use_thresholding=False,
            threshold=float("nan"),
        )


def test_params_category_output_allows_zero_threshold() -> None:
    """``threshold=0.0`` is the bottom of the sampled range, not a missing value."""
    params = ParamsCategoryOutput(
        use_quantile_range_filter=False,
        use_smoothing=False,
        use_thresholding=True,
        threshold=PARAM_DEFAULTS.postprocess.threshold.min,
    )
    assert params.threshold == 0.0


def test_params_category_output_allows_parameters_with_switch_off() -> None:
    """Parameters left in place with the switch off stay a legitimate skip."""
    params = ParamsCategoryOutput(
        use_quantile_range_filter=False,
        use_smoothing=False,
        use_thresholding=False,
        params_smoothing=ParamsSmoothing(sliding_metric="mean", window_size=5),
        threshold=0.5,
    )
    assert params.params_smoothing is not None
    assert params.threshold == 0.5


class _NoClsParamsPipeline(ParamsPipeline):
    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        _ = space.suggest_bool("balance_sample_weights")
        _ = space.suggest_bool("use_sliding_window_features")


def test_params_pipeline_subclass_inherits_classifier_field() -> None:
    """ParamsPipeline declares params_classifier=None on the base class so
    subclasses do not have to redeclare it."""
    src: dict[str, object] = {
        "balance_sample_weights": True,
        "use_sliding_window_features": False,
    }
    p = _NoClsParamsPipeline.init_from(src)
    assert p.params_classifier is None
    assert p.params_feature_aggregator is None


def test_without_postprocessing_returns_discretized() -> None:
    """without_postprocessing simply discretizes the result."""
    ds = tiny_annotated_dataset(seed=0)
    ext = tiny_kernel_extractor()
    stub = StubClassifier(random_state=0)
    # Fit on extractor-shaped features (2 features) so predict_proba can
    # consume the dataset's extracted features.
    rng = np.random.default_rng(0)
    n = 64
    X = rng.standard_normal((n, ext.num_features))
    y = (rng.uniform(size=n) > 0.5).astype(np.int64)
    _ = stub.fit(X, y)
    clf = ensure_valid_classifier(stub)
    pred = ds.predict(clf, ext, category_config=ds.category_config)
    out = without_postprocessing(pred)
    assert out.y_pred is not None


def test_category_sampling_counts_missing_category() -> None:
    """Missing category in `available` raises a contextual KeyError."""
    from vassi.optimization.helpers import category_sampling_counts

    message = (
        "available does not have the category 'a'. It has to contain the number of"
        " samples of every category in fractions."
    )
    with pytest.raises(KeyError) as raised:
        _ = category_sampling_counts({"a": 0.5}, {"b": 100})
    assert raised.value.args == (message,)


def test_params_category_sampling_init_from_bounded_clamps_above_default_max() -> None:
    """``upper > defaults.max`` clamps to defaults.max."""
    src: dict[str, object] = {"subsample_fraction": 0.42}
    space = ParameterSpace(source=src)
    # upper=3.5 stands for a ``max_count / available[cat]`` that
    # exceeds 1.0; bounded init must clamp internally rather than emit
    # an out-of-range upper to suggest_float.
    p = ParamsCategorySampling.init_from_bounded(space, upper=3.5)
    assert p.subsample_fraction == 0.42  # dict source short-circuits bounds
    # Behavioral check via optuna.Trial source (where bounds matter):
    import optuna

    captured: list[float] = []
    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=0), direction="maximize"
    )

    def _objective(trial: optuna.trial.Trial) -> float:
        sp = ParameterSpace(source=trial)
        inst = ParamsCategorySampling.init_from_bounded(sp, upper=3.5)
        captured.append(inst.subsample_fraction)
        return 0.0

    study.optimize(_objective, n_trials=10)
    defaults = PARAM_DEFAULTS.sampling.fraction
    assert all(defaults.min <= v <= defaults.max for v in captured), (
        f"clamped fractions outside [{defaults.min}, {defaults.max}]: {captured}"
    )


def test_params_category_sampling_init_from_bounded_below_default_max() -> None:
    """``upper < defaults.max`` is honored (no spurious clamp)."""
    import optuna

    captured: list[float] = []
    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=0), direction="maximize"
    )

    def _objective(trial: optuna.trial.Trial) -> float:
        sp = ParameterSpace(source=trial)
        inst = ParamsCategorySampling.init_from_bounded(sp, upper=0.4)
        captured.append(inst.subsample_fraction)
        return 0.0

    study.optimize(_objective, n_trials=10)
    defaults = PARAM_DEFAULTS.sampling.fraction
    assert all(defaults.min <= v <= 0.4 for v in captured)


def test_params_category_sampling_init_from_bounded_below_default_min() -> None:
    """``upper`` under ``defaults.min`` collapses the range instead of raising."""
    import optuna

    captured: list[float] = []
    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=0), direction="maximize"
    )

    def _objective(trial: optuna.trial.Trial) -> float:
        sp = ParameterSpace(source=trial)
        # ``max_count / available`` for a category with 100x more samples
        # available than the cap admits: the whole default range is out of
        # reach, so the low side has to follow the upper bound down.
        inst = ParamsCategorySampling.init_from_bounded(sp, upper=0.01)
        captured.append(inst.subsample_fraction)
        return 0.0

    study.optimize(_objective, n_trials=3, catch=())
    assert captured == [0.01, 0.01, 0.01]


@pytest.mark.parametrize("upper", [0.0, -0.5, float("nan")])
def test_params_category_sampling_init_from_bounded_rejects_nonpositive(
    upper: float,
) -> None:
    """An upper bound that is not above zero asks for no samples at all."""
    space = ParameterSpace(source={"subsample_fraction": 0.4})
    message = (
        f"upper, the maximum of subsample_fraction, must be above 0, got upper={upper}"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _ = ParamsCategorySampling.init_from_bounded(space, upper=upper)


def test_params_category_sampling_init_from_bounded_none_uses_default() -> None:
    """``upper=None`` (default) uses ``PARAM_DEFAULTS.sampling.fraction.max``."""
    import optuna

    captured: list[float] = []
    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=0), direction="maximize"
    )

    def _objective(trial: optuna.trial.Trial) -> float:
        sp = ParameterSpace(source=trial)
        inst = ParamsCategorySampling.init_from_bounded(sp)
        captured.append(inst.subsample_fraction)
        return 0.0

    study.optimize(_objective, n_trials=10)
    defaults = PARAM_DEFAULTS.sampling.fraction
    assert (defaults.min, defaults.max) == (0.1, 1.0)
    assert all(defaults.min <= v <= defaults.max for v in captured)


_TWO_CATEGORIES = CategoryConfig(["background", "a"], "background")
"""The category configuration most weighting tests resolve their codes against."""

_THREE_CATEGORIES = CategoryConfig(["background", "a", "b"], "background")
"""A third category, for the two tests that pin the divisor.

Two is the count a mistaken divisor is most likely to be fixed at, so a
weight computed over three categories is what separates the declared
count from a constant.
"""

_IMBALANCED_LABELS = np.array([0] + [1] * 9, dtype=np.uint8)
"""One drawn background label against nine foreground ones.

Every exponent gives the same weight of one on an even draw. An
interpolation test needs an uneven one, where the two ends differ.
"""


def _weighted(exponent: float) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """The weights ``exponent`` gives the imbalanced draw."""
    return ParamsWeighting(balance_exponent=exponent)(
        _IMBALANCED_LABELS, category_config=_TWO_CATEGORIES
    )


def test_params_weighting_at_one_reproduces_the_balanced_weights() -> None:
    """An exponent of 1.0 weights every sample as the flag form does."""
    expected = compute_balanced_weights(_IMBALANCED_LABELS, n_categories=2)
    np.testing.assert_array_equal(_weighted(1.0), expected)


def test_params_weighting_divides_by_the_declared_category_count() -> None:
    """A three-category draw divides by three."""
    labels = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2], dtype=np.uint8)
    expected = compute_balanced_weights(labels, n_categories=3)
    weighting = ParamsWeighting(balance_exponent=1.0)
    np.testing.assert_array_equal(
        weighting(labels, category_config=_THREE_CATEGORIES), expected
    )


def test_params_weighting_counts_a_category_the_draw_missed() -> None:
    """A declared category the draw skips still divides every weight.

    The count is read off the configuration and not off the labels, so a
    fold that drew two of the three categories divides by three.
    """
    labels = np.array([0, 0, 0, 1], dtype=np.uint8)
    expected = compute_balanced_weights(labels, n_categories=3)
    weighting = ParamsWeighting(balance_exponent=1.0)
    np.testing.assert_array_equal(
        weighting(labels, category_config=_THREE_CATEGORIES), expected
    )


def test_params_weighting_at_zero_returns_ones() -> None:
    """An exponent of 0.0 leaves every sample at weight one."""
    np.testing.assert_array_equal(
        _weighted(0.0), np.ones(_IMBALANCED_LABELS.size, dtype=np.float64)
    )


def test_params_weighting_between_the_ends_interpolates() -> None:
    """An exponent between the ends weights strictly between them.

    A category the draw over-represents is weighted below one and one it
    under-represents above one, so the two ends bracket the interpolated
    weight from opposite sides per category.
    """
    unweighted = np.ones(_IMBALANCED_LABELS.size, dtype=np.float64)
    balanced = _weighted(1.0)
    half = _weighted(0.5)
    assert bool(np.all(np.minimum(unweighted, balanced) < half))
    assert bool(np.all(half < np.maximum(unweighted, balanced)))


def _weighting_construction_constructor(exponent: float) -> object:
    return ParamsWeighting(balance_exponent=exponent)


def _weighting_construction_init_from(exponent: float) -> object:
    return ParamsWeighting.init_from({"balance_exponent": exponent})


def _weighting_construction_replace(exponent: float) -> object:
    balanced = ParamsWeighting(balance_exponent=1.0)
    return dataclasses.replace(balanced, balance_exponent=exponent)


class _WeightingPipeline(ParamsPipeline):
    """Pipeline whose define declares the searchable weighting form."""

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        space.assign("balance_sample_weights", ParamsWeighting.init_from(space))
        _ = space.suggest_bool("use_sliding_window_features")


def _weighting_construction_pipeline(exponent: float) -> object:
    return _WeightingPipeline.init_from(
        {"balance_exponent": exponent, "use_sliding_window_features": False}
    )


_WEIGHTING_CONSTRUCTIONS = [
    pytest.param(_weighting_construction_constructor, id="constructor"),
    pytest.param(_weighting_construction_init_from, id="init_from"),
    pytest.param(_weighting_construction_replace, id="replace"),
    pytest.param(_weighting_construction_pipeline, id="pipeline_nested"),
]


@pytest.mark.parametrize("construct", _WEIGHTING_CONSTRUCTIONS)
def test_params_weighting_rejects_a_negative_exponent(
    construct: Callable[[float], object],
) -> None:
    """A negative exponent is rejected however the set is constructed."""
    message = "balance_exponent must be zero or greater, got balance_exponent=-0.5"
    with pytest.raises(ValueError, match=re.escape(message) + "$"):
        _ = construct(-0.5)


@pytest.mark.parametrize("construct", _WEIGHTING_CONSTRUCTIONS)
@pytest.mark.parametrize(
    "exponent,offender",
    [
        pytest.param(float("nan"), "got balance_exponent=nan", id="nan"),
        pytest.param(float("inf"), "got balance_exponent=inf", id="infinity"),
        pytest.param(
            float("-inf"), "got balance_exponent=-inf", id="negative_infinity"
        ),
    ],
)
def test_params_weighting_rejects_a_non_finite_exponent(
    construct: Callable[[float], object], exponent: float, offender: str
) -> None:
    """A non-finite exponent is rejected however the set is constructed.

    Every comparison against a ``nan`` exponent is ``False``, so the sign
    check passes one through; the finiteness check is what names it.
    """
    message = f"balance_exponent must be finite, {offender}"
    with pytest.raises(ValueError, match=re.escape(message) + "$"):
        _ = construct(exponent)


def test_params_weighting_round_trip() -> None:
    """The exponent survives a replayed summary."""
    src: dict[str, object] = {"balance_exponent": 0.25}
    params = ParamsWeighting.init_from(src)
    assert params.balance_exponent == 0.25
    assert params.to_dict() == src


def test_params_weighting_samples_inside_its_bounds() -> None:
    """A search draws the exponent from ``PARAM_DEFAULTS.weighting``."""
    import optuna

    captured: list[float] = []
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))

    def _objective(trial: optuna.trial.Trial) -> float:
        captured.append(ParamsWeighting.init_from(trial).balance_exponent)
        return 0.0

    study.optimize(_objective, n_trials=10)
    bounds = PARAM_DEFAULTS.weighting.balance_exponent
    assert (bounds.min, bounds.max) == (0.0, 1.0)
    assert all(bounds.min <= value <= bounds.max for value in captured)


def test_params_pipeline_takes_the_nested_weighting_form() -> None:
    """A subclass that assigns the parameter set constructs with it."""
    params = _WeightingPipeline.init_from(
        {"balance_exponent": 0.25, "use_sliding_window_features": False}
    )
    assert params.balance_sample_weights == ParamsWeighting(balance_exponent=0.25)


@pytest.mark.parametrize("flag", [True, False])
def test_params_pipeline_keeps_the_flag_form(flag: bool) -> None:
    """A subclass that suggests the bool still constructs with it."""
    params = _NoClsParamsPipeline.init_from(
        {"balance_sample_weights": flag, "use_sliding_window_features": False}
    )
    assert params.balance_sample_weights is flag


def test_params_weighting_weights_a_k_fold_run() -> None:
    """A parameter set is accepted where a weighting callable is required."""
    dataset = tiny_annotated_dataset(seed=0)
    result = dataset.k_fold_predict(
        2,
        ensure_valid_classifier(StubClassifier(random_state=0)),
        tiny_kernel_extractor(),
        tiny_sampling_fn,
        balance_sample_weights=ParamsWeighting(balance_exponent=0.5),
        random_state=0,
    )
    assert result.y_proba.shape == (dataset.num_samples, 2)


# == bounds of the window sizes ==

_AGGREGATOR_WINDOW = PARAM_DEFAULTS.aggregator.window_size
_POSTPROCESS_WINDOW = PARAM_DEFAULTS.postprocess.window_size

_every_window = pytest.mark.parametrize(
    ("params_cls", "bounds", "name"),
    [
        (
            ParamsFeatureAggregator,
            _AGGREGATOR_WINDOW,
            "PARAM_DEFAULTS.aggregator.window_size",
        ),
        (
            ParamsQuantileRangeFilter,
            _POSTPROCESS_WINDOW,
            "PARAM_DEFAULTS.postprocess.window_size",
        ),
        (
            ParamsSmoothing,
            _POSTPROCESS_WINDOW,
            "PARAM_DEFAULTS.postprocess.window_size",
        ),
    ],
)


def _new_trial() -> optuna.trial.Trial:
    return optuna.create_study().ask()


@_every_window
def test_bounds_with_even_window_sizes_are_refused(
    monkeypatch: pytest.MonkeyPatch,
    params_cls: type[Params],
    bounds: object,
    name: str,
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(bounds, "min", 10)
        with pytest.raises(ValueError, match=rf"^{name}\.min is 10, but .* odd"):
            _ = params_cls.init_from(_new_trial())
    monkeypatch.setattr(bounds, "step", 5)
    with pytest.raises(ValueError, match=rf"^{name}\.step is 5, .* even number"):
        _ = params_cls.init_from(_new_trial())


@_every_window
def test_bounds_that_give_only_odd_window_sizes_are_used(
    monkeypatch: pytest.MonkeyPatch,
    params_cls: type[Params],
    bounds: object,
    name: str,
) -> None:
    del name
    monkeypatch.setattr(bounds, "min", 21)
    monkeypatch.setattr(bounds, "max", 21)
    monkeypatch.setattr(bounds, "step", 1)
    trial = _new_trial()
    _ = params_cls.init_from(trial)
    sizes = [value for key, value in trial.params.items() if "window_size" in key]
    assert set(sizes) == {21}


def test_bounds_that_are_not_used_are_not_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_POSTPROCESS_WINDOW, "min", 10)
    stored: dict[str, object] = {"sliding_metric": "mean", "window_size": 11}
    assert ParamsSmoothing.init_from(stored).window_size == 11
    inactive = ParameterSpace(source=_new_trial()).subspace("off", active=False)
    ParamsSmoothing.define(inactive)
