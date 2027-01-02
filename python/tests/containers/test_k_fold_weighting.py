"""Sample weighting in ``k_fold_predict``: the flag, the callable, the factory."""

from __future__ import annotations

import inspect
import typing
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest

from tests.containers.training_flies import Fit, recording_classifier
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.protocols import (
    SamplingFn,
    WeightingFn,
    per_category_weighting,
)
from vassi.containers.sampling import KernelExtractor
from vassi.postural_features.expressions.temporal import Point

_Features = npt.NDArray[np.float64]
_Labels = npt.NDArray[np.uint8]
_Weights = npt.NDArray[np.float64]
_Sampler = SamplingFn[AnnotatedDataset, KernelExtractor, CategoryConfig]

# The `category_config` fixture declares three categories, so a fold's
# probability matrix is three columns wide.
_NUM_CATEGORIES = 3

# A draw covering every declared code, as every fold must.
_FULL_DRAW: _Labels = np.array([0, 0, 0, 0, 1, 1, 2], dtype=np.uint8)

# A draw whose code 1 is absent below its highest code, leaving a label space
# with a hole in it.
_GAPPED_DRAW: _Labels = np.array([0, 0, 2, 2], dtype=np.uint8)

# A draw stopping one code short of the declared space. This is the asymmetric
# case: no classifier measured rejects it, every one fits the narrower space and
# returns a probability matrix one column short of the declared width, so only
# the coverage guard catches it.
_TOP_CODE_ABSENT_DRAW: _Labels = np.array([0, 0, 1, 1], dtype=np.uint8)

# A draw covering every declared code and one more besides. Code 7 is outside
# the declared space, so it widens the probability matrix instead of narrowing
# it, and the coverage check cannot see it at all.
_UNDECLARED_CODE_DRAW: _Labels = np.array([0, 1, 2, 7], dtype=np.uint8)


def _extractor() -> KernelExtractor:
    """A one-keypoint extractor over the two-group dataset's trajectories."""
    return KernelExtractor(
        Point("actor", 1).flatten().compile(), {"keypoints": "actor"}
    )


def _scripted_sampling_fn(
    draws: Sequence[_Labels],
    category_config: CategoryConfig,
) -> _Sampler:
    """A sampling function handing out one prepared label draw per fold.

    Returning a prepared draw, rather than sampling the fold's partition, puts
    the labels a weighting scheme sees under the test's control.
    """
    served = 0

    def sampling_fn(
        dataset: AnnotatedDataset,
        extractor: KernelExtractor,
        /,
        *,
        random_state: int | None = None,
    ) -> tuple[_Features, _Labels, CategoryConfig]:
        nonlocal served
        del dataset, extractor, random_state
        labels = draws[served % len(draws)]
        served += 1
        return np.zeros((labels.size, 2)), labels, category_config

    return sampling_fn


def _balanced_weights(labels: _Labels) -> _Weights:
    """The weights ``balance_sample_weights=True`` computes for ``labels``."""
    counts = np.bincount(labels, minlength=_NUM_CATEGORIES).astype(np.float64)
    return labels.size / (_NUM_CATEGORIES * counts[labels])


def _assert_both_folds_fit_with(weights: _Weights, fits: list[Fit]) -> None:
    assert len(fits) == 2
    for fit in fits:
        assert fit.sample_weight is not None
        np.testing.assert_allclose(fit.sample_weight, weights)


def _double_the_code(
    labels: _Labels, /, *, category_config: CategoryConfig
) -> _Weights:
    """A weighting scheme whose output no other scheme here reproduces."""
    del category_config
    return (labels.astype(np.float64) + 1.0) * 2.0


class TestFlagPaths:
    """``True`` balances the weights of the categories, and ``False`` gives none."""

    def test_true_fits_every_fold_with_balanced_weights(
        self, category_config: CategoryConfig, annotated: AnnotatedDataset
    ) -> None:
        model, fits = recording_classifier()

        _ = annotated.k_fold_predict(
            2,
            model,
            _extractor(),
            _scripted_sampling_fn([_FULL_DRAW], category_config),
            balance_sample_weights=True,
            random_state=42,
        )

        _assert_both_folds_fit_with(_balanced_weights(_FULL_DRAW), fits)

    def test_false_fits_every_fold_without_weights(
        self, category_config: CategoryConfig, annotated: AnnotatedDataset
    ) -> None:
        model, fits = recording_classifier()

        _ = annotated.k_fold_predict(
            2,
            model,
            _extractor(),
            _scripted_sampling_fn([_FULL_DRAW], category_config),
            balance_sample_weights=False,
            random_state=42,
        )

        assert [fit.sample_weight for fit in fits] == [None, None]


class TestCallablePath:
    """A callable decides the weights, and ``fit`` receives its return."""

    def test_the_returned_weights_are_what_reaches_fit(
        self, category_config: CategoryConfig, annotated: AnnotatedDataset
    ) -> None:
        model, fits = recording_classifier()

        _ = annotated.k_fold_predict(
            2,
            model,
            _extractor(),
            _scripted_sampling_fn([_FULL_DRAW], category_config),
            balance_sample_weights=_double_the_code,
            random_state=42,
        )

        expected = (_FULL_DRAW.astype(np.float64) + 1.0) * 2.0
        _assert_both_folds_fit_with(expected, fits)
        # The balanced path gives other weights. The assertion above fails if the
        # function is not called.
        assert not np.allclose(expected, _balanced_weights(_FULL_DRAW))

    def test_each_fold_supplies_its_own_draw_and_configuration(
        self, category_config: CategoryConfig, annotated: AnnotatedDataset
    ) -> None:
        model, _ = recording_classifier()
        first: _Labels = np.array([0, 1, 2], dtype=np.uint8)
        second: _Labels = np.array([0, 0, 1, 2, 2], dtype=np.uint8)
        seen: list[tuple[_Labels, CategoryConfig]] = []

        def weighting_fn(
            labels: _Labels, /, *, category_config: CategoryConfig
        ) -> _Weights:
            seen.append((labels.copy(), category_config))
            return np.ones(labels.size)

        _ = annotated.k_fold_predict(
            2,
            model,
            _extractor(),
            _scripted_sampling_fn([first, second], category_config),
            balance_sample_weights=weighting_fn,
            random_state=42,
        )

        assert [labels.tolist() for labels, _ in seen] == [
            first.tolist(),
            second.tolist(),
        ]
        assert all(labels.dtype == np.uint8 for labels, _ in seen)
        assert [config for _, config in seen] == [category_config, category_config]

    @pytest.mark.parametrize("k", [2, 4])
    def test_the_callable_is_invoked_once_per_fold(
        self, category_config: CategoryConfig, annotated: AnnotatedDataset, k: int
    ) -> None:
        model, _ = recording_classifier()
        calls: list[int] = []

        def weighting_fn(
            labels: _Labels, /, *, category_config: CategoryConfig
        ) -> _Weights:
            del category_config
            calls.append(labels.size)
            return np.ones(labels.size)

        _ = annotated.k_fold_predict(
            k,
            model,
            _extractor(),
            _scripted_sampling_fn([_FULL_DRAW], category_config),
            balance_sample_weights=weighting_fn,
            random_state=42,
        )

        assert len(calls) == k

    def test_a_wrong_length_return_is_rejected(
        self, category_config: CategoryConfig, annotated: AnnotatedDataset
    ) -> None:
        model, _ = recording_classifier()

        def weighting_fn(
            labels: _Labels, /, *, category_config: CategoryConfig
        ) -> _Weights:
            del category_config
            return np.ones(labels.size - 1)

        with pytest.raises(ValueError, match="one weight per label"):
            _ = annotated.k_fold_predict(
                2,
                model,
                _extractor(),
                _scripted_sampling_fn([_FULL_DRAW], category_config),
                balance_sample_weights=weighting_fn,
                random_state=42,
            )

    def test_the_error_a_weighting_scheme_raises_reaches_the_caller(
        self, category_config: CategoryConfig, annotated: AnnotatedDataset
    ) -> None:
        model, _ = recording_classifier()

        def weighting_fn(
            labels: _Labels, /, *, category_config: CategoryConfig
        ) -> _Weights:
            del labels, category_config
            raise KeyError("no weight for this category")

        with pytest.raises(KeyError, match="no weight for this category"):
            _ = annotated.k_fold_predict(
                2,
                model,
                _extractor(),
                _scripted_sampling_fn([_FULL_DRAW], category_config),
                balance_sample_weights=weighting_fn,
                random_state=42,
            )

    def test_a_value_that_is_neither_a_flag_nor_a_callable_is_rejected(
        self, category_config: CategoryConfig, annotated: AnnotatedDataset
    ) -> None:
        model, _ = recording_classifier()

        with pytest.raises(TypeError, match="balance_sample_weights"):
            _ = annotated.k_fold_predict(
                2,
                model,
                _extractor(),
                _scripted_sampling_fn([_FULL_DRAW], category_config),
                balance_sample_weights="balanced",  # pyright: ignore[reportArgumentType]
                random_state=42,
            )

    def test_the_predicted_variant_takes_a_callable_too(
        self, category_config: CategoryConfig, annotated: AnnotatedDataset
    ) -> None:
        model, fits = recording_classifier()
        predicted = annotated.k_fold_predict(
            2,
            model,
            _extractor(),
            _scripted_sampling_fn([_FULL_DRAW], category_config),
            balance_sample_weights=False,
            random_state=42,
        )
        assert isinstance(predicted, AnnotatedPredictedDataset)
        fits.clear()

        _ = predicted.k_fold_predict(
            2,
            model,
            _extractor(),
            _scripted_sampling_fn([_FULL_DRAW], category_config),
            balance_sample_weights=_double_the_code,
            random_state=42,
        )

        expected = (_FULL_DRAW.astype(np.float64) + 1.0) * 2.0
        _assert_both_folds_fit_with(expected, fits)


class TestCategoryCoverageGuard:
    """Every fold's draw must cover every declared category, on every path.

    The two draws below are not symmetric and one test does not stand in for
    the other. A code skipped below the draw's maximum is caught by one of the
    five classifiers measured; a draw stopping short of the top declared code
    is caught by none of them, and every one of them fits a narrower label
    space and returns a probability matrix one column short.
    """

    @pytest.mark.parametrize(
        "balance_sample_weights",
        [True, False, _double_the_code],
        ids=["balanced", "unweighted", "callable"],
    )
    def test_a_draw_skipping_a_code_below_its_maximum_is_rejected(
        self,
        category_config: CategoryConfig,
        annotated: AnnotatedDataset,
        balance_sample_weights: bool | WeightingFn[CategoryConfig],
    ) -> None:
        model, _ = recording_classifier()

        with pytest.raises(
            ValueError, match="^fold 1: sampling_fn did not draw samples of 'a'. "
        ):
            _ = annotated.k_fold_predict(
                2,
                model,
                _extractor(),
                _scripted_sampling_fn([_GAPPED_DRAW], category_config),
                balance_sample_weights=balance_sample_weights,
                random_state=42,
            )

    @pytest.mark.parametrize(
        "balance_sample_weights",
        [True, False, _double_the_code],
        ids=["balanced", "unweighted", "callable"],
    )
    def test_a_draw_skipping_the_top_declared_code_is_rejected(
        self,
        category_config: CategoryConfig,
        annotated: AnnotatedDataset,
        balance_sample_weights: bool | WeightingFn[CategoryConfig],
    ) -> None:
        model, fits = recording_classifier()

        with pytest.raises(
            ValueError, match="^fold 1: sampling_fn did not draw samples of 'b'. "
        ):
            _ = annotated.k_fold_predict(
                2,
                model,
                _extractor(),
                _scripted_sampling_fn([_TOP_CODE_ABSENT_DRAW], category_config),
                balance_sample_weights=balance_sample_weights,
                random_state=42,
            )
        assert fits == [], "the draw was refused before any fit"

    @pytest.mark.parametrize(
        "balance_sample_weights",
        [True, False, _double_the_code],
        ids=["balanced", "unweighted", "callable"],
    )
    def test_a_draw_carrying_an_undeclared_code_is_rejected(
        self,
        category_config: CategoryConfig,
        annotated: AnnotatedDataset,
        balance_sample_weights: bool | WeightingFn[CategoryConfig],
    ) -> None:
        # The coverage check passes on this draw, because every declared code
        # is present. Only the range check refuses it.
        model, fits = recording_classifier()

        with pytest.raises(ValueError, match=r"out of range"):
            _ = annotated.k_fold_predict(
                2,
                model,
                _extractor(),
                _scripted_sampling_fn([_UNDECLARED_CODE_DRAW], category_config),
                balance_sample_weights=balance_sample_weights,
                random_state=42,
            )
        assert fits == [], "the draw was refused before any fit"


class TestProtocolSurface:
    """The stub declares ``WeightingFn``."""

    def test_k_fold_predict_widens_balance_sample_weights_to_the_protocol(
        self,
    ) -> None:
        annotation = (
            inspect.signature(AnnotatedDataset.k_fold_predict)
            .parameters["balance_sample_weights"]
            .annotation
        )
        arguments = typing.get_args(annotation)
        assert bool in arguments
        assert any(typing.get_origin(a) is WeightingFn for a in arguments)


class TestPerCategoryWeighting:
    """The mapping-to-callable factory, and the three inputs it rejects."""

    def test_every_label_takes_its_category_weight(self) -> None:
        weighting = per_category_weighting({"bg": 0.5, "a": 2.0, "b": 4.0})
        config = CategoryConfig(["bg", "a", "b"], "bg")

        weights = weighting(
            np.array([0, 1, 2, 2, 0], dtype=np.uint8), category_config=config
        )

        np.testing.assert_allclose(weights, [0.5, 2.0, 4.0, 4.0, 0.5])
        assert weights.dtype == np.float64

    def test_the_weights_follow_the_declared_order_not_the_mapping_order(
        self,
    ) -> None:
        weighting = per_category_weighting({"b": 4.0, "bg": 0.5, "a": 2.0})
        config = CategoryConfig(["bg", "a", "b"], "bg")

        weights = weighting(np.array([0, 1, 2], dtype=np.uint8), category_config=config)

        np.testing.assert_allclose(weights, [0.5, 2.0, 4.0])

    def test_an_undeclared_category_is_rejected(self) -> None:
        weighting = per_category_weighting({"bg": 1.0, "a": 1.0, "grooming": 1.0})
        config = CategoryConfig(["bg", "a"], "bg")

        with pytest.raises(ValueError, match="grooming") as error:
            _ = weighting(np.array([0], dtype=np.uint8), category_config=config)

        assert "'bg', 'a'" in str(error.value)

    def test_a_category_with_no_weight_is_rejected(self) -> None:
        weighting = per_category_weighting({"bg": 1.0})
        config = CategoryConfig(["bg", "approach"], "bg")

        with pytest.raises(ValueError, match="approach"):
            _ = weighting(np.array([0], dtype=np.uint8), category_config=config)

    def test_a_negative_weight_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="approach") as error:
            _ = per_category_weighting({"bg": 1.0, "approach": -2.0})

        assert "-2.0" in str(error.value)

    @pytest.mark.parametrize("weight", [float("nan"), float("inf")])
    def test_a_weight_is_a_finite_number(self, weight: float) -> None:
        with pytest.raises(ValueError, match=rf"^weights\['a'\] is {weight}\. "):
            _ = per_category_weighting({"bg": 1.0, "a": weight})

    def test_the_factory_result_weights_a_fold(
        self, category_config: CategoryConfig, annotated: AnnotatedDataset
    ) -> None:
        model, fits = recording_classifier()

        _ = annotated.k_fold_predict(
            2,
            model,
            _extractor(),
            _scripted_sampling_fn([_FULL_DRAW], category_config),
            balance_sample_weights=per_category_weighting(
                {"bg": 0.5, "a": 2.0, "b": 4.0}
            ),
            random_state=42,
        )

        expected = np.array([0.5, 0.5, 0.5, 0.5, 2.0, 2.0, 4.0])
        _assert_both_folds_fit_with(expected, fits)
