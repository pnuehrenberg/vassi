"""Tests for Individual hierarchy (all four type-state variants)."""

from __future__ import annotations

import re

import numpy as np
import pytest

from tests.containers.conftest import (
    make_categorical_annotations,
    make_proba_with_argmax,
    rows_by_category,
)
from vassi.containers import CategoryConfig
from vassi.containers.individual import (
    AnnotatedIndividual,
    AnnotatedPredictedIndividual,
    Individual,
    PredictedIndividual,
)
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView


class TestIndividual:
    def test_construction(self, individual: Individual) -> None:
        assert isinstance(individual, Individual)

    def test_num_samples(self, individual: Individual) -> None:
        assert individual.num_samples == 5

    def test_trajectory_property(self, individual: Individual) -> None:
        traj = individual.trajectory
        assert isinstance(traj, QuantizedTrajectoryView)

    def test_repr(self, individual: Individual) -> None:
        r = repr(individual)
        assert "Individual" in r

    def test_describe(self, individual: Individual) -> None:
        desc = individual.describe()
        assert isinstance(desc, list)


class TestAnnotatedIndividual:
    def test_with_annotations(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = individual.with_annotations(
            annotations, category_config=category_config
        )
        assert isinstance(annotated, AnnotatedIndividual)

    def test_y_property(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = individual.with_annotations(
            annotations, category_config=category_config
        )
        y = annotated.y
        assert y.dtype == np.uint8
        assert y.shape == (individual.num_samples,)

    def test_category_config_property(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = individual.with_annotations(
            annotations, category_config=category_config
        )
        assert annotated.category_config == category_config

    def test_annotations_property(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = individual.with_annotations(
            annotations, category_config=category_config
        )
        ann = annotated.annotations
        assert isinstance(ann, QuantizedIntervalTable)

    def test_num_samples_by_category(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = individual.with_annotations(
            annotations, category_config=category_config
        )
        result = annotated.num_samples_by_category()
        # Annotations: [1,2]="a" (2 samples), [3,5]="b" (3 samples)
        assert result == {"a": 2, "b": 3}
        assert sum(result.values()) == annotated.num_samples

    def test_num_intervals_by_category(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        # The first two intervals are adjacent. Timestamps 3 and 5 are background.
        table = make_categorical_annotations(
            [1, 2, 4], [1, 2, 4], ["a", "a", "b"], category_config.categories
        )
        annotated = individual.with_annotations(table, category_config=category_config)
        result = annotated.num_intervals_by_category()
        assert result == rows_by_category(annotated.annotations)
        assert list(result.items()) == [("a", 1), ("b", 1), ("bg", 2)]

    def test_num_intervals_by_category_selects_categories(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = individual.with_annotations(
            annotations, category_config=category_config
        )
        result = annotated.num_intervals_by_category(categories=["bg", "a"])
        assert list(result.items()) == [("a", 1), ("bg", 0)]

    def test_original_unchanged(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        _ = individual.with_annotations(annotations, category_config=category_config)
        assert isinstance(individual, Individual)
        assert not isinstance(individual, AnnotatedIndividual)

    def test_with_annotations_accepts_integral_float(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        # A float IntervalTable whose bounds are all integer-valued is
        # auto-promoted onto the frame grid and yields the same result as the
        # equivalent QuantizedIntervalTable.
        float_annotations = annotations.dequantize(1.0)
        assert isinstance(float_annotations, IntervalTable)
        assert not isinstance(float_annotations, QuantizedIntervalTable)

        annotated_from_float = individual.with_annotations(
            float_annotations, category_config=category_config
        )
        assert isinstance(annotated_from_float, AnnotatedIndividual)

        annotated_from_quantized = individual.with_annotations(
            annotations, category_config=category_config
        )
        assert (
            annotated_from_float.num_samples_by_category()
            == annotated_from_quantized.num_samples_by_category()
        )

    def test_with_annotations_rejects_fractional_float(
        self,
        individual: Individual,
        category_config: CategoryConfig,
    ) -> None:
        # A fractional bound cannot lie on the integer frame grid; rejected with
        # a ValueError that points at .quantize(factor).
        fractional = IntervalTable(
            np.array([1.5], dtype=np.float64),
            np.array([3.0], dtype=np.float64),
        )
        with pytest.raises(ValueError, match="quantize"):
            _ = individual.with_annotations(fractional, category_config=category_config)


class TestPredictedIndividual:
    @staticmethod
    def _make_predicted(
        individual: Individual,
        category_config: CategoryConfig,
    ) -> PredictedIndividual:
        n = individual.num_samples
        n_cats = len(category_config.categories)
        rng = np.random.default_rng(42)
        y_proba = rng.random((n, n_cats))
        y_proba /= y_proba.sum(axis=1, keepdims=True)
        return individual.with_predictions(y_proba, category_config=category_config)

    @staticmethod
    def _make_predicted_favoring_a(
        individual: Individual,
        category_config: CategoryConfig,
    ) -> PredictedIndividual:
        """Predictions whose plain argmax is ``a`` (code 1) on every timestamp."""
        y_proba = np.tile([0.1, 0.6, 0.3], (individual.num_samples, 1))
        return individual.with_predictions(y_proba, category_config=category_config)

    def test_with_predictions(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        assert isinstance(predicted, PredictedIndividual)

    def test_y_proba_property(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        assert predicted.y_proba.shape == (5, 3)
        assert predicted.y_proba.dtype == np.float64

    def test_y_pred_none_before_discretize(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        assert predicted.y_pred is None

    def test_smooth_mean(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        smoothed = predicted.smooth(3, "mean")
        assert isinstance(smoothed, PredictedIndividual)
        assert smoothed.y_proba.shape == predicted.y_proba.shape

    @pytest.mark.parametrize(
        ("mode", "error"),
        [
            ("average", ValueError),
            (("average", 0.5), ValueError),
            (("quantile",), ValueError),
            (("quantile", "0.5"), TypeError),
            (3, TypeError),
        ],
    )
    def test_smooth_names_the_modes(
        self,
        individual: Individual,
        category_config: CategoryConfig,
        mode: object,
        error: type[Exception],
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        message = (
            "mode must be 'min', 'max', 'mean', 'median' or ('quantile', q), "
            f"got {mode!r}"
        )
        with pytest.raises(error, match=f"^{re.escape(message)}$"):
            _ = predicted.smooth(3, mode)  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize("window_size", [0, 4])
    def test_smooth_refuses_an_even_window(
        self,
        individual: Individual,
        category_config: CategoryConfig,
        window_size: int,
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        message = f"^window_size must be odd, got {window_size}$"
        with pytest.raises(ValueError, match=message):
            _ = predicted.smooth(window_size, "mean")

    def test_smooth_quantile(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        smoothed = predicted.smooth(3, ("quantile", 0.5))
        assert isinstance(smoothed, PredictedIndividual)
        assert smoothed.y_proba.shape == predicted.y_proba.shape

    def test_discretize(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        discretized = predicted.discretize()
        assert isinstance(discretized, PredictedIndividual)
        assert discretized.y_pred is not None
        assert discretized.y_pred.dtype == np.uint8
        assert discretized.y_pred.shape == (5,)

    def test_prediction_category_config(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        assert predicted.prediction_category_config == category_config

    def test_discretize_with_thresholds(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        thresholds = {"a": 0.3, "b": 0.3}
        discretized = predicted.discretize(thresholds)
        assert discretized.y_pred is not None

    def test_discretize_rejects_a_non_finite_threshold(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        """A ``nan`` threshold compares false against every probability.

        Left unchecked it would gate nothing at all, and the mapping would
        have to be read entry by entry to find the one that did it.
        """
        predicted = self._make_predicted(individual, category_config)
        for value, rendered in (
            (float("nan"), "NaN"),
            (float("inf"), "inf"),
            (float("-inf"), "-inf"),
        ):
            with pytest.raises(ValueError) as raised:
                _ = predicted.discretize({"a": 0.5, "b": value})
            message = str(raised.value)
            assert "category label b" in message
            assert "category label a" not in message
            assert rendered in message

    def test_discretize_threshold_above_one_masks_the_category_on_every_timestamp(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted_favoring_a(individual, category_config)
        unmasked = predicted.discretize().y_pred
        assert unmasked is not None
        assert unmasked.tolist() == [1] * 5
        masked = predicted.discretize({"a": 1.5}).y_pred
        assert masked is not None
        assert masked.tolist() == [2] * 5

    def test_discretize_assigns_a_category_masked_on_every_timestamp(
        self, individual: Individual
    ) -> None:
        """Masking a category is not the same as making it unassignable.

        Every category is masked here, the background included, so every
        timestamp falls back to the background and takes its code even
        though its own threshold is above 1.
        """
        category_config = CategoryConfig(["a", "b", "bg"], "bg")
        y_proba = np.tile([0.6, 0.3, 0.1], (individual.num_samples, 1))
        predicted = individual.with_predictions(
            y_proba, category_config=category_config
        )
        thresholds = {"a": 1.5, "b": 1.5, "bg": 1.5}
        y_pred = predicted.discretize(thresholds).y_pred
        assert y_pred is not None
        assert y_pred.tolist() == [2] * 5

    def test_discretize_threshold_at_or_below_zero_never_masks_the_category(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted_favoring_a(individual, category_config)
        for threshold in (0.0, -0.5):
            y_pred = predicted.discretize({"a": threshold, "b": threshold}).y_pred
            assert y_pred is not None
            assert y_pred.tolist() == [1] * 5, threshold

    def test_predictions_property(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        discretized = predicted.discretize()
        preds = discretized.predictions
        assert isinstance(preds, QuantizedIntervalTable)
        assert len(preds) > 0

    def test_predictions_requires_discretize(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = predicted.predictions

    @staticmethod
    def _make_discretized(
        individual: Individual,
        category_config: CategoryConfig,
    ) -> PredictedIndividual:
        """Predictions that discretize to ``a`` on samples 0-2 and ``b`` on 3-4."""
        y_proba = make_proba_with_argmax(
            [1, 1, 1, 2, 2], len(category_config.categories)
        )
        return individual.with_predictions(
            y_proba, category_config=category_config
        ).discretize()

    def test_num_samples_by_predicted_category(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_discretized(individual, category_config)
        result = predicted.num_samples_by_predicted_category()
        assert result == {"a": 3, "b": 2}
        assert sum(result.values()) == predicted.num_samples

    def test_num_intervals_by_predicted_category(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        y_proba = make_proba_with_argmax(
            [2, 1, 1, 0, 2], len(category_config.categories)
        )
        predicted = individual.with_predictions(
            y_proba, category_config=category_config
        ).discretize()
        result = predicted.num_intervals_by_predicted_category()
        assert result == rows_by_category(predicted.predictions)
        assert list(result.items()) == [("a", 1), ("b", 2), ("bg", 1)]
        assert not hasattr(predicted, "num_intervals_by_category")

    def test_counts_by_predicted_category_select_categories(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_discretized(individual, category_config)
        assert predicted.num_samples_by_predicted_category(categories=["a"]) == {"a": 3}
        assert predicted.num_intervals_by_predicted_category(
            categories=["bg", "a"]
        ) == {
            "bg": 0,
            "a": 1,
        }
        # "bg" is predicted on no timestamp and still reports a count.
        assert predicted.num_samples_by_predicted_category(categories=["bg"]) == {
            "bg": 0
        }
        with pytest.raises(ValueError, match="is no category"):
            _ = predicted.num_samples_by_predicted_category(categories=["nonexistent"])

    def test_counts_by_predicted_category_require_discretize(
        self, individual: Individual, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(individual, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = predicted.num_samples_by_predicted_category()
        with pytest.raises(ValueError, match="discretize"):
            _ = predicted.num_intervals_by_predicted_category()


class TestAnnotatedPredictedIndividual:
    @staticmethod
    def _make_annotated_predicted(
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> AnnotatedPredictedIndividual:
        annotated = individual.with_annotations(
            annotations, category_config=category_config
        )
        n = individual.num_samples
        n_cats = len(category_config.categories)
        rng = np.random.default_rng(42)
        y_proba = rng.random((n, n_cats))
        y_proba /= y_proba.sum(axis=1, keepdims=True)
        return annotated.with_predictions(y_proba, category_config=category_config)

    def test_has_both_y_and_y_proba(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        assert isinstance(ap, AnnotatedPredictedIndividual)
        assert ap.y.dtype == np.uint8
        assert ap.y.shape == (individual.num_samples,)
        assert ap.y_proba.dtype == np.float64
        assert ap.y_proba.shape == (
            individual.num_samples,
            len(category_config.categories),
        )

    def test_smooth_returns_annotated_predicted(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        smoothed = ap.smooth(3, "mean")
        assert isinstance(smoothed, AnnotatedPredictedIndividual)
        assert smoothed.y_proba.shape == ap.y_proba.shape

    def test_f1_score_timestamps(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        discretized = ap.discretize()
        scores = discretized.f1_score_timestamps()
        assert scores.dtype == np.float64
        assert scores.shape[0] == len(category_config.categories)

    def test_f1_score_annotations(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        discretized = ap.discretize()
        scores = discretized.f1_score_annotations()
        assert scores.dtype == np.float64

    def test_num_samples_by_category(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        result = ap.num_samples_by_category()
        assert result == {"a": 2, "b": 3}
        assert sum(result.values()) == ap.num_samples

    def test_smooth_does_not_mutate_original(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        original_proba = ap.y_proba.copy()
        _ = ap.smooth(3, "mean")
        np.testing.assert_array_equal(ap.y_proba, original_proba)

    def test_f1_score_predictions(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        discretized = ap.discretize()
        scores = discretized.f1_score_predictions()
        assert scores.dtype == np.float64

    def test_f1_score_timestamps_filtered_by_name(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        discretized = ap.discretize()
        full = discretized.f1_score_timestamps()
        filtered = discretized.f1_score_timestamps(categories=["a"])
        assert filtered.shape == (1,)
        assert filtered.dtype == np.float64
        assert filtered[0] == full[category_config.categories.index("a")]

    def test_f1_score_timestamps_foreground_macro(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        discretized = ap.discretize()
        foreground = category_config.foreground
        filtered = discretized.f1_score_timestamps(categories=foreground)
        assert filtered.shape == (len(foreground),)
        assert filtered.dtype == np.float64

    def test_f1_score_order_matches_input(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        discretized = ap.discretize()
        forward = discretized.f1_score_timestamps(categories=["a", "b"])
        reverse = discretized.f1_score_timestamps(categories=["b", "a"])
        np.testing.assert_array_equal(forward, reverse[::-1])

    def test_f1_score_unknown_category_raises(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        discretized = ap.discretize()
        with pytest.raises(ValueError):
            _ = discretized.f1_score_timestamps(categories=["missing"])

    def test_f1_score_empty_categories(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        discretized = ap.discretize()
        out = discretized.f1_score_timestamps(categories=[])
        assert out.shape == (0,)

    def test_f1_score_annotations_filtered(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        discretized = ap.discretize()
        filtered = discretized.f1_score_annotations(categories=["a"])
        assert filtered.shape == (1,)

    def test_f1_score_predictions_filtered(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        discretized = ap.discretize()
        filtered = discretized.f1_score_predictions(categories=["a"])
        assert filtered.shape == (1,)

    def test_predictions_property(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        discretized = ap.discretize()
        preds = discretized.predictions
        assert isinstance(preds, QuantizedIntervalTable)
        assert len(preds) > 0

    def test_predictions_requires_discretize(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.predictions

    def test_f1_score_timestamps_requires_discretize(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.f1_score_timestamps()

    def test_f1_score_annotations_requires_discretize(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.f1_score_annotations()

    def test_f1_score_predictions_requires_discretize(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.f1_score_predictions()

    @staticmethod
    def _make_annotated_predicted_discretized(
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> AnnotatedPredictedIndividual:
        """An annotated individual whose predictions disagree with its labels."""
        annotated = individual.with_annotations(
            annotations, category_config=category_config
        )
        y_proba = make_proba_with_argmax(
            [1, 2, 1, 1, 2], len(category_config.categories)
        )
        return annotated.with_predictions(
            y_proba, category_config=category_config
        ).discretize()

    def test_counts_by_predicted_category_differ_from_annotations(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted_discretized(
            individual, annotations, category_config
        )
        # Annotated: [1,2]="a" (2 samples), [3,5]="b" (3 samples). Predicted:
        # "a", "b", "a", "a", "b".
        assert ap.num_samples_by_category() == {"a": 2, "b": 3}
        assert ap.num_samples_by_predicted_category() == {"a": 3, "b": 2}
        assert ap.num_intervals_by_category() == {"a": 1, "b": 1}
        assert ap.num_intervals_by_predicted_category() == {"a": 2, "b": 2}

    def test_counts_by_predicted_category_use_the_prediction_config(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        """Each side counts and validates against its own category config."""
        annotated = individual.with_annotations(
            annotations, category_config=category_config
        )
        # A prediction config listing neither annotation foreground category.
        prediction_config = CategoryConfig(["bg", "chase"], "bg")
        ap = annotated.with_predictions(
            make_proba_with_argmax([1, 1, 1, 0, 0], 2),
            category_config=prediction_config,
        ).discretize()

        assert ap.num_samples_by_category() == {"a": 2, "b": 3}
        assert ap.num_samples_by_predicted_category() == {"bg": 2, "chase": 3}
        assert ap.num_intervals_by_predicted_category() == {"bg": 1, "chase": 1}
        with pytest.raises(ValueError, match="is no category"):
            _ = ap.num_samples_by_predicted_category(categories=["a"])
        with pytest.raises(ValueError, match="is no category"):
            _ = ap.num_intervals_by_predicted_category(categories=["a"])
        with pytest.raises(ValueError, match="is no category"):
            _ = ap.num_samples_by_category(categories=["chase"])
        with pytest.raises(ValueError, match="is no category"):
            _ = ap.num_intervals_by_category(categories=["chase"])

    def test_counts_by_predicted_category_select_categories(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted_discretized(
            individual, annotations, category_config
        )
        assert ap.num_samples_by_predicted_category(categories=["b"]) == {"b": 2}
        assert ap.num_intervals_by_predicted_category(categories=["b"]) == {"b": 2}
        with pytest.raises(ValueError, match="is no category"):
            _ = ap.num_samples_by_predicted_category(categories=["nonexistent"])

    def test_counts_by_predicted_category_require_discretize(
        self,
        individual: Individual,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(individual, annotations, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.num_samples_by_predicted_category()
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.num_intervals_by_predicted_category()
