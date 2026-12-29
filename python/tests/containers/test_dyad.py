"""Tests for Dyad, AnnotatedDyad, PredictedDyad, AnnotatedPredictedDyad."""

from __future__ import annotations

import numpy as np
import pytest

from tests.containers.conftest import (
    make_categorical_annotations,
    make_proba_with_argmax,
    rows_by_category,
)
from vassi.containers import CategoryConfig
from vassi.containers.dyad import (
    AnnotatedDyad,
    AnnotatedPredictedDyad,
    Dyad,
    PredictedDyad,
)
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView


class TestDyad:
    def test_construction(self, dyad: Dyad) -> None:
        assert isinstance(dyad, Dyad)

    def test_num_samples(self, dyad: Dyad) -> None:
        assert dyad.num_samples == 5

    def test_trajectory_property(self, dyad: Dyad) -> None:
        assert isinstance(dyad.trajectory, QuantizedTrajectoryView)

    def test_trajectory_other_property(self, dyad: Dyad) -> None:
        assert isinstance(dyad.trajectory_other, QuantizedTrajectoryView)

    def test_repr(self, dyad: Dyad) -> None:
        assert "Dyad" in repr(dyad)

    def test_describe(self, dyad: Dyad) -> None:
        desc = dyad.describe()
        assert isinstance(desc, list)


class TestAnnotatedDyad:
    def test_with_annotations(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = dyad.with_annotations(annotations, category_config=category_config)
        assert isinstance(annotated, AnnotatedDyad)

    def test_y_property(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = dyad.with_annotations(annotations, category_config=category_config)
        assert annotated.y.dtype == np.uint8
        assert annotated.y.shape == (dyad.num_samples,)

    def test_category_config_property(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = dyad.with_annotations(annotations, category_config=category_config)
        assert annotated.category_config == category_config

    def test_annotations_property(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = dyad.with_annotations(annotations, category_config=category_config)
        ann = annotated.annotations
        assert isinstance(ann, QuantizedIntervalTable)

    def test_num_samples_by_category(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = dyad.with_annotations(annotations, category_config=category_config)
        result = annotated.num_samples_by_category()
        # Annotations: [1,2]="a" (2 samples), [3,5]="b" (3 samples)
        assert result == {"a": 2, "b": 3}
        assert sum(result.values()) == annotated.num_samples

    def test_num_intervals_by_category(
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        # The first two intervals are adjacent. Timestamps 3 and 5 are background.
        table = make_categorical_annotations(
            [1, 2, 4], [1, 2, 4], ["a", "a", "b"], category_config.categories
        )
        annotated = dyad.with_annotations(table, category_config=category_config)
        result = annotated.num_intervals_by_category()
        assert result == rows_by_category(annotated.annotations)
        assert list(result.items()) == [("a", 1), ("b", 1), ("bg", 2)]

    def test_num_intervals_by_category_selects_categories(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        annotated = dyad.with_annotations(annotations, category_config=category_config)
        result = annotated.num_intervals_by_category(categories=["bg", "a"])
        assert list(result.items()) == [("a", 1), ("bg", 0)]

    def test_original_unchanged(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        _ = dyad.with_annotations(annotations, category_config=category_config)
        assert isinstance(dyad, Dyad)
        assert not isinstance(dyad, AnnotatedDyad)


class TestPredictedDyad:
    @staticmethod
    def _make_predicted(
        dyad: Dyad,
        category_config: CategoryConfig,
    ) -> PredictedDyad:
        n = dyad.num_samples
        n_cats = len(category_config.categories)
        rng = np.random.default_rng(42)
        y_proba = rng.random((n, n_cats))
        y_proba /= y_proba.sum(axis=1, keepdims=True)
        return dyad.with_predictions(y_proba, category_config=category_config)

    def test_with_predictions(
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(dyad, category_config)
        assert isinstance(predicted, PredictedDyad)

    def test_y_proba_property(
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(dyad, category_config)
        assert predicted.y_proba.shape == (5, 3)
        assert predicted.y_proba.dtype == np.float64

    def test_y_pred_none_before_discretize(
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(dyad, category_config)
        assert predicted.y_pred is None

    def test_smooth_mean(self, dyad: Dyad, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(dyad, category_config)
        smoothed = predicted.smooth(3, "mean")
        assert isinstance(smoothed, PredictedDyad)
        assert smoothed.y_proba.shape == predicted.y_proba.shape

    def test_smooth_quantile(self, dyad: Dyad, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(dyad, category_config)
        smoothed = predicted.smooth(3, ("quantile", 0.5))
        assert isinstance(smoothed, PredictedDyad)
        assert smoothed.y_proba.shape == predicted.y_proba.shape

    def test_discretize(self, dyad: Dyad, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(dyad, category_config)
        discretized = predicted.discretize()
        assert isinstance(discretized, PredictedDyad)
        assert discretized.y_pred is not None
        assert discretized.y_pred.dtype == np.uint8
        assert discretized.y_pred.shape == (5,)

    def test_prediction_category_config(
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(dyad, category_config)
        assert predicted.prediction_category_config == category_config

    def test_discretize_with_thresholds(
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(dyad, category_config)
        thresholds = {"a": 0.3, "b": 0.3}
        discretized = predicted.discretize(thresholds)
        assert discretized.y_pred is not None

    def test_predictions_property(
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(dyad, category_config)
        discretized = predicted.discretize()
        preds = discretized.predictions
        assert isinstance(preds, QuantizedIntervalTable)
        assert len(preds) > 0

    def test_predictions_requires_discretize(
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(dyad, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = predicted.predictions

    @staticmethod
    def _make_discretized(
        dyad: Dyad,
        category_config: CategoryConfig,
    ) -> PredictedDyad:
        """Predictions that discretize to ``a`` on samples 0-2 and ``b`` on 3-4."""
        y_proba = make_proba_with_argmax(
            [1, 1, 1, 2, 2], len(category_config.categories)
        )
        return dyad.with_predictions(
            y_proba, category_config=category_config
        ).discretize()

    def test_num_samples_by_predicted_category(
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_discretized(dyad, category_config)
        result = predicted.num_samples_by_predicted_category()
        assert result == {"a": 3, "b": 2}
        assert sum(result.values()) == predicted.num_samples

    def test_num_intervals_by_predicted_category(
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        y_proba = make_proba_with_argmax(
            [2, 1, 1, 0, 2], len(category_config.categories)
        )
        predicted = dyad.with_predictions(
            y_proba, category_config=category_config
        ).discretize()
        result = predicted.num_intervals_by_predicted_category()
        assert result == rows_by_category(predicted.predictions)
        assert list(result.items()) == [("a", 1), ("b", 2), ("bg", 1)]
        assert not hasattr(predicted, "num_intervals_by_category")

    def test_counts_by_predicted_category_select_categories(
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_discretized(dyad, category_config)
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
        self, dyad: Dyad, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(dyad, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = predicted.num_samples_by_predicted_category()
        with pytest.raises(ValueError, match="discretize"):
            _ = predicted.num_intervals_by_predicted_category()


class TestAnnotatedPredictedDyad:
    @staticmethod
    def _make_annotated_predicted(
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> AnnotatedPredictedDyad:
        annotated = dyad.with_annotations(annotations, category_config=category_config)
        n = dyad.num_samples
        n_cats = len(category_config.categories)
        rng = np.random.default_rng(42)
        y_proba = rng.random((n, n_cats))
        y_proba /= y_proba.sum(axis=1, keepdims=True)
        return annotated.with_predictions(y_proba, category_config=category_config)

    def test_has_both_y_and_y_proba(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        assert isinstance(ap, AnnotatedPredictedDyad)
        assert ap.y.dtype == np.uint8
        assert ap.y.shape == (dyad.num_samples,)
        assert ap.y_proba.dtype == np.float64
        assert ap.y_proba.shape == (dyad.num_samples, len(category_config.categories))

    def test_smooth_returns_annotated_predicted(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        smoothed = ap.smooth(3, "mean")
        assert isinstance(smoothed, AnnotatedPredictedDyad)
        assert smoothed.y_proba.shape == ap.y_proba.shape

    def test_f1_score_timestamps(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        discretized = ap.discretize()
        scores = discretized.f1_score_timestamps()
        assert scores.dtype == np.float64
        assert scores.shape[0] == len(category_config.categories)

    def test_f1_score_annotations(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        discretized = ap.discretize()
        scores = discretized.f1_score_annotations()
        assert scores.dtype == np.float64

    def test_f1_score_predictions(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        discretized = ap.discretize()
        scores = discretized.f1_score_predictions()
        assert scores.dtype == np.float64

    def test_f1_score_timestamps_filtered_by_name(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        discretized = ap.discretize()
        full = discretized.f1_score_timestamps()
        filtered = discretized.f1_score_timestamps(categories=["a"])
        assert filtered.shape == (1,)
        assert filtered.dtype == np.float64
        assert filtered[0] == full[category_config.categories.index("a")]

    def test_f1_score_timestamps_foreground_macro(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        discretized = ap.discretize()
        foreground = category_config.foreground
        filtered = discretized.f1_score_timestamps(categories=foreground)
        assert filtered.shape == (len(foreground),)
        assert filtered.dtype == np.float64

    def test_f1_score_order_matches_input(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        discretized = ap.discretize()
        forward = discretized.f1_score_timestamps(categories=["a", "b"])
        reverse = discretized.f1_score_timestamps(categories=["b", "a"])
        np.testing.assert_array_equal(forward, reverse[::-1])

    def test_f1_score_unknown_category_raises(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        discretized = ap.discretize()
        with pytest.raises(ValueError):
            _ = discretized.f1_score_timestamps(categories=["missing"])

    def test_f1_score_empty_categories(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        discretized = ap.discretize()
        out = discretized.f1_score_timestamps(categories=[])
        assert out.shape == (0,)

    def test_f1_score_annotations_filtered(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        discretized = ap.discretize()
        filtered = discretized.f1_score_annotations(categories=["a"])
        assert filtered.shape == (1,)

    def test_f1_score_predictions_filtered(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        discretized = ap.discretize()
        filtered = discretized.f1_score_predictions(categories=["a"])
        assert filtered.shape == (1,)

    def test_num_samples_by_category(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        result = ap.num_samples_by_category()
        assert result == {"a": 2, "b": 3}
        assert sum(result.values()) == ap.num_samples

    def test_smooth_does_not_mutate_original(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        original_proba = ap.y_proba.copy()
        _ = ap.smooth(3, "mean")
        np.testing.assert_array_equal(ap.y_proba, original_proba)

    def test_predictions_property(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        discretized = ap.discretize()
        preds = discretized.predictions
        assert isinstance(preds, QuantizedIntervalTable)
        assert len(preds) > 0

    def test_predictions_requires_discretize(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.predictions

    def test_f1_score_timestamps_requires_discretize(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.f1_score_timestamps()

    def test_f1_score_annotations_requires_discretize(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.f1_score_annotations()

    def test_f1_score_predictions_requires_discretize(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.f1_score_predictions()

    @staticmethod
    def _make_annotated_predicted_discretized(
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> AnnotatedPredictedDyad:
        """An annotated dyad whose predictions disagree with its labels."""
        annotated = dyad.with_annotations(annotations, category_config=category_config)
        y_proba = make_proba_with_argmax(
            [1, 2, 1, 1, 2], len(category_config.categories)
        )
        return annotated.with_predictions(
            y_proba, category_config=category_config
        ).discretize()

    def test_counts_by_predicted_category_differ_from_annotations(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted_discretized(
            dyad, annotations, category_config
        )
        # Annotated: [1,2]="a" (2 samples), [3,5]="b" (3 samples). Predicted:
        # "a", "b", "a", "a", "b".
        assert ap.num_samples_by_category() == {"a": 2, "b": 3}
        assert ap.num_samples_by_predicted_category() == {"a": 3, "b": 2}
        assert ap.num_intervals_by_category() == {"a": 1, "b": 1}
        assert ap.num_intervals_by_predicted_category() == {"a": 2, "b": 2}

    def test_counts_by_predicted_category_select_categories(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted_discretized(
            dyad, annotations, category_config
        )
        assert ap.num_samples_by_predicted_category(categories=["b"]) == {"b": 2}
        assert ap.num_intervals_by_predicted_category(categories=["b"]) == {"b": 2}
        with pytest.raises(ValueError, match="is no category"):
            _ = ap.num_samples_by_predicted_category(categories=["nonexistent"])

    def test_counts_by_predicted_category_require_discretize(
        self,
        dyad: Dyad,
        annotations: QuantizedIntervalTable,
        category_config: CategoryConfig,
    ) -> None:
        ap = self._make_annotated_predicted(dyad, annotations, category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.num_samples_by_predicted_category()
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.num_intervals_by_predicted_category()
