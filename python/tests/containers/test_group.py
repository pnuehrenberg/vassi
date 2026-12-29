"""Tests for Group, AnnotatedGroup, PredictedGroup, AnnotatedPredictedGroup."""

from __future__ import annotations

import numpy as np
import pytest

from tests._columns import make_quantized_with_keypoints
from tests.containers.conftest import (
    make_proba_with_argmax,
    make_quantized,
    rows_by_category,
)
from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import ColumnBuffer
from vassi.containers import CategoryConfig
from vassi.containers.dyad import Dyad
from vassi.containers.group import (
    AnnotatedGroup,
    AnnotatedPredictedGroup,
    Group,
    PredictedGroup,
)
from vassi.containers.individual import Individual
from vassi.containers.protocols import ensure_valid_classifier
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView

_NO_GROUP = (
    r"^Group\.with_selection takes actor ids without a group, got {key}\."
    r" Pass the actor id alone$"
)


def _make_individual_group() -> Group:
    """Group of 2 individuals, 5 samples each.

    Actors have non-overlapping timestamp ranges so that group-level
    annotation tables (concatenated per-element) stay globally sorted,
    which is required by f1_score_annotations / f1_score_predictions.
    """
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        0: make_quantized([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0]),
        1: make_quantized([6.0, 7.0, 8.0, 9.0, 10.0], [50.0, 40.0, 30.0, 20.0, 10.0]),
    }
    return Group.from_trajectories(
        trajectories, actor_dtype=int, element_type="individual"
    )


def _make_categorical_actor_group() -> Group:
    """Group of 2 individuals whose actor ids are category labels."""
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        "alice": make_quantized(
            [1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0]
        ),
        "bob": make_quantized(
            [6.0, 7.0, 8.0, 9.0, 10.0], [50.0, 40.0, 30.0, 20.0, 10.0]
        ),
    }
    return Group.from_trajectories(
        trajectories,
        actor_dtype=CategoricalDType(["alice", "bob"]),
        element_type="individual",
    )


def _make_group_annotations() -> QuantizedIntervalTable:
    """Annotations for a 2-individual group (10 total samples).

    Each individual spans timestamps [1, 5]. Two intervals per individual.
    The table needs a "category" column (CategoricalDType) and an
    "actor" column (I64) to partition intervals to individuals.
    """
    # Actor 0 spans [1,5], actor 1 spans [6,10]
    categories = ["bg", "a", "b"]
    labels = ["a", "b", "b", "a"]
    cat_dtype = CategoricalDType(categories)
    codes = cat_dtype.encode_array(np.array(labels))
    buf = ColumnBuffer(cat_dtype, (len(labels),))
    buf.extend(codes)
    col = buf.into_column()
    table = QuantizedIntervalTable(
        np.array([1, 3, 6, 8], dtype=np.int64),
        np.array([2, 5, 7, 10], dtype=np.int64),
    )
    table = table.with_column("category", col)
    # Add the partition key column, the actor id (I64) matching IntDType
    table = table.with_column("actor", np.array([0, 0, 1, 1], dtype=np.int64))
    return table.sort(["actor"])


class TestGroup:
    def test_construction(self) -> None:
        group = _make_individual_group()
        assert isinstance(group, Group)

    def test_len(self) -> None:
        group = _make_individual_group()
        assert len(group) == 2

    def test_iteration(self) -> None:
        group = _make_individual_group()
        elements = list(group)
        assert len(elements) == 2
        for _key, element in elements:
            assert isinstance(element, Individual)

    def test_get(self) -> None:
        group = _make_individual_group()
        ind = group.get(0)
        assert isinstance(ind, Individual)

    def test_get_missing_raises(self) -> None:
        group = _make_individual_group()
        with pytest.raises(KeyError):
            _ = group.get(999)

    def test_num_samples(self) -> None:
        group = _make_individual_group()
        assert group.num_samples == 10

    def test_repr(self) -> None:
        group = _make_individual_group()
        assert "Group" in repr(group)

    def test_describe(self) -> None:
        group = _make_individual_group()
        desc = group.describe()
        assert isinstance(desc, list)

    def test_with_selection_keep(self) -> None:
        group = _make_individual_group()
        selected = group.with_selection([0])
        assert selected.actors == {0}

    def test_with_selection_discard(self) -> None:
        group = _make_individual_group()
        selected = group.with_selection([0], discard=True)
        # Discarding actor 0 leaves actor 1
        assert 0 not in selected.actors
        assert 1 in selected.actors

    def test_with_selection_actor_scope_i64(self) -> None:
        """An Actor selects the same rows as the bare id it wraps."""
        from vassi.containers.scoping.selection_scope import Actor

        group = _make_individual_group()
        assert group.with_selection([Actor(0)]).actors == {0}

    def test_with_selection_actor_scope_categorical(self) -> None:
        from vassi.containers.scoping.selection_scope import Actor

        group = _make_categorical_actor_group()
        assert group.with_selection([Actor("alice")]).actors == {"alice"}

    def test_with_selection_actor_scope_discards(self) -> None:
        from vassi.containers.scoping.selection_scope import Actor

        group = _make_individual_group()
        selected = group.with_selection([Actor(0)], discard=True)
        assert selected.actors == {1}

    def test_with_selection_mixes_actor_scope_and_bare_ids(self) -> None:
        from vassi.containers.scoping.selection_scope import Actor

        group = _make_individual_group()
        assert group.with_selection([Actor(0), 1]).actors == {0, 1}

    def test_with_selection_rejects_specific_actor(self) -> None:
        """SpecificActor names a group, which a group-level selection has not."""
        from vassi.containers.scoping.selection_scope import SpecificActor

        group = _make_individual_group()
        key = r"SpecificActor\(group=0, actor=0\)"
        with pytest.raises(TypeError, match=_NO_GROUP.format(key=key)):
            _ = group.with_selection([SpecificActor(0, 0)])  # pyright: ignore[reportArgumentType]

    def test_with_selection_rejects_a_group_qualified_pair(self) -> None:
        """A (group, actor) pair names a group the same way SpecificActor does."""
        group = _make_individual_group()
        with pytest.raises(TypeError, match=_NO_GROUP.format(key=r"\(0, 0\)")):
            _ = group.with_selection([(0, 0)])  # pyright: ignore[reportArgumentType]

    def test_with_selection_names_a_tuple_that_is_not_a_pair(self) -> None:
        """The refusal names the key as written, not the class it resembles."""
        group = _make_individual_group()
        with pytest.raises(TypeError, match=_NO_GROUP.format(key=r"\(0, 0, 1\)")):
            _ = group.with_selection([(0, 0, 1)])  # pyright: ignore[reportArgumentType]

    def test_with_selection_rejects_a_group_scope(self) -> None:
        """A selection Group names a group a Group container has not."""
        from vassi.containers.scoping.selection_scope import Group as GroupSelection

        group = _make_individual_group()
        with pytest.raises(TypeError, match=_NO_GROUP.format(key=r"Group\(.*\)")):
            _ = group.with_selection([GroupSelection({0: [0]})])  # pyright: ignore[reportArgumentType]

    def test_actors(self) -> None:
        group = _make_individual_group()
        assert group.actors == {0, 1}

    def test_sampler(self) -> None:
        from vassi.containers.sampling import Sampler

        group = _make_individual_group()
        sampler = group.sampler()
        assert isinstance(sampler, Sampler)

    def test_sampler_matches_constructor(self) -> None:
        from vassi.containers.sampling import Sampler

        group = _make_individual_group()
        via_method = group.sampler(random_state=42)
        via_constructor = Sampler(group, random_state=42)
        idx_m, s_m = via_method.subsample_indices(5)
        idx_c, s_c = via_constructor.subsample_indices(5)
        np.testing.assert_array_equal(idx_m, idx_c)
        np.testing.assert_array_equal(s_m.excluded, s_c.excluded)


class TestAnnotatedGroup:
    def test_with_annotations(self, category_config: CategoryConfig) -> None:
        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        assert isinstance(annotated, AnnotatedGroup)

    def test_with_annotations_integral_float_preserves_partition_keys(
        self, category_config: CategoryConfig
    ) -> None:
        # Dequantizing to float keeps the actor/category metadata columns; the
        # integral-float table must promote AND keep those columns so the group
        # can partition intervals to its individuals, matching the quantized path.
        group = _make_individual_group()
        quantized_annotations = _make_group_annotations()
        float_annotations = quantized_annotations.dequantize(1.0)
        assert isinstance(float_annotations, IntervalTable)
        assert not isinstance(float_annotations, QuantizedIntervalTable)

        annotated_from_float = group.with_annotations(
            float_annotations, category_config=category_config
        )
        assert isinstance(annotated_from_float, AnnotatedGroup)

        annotated_from_quantized = group.with_annotations(
            quantized_annotations, category_config=category_config
        )
        assert (
            annotated_from_float.num_samples_by_category()
            == annotated_from_quantized.num_samples_by_category()
        )

    def test_y_property(self, category_config: CategoryConfig) -> None:
        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        assert annotated.y.dtype == np.uint8
        assert annotated.y.shape == (group.num_samples,)

    def test_annotations_property(self, category_config: CategoryConfig) -> None:
        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        ann = annotated.annotations
        assert isinstance(ann, QuantizedIntervalTable)

    def test_category_config_property(self, category_config: CategoryConfig) -> None:
        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        assert annotated.category_config == category_config

    def test_num_samples_by_category(self, category_config: CategoryConfig) -> None:
        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        result = annotated.num_samples_by_category()
        # Actor 0: [1,2]="a"(2), [3,5]="b"(3); Actor 1: [6,7]="b"(2), [8,10]="a"(3)
        assert result == {"a": 5, "b": 5}
        assert sum(result.values()) == annotated.num_samples

    def test_num_samples_by_category_subselection(
        self, category_config: CategoryConfig
    ) -> None:
        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        # Select only "a"
        result = annotated.num_samples_by_category(categories=["a"])
        assert result == {"a": 5}
        # "bg" has zero intervals and is included with count 0
        result = annotated.num_samples_by_category(categories=["bg"])
        assert result == {"bg": 0}
        # Select both
        result = annotated.num_samples_by_category(categories=["a", "b"])
        assert result == {"a": 5, "b": 5}

    def test_num_samples_by_category_invalid_category(
        self, category_config: CategoryConfig
    ) -> None:
        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        with pytest.raises(ValueError, match="is no category"):
            _ = annotated.num_samples_by_category(categories=["nonexistent"])

    def test_num_intervals_by_category(self, category_config: CategoryConfig) -> None:
        annotated = _make_individual_group().with_annotations(
            _make_group_annotations(), category_config=category_config
        )
        # Actor 0 ends with "b" at timestamp 5, and actor 1 starts with it at 6.
        assert annotated.num_intervals_by_category() == {"a": 2, "b": 2}
        assert rows_by_category(annotated.annotations) == {"a": 2, "b": 2}
        assert annotated.num_intervals_by_category(categories=["bg", "b"]) == {
            "b": 2,
            "bg": 0,
        }

    def test_num_intervals_by_category_of_a_selection(
        self, category_config: CategoryConfig
    ) -> None:
        annotations = _make_group_annotations().select_indices(np.array([0, 2, 3]))
        annotated = _make_individual_group().with_annotations(
            annotations, category_config=category_config
        )
        selected = annotated.with_selection([0])
        assert selected.num_intervals_by_category() == {"a": 1, "bg": 1}
        assert rows_by_category(selected.annotations) == {"a": 1, "bg": 1}

    def test_sampler_on_annotated(self, category_config: CategoryConfig) -> None:
        from vassi.containers.sampling import Sampler

        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        sampler = annotated.sampler(random_state=42)
        assert isinstance(sampler, Sampler)

    def test_subsample_indices_by_categories(
        self, category_config: CategoryConfig
    ) -> None:
        from vassi.containers.sampling import Sampler

        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        sampler = Sampler(annotated, random_state=42)
        indices, subset_cfg, new_sampler = sampler.subsample_indices_by_categories(
            {"a": 2}, background="a"
        )
        assert len(indices) == 2
        assert isinstance(subset_cfg, CategoryConfig)
        assert set(subset_cfg.categories) == {"a"}
        assert subset_cfg.background == "a"
        assert isinstance(new_sampler, Sampler)

    def test_subsample_indices_by_categories_auto_background(
        self, category_config: CategoryConfig
    ) -> None:
        from vassi.containers.sampling import Sampler

        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        sampler = Sampler(annotated, random_state=42)
        # "bg" is in category_sizes, so auto-detection works
        # (bg has 0 intervals in test data, so only "a" indices are returned)
        indices, subset_cfg, _ = sampler.subsample_indices_by_categories(
            {"a": 2, "bg": 1}
        )
        assert subset_cfg.background == "bg"
        assert len(indices) == 2

    def test_predict(self, category_config: CategoryConfig) -> None:
        from sklearn.tree import DecisionTreeClassifier

        from vassi.containers.group import AnnotatedPredictedGroup
        from vassi.containers.sampling import KernelExtractor, Sampler
        from vassi.postural_features.expressions.temporal import Point

        # Build group with keypoint trajectories, with a distinct xy per category
        trajs: dict[int | str, QuantizedTrajectoryView] = {
            0: make_quantized_with_keypoints(
                [1.0, 2.0, 3.0, 4.0, 5.0],
                [(0.0, 0.0), (0.1, 0.0), (10.0, 10.0), (10.1, 10.0), (10.2, 10.0)],
            ),
            1: make_quantized_with_keypoints(
                [6.0, 7.0, 8.0, 9.0, 10.0],
                [(10.0, 10.0), (10.1, 10.0), (0.0, 0.0), (0.1, 0.0), (0.2, 0.0)],
            ),
        }
        group = Group.from_trajectories(
            trajs, actor_dtype=int, element_type="individual"
        )
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)

        # Build extractor
        kernel = Point("actor", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"keypoints": "actor"})

        # Sample and fit model
        sampler = Sampler(annotated, random_state=42)
        (X, y, train_cfg), _ = sampler.sample_by_categories(
            {"a": 1.0, "b": 1.0}, extractor, background="a"
        )
        model = DecisionTreeClassifier(random_state=42).fit(X, y)

        # category_config must match the model's output classes
        predicted = annotated.predict(
            ensure_valid_classifier(model), extractor, category_config=train_cfg
        )
        assert isinstance(predicted, AnnotatedPredictedGroup)
        assert predicted.y_proba.shape == (
            annotated.num_samples,
            len(train_cfg.categories),
        )
        assert predicted.y_proba.dtype == np.float64
        np.testing.assert_allclose(predicted.y_proba.sum(axis=1), 1.0)
        assert predicted.prediction_category_config == train_cfg


class TestPredictedGroup:
    @staticmethod
    def _make_predicted(category_config: CategoryConfig) -> PredictedGroup:
        group = _make_individual_group()
        n = group.num_samples
        n_cats = len(category_config.categories)
        rng = np.random.default_rng(42)
        y_proba = rng.random((n, n_cats))
        y_proba /= y_proba.sum(axis=1, keepdims=True)
        return group.with_predictions(y_proba, category_config=category_config)

    def test_with_predictions(self, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(category_config)
        assert isinstance(predicted, PredictedGroup)

    def test_smooth(self, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(category_config)
        smoothed = predicted.smooth(3, "mean")
        assert isinstance(smoothed, PredictedGroup)
        assert smoothed.y_proba.shape == predicted.y_proba.shape

    def test_discretize(self, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(category_config)
        discretized = predicted.discretize()
        assert discretized.y_pred is not None
        assert discretized.y_pred.dtype == np.uint8

    def test_discretize_rejects_a_non_finite_threshold(
        self, category_config: CategoryConfig
    ) -> None:
        """The container path validates thresholds like the element path.

        A group discretizes every element from one shared threshold map, so
        the check has to sit ahead of that loop rather than inside it.
        """
        predicted = self._make_predicted(category_config)
        with pytest.raises(ValueError, match="category label a"):
            _ = predicted.discretize({"a": float("nan")})

    def test_prediction_category_config(self, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(category_config)
        assert predicted.prediction_category_config == category_config

    def test_with_selection_preserves_predicted(
        self, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(category_config)
        selected = predicted.with_selection([0])
        assert isinstance(selected, PredictedGroup)
        assert selected.actors == {0}
        assert selected.y_proba.shape[0] == selected.num_samples

    def test_predictions_property(self, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(category_config)
        discretized = predicted.discretize()
        preds = discretized.predictions
        assert isinstance(preds, QuantizedIntervalTable)
        assert len(preds) > 0

    def test_predictions_requires_discretize(
        self, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = predicted.predictions

    @staticmethod
    def _make_discretized(category_config: CategoryConfig) -> PredictedGroup:
        """Predictions that discretize to ``a`` on 6 timestamps and ``b`` on 4."""
        group = _make_individual_group()
        y_proba = make_proba_with_argmax(
            [1] * 6 + [2] * 4, len(category_config.categories)
        )
        return group.with_predictions(
            y_proba, category_config=category_config
        ).discretize()

    def test_num_samples_by_predicted_category(
        self, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_discretized(category_config)
        result = predicted.num_samples_by_predicted_category()
        assert result == {"a": 6, "b": 4}
        assert sum(result.values()) == predicted.num_samples

    def test_num_intervals_by_predicted_category(
        self, category_config: CategoryConfig
    ) -> None:
        # The first element ends with the category with which the second one starts.
        y_proba = make_proba_with_argmax(
            [0, 2, 2, 1, 1] + [1, 0, 2, 1, 1], len(category_config.categories)
        )
        predicted = (
            _make_individual_group()
            .with_predictions(y_proba, category_config=category_config)
            .discretize()
        )
        result = predicted.num_intervals_by_predicted_category()
        assert result == rows_by_category(predicted.predictions)
        assert list(result.items()) == [("a", 3), ("b", 2), ("bg", 2)]
        assert not hasattr(predicted, "num_intervals_by_category")

    def test_counts_by_predicted_category_select_categories(
        self, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_discretized(category_config)
        assert predicted.num_samples_by_predicted_category(categories=["a"]) == {"a": 6}
        assert predicted.num_intervals_by_predicted_category(
            categories=["bg", "a"]
        ) == {
            "bg": 0,
            "a": 2,
        }
        # "bg" is predicted on no timestamp and still reports a count.
        assert predicted.num_samples_by_predicted_category(categories=["bg"]) == {
            "bg": 0
        }
        with pytest.raises(ValueError, match="is no category"):
            _ = predicted.num_samples_by_predicted_category(categories=["nonexistent"])

    def test_counts_by_predicted_category_require_discretize(
        self, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_predicted(category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = predicted.num_samples_by_predicted_category()
        with pytest.raises(ValueError, match="discretize"):
            _ = predicted.num_intervals_by_predicted_category()


class TestAnnotatedPredictedGroup:
    @staticmethod
    def _make_annotated_predicted(
        category_config: CategoryConfig,
    ) -> AnnotatedPredictedGroup:
        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        n = group.num_samples
        n_cats = len(category_config.categories)
        rng = np.random.default_rng(42)
        y_proba = rng.random((n, n_cats))
        y_proba /= y_proba.sum(axis=1, keepdims=True)
        return annotated.with_predictions(y_proba, category_config=category_config)

    def test_has_both_y_and_y_proba(self, category_config: CategoryConfig) -> None:
        ap = self._make_annotated_predicted(category_config)
        assert isinstance(ap, AnnotatedPredictedGroup)
        assert ap.y.dtype == np.uint8
        assert ap.y.shape == (ap.num_samples,)
        assert ap.y_proba.dtype == np.float64
        assert ap.y_proba.shape == (ap.num_samples, len(category_config.categories))

    def test_num_samples_by_category(self, category_config: CategoryConfig) -> None:
        ap = self._make_annotated_predicted(category_config)
        result = ap.num_samples_by_category()
        assert result == {"a": 5, "b": 5}
        assert sum(result.values()) == ap.num_samples

    def test_f1_score_timestamps(self, category_config: CategoryConfig) -> None:
        ap = self._make_annotated_predicted(category_config)
        discretized = ap.discretize()
        scores = discretized.f1_score_timestamps()
        assert scores.dtype == np.float64
        assert scores.shape[0] == len(category_config.categories)

    def test_f1_score_annotations(self, category_config: CategoryConfig) -> None:
        ap = self._make_annotated_predicted(category_config)
        discretized = ap.discretize()
        scores = discretized.f1_score_annotations()
        assert scores.dtype == np.float64

    def test_f1_score_predictions(self, category_config: CategoryConfig) -> None:
        ap = self._make_annotated_predicted(category_config)
        discretized = ap.discretize()
        scores = discretized.f1_score_predictions()
        assert scores.dtype == np.float64

    def test_f1_score_timestamps_filtered_by_name(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted(category_config)
        discretized = ap.discretize()
        full = discretized.f1_score_timestamps()
        filtered = discretized.f1_score_timestamps(categories=["a"])
        assert filtered.shape == (1,)
        assert filtered.dtype == np.float64
        assert filtered[0] == full[category_config.categories.index("a")]

    def test_f1_score_timestamps_foreground_macro(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted(category_config)
        discretized = ap.discretize()
        foreground = category_config.foreground
        filtered = discretized.f1_score_timestamps(categories=foreground)
        assert filtered.shape == (len(foreground),)
        assert filtered.dtype == np.float64

    def test_f1_score_order_matches_input(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted(category_config)
        discretized = ap.discretize()
        forward = discretized.f1_score_timestamps(categories=["a", "b"])
        reverse = discretized.f1_score_timestamps(categories=["b", "a"])
        np.testing.assert_array_equal(forward, reverse[::-1])

    def test_f1_score_unknown_category_raises(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted(category_config)
        discretized = ap.discretize()
        with pytest.raises(ValueError):
            _ = discretized.f1_score_timestamps(categories=["missing"])

    def test_f1_score_empty_categories(self, category_config: CategoryConfig) -> None:
        ap = self._make_annotated_predicted(category_config)
        discretized = ap.discretize()
        out = discretized.f1_score_timestamps(categories=[])
        assert out.shape == (0,)

    def test_f1_score_annotations_filtered(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted(category_config)
        discretized = ap.discretize()
        filtered = discretized.f1_score_annotations(categories=["a"])
        assert filtered.shape == (1,)

    def test_f1_score_predictions_filtered(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted(category_config)
        discretized = ap.discretize()
        filtered = discretized.f1_score_predictions(categories=["a"])
        assert filtered.shape == (1,)

    def test_predictions_property(self, category_config: CategoryConfig) -> None:
        ap = self._make_annotated_predicted(category_config)
        discretized = ap.discretize()
        preds = discretized.predictions
        assert isinstance(preds, QuantizedIntervalTable)
        assert len(preds) > 0

    def test_predictions_requires_discretize(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted(category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.predictions

    def test_f1_score_timestamps_requires_discretize(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted(category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.f1_score_timestamps()

    def test_f1_score_annotations_requires_discretize(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted(category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.f1_score_annotations()

    def test_f1_score_predictions_requires_discretize(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted(category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.f1_score_predictions()

    @staticmethod
    def _make_annotated_predicted_discretized(
        category_config: CategoryConfig,
    ) -> AnnotatedPredictedGroup:
        """An annotated group whose predictions disagree with its labels."""
        group = _make_individual_group()
        annotations = _make_group_annotations()
        annotated = group.with_annotations(annotations, category_config=category_config)
        y_proba = make_proba_with_argmax(
            [1] * 6 + [2] * 4, len(category_config.categories)
        )
        return annotated.with_predictions(
            y_proba, category_config=category_config
        ).discretize()

    def test_counts_by_predicted_category_differ_from_annotations(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted_discretized(category_config)
        # Annotated: 5 samples of "a" and 5 of "b" across the two elements.
        # Predicted: "a" on the first 6 timestamps, "b" on the last 4.
        assert ap.num_samples_by_category() == {"a": 5, "b": 5}
        assert ap.num_samples_by_predicted_category() == {"a": 6, "b": 4}
        assert ap.num_intervals_by_category() == {"a": 2, "b": 2}
        assert ap.num_intervals_by_predicted_category() == {"a": 2, "b": 1}

    def test_counts_by_predicted_category_select_categories(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted_discretized(category_config)
        assert ap.num_samples_by_predicted_category(categories=["b"]) == {"b": 4}
        assert ap.num_intervals_by_predicted_category(categories=["b"]) == {"b": 1}
        with pytest.raises(ValueError, match="is no category"):
            _ = ap.num_samples_by_predicted_category(categories=["nonexistent"])

    def test_counts_by_predicted_category_require_discretize(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted(category_config)
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.num_samples_by_predicted_category()
        with pytest.raises(ValueError, match="discretize"):
            _ = ap.num_intervals_by_predicted_category()


def _make_dyad_group() -> Group:
    """Group of dyads from 2 actors (2 directed pairs)."""
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        0: make_quantized([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0]),
        1: make_quantized([1.0, 2.0, 3.0, 4.0, 5.0], [50.0, 40.0, 30.0, 20.0, 10.0]),
    }
    return Group.from_trajectories(trajectories, actor_dtype=int, element_type="dyad")


class TestGroupIndividuals:
    def test_individuals_individual_container_equals_actors(self) -> None:
        group = _make_individual_group()
        assert group.individuals == group.actors

    def test_individuals_individual_container_is_set(self) -> None:
        group = _make_individual_group()
        result = group.individuals
        assert isinstance(result, set)
        assert result == {0, 1}

    def test_individuals_dyad_container_equals_actors(self) -> None:
        # Both actors of _make_dyad_group appear as actor AND recipient.
        group = _make_dyad_group()
        assert group.individuals == group.actors
        assert group.individuals == {0, 1}

    def test_individuals_dyad_container_includes_recipient_only(self) -> None:
        # Build a 3-actor dyad group (produces all 6 directed dyads), then use
        # with_selection([0]) to keep only the dyads where actor 0 is focal:
        # (0, 1) and (0, 2). Actors 1 and 2 become recipient-only individuals.
        trajectories: dict[int | str, QuantizedTrajectoryView] = {
            0: make_quantized([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]),
            1: make_quantized([1.0, 2.0, 3.0], [40.0, 50.0, 60.0]),
            2: make_quantized([1.0, 2.0, 3.0], [70.0, 80.0, 90.0]),
        }
        group = Group.from_trajectories(
            trajectories, actor_dtype=int, element_type="dyad"
        )
        # Select only actor 0 as focal, which retains dyads (0→1) and (0→2).
        # Individuals 1 and 2 now appear only as recipients.
        focal_only = group.with_selection([0])
        assert focal_only.actors == {0}
        assert focal_only.individuals == {0, 1, 2}
        # individuals() is strictly larger than actors()
        assert focal_only.individuals > focal_only.actors


class TestDyadGroup:
    def test_construction(self) -> None:
        group = _make_dyad_group()
        assert isinstance(group, Group)
        # 2 actors -> 2 directed pairs: (0,1) and (1,0)
        assert len(group) == 2

    def test_iteration_yields_dyads(self) -> None:
        group = _make_dyad_group()
        for _key, element in group:
            assert isinstance(element, Dyad)
