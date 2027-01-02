"""Tests for Dataset, AnnotatedDataset, PredictedDataset, AnnotatedPredictedDataset."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pytest

from tests.containers.conftest import (
    make_annotated_two_group_keypoint_dataset,
    make_proba_with_argmax,
    make_quantized,
    make_track_dataset,
    make_two_group_annotations,
    make_two_group_annotations_with_scarce_b,
    rows_by_category,
)
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import CategoryConfig
from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
    PredictedDataset,
)
from vassi.containers.group import Group
from vassi.containers.protocols import SamplingFn, ensure_valid_classifier
from vassi.containers.sampling import KernelExtractor
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView


def _make_dataset() -> Dataset:
    """Dataset with 2 groups, each with 2 individuals, 5 samples each.

    Group 0: actors 0, 1 with disjoint timestamp ranges.
    Group 1: actors 2, 3 with disjoint timestamp ranges offset further.
    Total: 20 samples.
    """
    trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {
        0: {
            0: make_quantized(
                [1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0]
            ),
            1: make_quantized(
                [6.0, 7.0, 8.0, 9.0, 10.0], [50.0, 40.0, 30.0, 20.0, 10.0]
            ),
        },
        1: {
            2: make_quantized(
                [11.0, 12.0, 13.0, 14.0, 15.0], [10.0, 20.0, 30.0, 40.0, 50.0]
            ),
            3: make_quantized(
                [16.0, 17.0, 18.0, 19.0, 20.0], [50.0, 40.0, 30.0, 20.0, 10.0]
            ),
        },
    }
    return Dataset.from_trajectories(
        trajectories, group_dtype=int, actor_dtype=int, element_type="individual"
    )


class TestDataset:
    def test_construction(self) -> None:
        dataset = _make_dataset()
        assert isinstance(dataset, Dataset)

    def test_len(self) -> None:
        dataset = _make_dataset()
        assert len(dataset) == 2

    def test_iteration(self) -> None:
        dataset = _make_dataset()
        elements = list(dataset)
        assert len(elements) == 2
        for _key, group in elements:
            assert isinstance(group, Group)

    def test_get(self) -> None:
        dataset = _make_dataset()
        group = dataset.get(0)
        assert isinstance(group, Group)

    def test_get_missing_raises(self) -> None:
        dataset = _make_dataset()
        with pytest.raises(KeyError):
            _ = dataset.get(999)

    def test_num_samples(self) -> None:
        dataset = _make_dataset()
        assert dataset.num_samples == 20

    def test_repr(self) -> None:
        dataset = _make_dataset()
        assert "Dataset" in repr(dataset)

    def test_describe(self) -> None:
        dataset = _make_dataset()
        desc = dataset.describe()
        assert isinstance(desc, list)

    def test_split_by_fraction(self) -> None:
        dataset = _make_dataset()
        train, test = dataset.split(0.5, random_state=42)
        assert isinstance(train, Dataset)
        assert isinstance(test, Dataset)
        # Split is at actor level; both halves may still contain all groups
        assert train.num_samples + test.num_samples == dataset.num_samples

    def test_split_by_count(self) -> None:
        dataset = _make_dataset()
        train, test = dataset.split(1, random_state=42)
        assert isinstance(train, Dataset)
        assert isinstance(test, Dataset)
        assert train.num_samples + test.num_samples == dataset.num_samples

    @pytest.mark.parametrize("size", [0, 99, 1.0, 0.001])
    def test_split_shows_a_size_that_it_refuses(self, size: float) -> None:
        with pytest.raises(ValueError, match=rf"^the (size|fraction) {size} "):
            _ = _make_dataset().split(size, random_state=42)

    def test_k_fold(self) -> None:
        dataset = _make_dataset()
        folds = dataset.k_fold(2, random_state=42)
        assert len(folds) == 2
        all_actors = dataset.actors
        for train, val in folds:
            assert isinstance(train, Dataset)
            assert isinstance(val, Dataset)
            # Train + val cover all samples
            assert train.num_samples + val.num_samples == dataset.num_samples
            # No actor appears in both train and val
            assert train.actors.isdisjoint(val.actors)
            # Together they cover all actors
            assert train.actors | val.actors == all_actors

    def test_with_selection(self) -> None:
        dataset = _make_dataset()
        selected = dataset.with_selection([(0, 0)])
        assert (0, 0) in selected.actors
        assert (0, 1) not in selected.actors

    def test_actors(self) -> None:
        dataset = _make_dataset()
        actor_set = dataset.actors
        # 4 actors across 2 groups: (group, actor) tuples
        assert len(actor_set) == 4

    def test_individuals_individual_container_equals_actors(self) -> None:
        dataset = _make_dataset()
        assert dataset.individuals == dataset.actors

    def test_individuals_returns_set_of_tuples(self) -> None:
        dataset = _make_dataset()
        result = dataset.individuals
        assert isinstance(result, set)
        for item in result:
            assert isinstance(item, tuple)
            assert len(item) == 2

    def test_individuals_individual_container_has_correct_contents(self) -> None:
        dataset = _make_dataset()
        result = dataset.individuals
        # Group 0: actors 0, 1. Group 1: actors 2, 3
        assert (0, 0) in result
        assert (0, 1) in result
        assert (1, 2) in result
        assert (1, 3) in result
        assert len(result) == 4

    def test_with_selection_actor_scope(self) -> None:
        from vassi.containers.scoping.selection_scope import Actor

        dataset = _make_dataset()
        selected = dataset.with_selection([Actor(0)])
        # Actor 0 exists in group 0. All (group, 0) pairs are kept
        assert all(actor_id == 0 for _, actor_id in selected.actors)

    def test_with_selection_specific_actor(self) -> None:
        from vassi.containers.scoping.selection_scope import SpecificActor

        dataset = _make_dataset()
        selected = dataset.with_selection([SpecificActor(0, 0)])
        assert (0, 0) in selected.actors

    def test_with_selection_bare_tuple(self) -> None:
        dataset = _make_dataset()
        selected = dataset.with_selection([(0, 1)])
        assert (0, 1) in selected.actors
        assert (0, 0) not in selected.actors

    def test_with_selection_bare_int(self) -> None:
        dataset = _make_dataset()
        selected = dataset.with_selection([0])
        assert all(actor_id == 0 for _, actor_id in selected.actors)

    def test_with_selection_mixed_bare_and_scope(self) -> None:
        from vassi.containers.scoping.selection_scope import SpecificActor

        dataset = _make_dataset()
        selected = dataset.with_selection([0, SpecificActor(1, 3)])
        actors = selected.actors
        # Actor 0 across all groups + specific (1, 3)
        assert len(actors) > 0

    @pytest.mark.parametrize(
        ("discard", "expected"),
        [(True, [(1, 0), (1, 2), (2, 0), (2, 1)]), (False, [(0, 1), (0, 2)])],
    )
    def test_with_selection_matches_the_actor_of_a_dyad(
        self, discard: bool, expected: list[tuple[int, int]]
    ) -> None:
        dataset = make_track_dataset(
            [(0, actor, [0.0, 1.0, 2.0]) for actor in range(3)], "dyad"
        )
        for group in (
            dataset.with_selection([0], discard=discard).get(0),
            dataset.get(0).with_selection([0], discard=discard),
        ):
            assert [key for key, _ in group] == expected

    def test_with_selection_group_scope_names_actors_of_one_group(self) -> None:
        from vassi.containers.scoping.selection_scope import Group, SpecificActor

        dataset = _make_dataset()
        by_group = dataset.with_selection([Group({0: [0]})])
        specific = dataset.with_selection([SpecificActor(0, 0)])
        assert by_group.actors == specific.actors

    def test_with_selection_group_scope_takes_an_actor_value(self) -> None:
        from vassi.containers.scoping.selection_scope import Actor, Group

        dataset = _make_dataset()
        wrapped = dataset.with_selection([Group({0: Actor(0)})])
        bare = dataset.with_selection([Group({0: [0]})])
        assert wrapped.actors == bare.actors

    def test_with_selection_group_scope_names_several_actors_of_one_group(
        self,
    ) -> None:
        from vassi.containers.scoping.selection_scope import Group, SpecificActor

        dataset = _make_dataset()
        by_group = dataset.with_selection([Group({0: [0, 1]})])
        specific = dataset.with_selection([SpecificActor(0, 0), SpecificActor(0, 1)])
        assert by_group.actors == specific.actors

    @pytest.mark.parametrize("one_shot", [iter, lambda ids: (i for i in ids)])
    def test_with_selection_reuses_a_group_scope_built_from_a_generator(
        self, one_shot: Callable[[list[int]], Iterable[int]]
    ) -> None:
        from vassi.containers.scoping.selection_scope import Group

        dataset = _make_dataset()
        expected = dataset.with_selection([Group({0: [0, 1], 1: [2]})]).actors
        scope = Group({0: one_shot([0, 1]), 1: [2]})
        assert dataset.with_selection([scope]).actors == expected
        assert dataset.with_selection([scope]).actors == expected

    def test_with_selection_group_scope_keeps_the_ids_it_was_built_with(self) -> None:
        from vassi.containers.scoping.selection_scope import Group

        dataset = _make_dataset()
        ids = [0]
        scope = Group({0: ids})
        ids.append(1)
        assert dataset.with_selection([scope]).actors == {(0, 0)}

    @pytest.mark.parametrize("value", [3.5, True, None, [0, 3.5], [True]])
    def test_with_selection_resolves_the_ids_of_a_group_scope(
        self, value: object
    ) -> None:
        from vassi.containers.scoping.selection_scope import Group

        scope = Group({0: value})  # pyright: ignore[reportArgumentType]
        with pytest.raises(TypeError):
            _ = _make_dataset().with_selection([scope])

    def test_with_selection_group_scope_unions_with_a_bare_id(self) -> None:
        from vassi.containers.scoping.selection_scope import Group

        dataset = _make_dataset()
        selected = dataset.with_selection([Group({0: [0]}), 1])
        assert (0, 0) in selected.actors
        assert all(actor == 0 or actor == 1 for _, actor in selected.actors)

    def test_with_selection_rejects_a_group_inside_a_group(self) -> None:
        from vassi.containers.scoping.selection_scope import Group

        with pytest.raises(TypeError) as raised:
            _ = Group({0: Group({1: [0]})})  # pyright: ignore[reportArgumentType]

        assert str(raised.value) == (
            "selection_scope.Group nests one level: a value is an actor id, an"
            " Actor, or an iterable of either."
        )

    @pytest.mark.parametrize("mapping", [{0: []}, {0: [], 1: ()}])
    def test_a_group_scope_without_an_actor_is_refused(
        self, mapping: dict[int | str, Iterable[int]]
    ) -> None:
        from vassi.containers.scoping.selection_scope import Group

        with pytest.raises(ValueError, match="does not name an actor, got {0: "):
            _ = Group(mapping)

    def test_a_group_scope_can_leave_a_group_without_an_actor(self) -> None:
        from vassi.containers.scoping.selection_scope import Group

        selected = _make_dataset().with_selection([Group({0: [], 1: [2]})])
        assert selected.actors == {(1, 2)}

    def test_with_selection_rejects_a_bool_as_an_actor_id(self) -> None:
        dataset = _make_dataset()
        with pytest.raises(TypeError, match="True is no actor id"):
            _ = dataset.with_selection([True])

    def test_with_selection_discard(self) -> None:
        dataset = _make_dataset()
        all_actors = dataset.actors
        selected = dataset.with_selection([(0, 0)], discard=True)
        remaining = selected.actors
        assert (0, 0) not in remaining
        assert len(remaining) == len(all_actors) - 1


class TestDatasetCategoricalDtypes:
    """Tests with different CategoricalDType for group and actor dtypes.

    This catches bugs where group_dtype and actor_dtype are confused,
    which integer-only tests miss since int IDs parse identically.
    """

    @staticmethod
    def _make_categorical_dataset() -> Dataset:
        group_dtype = CategoricalDType(["group_a", "group_b"])
        actor_dtype = CategoricalDType(["alice", "bob", "carol"])
        trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {
            "group_a": {
                "alice": make_quantized(
                    [1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0]
                ),
                "bob": make_quantized(
                    [1.0, 2.0, 3.0, 4.0, 5.0], [50.0, 40.0, 30.0, 20.0, 10.0]
                ),
            },
            "group_b": {
                "carol": make_quantized(
                    [6.0, 7.0, 8.0, 9.0, 10.0], [15.0, 25.0, 35.0, 45.0, 55.0]
                ),
            },
        }
        return Dataset.from_trajectories(
            trajectories,
            group_dtype=group_dtype,
            actor_dtype=actor_dtype,
            element_type="individual",
        )

    def test_construction(self) -> None:
        ds = self._make_categorical_dataset()
        assert len(ds) == 2
        assert ds.num_samples == 15

    def test_with_selection_actor_string(self) -> None:
        ds = self._make_categorical_dataset()
        selected = ds.with_selection(["alice"])
        assert all(actor == "alice" for _, actor in selected.actors)

    def test_with_selection_actor_scope(self) -> None:
        from vassi.containers.scoping.selection_scope import Actor

        ds = self._make_categorical_dataset()
        selected = ds.with_selection([Actor("bob")])
        assert all(actor == "bob" for _, actor in selected.actors)

    def test_with_selection_refuses_a_single_string(self) -> None:
        ds = self._make_categorical_dataset()
        message = r"^actors must be .* string 'bob'\. Pass a list: \['bob'\]$"
        with pytest.raises(TypeError, match=message):
            _ = ds.with_selection("bob")
        with pytest.raises(TypeError, match=message):
            _ = ds.get("group_a").with_selection("bob")

    def test_with_selection_specific_actor(self) -> None:
        from vassi.containers.scoping.selection_scope import SpecificActor

        ds = self._make_categorical_dataset()
        selected = ds.with_selection([SpecificActor("group_a", "alice")])
        assert ("group_a", "alice") in selected.actors
        assert ("group_a", "bob") not in selected.actors

    def test_with_selection_group_scope_reads_a_str_value_whole(self) -> None:
        from vassi.containers.scoping.selection_scope import Group

        ds = self._make_categorical_dataset()
        selected = ds.with_selection([Group({"group_a": "alice"})])
        assert selected.actors == {("group_a", "alice")}

    def test_with_selection_tuple(self) -> None:
        ds = self._make_categorical_dataset()
        selected = ds.with_selection([("group_b", "carol")])
        assert ("group_b", "carol") in selected.actors
        assert len(selected.actors) == 1

    def test_with_selection_discard(self) -> None:
        ds = self._make_categorical_dataset()
        selected = ds.with_selection(["alice"], discard=True)
        assert all(actor != "alice" for _, actor in selected.actors)

    def test_with_selection_mixed(self) -> None:
        from vassi.containers.scoping.selection_scope import SpecificActor

        ds = self._make_categorical_dataset()
        selected = ds.with_selection(["alice", SpecificActor("group_b", "carol")])
        actors = selected.actors
        assert ("group_a", "alice") in actors
        assert ("group_b", "carol") in actors

    def test_sampler(self) -> None:
        from vassi.containers.sampling import Sampler

        dataset = _make_dataset()
        sampler = dataset.sampler()
        assert isinstance(sampler, Sampler)

    def test_sampler_matches_constructor(self) -> None:
        from vassi.containers.sampling import Sampler

        dataset = _make_dataset()
        via_method = dataset.sampler(random_state=42)
        via_constructor = Sampler(dataset, random_state=42)
        idx_m, s_m = via_method.subsample_indices(10)
        idx_c, s_c = via_constructor.subsample_indices(10)
        np.testing.assert_array_equal(idx_m, idx_c)
        np.testing.assert_array_equal(s_m.excluded, s_c.excluded)


class TestAnnotatedDataset:
    def test_with_annotations(self, category_config: CategoryConfig) -> None:
        dataset = _make_dataset()
        annotations = make_two_group_annotations()
        annotated = dataset.with_annotations(
            annotations, category_config=category_config
        )
        assert isinstance(annotated, AnnotatedDataset)

    def test_y_property(self, category_config: CategoryConfig) -> None:
        dataset = _make_dataset()
        annotations = make_two_group_annotations()
        annotated = dataset.with_annotations(
            annotations, category_config=category_config
        )
        assert annotated.y.dtype == np.uint8
        assert annotated.y.shape == (dataset.num_samples,)

    def test_category_config_property(self, category_config: CategoryConfig) -> None:
        dataset = _make_dataset()
        annotations = make_two_group_annotations()
        annotated = dataset.with_annotations(
            annotations, category_config=category_config
        )
        assert annotated.category_config == category_config

    def test_annotations_property(self, category_config: CategoryConfig) -> None:
        dataset = _make_dataset()
        annotations = make_two_group_annotations()
        annotated = dataset.with_annotations(
            annotations, category_config=category_config
        )
        ann = annotated.annotations
        assert isinstance(ann, QuantizedIntervalTable)

    def test_num_samples_by_category(self, category_config: CategoryConfig) -> None:
        dataset = _make_dataset()
        annotations = make_two_group_annotations()
        annotated = dataset.with_annotations(
            annotations, category_config=category_config
        )
        result = annotated.num_samples_by_category()
        # 4 actors × 2 intervals each, symmetric pattern: a=2+3+2+3=10, b=3+2+3+2=10
        assert result == {"a": 10, "b": 10}
        assert sum(result.values()) == annotated.num_samples

    def test_num_intervals_by_category(self, category_config: CategoryConfig) -> None:
        annotated = _make_dataset().with_annotations(
            make_two_group_annotations(), category_config=category_config
        )
        # Each actor starts with the category with which the one before ends.
        assert annotated.num_intervals_by_category() == {"a": 4, "b": 4}
        assert rows_by_category(annotated.annotations) == {"a": 4, "b": 4}
        assert annotated.num_intervals_by_category(categories=["bg", "b"]) == {
            "b": 4,
            "bg": 0,
        }

    def test_sampler_on_annotated(self, category_config: CategoryConfig) -> None:
        from vassi.containers.sampling import Sampler

        dataset = _make_dataset()
        annotations = make_two_group_annotations()
        annotated = dataset.with_annotations(
            annotations, category_config=category_config
        )
        sampler = annotated.sampler(random_state=42)
        assert isinstance(sampler, Sampler)

    def test_subsample_indices_by_categories(
        self, category_config: CategoryConfig
    ) -> None:
        from vassi.containers.sampling import Sampler

        dataset = _make_dataset()
        annotations = make_two_group_annotations()
        annotated = dataset.with_annotations(
            annotations, category_config=category_config
        )
        sampler = Sampler(annotated, random_state=42)
        indices, subset_cfg, new_sampler = sampler.subsample_indices_by_categories(
            {"a": 3}, background="a"
        )
        assert len(indices) == 3
        assert isinstance(subset_cfg, CategoryConfig)
        assert set(subset_cfg.categories) == {"a"}
        assert isinstance(new_sampler, Sampler)

    def test_predict(self, category_config: CategoryConfig) -> None:
        from sklearn.tree import DecisionTreeClassifier

        from vassi.containers.dataset import AnnotatedPredictedDataset
        from vassi.containers.sampling import KernelExtractor, Sampler
        from vassi.postural_features.expressions.temporal import Point

        annotated = make_annotated_two_group_keypoint_dataset(category_config)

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
        assert isinstance(predicted, AnnotatedPredictedDataset)
        assert predicted.y_proba.shape == (
            annotated.num_samples,
            len(train_cfg.categories),
        )
        assert predicted.y_proba.dtype == np.float64
        np.testing.assert_allclose(predicted.y_proba.sum(axis=1), 1.0)
        assert predicted.prediction_category_config == train_cfg

    def test_k_fold_predict(
        self,
        annotated: AnnotatedDataset,
        keypoint_extractor_and_sampling_fn: tuple[
            KernelExtractor,
            SamplingFn[AnnotatedDataset, KernelExtractor, CategoryConfig],
        ],
    ) -> None:
        from sklearn.tree import DecisionTreeClassifier

        from vassi.containers.dataset import AnnotatedPredictedDataset

        extractor, sampling_fn = keypoint_extractor_and_sampling_fn
        model = DecisionTreeClassifier(random_state=42)

        predicted = annotated.k_fold_predict(
            2,
            ensure_valid_classifier(model),
            extractor,
            sampling_fn,
            balance_sample_weights=True,
            random_state=42,
        )
        assert isinstance(predicted, AnnotatedPredictedDataset)
        assert predicted.y_proba.shape[0] == annotated.num_samples
        assert predicted.y_proba.dtype == np.float64
        np.testing.assert_allclose(predicted.y_proba.sum(axis=1), 1.0)

        def cut(
            feature_rows: slice, label_rows: slice
        ) -> SamplingFn[AnnotatedDataset, KernelExtractor, CategoryConfig]:
            def draw(
                train: AnnotatedDataset,
                extractor: KernelExtractor,
                /,
                *,
                random_state: int | None = None,
            ) -> tuple[
                np.ndarray[tuple[int, int], np.dtype[np.float64]],
                np.ndarray[tuple[int], np.dtype[np.uint8]],
                CategoryConfig,
            ]:
                features, labels, config = sampling_fn(
                    train, extractor, random_state=random_state
                )
                return features[feature_rows], labels[label_rows], config

            return draw

        for draw, message in (
            (cut(slice(1, None), slice(None)), r"returned \d+ rows .* \d+ labels"),
            (
                cut(slice(0), slice(0)),
                "sampling_fn did not draw samples of 'a' or 'b'",
            ),
        ):
            with pytest.raises(ValueError, match=message):
                _ = annotated.k_fold_predict(
                    2, ensure_valid_classifier(model), extractor, draw, random_state=42
                )


class TestPredictedDataset:
    @staticmethod
    def _make_predicted(category_config: CategoryConfig) -> PredictedDataset:
        dataset = _make_dataset()
        n = dataset.num_samples
        n_cats = len(category_config.categories)
        rng = np.random.default_rng(42)
        y_proba = rng.random((n, n_cats))
        y_proba /= y_proba.sum(axis=1, keepdims=True)
        return dataset.with_predictions(y_proba, category_config=category_config)

    def test_with_predictions(self, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(category_config)
        assert isinstance(predicted, PredictedDataset)

    def test_smooth(self, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(category_config)
        smoothed = predicted.smooth(3, "mean")
        assert isinstance(smoothed, PredictedDataset)
        assert smoothed.y_proba.shape == predicted.y_proba.shape

    def test_discretize(self, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(category_config)
        discretized = predicted.discretize()
        assert discretized.y_pred is not None
        assert discretized.y_pred.dtype == np.uint8

    def test_split_preserves_predicted(self, category_config: CategoryConfig) -> None:
        predicted = self._make_predicted(category_config)
        train, test = predicted.split(0.5, random_state=42)
        assert isinstance(train, PredictedDataset)
        assert isinstance(test, PredictedDataset)
        assert train.num_samples + test.num_samples == predicted.num_samples
        assert train.y_proba.shape[0] == train.num_samples
        assert test.y_proba.shape[0] == test.num_samples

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
    def _make_discretized(category_config: CategoryConfig) -> PredictedDataset:
        """Predictions that discretize to ``a`` on 12 timestamps and ``b`` on 8."""
        dataset = _make_dataset()
        y_proba = make_proba_with_argmax(
            [1] * 12 + [2] * 8, len(category_config.categories)
        )
        return dataset.with_predictions(
            y_proba, category_config=category_config
        ).discretize()

    def test_num_samples_by_predicted_category(
        self, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_discretized(category_config)
        result = predicted.num_samples_by_predicted_category()
        assert result == {"a": 12, "b": 8}
        assert sum(result.values()) == predicted.num_samples

    def test_num_intervals_by_predicted_category(
        self, category_config: CategoryConfig
    ) -> None:
        # The first element ends with the category with which the second one starts.
        y_proba = make_proba_with_argmax(
            ([0, 2, 2, 1, 1] + [1, 0, 2, 1, 1]) * 2, len(category_config.categories)
        )
        predicted = (
            _make_dataset()
            .with_predictions(y_proba, category_config=category_config)
            .discretize()
        )
        result = predicted.num_intervals_by_predicted_category()
        assert result == rows_by_category(predicted.predictions)
        assert list(result.items()) == [("a", 6), ("b", 4), ("bg", 4)]
        assert not hasattr(predicted, "num_intervals_by_category")

    def test_counts_by_predicted_category_select_categories(
        self, category_config: CategoryConfig
    ) -> None:
        predicted = self._make_discretized(category_config)
        assert predicted.num_samples_by_predicted_category(categories=["a"]) == {
            "a": 12
        }
        assert predicted.num_intervals_by_predicted_category(
            categories=["bg", "a"]
        ) == {
            "bg": 0,
            "a": 3,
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


class TestAnnotatedPredictedDataset:
    @staticmethod
    def _make_annotated_predicted(
        category_config: CategoryConfig,
    ) -> AnnotatedPredictedDataset:
        dataset = _make_dataset()
        annotations = make_two_group_annotations()
        annotated = dataset.with_annotations(
            annotations, category_config=category_config
        )
        n = dataset.num_samples
        n_cats = len(category_config.categories)
        rng = np.random.default_rng(42)
        y_proba = rng.random((n, n_cats))
        y_proba /= y_proba.sum(axis=1, keepdims=True)
        return annotated.with_predictions(y_proba, category_config=category_config)

    def test_has_both_y_and_y_proba(self, category_config: CategoryConfig) -> None:
        ap = self._make_annotated_predicted(category_config)
        assert isinstance(ap, AnnotatedPredictedDataset)
        assert ap.y.dtype == np.uint8
        assert ap.y.shape == (ap.num_samples,)
        assert ap.y_proba.dtype == np.float64
        assert ap.y_proba.shape == (ap.num_samples, len(category_config.categories))

    def test_num_samples_by_category(self, category_config: CategoryConfig) -> None:
        ap = self._make_annotated_predicted(category_config)
        result = ap.num_samples_by_category()
        assert result == {"a": 10, "b": 10}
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
    ) -> AnnotatedPredictedDataset:
        """An annotated dataset whose predictions disagree with its labels."""
        dataset = _make_dataset()
        annotations = make_two_group_annotations()
        annotated = dataset.with_annotations(
            annotations, category_config=category_config
        )
        y_proba = make_proba_with_argmax(
            [1] * 12 + [2] * 8, len(category_config.categories)
        )
        return annotated.with_predictions(
            y_proba, category_config=category_config
        ).discretize()

    @pytest.mark.parametrize("tables_are_read_before", [False, True])
    def test_interval_counts_of_selections_groups_and_elements(
        self, category_config: CategoryConfig, tables_are_read_before: bool
    ) -> None:
        """A selection takes over the rows of tables that were read before."""
        annotated = _make_dataset().with_annotations(
            make_two_group_annotations_with_scarce_b(), category_config=category_config
        )
        y_proba = make_proba_with_argmax([1, 1, 0, 2, 2, 2, 1] * 2 + [1, 2] * 3, 3)
        ap = annotated.with_predictions(
            y_proba, category_config=category_config
        ).discretize()
        if tables_are_read_before:
            assert len(ap.annotations) > 0
            assert len(ap.predictions) > 0

        selected = ap.with_selection([1, 2])
        groups = [group for _, group in selected]
        elements = [element for group in groups for _, element in group]
        assert len(elements) == 2
        for container in (ap, selected, *groups, *elements):
            assert container.num_intervals_by_category() == rows_by_category(
                container.annotations
            )
            assert container.num_intervals_by_predicted_category() == rows_by_category(
                container.predictions
            )
        # Actor 1 has "b", "bg", "a", "bg", and actor 2 has "a", "bg", "a", "bg".
        assert selected.num_intervals_by_category() == {"a": 3, "b": 1, "bg": 4}

    def test_counts_by_predicted_category_differ_from_annotations(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted_discretized(category_config)
        # Annotated: 10 samples of "a" and 10 of "b" across the four actors.
        # Predicted: "a" on the first 12 timestamps, "b" on the last 8.
        assert ap.num_samples_by_category() == {"a": 10, "b": 10}
        assert ap.num_samples_by_predicted_category() == {"a": 12, "b": 8}
        assert ap.num_intervals_by_category() == {"a": 4, "b": 4}
        assert ap.num_intervals_by_predicted_category() == {"a": 3, "b": 2}

    def test_counts_by_predicted_category_use_the_prediction_config(
        self, category_config: CategoryConfig
    ) -> None:
        """Each side counts and validates against its own category config."""
        dataset = _make_dataset()
        annotations = make_two_group_annotations()
        annotated = dataset.with_annotations(
            annotations, category_config=category_config
        )
        # A prediction config listing neither annotation foreground category.
        prediction_config = CategoryConfig(["bg", "chase"], "bg")
        ap = annotated.with_predictions(
            make_proba_with_argmax([1] * 12 + [0] * 8, 2),
            category_config=prediction_config,
        ).discretize()

        assert ap.num_samples_by_category() == {"a": 10, "b": 10}
        assert ap.num_samples_by_predicted_category() == {"bg": 8, "chase": 12}
        assert ap.num_intervals_by_predicted_category() == {"bg": 2, "chase": 3}
        with pytest.raises(ValueError, match="is no category"):
            _ = ap.num_samples_by_predicted_category(categories=["a"])
        with pytest.raises(ValueError, match="is no category"):
            _ = ap.num_intervals_by_predicted_category(categories=["a"])
        with pytest.raises(ValueError, match="is no category"):
            _ = ap.num_samples_by_category(categories=["chase"])
        with pytest.raises(ValueError, match="is no category"):
            _ = ap.num_intervals_by_category(categories=["chase"])

    def test_counts_by_predicted_category_select_categories(
        self, category_config: CategoryConfig
    ) -> None:
        ap = self._make_annotated_predicted_discretized(category_config)
        assert ap.num_samples_by_predicted_category(categories=["b"]) == {"b": 8}
        assert ap.num_intervals_by_predicted_category(categories=["b"]) == {"b": 2}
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
