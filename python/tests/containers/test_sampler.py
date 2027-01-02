"""Tests of ``Sampler``, ``DistanceMatrix`` and the draws from a sampler."""

from __future__ import annotations

import re

import numpy as np
import pytest

from tests._columns import make_quantized_with_keypoints
from vassi.containers.dataset import AnnotatedDataset
from vassi.containers.group import AnnotatedGroup, Group
from vassi.containers.sampling import DistanceMatrix, KernelExtractor, Sampler
from vassi.containers.scoping.interaction_scope import AnyDyad
from vassi.postural_features.expressions.temporal import Point

#: The rows of a dyad with the timestamps 1 to 10: all, those of the intervals [2, 5]
#: and [7, 9], and the others.
ALL = list(range(10))
ACTIVE = [1, 2, 3, 4, 6, 7, 8]
REST = [0, 5, 9]


def _rows_in_both_groups(rows_by_dyad: dict[int, list[int]]) -> list[int]:
    """The rows of a dataset with two equal groups of six dyads."""
    rows = [10 * dyad + row for dyad, kept in rows_by_dyad.items() for row in kept]
    return rows + [60 + row for row in rows]


class TestWhere:
    def test_filter_then_subsample_returns_new_sampler(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        pool, _ = sampler.where(
            category=AnyDyad("a"),
            keypoint_key="keypoints",
        )
        indices, new_sampler = sampler.subsample_indices_from(pool, 5)
        assert isinstance(indices, np.ndarray)
        assert isinstance(new_sampler, Sampler)

    def test_is_a_pure_filter(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        idx_a, _ = sampler.where(category=AnyDyad("a"), keypoint_key="keypoints")
        idx_b, _ = sampler.where(category=AnyDyad("a"), keypoint_key="keypoints")
        # The filter is deterministic and does not advance the generator, so
        # repeating it returns the identical matching set.
        assert len(idx_a) >= 5
        assert np.array_equal(idx_a, idx_b)

    def test_chained_subsamples_advance_rng(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        pool, _ = sampler.where(category=AnyDyad("a"), keypoint_key="keypoints")
        idx_a, s1 = sampler.subsample_indices_from(pool, 5)
        idx_b, _ = s1.subsample_indices_from(pool, 5)
        assert len(idx_a) >= 5
        assert len(idx_b) >= 5
        assert not np.array_equal(idx_a, idx_b), (
            "chained subsample_indices_from calls must draw different samples"
        )

    @pytest.mark.parametrize(
        ("category", "neighbor_rank", "expected", "expected_not_directed"),
        [
            (
                None,
                None,
                dict.fromkeys(range(6), ALL),
                {0: REST, 1: ALL, 2: ALL, 3: REST, 4: REST, 5: ALL},
            ),
            (
                None,
                [0],
                {0: ALL, 2: ALL, 5: ALL},
                {0: REST, 2: ALL, 5: ALL},
            ),
            (
                AnyDyad("a"),
                None,
                dict.fromkeys(range(6), ACTIVE),
                {1: ACTIVE, 2: ACTIVE, 5: ACTIVE},
            ),
            (
                AnyDyad("a"),
                [0],
                {0: ACTIVE, 2: ACTIVE, 5: ACTIVE},
                {2: ACTIVE, 5: ACTIVE},
            ),
        ],
        ids=["alone", "rank", "category", "rank and category"],
    )
    def test_not_directed_at_recipient_keeps_the_background_of_a_dyad(
        self,
        annotated_three_actor_dataset_with_named_groups: AnnotatedDataset,
        category: AnyDyad | None,
        neighbor_rank: list[int] | None,
        expected: dict[int, list[int]],
        expected_not_directed: dict[int, list[int]],
    ) -> None:
        """The dyads 0 to 5 of a group are alice with bob, alice with carol, bob with
        alice, bob with carol, carol with alice and carol with bob. Those with an
        interval are 0, 3 and 4. The recipient is the nearest neighbor in 0, 2 and 5.
        """
        sampler = Sampler(
            annotated_three_actor_dataset_with_named_groups, random_state=0
        )
        rows, _ = sampler.where(
            category=category, neighbor_rank=neighbor_rank, keypoint_key="keypoints"
        )
        assert rows.tolist() == _rows_in_both_groups(expected)
        rows, _ = sampler.where(
            category=category,
            neighbor_rank=neighbor_rank,
            not_directed_at_recipient=True,
            keypoint_key="keypoints",
        )
        assert rows.tolist() == _rows_in_both_groups(expected_not_directed)


class TestSubsampleForegroundWithOther:
    def test_returns_new_sampler(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(
            annotated_three_actor_dyad_group_with_keypoints, random_state=42
        )
        indices, dm, new_sampler = sampler.subsample_foreground_with_other(
            {(0, 1): 3},
            keypoint_key="keypoints",
        )
        assert isinstance(indices, np.ndarray)
        assert dm is not None
        assert isinstance(new_sampler, Sampler)

    def test_chained_calls_advance_rng(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(
            annotated_three_actor_dyad_group_with_keypoints, random_state=42
        )
        idx_a, _, s1 = sampler.subsample_foreground_with_other(
            {(0, 1): 3}, keypoint_key="keypoints"
        )
        idx_b, _, _ = s1.subsample_foreground_with_other(
            {(0, 1): 3}, keypoint_key="keypoints"
        )
        # If the fixture produces very few foreground samples this test is
        # vacuous; bump interval coverage or Count if needed.
        if len(idx_a) < 2:
            return
        assert not np.array_equal(idx_a, idx_b), (
            "chained subsample_foreground_with_other calls must draw differently"
        )


class TestSizePerRankKeyForms:
    def test_bare_int_key_accepted(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(
            annotated_three_actor_dyad_group_with_keypoints, random_state=42
        )
        # Bare int 0 is shorthand for (0,).
        indices, _, _ = sampler.subsample_foreground_with_other(
            {0: 3},
            keypoint_key="keypoints",
        )
        assert isinstance(indices, np.ndarray)

    def test_tuple_key_accepted(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(
            annotated_three_actor_dyad_group_with_keypoints, random_state=42
        )
        indices, _, _ = sampler.subsample_foreground_with_other(
            {(0, 1): 3},
            keypoint_key="keypoints",
        )
        assert isinstance(indices, np.ndarray)

    def test_mixed_key_forms_accepted(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(
            annotated_three_actor_dyad_group_with_keypoints, random_state=42
        )
        indices, _, _ = sampler.subsample_foreground_with_other(
            {0: 3, (1, 2): 2},
            keypoint_key="keypoints",
        )
        assert isinstance(indices, np.ndarray)


class TestPrecomputedDistanceMatrix:
    def test_group_dm_reused(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        """Passing a precomputed DM short-circuits DM computation."""
        sampler = Sampler(
            annotated_three_actor_dyad_group_with_keypoints, random_state=42
        )
        _, dm1, _ = sampler.subsample_foreground_with_other(
            {0: 3}, keypoint_key="keypoints"
        )
        assert isinstance(dm1, DistanceMatrix)
        fresh = Sampler(
            annotated_three_actor_dyad_group_with_keypoints, random_state=42
        )
        _, dm2, _ = fresh.subsample_foreground_with_other(
            {0: 3}, keypoint_key="keypoints", dm=dm1
        )
        assert isinstance(dm2, DistanceMatrix)
        # Wrapper rebuilds PyDistanceMatrix around same inner Arc; Python
        # object identity is NOT guaranteed. Assert matrix equality instead.
        np.testing.assert_array_equal(dm2.matrix, dm1.matrix)

    def test_group_where_accepts_dm(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        _, dm1 = sampler.where(
            category=AnyDyad("a"),
            neighbor_rank=[0, 1],
            keypoint_key="keypoints",
        )
        assert isinstance(dm1, DistanceMatrix)
        fresh = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        _, dm2 = fresh.where(
            category=AnyDyad("a"),
            neighbor_rank=[0, 1],
            keypoint_key="keypoints",
            dm=dm1,
        )
        assert isinstance(dm2, DistanceMatrix)
        np.testing.assert_array_equal(dm2.matrix, dm1.matrix)

    def test_group_dm_rejects_dict(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        """Passing a dict to a Group sampler must raise TypeError."""
        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        with pytest.raises(TypeError, match="Group"):
            _ = sampler.subsample_foreground_with_other(
                {0: 3}, keypoint_key="keypoints", dm={}
            )

    def test_dataset_foreground_with_other_dm_roundtrip(
        self,
        annotated_three_actor_dataset_with_named_groups: AnnotatedDataset,
    ) -> None:
        """Dataset-level dm= accepts the decoded dict returned by a previous call.

        Covers the str -> Id::Categorical decode path in the Dataset branch of
        extract_dataset_dm.

        Note on identity: the wrapper rebuilds PyDistanceMatrix around the
        same inner Arc, and `.matrix` copies into a new numpy array on every
        read. So `assert_array_equal` here is a content check, not a
        same-allocation guard.
        """
        sampler = Sampler(
            annotated_three_actor_dataset_with_named_groups, random_state=42
        )
        _, dm_map_1, _ = sampler.subsample_foreground_with_other(
            {0: 3}, keypoint_key="keypoints"
        )
        assert isinstance(dm_map_1, dict)
        assert set(dm_map_1.keys()) == {"session_a", "session_b"}

        fresh = Sampler(
            annotated_three_actor_dataset_with_named_groups, random_state=42
        )
        _, dm_map_2, _ = fresh.subsample_foreground_with_other(
            {0: 3}, keypoint_key="keypoints", dm=dm_map_1
        )
        assert isinstance(dm_map_2, dict)
        assert set(dm_map_2.keys()) == set(dm_map_1.keys())
        for key in dm_map_1:
            np.testing.assert_array_equal(dm_map_2[key].matrix, dm_map_1[key].matrix)

    @pytest.mark.parametrize("size_per_rank", [{}, {0: 3}, {0: 3, 1: 0.5}])
    def test_distances_of_some_groups_are_completed(
        self,
        annotated_three_actor_dataset_with_named_groups: AnnotatedDataset,
        size_per_rank: dict[int | tuple[int, ...], int | float],
    ) -> None:
        dataset = annotated_three_actor_dataset_with_named_groups
        every_group = dataset.distance_matrix("keypoints")
        one_group: dict[int | str, DistanceMatrix] = {
            "session_b": every_group["session_b"]
        }
        (_, from_all), (rows, from_one), (drawn, computed) = (
            Sampler(dataset, random_state=42).subsample_foreground_with_other(
                size_per_rank, keypoint_key="keypoints", dm=dm
            )[:2]
            for dm in (every_group, one_group, None)
        )
        np.testing.assert_array_equal(rows, drawn)
        for distances in (from_all, from_one, computed):
            assert isinstance(distances, dict)
            assert list(distances) == ["session_a", "session_b"]
            for group, matrix in every_group.items():
                np.testing.assert_array_equal(distances[group].matrix, matrix.matrix)

    def test_dataset_where_dm_roundtrip(
        self,
        annotated_dyad_dataset_with_named_groups: AnnotatedDataset,
    ) -> None:
        """Dataset-level dm= on the pure ``where`` filter accepts the decoded
        dict returned by a previous call."""
        sampler = Sampler(annotated_dyad_dataset_with_named_groups, random_state=42)
        _, dm_map_1 = sampler.where(
            category=AnyDyad("a"),
            neighbor_rank=[0, 1],
            keypoint_key="keypoints",
        )
        assert isinstance(dm_map_1, dict)
        assert set(dm_map_1.keys()) == {"session_a", "session_b"}

        fresh = Sampler(annotated_dyad_dataset_with_named_groups, random_state=42)
        _, dm_map_2 = fresh.where(
            category=AnyDyad("a"),
            neighbor_rank=[0, 1],
            keypoint_key="keypoints",
            dm=dm_map_1,
        )
        assert isinstance(dm_map_2, dict)
        assert set(dm_map_2.keys()) == set(dm_map_1.keys())
        for key in dm_map_1:
            np.testing.assert_array_equal(dm_map_2[key].matrix, dm_map_1[key].matrix)


class TestDatasetGroupKeyDecoding:
    def test_dataset_dm_keys_are_group_names(
        self, annotated_three_actor_dataset_with_named_groups: AnnotatedDataset
    ) -> None:
        """For a dataset with categorical group dtype, dm keys must be decoded."""
        sampler = Sampler(
            annotated_three_actor_dataset_with_named_groups, random_state=42
        )
        _, dm_map, _ = sampler.subsample_foreground_with_other(
            {0: 3}, keypoint_key="keypoints"
        )
        assert isinstance(dm_map, dict)
        assert set(dm_map.keys()) == {"session_a", "session_b"}

    def test_dm_individuals_keyed_by_decoded_actor_names(
        self, annotated_three_actor_dataset_with_named_groups: AnnotatedDataset
    ) -> None:
        """DistanceMatrix.individuals must decode categorical actor codes."""
        sampler = Sampler(
            annotated_three_actor_dataset_with_named_groups, random_state=42
        )
        _, dm_map, _ = sampler.subsample_foreground_with_other(
            {0: 3}, keypoint_key="keypoints"
        )
        assert isinstance(dm_map, dict)
        any_dm = next(iter(dm_map.values()))
        assert all(isinstance(k, str) for k in any_dm.individuals), (
            f"expected decoded actor names, got {list(any_dm.individuals.keys())}"
        )
        assert set(any_dm.individuals.keys()) == {"alice", "bob", "carol"}

    @pytest.mark.parametrize("key", [0, True])
    def test_a_labeled_group_is_not_named_by_a_number(
        self,
        annotated_three_actor_dataset_with_named_groups: AnnotatedDataset,
        key: int,
    ) -> None:
        dataset = annotated_three_actor_dataset_with_named_groups
        sampler = Sampler(dataset, random_state=42)
        dm: dict[int | str, DistanceMatrix] = {
            key: dataset.distance_matrix("keypoints")["session_a"]
        }
        listed = "the group ids are 'session_a', 'session_b'"
        expected = f"^dm: {key} is no group id; {listed}$"
        with pytest.raises(TypeError, match=expected):
            _ = sampler.where(neighbor_rank=[0], keypoint_key="keypoints", dm=dm)
        with pytest.raises(TypeError, match=expected):
            _ = sampler.subsample_foreground_with_other(
                {0: 3}, keypoint_key="keypoints", dm=dm
            )


_NEEDS_DYADS = r"needs annotated dyads, got a sampler of .*Group\[(Dyad|Individual)\]"


class TestAnnotatedContainerPreconditions:
    """Sampler methods that require an annotated container must raise ValueError.

    Covers the dispatch ``_ =>`` arms that guard annotation-dependent
    operations. Each test uses a raw (unannotated) Group[Dyad] to hit the
    unannotated path; ``where`` and ``subsample_foreground_with_other`` also
    accept an annotated Group[Individual] to hit the annotated-but-individual
    (non-dyad) path.
    """

    def test_subsample_indices_by_categories_raises_for_unannotated(
        self, raw_dyad_group: Group
    ) -> None:
        sampler = Sampler(raw_dyad_group, random_state=42)
        with pytest.raises(ValueError, match="^the container has no annotations"):
            _ = sampler.subsample_indices_by_categories({"a": 5})

    def test_sample_by_categories_raises_for_unannotated(
        self, raw_dyad_group: Group
    ) -> None:
        kernel = Point("actor_pose", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"keypoints": "actor_pose"})
        sampler = Sampler(raw_dyad_group, random_state=42)
        with pytest.raises(ValueError, match="^the container has no annotations"):
            _ = sampler.sample_by_categories({"a": 5}, extractor)

    def test_where_raises_for_unannotated(self, raw_dyad_group: Group) -> None:
        sampler = Sampler(raw_dyad_group, random_state=42)
        with pytest.raises(ValueError, match=_NEEDS_DYADS):
            _ = sampler.where(
                category=AnyDyad("a"),
                keypoint_key="keypoints",
            )

    def test_where_raises_for_annotated_individual(
        self, annotated_individual_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(annotated_individual_group_with_keypoints, random_state=42)
        with pytest.raises(ValueError, match=_NEEDS_DYADS):
            _ = sampler.where(
                category=AnyDyad("a"),
                keypoint_key="keypoints",
            )

    def test_subsample_foreground_with_other_raises_for_unannotated(
        self, raw_dyad_group: Group
    ) -> None:
        sampler = Sampler(raw_dyad_group, random_state=42)
        with pytest.raises(ValueError, match=_NEEDS_DYADS):
            _ = sampler.subsample_foreground_with_other(
                {(0, 1): 3},
                keypoint_key="keypoints",
            )

    def test_subsample_foreground_with_other_raises_for_annotated_individual(
        self, annotated_individual_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(annotated_individual_group_with_keypoints, random_state=42)
        with pytest.raises(ValueError, match=_NEEDS_DYADS):
            _ = sampler.subsample_foreground_with_other(
                {(0, 1): 3},
                keypoint_key="keypoints",
            )


class TestWithPinnedIndexDtype:
    """with_pinned accepts int64 and uint64 index arrays; rejects negative int64."""

    def test_accepts_int64(self, raw_dyad_group: Group) -> None:
        sampler = Sampler(raw_dyad_group, random_state=42)
        indices = np.array([0, 1, 2], dtype=np.int64)
        new_sampler = sampler.with_pinned(indices)
        assert isinstance(new_sampler, Sampler)
        # Verify the pinned indices were actually recorded, not silently dropped.
        assert set(new_sampler.pinned.tolist()) == {0, 1, 2}

    def test_accepts_intp_the_numpy_index_dtype(self, raw_dyad_group: Group) -> None:
        # np.intp is the dtype returned by np.where / np.argwhere at runtime.
        # On 64-bit platforms it is identical to int64.
        sampler = Sampler(raw_dyad_group, random_state=42)
        indices = np.array([0, 1, 2], dtype=np.intp)
        new_sampler = sampler.with_pinned(indices)
        assert isinstance(new_sampler, Sampler)

    def test_accepts_uint64(self, raw_dyad_group: Group) -> None:
        # uint64 is the zero-copy path through extract_indices.
        sampler = Sampler(raw_dyad_group, random_state=42)
        uint_indices = np.array([0, 1, 2], dtype=np.uint64)
        new_sampler = sampler.with_pinned(uint_indices)
        assert isinstance(new_sampler, Sampler)
        # Verify the pinned indices were actually recorded, not silently dropped.
        assert set(new_sampler.pinned.tolist()) == {0, 1, 2}

    def test_rejects_negative_int64(self, raw_dyad_group: Group) -> None:
        sampler = Sampler(raw_dyad_group, random_state=42)
        indices = np.array([-1, 0, 1], dtype=np.int64)
        with pytest.raises(ValueError, match="negative"):
            _ = sampler.with_pinned(indices)

    def test_rejects_float64_naming_the_parameter(self, raw_dyad_group: Group) -> None:
        sampler = Sampler(raw_dyad_group, random_state=42)
        with pytest.raises(
            TypeError,
            match=(
                r"^indices must be a 1-D array of dtype int64 or uint64, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            _ = sampler.with_pinned(np.array([0.0, 1.0]))


class TestSampledConfigOrder:
    """A sampled config keeps the relative order of the config it derives from."""

    def test_sampled_config_keeps_the_source_category_order(
        self, annotated_dataset_unsorted_categories: AnnotatedDataset
    ) -> None:
        """The sampled config is what f1_score_* orders its output by."""
        dataset = annotated_dataset_unsorted_categories
        source_order = list(dataset.category_config.categories)
        kernel = Point("actor_pose", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"keypoints": "actor_pose"})
        sampler = Sampler(dataset, random_state=0)
        (_, _, subset_config), _ = sampler.sample_by_categories(
            {name: 2 for name in source_order},
            extractor,
            background="background",
            random_state=0,
        )
        assert list(subset_config.categories) == source_order

    def test_sampled_config_is_a_subsequence_when_a_category_is_omitted(
        self, annotated_dataset_unsorted_categories: AnnotatedDataset
    ) -> None:
        """Omitting a category drops it without reordering the survivors.

        Omitting ``"chase"`` rather than ``"groom"`` is what makes this
        discriminating. The requested names reach the subset already sorted,
        so ``["background", "chase"]`` is the answer either way, while
        ``["groom", "background"]`` is only reachable by keeping the source
        order.
        """
        dataset = annotated_dataset_unsorted_categories
        kernel = Point("actor_pose", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"keypoints": "actor_pose"})
        sampler = Sampler(dataset, random_state=0)
        (_, _, subset_config), _ = sampler.sample_by_categories(
            {"groom": 2, "background": 2},
            extractor,
            background="background",
            random_state=0,
        )
        assert list(subset_config.categories) == ["groom", "background"]


class TestSubsampleIndicesFromIndexDtype:
    """subsample_indices_from: int64/uint64 pool accepted; negative int64 rejected."""

    def test_accepts_int64(self, raw_dyad_group: Group) -> None:
        sampler = Sampler(raw_dyad_group, random_state=42)
        n = len(raw_dyad_group)
        pool = np.arange(n, dtype=np.int64)
        result_indices, new_sampler = sampler.subsample_indices_from(pool, 2)
        assert isinstance(new_sampler, Sampler)
        # Verify the result is non-empty and every returned index came from the pool.
        assert len(result_indices) > 0
        pool_set = set(pool.tolist())
        assert all(int(idx) in pool_set for idx in result_indices.tolist())

    def test_accepts_intp_the_numpy_index_dtype(self, raw_dyad_group: Group) -> None:
        # np.intp is the dtype returned by np.where / np.argwhere at runtime.
        # On 64-bit platforms it is identical to int64.
        sampler = Sampler(raw_dyad_group, random_state=42)
        n = len(raw_dyad_group)
        pool = np.arange(n, dtype=np.intp)
        _, new_sampler = sampler.subsample_indices_from(pool, 2)
        assert isinstance(new_sampler, Sampler)

    def test_accepts_uint64(self, raw_dyad_group: Group) -> None:
        # uint64 is the zero-copy path through extract_indices.
        sampler = Sampler(raw_dyad_group, random_state=42)
        n = len(raw_dyad_group)
        uint_pool = np.arange(n, dtype=np.uint64)
        result_indices, new_sampler = sampler.subsample_indices_from(uint_pool, 2)
        assert isinstance(new_sampler, Sampler)
        # Verify the result is non-empty and every returned index came from the pool.
        assert len(result_indices) > 0
        pool_set = set(int(v) for v in uint_pool.tolist())
        assert all(int(idx) in pool_set for idx in result_indices.tolist())

    def test_rejects_negative_int64(self, raw_dyad_group: Group) -> None:
        sampler = Sampler(raw_dyad_group, random_state=42)
        pool = np.array([-1, 0, 1], dtype=np.int64)
        with pytest.raises(ValueError, match="^pool contains the negative index -1$"):
            _ = sampler.subsample_indices_from(pool, 1)

    def test_rejects_float64_naming_the_pool(self, raw_dyad_group: Group) -> None:
        sampler = Sampler(raw_dyad_group, random_state=42)
        with pytest.raises(
            TypeError,
            match=(
                r"^pool must be a 1-D array of dtype int64 or uint64, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            _ = sampler.subsample_indices_from(np.array([0.0, 1.0]), 1)


class TestCategoryBackgroundMustBeSampled:
    """The background of the returned config has to be one of the sampled categories."""

    @pytest.mark.parametrize("background", [None, "background"])
    def test_background_absent_from_sizes(
        self,
        annotated_dataset_unsorted_categories: AnnotatedDataset,
        background: str | None,
    ) -> None:
        sampler = Sampler(annotated_dataset_unsorted_categories, random_state=0)
        named = "^background 'background' must be among the categories named in "
        with pytest.raises(ValueError, match=f"{named}category_sizes$"):
            _ = sampler.subsample_indices_by_categories(
                {"groom": 2, "chase": 2}, background=background
            )

    def test_an_unknown_category_is_reported_first(
        self, annotated_dataset_unsorted_categories: AnnotatedDataset
    ) -> None:
        sampler = Sampler(annotated_dataset_unsorted_categories, random_state=0)
        with pytest.raises(ValueError, match="^category_sizes: 'grooming' is no "):
            _ = sampler.subsample_indices_by_categories({"grooming": 2})

    def test_background_among_the_sizes_is_accepted(
        self, annotated_dataset_unsorted_categories: AnnotatedDataset
    ) -> None:
        sampler = Sampler(annotated_dataset_unsorted_categories, random_state=0)
        indices, config, _ = sampler.subsample_indices_by_categories(
            {"groom": 2, "background": 2}, background="background"
        )
        assert indices.size > 0
        assert config.background == "background"


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        (
            {"background": 0, "groom": 2},
            r"samples of 'background' cannot be drawn with the size 0\. "
            + r"12 samples are available$",
        ),
        (
            {("chase", "groom"): 0.0, "background": 2},
            r"samples of 'chase' or 'groom' cannot be drawn with the size 0\.0\. "
            + r"28 samples are available$",
        ),
        (
            {"background": 2.0, "groom": 2},
            r"the fraction 2\.0 of the samples of 'background' is above 1$",
        ),
    ],
)
def test_a_size_without_a_row_names_the_category(
    annotated_dataset_unsorted_categories: AnnotatedDataset,
    sizes: dict[str | tuple[str, ...], int | float],
    expected: str,
) -> None:
    sampler = Sampler(annotated_dataset_unsorted_categories, random_state=0)
    with pytest.raises(ValueError, match=f"^{expected}"):
        _ = sampler.subsample_indices_by_categories(sizes)


def test_a_draw_without_rows_says_which_rows_are_missing(
    annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup,
) -> None:
    sampler = Sampler(annotated_three_actor_dyad_group_with_keypoints, random_state=0)
    rows = np.arange(60)
    without_rows = sampler.with_excluded(rows)
    all_excluded = (
        "the sampler excludes all samples of the container, 60 in total."
        " Sampler.reset() removes the exclusions"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(all_excluded)}$"):
        _ = without_rows.subsample_indices(3)
    with pytest.raises(ValueError, match="^pool is empty$"):
        _ = sampler.subsample_indices_from(rows[:0], 3)
    unusable_pool = (
        "every index in pool, 2 in total, is excluded or past the last sample of the"
        " container"
    )
    for drawn, pool in ((without_rows, rows[:2]), (sampler, np.array([60, 99]))):
        with pytest.raises(ValueError, match=f"^{unusable_pool}$"):
            _ = drawn.subsample_indices_from(pool, 3)


@pytest.mark.parametrize(
    ("ranks", "written"), [(5, "5"), ((5, 7), r"\(5, 7\)"), (-1, "-1")]
)
def test_a_draw_names_the_ranks_without_rows(
    annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup,
    ranks: int | tuple[int, ...],
    written: str,
) -> None:
    sampler = Sampler(annotated_three_actor_dyad_group_with_keypoints, random_state=0)
    expected = (
        "^the container does not have samples to draw for the key"
        f" {written} of size_per_rank\\. "
    )
    with pytest.raises(ValueError, match=expected):
        _ = sampler.subsample_foreground_with_other(
            {0: 1, ranks: 3}, keypoint_key="keypoints"
        )


def test_a_rank_below_minus_one_is_refused(
    annotated_group_with_an_untracked_actor: AnnotatedGroup,
) -> None:
    """Rank -1 stands for the timestamps without a distance."""
    sampler = Sampler(annotated_group_with_an_untracked_actor, random_state=0)
    without_distance, _ = sampler.where(neighbor_rank=[-1], keypoint_key="keypoints")
    assert len(without_distance) == 40
    with pytest.raises(ValueError, match="^neighbor_rank contains the rank -2. "):
        _ = sampler.where(neighbor_rank=[0, -2], keypoint_key="keypoints")
    with pytest.raises(ValueError, match="^size_per_rank contains the rank -3. "):
        _ = sampler.subsample_foreground_with_other(
            {(0, -3): 1}, keypoint_key="keypoints"
        )


def test_distances_that_end_before_the_dyads_are_refused(
    annotated_dyad_group_with_keypoints: AnnotatedGroup,
) -> None:
    group = annotated_dyad_group_with_keypoints
    short = make_quantized_with_keypoints([1.0, 2.0, 3.0], [(0.0, 0.0)] * 3)
    distances = Group.from_trajectories(
        {1: short, 2: short}, actor_dtype=int, element_type="dyad"
    ).distance_matrix("keypoints")
    expected = r"^dm covers the timestamps 1 to 3, but the dyad \(1, 2\) has 1 to 10\. "
    with pytest.raises(IndexError, match=expected):
        _ = Sampler(group).where(
            neighbor_rank=[0], keypoint_key="keypoints", dm=distances
        )
