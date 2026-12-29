"""The accessors that produce a DistanceMatrix, and its neighbor rankings."""

from __future__ import annotations

from typing import Literal, cast

import numpy as np
import pytest

from tests._columns import make_keypoint_track
from tests.containers.conftest import (
    make_quantized_with_scalar_columns,
    make_raw_dyad_group,
)
from vassi.containers.dataset import AnnotatedDataset, Dataset
from vassi.containers.group import AnnotatedGroup, Group
from vassi.containers.sampling import DistanceMatrix, Sampler
from vassi.containers.scoping.interaction_scope import AnyDyad
from vassi.postural_features import Layout
from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.expressions.temporal import (
    Point,
    Vector,
    cached_point,
)
from vassi.trajectory.trajectory import QuantizedTrajectoryView

type _Kind = Literal["individual", "dyad"]
type _Points = np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
#: The first timestamp of an individual and its keypoints by column.
type _Track = tuple[int, dict[str, _Points]]

BODY = Point("body", Layout().entry("nose").entry("left_ear").entry("right_ear"))
NOSE = BODY.select(["nose"])
KINDS: tuple[_Kind, _Kind] = ("individual", "dyad")
every_kind = pytest.mark.parametrize("kind", KINDS)


def _distance_matrix(group: AnnotatedGroup) -> DistanceMatrix:
    """Recover a group's distance matrix through the sampler filter.

    A DistanceMatrix cannot be constructed directly, so the neighbor-rank
    filter on ``where`` is the shortest path to one.
    """
    sampler = Sampler(group, random_state=42)
    _, dm = sampler.where(
        category=AnyDyad("a"), neighbor_rank=[0], keypoint_key="keypoints"
    )
    assert isinstance(dm, DistanceMatrix)
    return dm


class TestNearest:
    def test_orders_ascending_and_omits_the_actor(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        dm = _distance_matrix(annotated_three_actor_dyad_group_with_keypoints)
        distances, partners = dm.nearest(2)

        assert distances.shape == (10, 3, 2)
        assert partners.shape == (10, 3, 2)
        assert np.all(np.diff(distances, axis=2) >= 0.0)
        actor_axis = np.arange(3, dtype=np.int32).reshape(1, 3, 1)
        assert not np.any(partners == actor_axis), (
            "an actor must never rank among its own neighbors"
        )

    def test_indices_correspond_to_the_distances(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        dm = _distance_matrix(annotated_three_actor_dyad_group_with_keypoints)
        distances, partners = dm.nearest(2)

        timestamp_index, actor_index, _ = np.indices(partners.shape)
        np.testing.assert_allclose(
            distances, dm.matrix[timestamp_index, actor_index, partners]
        )

    def test_pads_beyond_the_available_partners(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        dm = _distance_matrix(annotated_three_actor_dyad_group_with_keypoints)
        # Three individuals give two partners each, so slots 2 and 3 pad.
        distances, partners = dm.nearest(4)

        assert distances.shape == (10, 3, 4)
        assert np.all(np.isnan(distances[:, :, 2:]))
        assert np.all(partners[:, :, 2:] == -1)

    def test_pads_an_unobserved_partner(
        self, annotated_group_with_an_untracked_actor: AnnotatedGroup
    ) -> None:
        dm = _distance_matrix(annotated_group_with_an_untracked_actor)
        distances, partners = dm.nearest(2)

        actor_1 = dm.individuals[1]
        actor_2 = dm.individuals[2]
        np.testing.assert_allclose(distances[:, actor_1, 0], 5.0)
        assert np.all(partners[:, actor_1, 0] == actor_2)
        assert np.all(np.isnan(distances[:, actor_1, 1]))
        assert np.all(partners[:, actor_1, 1] == -1)

    def test_pads_every_slot_of_an_unobserved_actor(
        self, annotated_group_with_an_untracked_actor: AnnotatedGroup
    ) -> None:
        dm = _distance_matrix(annotated_group_with_an_untracked_actor)
        distances, partners = dm.nearest(2)

        actor_3 = dm.individuals[3]
        assert np.all(np.isnan(distances[:, actor_3, :]))
        assert np.all(partners[:, actor_3, :] == -1)

    def test_gives_tied_partners_consecutive_slots(
        self, annotated_group_with_equidistant_actors: AnnotatedGroup
    ) -> None:
        dm = _distance_matrix(annotated_group_with_equidistant_actors)
        distances, partners = dm.nearest(3)

        actor_1 = dm.individuals[1]
        # Actors 2 and 3 tie at 5.0 and take slots 0 and 1, lower index first;
        # actor 4 follows at 20.0.
        expected_distances = np.tile(np.array([5.0, 5.0, 20.0]), (10, 1))
        np.testing.assert_allclose(distances[:, actor_1], expected_distances)
        expected = [dm.individuals[actor] for actor in (2, 3, 4)]
        assert partners[:, actor_1].tolist() == [expected] * 10

    def test_zero_slots_gives_an_empty_trailing_axis(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        dm = _distance_matrix(annotated_three_actor_dyad_group_with_keypoints)
        distances, partners = dm.nearest(0)

        assert distances.shape == (10, 3, 0)
        assert partners.shape == (10, 3, 0)


class TestRank:
    def test_shape_and_unranked_diagonal(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        dm = _distance_matrix(annotated_three_actor_dyad_group_with_keypoints)
        ranks = dm.rank()

        assert ranks.shape == (10, 3, 3)
        assert ranks.dtype == np.int32
        for actor in range(3):
            assert np.all(ranks[:, actor, actor] == -1)

    def test_agrees_with_the_nearest_ordering(
        self, annotated_three_actor_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        dm = _distance_matrix(annotated_three_actor_dyad_group_with_keypoints)
        ranks = dm.rank()
        _, partners = dm.nearest(2)

        # No two partners tie in this group, so slot s holds the rank-s partner.
        timestamp_index, actor_index, slot_index = np.indices(partners.shape)
        np.testing.assert_array_equal(
            ranks[timestamp_index, actor_index, partners], slot_index
        )

    def test_a_tie_consumes_every_rank_it_spans(
        self, annotated_group_with_equidistant_actors: AnnotatedGroup
    ) -> None:
        dm = _distance_matrix(annotated_group_with_equidistant_actors)
        ranks = dm.rank()
        _, partners = dm.nearest(3)

        actor_1 = dm.individuals[1]
        actor_2 = dm.individuals[2]
        actor_3 = dm.individuals[3]
        actor_4 = dm.individuals[4]
        # Actors 2 and 3 share rank 0, so rank 1 goes unused and actor 4 takes
        # rank 2, the count of partners strictly closer than it.
        assert np.all(ranks[:, actor_1, actor_1] == -1)
        assert np.all(ranks[:, actor_1, actor_2] == 0)
        assert np.all(ranks[:, actor_1, actor_3] == 0)
        assert np.all(ranks[:, actor_1, actor_4] == 2)
        # The tied pair still occupies separate nearest slots, so a slot index
        # matches a rank only where every partner distance differs.
        slot_index = np.arange(3, dtype=np.int32)
        rank_by_slot = ranks[0, actor_1, partners[0, actor_1]]
        np.testing.assert_array_equal(rank_by_slot, np.array([0, 0, 2]))
        assert not np.array_equal(rank_by_slot, slot_index)

    def test_marks_unobserved_pairs(
        self, annotated_group_with_an_untracked_actor: AnnotatedGroup
    ) -> None:
        dm = _distance_matrix(annotated_group_with_an_untracked_actor)
        ranks = dm.rank()

        actor_1 = dm.individuals[1]
        actor_2 = dm.individuals[2]
        actor_3 = dm.individuals[3]
        # Actor 3 is untracked, so every pair it belongs to is unranked, while
        # the one observed pair still ranks from 0.
        assert np.all(ranks[:, actor_1, actor_3] == -1)
        assert np.all(ranks[:, actor_3, actor_1] == -1)
        assert np.all(ranks[:, actor_1, actor_2] == 0)
        assert np.all(ranks[:, actor_2, actor_1] == 0)


class TestGroupDistanceMatrix:
    def test_matches_the_matrix_the_sampler_computes(
        self,
        raw_dyad_group: Group,
        annotated_dyad_group_with_keypoints: AnnotatedGroup,
    ) -> None:
        direct = raw_dyad_group.distance_matrix("keypoints")
        sampled = _distance_matrix(annotated_dyad_group_with_keypoints)

        np.testing.assert_array_equal(direct.matrix, sampled.matrix)
        assert direct.individuals == sampled.individuals
        assert (direct.start, direct.stop) == (sampled.start, sampled.stop)

    def test_rejects_a_missing_column(self, raw_dyad_group: Group) -> None:
        with pytest.raises(KeyError, match="no column 'absent'"):
            _ = raw_dyad_group.distance_matrix("absent")

    def test_rejects_a_column_that_is_not_keypoint_shaped(self) -> None:
        group = make_raw_dyad_group(make_quantized_with_scalar_columns)

        expected = (
            r"^column 'speeds' has shape \(10, 1\), expected \(T, N, 2\): "
            "x and y of N points at each of T timestamps$"
        )
        with pytest.raises(ValueError, match=expected):
            _ = group.distance_matrix("speeds")


class TestDatasetDistanceMatrix:
    def test_returns_one_matrix_per_group(
        self, annotated_dyad_dataset_with_named_groups: AnnotatedDataset
    ) -> None:
        dataset = annotated_dyad_dataset_with_named_groups
        matrices = dataset.distance_matrix("keypoints")
        sampler = Sampler(dataset, random_state=42)
        _, sampled = sampler.where(
            category=AnyDyad("a"), neighbor_rank=[0], keypoint_key="keypoints"
        )

        assert isinstance(sampled, dict)
        assert set(matrices) == {"session_a", "session_b"}
        for group_id, matrix in matrices.items():
            np.testing.assert_array_equal(matrix.matrix, sampled[group_id].matrix)


def _track(seed: int, start: int, stop: int) -> _Track:
    """Random keypoints from ``start`` to ``stop``, three and two of them.

    The nose is missing at every fifth timestamp, and all of "body" at every seventh.
    """
    rng = np.random.default_rng(seed)
    duration = stop - start + 1
    body = rng.uniform(-50.0, 50.0, (duration, 3, 2))
    body[::5, 0] = np.nan
    body[::7] = np.nan
    return start, {"body": body, "tail": rng.uniform(-50.0, 50.0, (duration, 2, 2))}


#: The timestamps of 1, 2, 3 and 5 overlap in part, except for those of 1 and 3.
#: Individual 4 is apart from all others.
TRACKS: dict[int, _Track] = {
    1: _track(1, 0, 19),
    2: _track(2, 12, 40),
    3: _track(3, 30, 55),
    4: _track(4, 70, 80),
    5: _track(5, 15, 34),
}


def _trajectories(*ids: int) -> dict[int | str, QuantizedTrajectoryView]:
    """The tracks of the individuals ``ids``, or all of them."""
    return {
        id_: make_keypoint_track(
            np.arange(len(columns["body"]), dtype=float) + start, columns
        )
        for id_, (start, columns) in TRACKS.items()
        if not ids or id_ in ids
    }


def _group(kind: _Kind, *ids: int) -> Group:
    return Group.from_trajectories(
        _trajectories(*ids), actor_dtype=int, element_type=kind
    )


def _dataset(kind: _Kind, groups: dict[int | str, tuple[int, ...]]) -> Dataset:
    return Dataset.from_trajectories(
        {group: _trajectories(*ids) for group, ids in groups.items()},
        group_dtype=int,
        actor_dtype=int,
        element_type=kind,
    )


def _side(column: str, points: list[int], id_: int, timestamp: int) -> _Points | None:
    """The keypoints of an individual at a timestamp, if it has a row there."""
    start, columns = TRACKS[id_]
    row = timestamp - start
    if not 0 <= row < len(columns[column]):
        return None
    return columns[column][row : row + 1, points]


def _expected(
    dm: DistanceMatrix, first: tuple[str, list[int]], second: tuple[str, list[int]]
) -> _Points:
    """The matrix from the keypoints ``first`` of a row to ``second`` of a column."""
    expected = np.full(dm.matrix.shape, np.nan)
    for t, timestamp in enumerate(range(dm.start, dm.stop + 1)):
        for i, row in dm.individuals.items():
            for j, column in dm.individuals.items():
                points = _side(*first, int(i), timestamp)
                others = _side(*second, int(j), timestamp)
                if i == j or points is None or others is None:
                    continue
                offsets = points[0][:, None] - others[0][None]
                distances = np.sqrt((offsets**2).sum(axis=-1))
                known = distances[~np.isnan(distances)]
                if known.size:
                    expected[t, row, column] = known.min()
    return expected


def _assert_same(actual: DistanceMatrix, expected: DistanceMatrix) -> None:
    assert actual.matrix.tobytes() == expected.matrix.tobytes()
    assert actual.individuals == expected.individuals
    assert (actual.start, actual.stop) == (expected.start, expected.stop)


class TestSides:
    @every_kind
    @pytest.mark.parametrize(
        ("first", "second", "indices", "indices_other"),
        [
            (NOSE, BODY, ("body", [0]), ("body", [0, 1, 2])),
            (NOSE, "body", ("body", [0]), ("body", [0, 1, 2])),
            ("tail", BODY.select([2, 1]), ("tail", [0, 1]), ("body", [2, 1])),
            (
                BODY.select([2, 0, 2]).select([1, 2]),
                Point("tail", 2).select([1]),
                ("body", [0, 2]),
                ("tail", [1]),
            ),
        ],
        ids=["one column", "a name for one side", "two columns", "nested"],
    )
    def test_an_entry_is_from_the_first_side_to_the_second(
        self,
        kind: _Kind,
        first: str | Point,
        second: str | Point,
        indices: tuple[str, list[int]],
        indices_other: tuple[str, list[int]],
    ) -> None:
        dm = _group(kind).distance_matrix(first, second)
        expected = _expected(dm, indices, indices_other)
        assert np.isfinite(expected).any()
        np.testing.assert_allclose(dm.matrix, expected, rtol=1e-12)

        # With swapped sides, the same distance is in the mirrored entry.
        reverse = _group(kind).distance_matrix(second, first)
        np.testing.assert_array_equal(reverse.matrix, dm.matrix.transpose(0, 2, 1))
        assert not np.array_equal(reverse.matrix, dm.matrix, equal_nan=True)

    @every_kind
    def test_equal_sides_give_the_matrix_of_one(self, kind: _Kind) -> None:
        group = _group(kind)
        plain = group.distance_matrix("body")
        np.testing.assert_allclose(
            plain.matrix,
            _expected(plain, ("body", [0, 1, 2]), ("body", [0, 1, 2])),
            rtol=1e-12,
        )
        symmetric = plain.matrix.transpose(0, 2, 1)
        np.testing.assert_array_equal(plain.matrix, symmetric)

        ears = BODY.select(["left_ear", "right_ear"])
        _assert_same(group.distance_matrix(keypoint_key="body"), plain)
        _assert_same(group.distance_matrix("body", None), plain)
        _assert_same(group.distance_matrix(BODY), plain)
        _assert_same(group.distance_matrix("body", "body"), plain)
        _assert_same(
            group.distance_matrix(
                keypoint_key=Point("body", 3), keypoint_key_other=BODY
            ),
            plain,
        )
        _assert_same(group.distance_matrix(ears), group.distance_matrix(ears, ears))

    def test_a_missing_keypoint_counts_for_its_side(self) -> None:
        dm = _group("dyad").distance_matrix(NOSE, BODY.select([1]))
        # The nose of individual 2 is missing at timestamp 17, that of 1 at 15.
        one, two = dm.individuals[1], dm.individuals[2]
        at_17, at_15 = dm.matrix[17 - dm.start], dm.matrix[15 - dm.start]
        assert np.isnan(at_17[two, one])
        assert np.isfinite(at_17[one, two])
        assert np.isnan(at_15[one, two])
        assert np.isfinite(at_15[two, one])

    def test_neighbors_belong_to_the_actor(self) -> None:
        dm = _group("dyad").distance_matrix(NOSE, "tail")
        matrix = dm.matrix
        ranks = dm.rank()
        distances, neighbors = dm.nearest(2)
        for t, actor in np.ndindex(matrix.shape[:2]):
            row = matrix[t, actor]
            order = [int(j) for j in np.argsort(row) if np.isfinite(row[j])]
            found = neighbors[t, actor]
            assert found[found >= 0].tolist() == order[:2]
            np.testing.assert_array_equal(
                distances[t, actor, : len(order[:2])], row[order[:2]]
            )
            assert [int(ranks[t, actor, j]) for j in order] == list(range(len(order)))
        assert not np.array_equal(ranks, ranks.transpose(0, 2, 1))


class TestIndividuals:
    @pytest.mark.parametrize("sides", [("body",), (NOSE, "tail")], ids=["one", "two"])
    @pytest.mark.parametrize("ids", [(), (1, 2), (1, 3, 5)], ids=str)
    def test_have_the_matrix_of_their_dyads(
        self, ids: tuple[int, ...], sides: tuple[str | Point, ...]
    ) -> None:
        dm = _group("individual", *ids).distance_matrix(*sides)
        _assert_same(dm, _group("dyad", *ids).distance_matrix(*sides))
        assert 4 not in dm.individuals

    def test_the_window_goes_from_the_first_to_the_last_shared_timestamp(self) -> None:
        dm = _group("individual").distance_matrix("body")
        assert (dm.start, dm.stop) == (12, 40)
        assert dm.individuals == {1: 0, 2: 1, 3: 2, 5: 3}

    @pytest.mark.parametrize("ids", [(1,), (1, 3, 4)], ids=["one", "apart"])
    def test_need_a_shared_timestamp(self, ids: tuple[int, ...]) -> None:
        group = _group("individual", *ids)
        expected = "^no two individuals of the group share a timestamp$"
        with pytest.raises(ValueError, match=expected):
            _ = group.distance_matrix("body")
        # The columns of a group without distances are not checked.
        with pytest.raises(ValueError, match=expected):
            _ = group.distance_matrix("absent")

    def test_a_dataset_leaves_out_groups_without_a_shared_timestamp(self) -> None:
        dataset = _dataset("individual", {1: (1, 3, 4), 2: (1, 2, 4), 3: (1,)})
        matrices = dataset.distance_matrix(NOSE, "tail")
        assert list(matrices) == [2]
        _assert_same(matrices[2], _group("dyad", 1, 2, 4).distance_matrix(NOSE, "tail"))

    @every_kind
    def test_a_dataset_has_the_matrices_of_its_groups(self, kind: _Kind) -> None:
        ids = tuple(TRACKS)
        groups: dict[int | str, tuple[int, ...]] = {
            group: tuple(ids[: 2 + group % (len(ids) - 1)]) for group in range(40)
        }
        dataset = _dataset(kind, groups)
        matrices = dataset.distance_matrix(NOSE, "tail")
        assert len(matrices) > 10
        for group, matrix in matrices.items():
            _assert_same(matrix, dataset.get(group).distance_matrix(NOSE, "tail"))

    def test_annotations_make_no_difference(
        self, annotated_individual_group_with_keypoints: AnnotatedGroup
    ) -> None:
        # The two tracks of this group follow each other.
        with pytest.raises(ValueError, match="share a timestamp"):
            _ = annotated_individual_group_with_keypoints.distance_matrix("keypoints")


def test_the_error_of_the_first_group_is_raised() -> None:
    def track(rows: int, points: int) -> QuantizedTrajectoryView:
        keypoints = np.zeros((rows, points, 2))
        return make_keypoint_track(np.arange(float(rows)), {"body": keypoints})

    # The first groups have the most rows and take the longest.
    dataset = Dataset.from_trajectories(
        {
            group: {0: track(4000 // group, 2), group: track(4000 // group, 1)}
            for group in range(1, 40)
        },
        group_dtype=int,
        actor_dtype=int,
        element_type="individual",
    )
    for _ in range(5):
        with pytest.raises(ValueError, match=r"individual 1\b"):
            _ = dataset.distance_matrix("body")


@pytest.mark.parametrize(
    ("actor", "individuals", "window"),
    [(1, {1: 0, 2: 1, 5: 2}, (12, 19)), (3, {2: 0, 3: 1, 5: 2}, (30, 40))],
    ids=["first", "last"],
)
def test_the_dyads_of_one_actor_give_all_their_individuals(
    actor: int, individuals: dict[int, int], window: tuple[int, int]
) -> None:
    dyads = _group("dyad").with_selection([actor])
    dm = dyads.distance_matrix(NOSE, "body")
    assert dm.individuals == individuals
    assert (dm.start, dm.stop) == window
    expected = _expected(dm, ("body", [0]), ("body", [0, 1, 2]))
    np.testing.assert_allclose(dm.matrix, expected, rtol=1e-12)


NOT_A_COLUMN = {
    "define": BODY.define("pose"),
    "cache": BODY.cache("pose"),
    "absolute": BODY.absolute(),
    "fill_non_finite": BODY.fill_non_finite(0.0),
    "finalize_shift": BODY.shift([-1], cross=False).finalize_shift("edge"),
    "cached_point": cached_point("pose", 3),
}


class TestArguments:
    @pytest.mark.parametrize("position", [0, 1])
    @pytest.mark.parametrize("select", [False, True], ids=["all", "selection"])
    @pytest.mark.parametrize("operation", NOT_A_COLUMN)
    def test_refuse_a_point_that_is_not_read_from_a_column(
        self, operation: str, select: bool, position: int
    ) -> None:
        point = NOT_A_COLUMN[operation]
        sides: list[str | Point] = ["body", "body"]
        sides[position] = point.select([0]) if select else point
        name = ("keypoint_key", "keypoint_key_other")[position]
        with pytest.raises(ValueError, match=f"^{name} must be a Point of a traj"):
            _ = _group("dyad").distance_matrix(*sides)

    @every_kind
    def test_refuse_a_selection_without_keypoints(self, kind: _Kind) -> None:
        expected = "^the Point of column 'body' has an empty selection$"
        with pytest.raises(ValueError, match=expected):
            _ = _group(kind).distance_matrix("body", BODY.select([]))
        with pytest.raises(ValueError, match=expected):
            _ = _dataset(kind, {1: ()}).distance_matrix(BODY.select([]))

    @every_kind
    @pytest.mark.parametrize("cardinality", [3, 10**13], ids=["close", "huge"])
    def test_refuse_a_point_with_another_number_of_keypoints(
        self, kind: _Kind, cardinality: int
    ) -> None:
        expected = (
            "^column 'tail' has 2 keypoints, "
            f"but the Point has a cardinality of {cardinality}$"
        )
        tail = Point("tail", cardinality)
        for point in (tail, tail.select([0])):
            with pytest.raises(ValueError, match=expected):
                _ = _group(kind).distance_matrix("body", point)

    @every_kind
    def test_refuse_an_unknown_column_on_either_side(self, kind: _Kind) -> None:
        group = _group(kind)
        for sides in (("absent", "body"), ("body", Point("absent", 3))):
            with pytest.raises(KeyError, match="no column 'absent'"):
                _ = group.distance_matrix(*sides)

    @pytest.mark.parametrize(
        ("value", "name"),
        [
            (StaticPoint("body", 3), "StaticPoint"),
            (BODY.shift([-1], cross=False), "ShiftedPoint"),
            (Vector("body", 3), "Vector"),
            (3, "int"),
            (None, "NoneType"),
        ],
        ids=["static", "shifted", "vector", "int", "none"],
    )
    def test_refuse_other_types(self, value: object, name: str) -> None:
        group = _group("dyad")
        wrong = cast("str", value)
        expected = f"^keypoint_key must be a str or a Point, got {name}$"
        with pytest.raises(TypeError, match=expected):
            _ = group.distance_matrix(wrong)
        with pytest.raises(TypeError, match=expected):
            _ = _dataset("dyad", {1: ()}).distance_matrix(wrong)
        if value is not None:
            expected = f"^keypoint_key_other must be a str or a Point, got {name}$"
            with pytest.raises(TypeError, match=expected):
                _ = group.distance_matrix("body", wrong)
