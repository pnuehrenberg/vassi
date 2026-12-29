"""Integration tests for extract_observations."""

from collections.abc import Iterable

import pytest

from tests.containers.conftest import make_trajectory_with_annotation
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import extract_observations
from vassi.containers.dataset import Dataset
from vassi.containers.dyad import Dyad
from vassi.containers.group import Group
from vassi.containers.individual import Individual
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView


class TestExtractObservationsGroup:
    """extract_observations on Group containers."""

    def test_group_individual_basic(self) -> None:
        categories = ["bg", "a", "b"]
        traj1 = make_trajectory_with_annotation(
            [0.0, 1.0, 2.0, 3.0], [0, 0, 1, 1], categories
        )
        traj2 = make_trajectory_with_annotation(
            [10.0, 11.0, 12.0], [2, 2, 1], categories
        )
        group = Group.from_trajectories(
            {1: traj1, 2: traj2},
            actor_dtype=int,
            element_type="individual",
        )
        table = extract_observations(group, column="annotation")
        assert len(table) == 4
        starts = table.start.tolist()
        stops = table.stop.tolist()
        assert starts == [0, 2, 10, 12]
        assert stops == [1, 3, 11, 12]
        # Has "actor" identity column
        assert "actor" in table.columns

    def test_group_individual_identity_columns(self) -> None:
        categories = ["a", "b"]
        traj1 = make_trajectory_with_annotation([0.0, 1.0], [0, 1], categories)
        traj2 = make_trajectory_with_annotation([10.0, 11.0], [1, 0], categories)
        group = Group.from_trajectories(
            {1: traj1, 2: traj2},
            actor_dtype=int,
            element_type="individual",
        )
        table = extract_observations(group, column="annotation")
        assert "actor" in table.columns
        assert "recipient" not in table.columns


class TestExtractObservationsDataset:
    """extract_observations on Dataset containers."""

    def test_dataset_individual_has_group_and_actor(self) -> None:
        categories = ["a", "b"]
        traj1 = make_trajectory_with_annotation([0.0, 1.0], [0, 1], categories)
        traj2 = make_trajectory_with_annotation([10.0, 11.0], [1, 0], categories)
        dataset = Dataset.from_trajectories(
            {1: {1: traj1}, 2: {2: traj2}},
            group_dtype=int,
            actor_dtype=int,
            element_type="individual",
        )
        table = extract_observations(dataset, column="annotation")
        assert len(table) == 4
        assert "group" in table.columns
        assert "actor" in table.columns


class TestExtractObservationsIndividual:
    """extract_observations on Individual containers."""

    def test_individual_no_identity_columns(self) -> None:
        categories = ["a", "b"]
        traj = make_trajectory_with_annotation([0.0, 1.0, 2.0], [0, 0, 1], categories)
        ind = Individual(traj)
        table = extract_observations(ind, column="annotation")
        assert len(table) == 2
        assert "actor" not in table.columns
        assert "group" not in table.columns


class TestExtractObservationsDyad:
    """extract_observations on Dyad containers."""

    def test_dyad_no_identity_columns(self) -> None:
        categories = ["a", "b"]
        # Only the actor trajectory (traj_a) is read by extract_observations
        traj_a = make_trajectory_with_annotation([0.0, 1.0, 2.0], [0, 0, 1], categories)
        traj_b = make_trajectory_with_annotation([0.0, 1.0, 2.0], [1, 1, 0], categories)
        dyad = Dyad(traj_a, traj_b)
        table = extract_observations(dyad, column="annotation")
        assert len(table) == 2  # 2 intervals from traj_a: a@[0,1], b@[2,2]
        assert "actor" not in table.columns
        assert "recipient" not in table.columns


class TestExtractObservationsErrors:
    """Error cases for extract_observations."""

    def test_missing_column(self) -> None:
        categories = ["a"]
        traj = make_trajectory_with_annotation([0.0, 1.0], [0, 0], categories)
        ind = Individual(traj)
        with pytest.raises(KeyError):
            _ = extract_observations(ind, column="nonexistent")

    def test_non_categorical_column(self) -> None:
        categories = ["a"]
        traj = make_trajectory_with_annotation([0.0, 1.0], [0, 0], categories)
        ind = Individual(traj)
        with pytest.raises(ValueError):
            _ = extract_observations(ind, column="x")

    def test_invalid_container_type(self) -> None:
        with pytest.raises(TypeError):
            _ = extract_observations("not a container", column="annotation")  # pyright: ignore[reportArgumentType]


def _categories(table: QuantizedIntervalTable) -> list[str]:
    dtype = table.dtype_for("category")
    assert isinstance(dtype, CategoricalDType)
    return dtype.categories


class TestExtractObservationsExclude:
    """The rows and the element type without the excluded categories."""

    CATEGORIES: list[str] = ["a", "undefined", "bg", "b"]

    def _trajectories(self) -> dict[int | str, QuantizedTrajectoryView]:
        codes = ([0, 1, 1, 3, 2, 2], [1, 1, 2, 0, 0, 3])
        return {
            actor: make_trajectory_with_annotation(
                [float(t) for t in range(6)], values, self.CATEGORIES
            )
            for actor, values in enumerate(codes)
        }

    def _group(self) -> Group:
        return Group.from_trajectories(
            self._trajectories(), actor_dtype=int, element_type="individual"
        )

    @staticmethod
    def _rows(table: QuantizedIntervalTable) -> list[tuple[int, int, int, str]]:
        categories = _categories(table)
        columns = [table.column(name) for name in ("actor", "start", "stop")]
        names = [categories[code] for code in table.column("category")]
        return [
            (int(actor), int(start), int(stop), name)
            for actor, start, stop, name in zip(*columns, names, strict=True)
        ]

    @pytest.mark.parametrize(
        "exclude", [["undefined"], ["b", "a"], ("bg", "bg"), {"undefined": 0}, []]
    )
    def test_leaves_out_rows_and_categories(self, exclude: Iterable[str]) -> None:
        group = self._group()
        everything = self._rows(extract_observations(group, column="annotation"))
        table = extract_observations(group, column="annotation", exclude=exclude)
        names = set(exclude)
        assert self._rows(table) == [row for row in everything if row[3] not in names]
        assert _categories(table) == [
            name for name in self.CATEGORIES if name not in names
        ]

    def test_accepts_every_container(self) -> None:
        group = self._group()
        element = group.get(0)
        dataset = Dataset.from_trajectories(
            {7: self._trajectories()},
            group_dtype=int,
            actor_dtype=int,
            element_type="individual",
        )
        for container in (element, dataset):
            table = extract_observations(
                container, column="annotation", exclude=["undefined"]
            )
            assert _categories(table) == ["a", "bg", "b"]
            assert table.start.tolist()[:3] == [0, 3, 4]

    def test_excluding_a_category_without_rows(self) -> None:
        trajectory = make_trajectory_with_annotation([0.0, 1.0], [0, 0], ["a", "b"])
        individual = Individual(trajectory)
        table = extract_observations(individual, column="annotation", exclude=["b"])
        assert _categories(table) == ["a"]
        table = extract_observations(individual, column="annotation", exclude=["a"])
        assert _categories(table) == ["b"]
        assert len(table) == 0

    def test_unknown_name(self) -> None:
        with pytest.raises(ValueError, match="nothing"):
            _ = extract_observations(
                self._group(), column="annotation", exclude=["a", "nothing"]
            )

    def test_single_string(self) -> None:
        with pytest.raises(TypeError, match="undefined"):
            _ = extract_observations(
                self._group(), column="annotation", exclude="undefined"
            )

    def test_every_category(self) -> None:
        with pytest.raises(ValueError, match="'annotation'"):
            _ = extract_observations(
                self._group(), column="annotation", exclude=self.CATEGORIES
            )
