"""The columns that `with_annotations` reads."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from tests.containers.conftest import make_categorical_annotations, make_quantized
from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.containers.dyad import Dyad
from vassi.containers.group import Group
from vassi.containers.individual import Individual
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView

type _Container = Individual | Dyad | Group | Dataset

CONFIG = CategoryConfig(["bg", "a"], "bg")
IDENTITY = {"group": 1, "actor": 1, "recipient": 2}
TIMES = [float(t) for t in range(6)]


def _containers() -> dict[str, tuple[_Container, list[str]]]:
    """A container of every kind with the identity columns it reads."""
    trajectory = make_quantized(TIMES, TIMES)
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        1: trajectory,
        2: trajectory,
    }
    dataset = Dataset.from_trajectories(
        {1: trajectories}, group_dtype=int, actor_dtype=int, element_type="individual"
    )
    dyads = Dataset.from_trajectories(
        {1: trajectories}, group_dtype=int, actor_dtype=int, element_type="dyad"
    )
    return {
        "Individual": (Individual(trajectory), []),
        "Dyad": (Dyad(trajectory, trajectory), []),
        "Group[Individual]": (dataset.get(1), ["actor"]),
        "Group[Dyad]": (dyads.get(1), ["actor", "recipient"]),
        "Dataset[Individual]": (dataset, ["group", "actor"]),
        "Dataset[Dyad]": (dyads, ["group", "actor", "recipient"]),
    }


CONTAINERS = _containers()


def _table(columns: list[str], stop: int) -> QuantizedIntervalTable:
    table = make_categorical_annotations([0], [stop], ["a"], CONFIG.categories)
    for column in columns:
        value = np.array([IDENTITY.get(column, 7)], dtype=np.int64)
        table = table.with_column(column, value)
    return table


@pytest.mark.parametrize("name", CONTAINERS)
@pytest.mark.parametrize("gaps", ["background", "unlabeled"])
@pytest.mark.parametrize("stop", [2, 5], ids=["with gaps", "covered"])
def test_a_column_that_is_not_read_is_named(
    name: str, gaps: Literal["background", "unlabeled"], stop: int
) -> None:
    container, identity = CONTAINERS[name]
    table = _table([*identity, "note", "bout_id"], stop)
    kept = ["category", *identity]
    message = (
        r"columns that are not used here: ('note', 'bout_id'|'bout_id', 'note')\. .*"
        rf"select_metadata_columns\(\[{', '.join(repr(key) for key in kept)}\]\)"
    )
    with pytest.raises(ValueError, match=message):
        _ = container.with_annotations(table, category_config=CONFIG, gaps=gaps)

    labeled = container.with_annotations(
        table.select_metadata_columns(kept), category_config=CONFIG, gaps=gaps
    )
    expected = container.with_annotations(
        _table(identity, stop), category_config=CONFIG, gaps=gaps
    )
    np.testing.assert_array_equal(labeled.y, expected.y)


@pytest.mark.parametrize("name", ["Individual", "Dyad"])
def test_an_element_reads_no_identity_column(name: str) -> None:
    container, _ = CONTAINERS[name]
    with pytest.raises(ValueError, match=r"not used here: 'actor'\."):
        _ = container.with_annotations(_table(["actor"], 2), category_config=CONFIG)


@pytest.mark.parametrize("name", CONTAINERS)
def test_a_missing_column_is_named_with_the_columns_of_the_table(name: str) -> None:
    container, identity = CONTAINERS[name]
    needed = ["category", *identity]
    table = _table(identity, 2)
    for missing in needed:
        kept = [column for column in needed if column != missing]
        columns = ", ".join(repr(column) for column in sorted([*kept, "start", "stop"]))
        message = f"^no column '{missing}'; the table has the columns {columns}$"
        with pytest.raises(ValueError, match=message):
            _ = container.with_annotations(
                table.select_metadata_columns(kept), category_config=CONFIG
            )


@pytest.mark.parametrize("name", CONTAINERS)
def test_the_category_column_needs_the_categories_of_the_config(name: str) -> None:
    container, identity = CONTAINERS[name]
    codes = QuantizedIntervalTable(np.array([0]), np.array([2]))
    for column in identity:
        codes = codes.with_column(column, np.array([IDENTITY[column]]))
    codes = codes.with_column("category", np.array([1]))
    message = "^column 'category' has dtype int64, expected categorical$"
    with pytest.raises(ValueError, match=message):
        _ = container.with_annotations(codes, category_config=CONFIG)

    reordered = CategoryConfig(["a", "bg"], "bg")
    message = (
        "^column 'category' must have the categories of category_config in the same "
        "order: expected 'a', 'bg', got 'bg', 'a'. The first difference is at index 0: "
        "expected 'a', got 'bg'$"
    )
    with pytest.raises(ValueError, match=message):
        _ = container.with_annotations(_table(identity, 2), category_config=reordered)


@pytest.mark.parametrize("name", ["Individual", "Dyad"])
def test_overlapping_intervals_of_one_element(name: str) -> None:
    container, _ = CONTAINERS[name]
    table = make_categorical_annotations([0, 2], [3, 4], ["a", "a"], CONFIG.categories)
    message = (
        f"^the intervals of the {name.lower()} overlap within its timestamps: "
        "0 to 3 and 2 to 4. An interval includes its stop. Each one has to stop before "
        "the next one starts$"
    )
    with pytest.raises(ValueError, match=message):
        _ = container.with_annotations(table, category_config=CONFIG)
