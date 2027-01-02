"""The texts of the errors, which name the argument, the value and what is allowed."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from tests._system_errors import IS_A_FOLDER, NO_FOLDER
from tests.tabular_intervals.conftest import categorical_column
from vassi.columnar_store import DTypeError, Schema
from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import ColumnBuffer
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable


def assert_raises(
    error_type: type[Exception], message: str, *calls: Callable[[], object]
) -> None:
    for call in calls:
        with pytest.raises(error_type) as error:
            _ = call()
        assert error.value.args == (message,)


@pytest.fixture
def table() -> QuantizedIntervalTable:
    """Three rows with a categorical, an integer and a float column."""
    codes = np.array([1, 1, 0], dtype=np.uint8)
    return (
        QuantizedIntervalTable(np.array([0, 3, 8]), np.array([5, 7, 9]))
        .with_column("actor", categorical_column(["ann", "bob"], codes))
        .with_column("trial", np.array([4, 4, 4]))
        .with_column("score", np.array([0.5, 1.5, 2.5]))
    )


class TestMissingColumns:
    def test_not_in_the_table(self, table: QuantizedIntervalTable):
        keys = ["actor", "q"]
        assert_raises(
            KeyError,
            (
                "no column 'q'; the table has the columns "
                "'actor', 'score', 'start', 'stop', 'trial'"
            ),
            lambda: table.dtype_for("q"),
            lambda: table.column("q"),
            lambda: table.select_metadata_columns(keys),
            lambda: table.partition_by(keys),
            lambda: table.partition_by_sorted(keys),
            lambda: table.sort(group_by=keys),
            lambda: table.check(group_by=keys),
            lambda: table.check_sorted(group_by=keys),
            lambda: table.merge(group_by=keys),
            lambda: table.merge(condition=keys),
            lambda: table.clip((0, 5), group_by=keys),
            lambda: table.densify(group_by=keys),
            lambda: table.densify(defaults={"q": 0}),
            lambda: table.resolve("score", group_by=keys),
            lambda: table.resolve("q"),
            lambda: table.aggregate(0, group_by=keys),
            lambda: table.aggregate(0, background=("q", 0)),
            lambda: table.aggregate(0, background=("q", "a")),
        )

    def test_not_in_the_bounds(self, table: QuantizedIntervalTable):
        bounds = QuantizedIntervalTable(np.array([0]), np.array([5]))
        assert_raises(
            KeyError,
            "no column 'actor'; the table of bounds has the columns 'start', 'stop'",
            lambda: table.clip(bounds, group_by=["actor"]),
            lambda: table.densify(group_by=["actor"], within=bounds),
        )

    def test_group_column_of_floats(self, table: QuantizedIntervalTable):
        assert_raises(
            DTypeError,
            (
                "column 'score' has dtype FloatDType; a discrete dtype (IntDType or "
                "CategoricalDType) is required"
            ),
            lambda: table.partition_by(["score"]),
            lambda: table.sort(group_by=["score"]),
            lambda: table.merge(condition=["score"]),
            lambda: table.aggregate(0, group_by=["score"]),
        )


class TestValuesForColumns:
    @pytest.mark.parametrize(
        ("column", "value", "problem"),
        [
            ("score", 0, "has wrong type: expected float64, got int64"),
            ("trial", 0.0, "has wrong type: expected int64, got float64"),
            (
                "trial",
                "a",
                "must be a number, because that column has dtype int64, got 'a'",
            ),
            ("score", None, "must be int, float or str, got NoneType"),
            (
                "actor",
                0,
                "has wrong type: expected a category label (str), got int64",
            ),
        ],
    )
    def test_value_of_another_type(
        self,
        table: QuantizedIntervalTable,
        column: str,
        value: int | float | str,
        problem: str,
    ):
        assert_raises(
            TypeError,
            f"background value for column '{column}' {problem}",
            lambda: table.aggregate(0, background=(column, value)),
            lambda: table.slice(0, 0).aggregate(0, background=(column, value)),
        )
        others: dict[str, int | float | str] = {
            "actor": "ann",
            "trial": 0,
            "score": 0.0,
        }
        assert_raises(
            TypeError,
            f"default for column '{column}' {problem}",
            lambda: table.densify(defaults=others | {column: value}),
        )

    def test_unknown_category(self, table: QuantizedIntervalTable):
        problem = (
            "for column 'actor': 'eve' is no category; the categories are 'ann', 'bob'"
        )
        assert_raises(
            ValueError,
            f"background value {problem}",
            lambda: table.aggregate(0, background=("actor", "eve")),
        )
        assert_raises(
            ValueError,
            f"default {problem}",
            lambda: table.densify(defaults={"actor": "eve"}),
        )

    def test_column_without_categories(self):
        times = np.array([], dtype=np.int64)
        table = QuantizedIntervalTable(times, times).with_column(
            "actor", categorical_column([], times.astype(np.uint8))
        )
        assert_raises(
            ValueError,
            (
                "background value for column 'actor': 'eve' is no category; "
                "the list of categories is empty"
            ),
            lambda: table.aggregate(0, background=("actor", "eve")),
        )


class TestIntervals:
    def test_overlap(self, table: QuantizedIntervalTable):
        assert_raises(
            ValueError,
            (
                "overlapping intervals at rows 0,1 of the sorted table: 0 to 5 and "
                "3 to 7; pass group_by if they belong to different groups. If not, "
                "call QuantizedIntervalTable.resolve(priority_col) for different "
                "categories, or merge() for the same one, with the category column "
                "(if any) in condition"
            ),
            lambda: table.check(),
            lambda: table.check_sorted(),
            lambda: table.select_indices(np.array([2, 1, 0])).check(),
            lambda: table.select_metadata_columns([]).densify(),
        )

    def test_overlap_in_a_group(self, table: QuantizedIntervalTable):
        group_by = ["actor", "trial"]
        assert_raises(
            ValueError,
            (
                "overlapping intervals of actor 'bob', trial 4 at rows 0,1 of the "
                "sorted group: 0 to 5 and 3 to 7; add a column to group_by if they "
                "belong to different groups. If not, use the same group_by and call "
                "QuantizedIntervalTable.resolve(priority_col) for different "
                "categories, or merge() for the same one, with the category column "
                "(if any) in condition"
            ),
            lambda: table.check(group_by),
            lambda: table.check_sorted(group_by),
            lambda: table.densify(group_by, defaults={"score": 0.0}),
        )

    def test_unsorted_table(self, table: QuantizedIntervalTable):
        unsorted = table.select_indices(np.array([2, 1, 0]))
        assert_raises(
            ValueError,
            (
                "intervals are not sorted by start: row 0 of the table starts at 8 and "
                "row 1 at 3; call sort() first, or call check() instead"
            ),
            lambda: unsorted.check_sorted(),
        )
        assert_raises(
            ValueError,
            (
                "intervals of actor 'bob' are not sorted by start: row 0 of the group "
                "starts at 3 and row 1 at 0; call sort() with the same group_by first, "
                "or call check() instead"
            ),
            lambda: unsorted.check_sorted(["actor"]),
        )

    def test_group_with_two_bounds(self, table: QuantizedIntervalTable):
        group_by = ["actor", "trial"]
        defaults: dict[str, int | float | str] = {"score": 0.0}
        assert_raises(
            ValueError,
            (
                "the table of bounds has several rows for actor 'bob', trial 4; "
                "it must have one row for each group"
            ),
            lambda: table.clip(table, group_by),
            lambda: table.densify(group_by, within=table, defaults=defaults),
        )

    def test_start_after_stop(self):
        assert_raises(
            ValueError,
            (
                "the interval in row 1 starts at 9 and stops at 7; "
                "the start must not be after the stop"
            ),
            lambda: QuantizedIntervalTable(np.array([0, 9]), np.array([5, 7])),
            lambda: IntervalTable(np.array([0.5, 9.0]), np.array([5.0, 7.0])),
        )

    def test_several_values_per_row(self, table: QuantizedIntervalTable):
        buffer = ColumnBuffer(int, (3, 2))
        buffer.fill_repeating(0)
        assert_raises(
            DTypeError,
            "column 'x' has shape (3, 2); an interval table needs one value per row",
            lambda: table.with_column("x", buffer.into_column()),
        )

    def test_boundary_between_two_steps(self):
        table = IntervalTable(np.array([0.0, 2.0]), np.array([1.0, 3.5]))
        assert_raises(
            ValueError,
            (
                "boundary 3.5 is not a multiple of the conversion factor 1.0; round "
                "the boundaries to multiples of it first, or pass another factor"
            ),
            lambda: table.quantize(1.0),
        )


CSV_SCHEMA = (
    Schema()
    .column("start", int, None)
    .column("stop", int, None)
    .column("actor", CategoricalDType([]), None)
)


class TestCsv:
    def test_path_is_named(self, table: QuantizedIntervalTable, tmp_path: Path):
        path = tmp_path / "no" / "table.csv"
        assert_raises(
            OSError,
            f"cannot read '{path}': {NO_FOLDER}",
            lambda: IntervalTable.from_csv(path, CSV_SCHEMA),
            lambda: QuantizedIntervalTable.from_csv(path, CSV_SCHEMA),
        )
        assert_raises(
            OSError,
            f"cannot write '{path}': {NO_FOLDER}",
            lambda: table.to_csv(path),
        )
        assert_raises(
            OSError,
            f"cannot read '{tmp_path}': {IS_A_FOLDER}",
            lambda: QuantizedIntervalTable.from_csv(tmp_path, CSV_SCHEMA),
        )

    def test_schema_with_a_trailing_shape(self, tmp_path: Path):
        path = tmp_path / "table.csv"
        _ = path.write_text("start,stop,actor,pose\n0,1,a,2\n")
        schema = CSV_SCHEMA.column("pose", float, (17, 2))
        assert_raises(
            TypeError,
            (
                "column 'pose' has the trailing shape (17, 2) in the schema, but a CSV "
                "file has one value per row and column"
            ),
            lambda: QuantizedIntervalTable.from_csv(path, schema),
        )

    def test_label_of_a_dtype_without_categories(self, tmp_path: Path):
        path = tmp_path / "table.csv"
        _ = path.write_text("start,stop,actor\n0,1,ann\n")
        assert_raises(
            ValueError,
            (
                f"cannot read '{path}': CSV parse errors (1 issue):\n"
                "  column 'actor': unknown categories [\"ann\"]"
            ),
            lambda: QuantizedIntervalTable.from_csv(path, CSV_SCHEMA),
        )


class TestNegativeArguments:
    def test_argument_is_named(self, tmp_path: Path):
        path = tmp_path / "table.arrow"
        for table in (
            IntervalTable(np.zeros(3), np.ones(3)),
            QuantizedIntervalTable(np.array([0, 2, 4]), np.array([1, 3, 5])),
        ):
            table.to_file(path)
            calls: dict[str, Callable[[], object]] = {
                "start": lambda: table.slice(-1, 2),
                "stop": lambda: table.slice(0, -1),
                "a bound in ranges": lambda: table.select_ranges([(0, 1), (-1, 2)]),
                "mmap_threshold": lambda: table.from_file(path, mmap_threshold=-1),
            }
            for argument, call in calls.items():
                assert_raises(
                    ValueError, f"{argument} must not be negative, got -1", call
                )
