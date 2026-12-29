from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from tests.tabular_intervals.conftest import categorical_column
from vassi.columnar_store import DTypeError, Schema
from vassi.columnar_store.dtype import (
    CategoricalDType,
    DType,
    FloatDType,
    IntDType,
)
from vassi.columnar_store.store import Column, ColumnBuffer, DataStore
from vassi.columnar_store.view import CollectionView
from vassi.tabular_intervals import QuantizedIntervalTable

_BOUNDS = {"start": np.array([0, 10]), "stop": np.array([5, 15])}


def _non_scalar_column(dtype: DType) -> Column:
    """A column of shape (2, 2) under `dtype`, filled with its zero value."""
    buffer = ColumnBuffer(dtype, (2, 2))
    if isinstance(dtype, CategoricalDType):
        buffer.extend(dtype.encode_array(np.array(["a", "a", "a", "a"])).reshape(2, 2))
    elif isinstance(dtype, FloatDType):
        buffer.extend(np.zeros((2, 2)))
    else:
        buffer.extend(np.zeros((2, 2), dtype=np.int64))
    return buffer.into_column()


def _store_with_non_scalar_column(name: str, dtype: DType) -> DataStore:
    """Two intervals in a store whose column `name` has shape (2, 2).

    Name a bound column ("start" or "stop") to give that bound trailing
    dimensions. Any other name adds a metadata column beside scalar bounds.
    """
    keys = list(_BOUNDS) if name in _BOUNDS else [*_BOUNDS, name]
    schema = Schema()
    for key in keys:
        element = int if key in _BOUNDS else dtype
        schema = schema.column(key, element, (2,) if key == name else ())
    store = DataStore(schema)
    for key in keys:
        if key == name:
            store = store.with_column(key, _non_scalar_column(dtype))
            continue
        buffer = ColumnBuffer(IntDType(), (2,))
        buffer.extend(_BOUNDS[key])
        store = store.with_column(key, buffer.into_column())
    return store


_ROW_READERS: list[tuple[str, Callable[[QuantizedIntervalTable], object]]] = [
    ("repr", repr),
    ("repr_html", lambda table: table._repr_html_()),
    ("sort", lambda table: table.sort()),
    ("merge", lambda table: table.merge()),
    ("check", lambda table: table.check()),
    ("aggregate", lambda table: table.aggregate(max_gap=0)),
]


@pytest.mark.parametrize("bound", list(_BOUNDS))
def test_non_scalar_bound_column_is_rejected_at_construction(bound: str):
    store = _store_with_non_scalar_column(bound, IntDType())
    with pytest.raises(ValueError, match=f"column '{bound}' has shape"):
        _ = QuantizedIntervalTable.from_view(store.as_view())


@pytest.mark.parametrize(
    "read",
    [reader for _, reader in _ROW_READERS],
    ids=[name for name, _ in _ROW_READERS],
)
def test_non_scalar_metadata_column_never_panics(
    read: Callable[[QuantizedIntervalTable], object],
):
    # from_view accepts a non-scalar metadata column, and each operation below
    # then reads one. A PanicException subclasses BaseException and escapes the
    # guard, failing this test. A rejection is an acceptable outcome.
    store = _store_with_non_scalar_column("meta", IntDType())
    table = QuantizedIntervalTable.from_view(store.as_view())
    try:
        _ = read(table)
    except (ValueError, TypeError):
        pass


_GROUPING_METHODS: list[
    tuple[str, Callable[[QuantizedIntervalTable, list[str]], object]]
] = [
    ("check", lambda table, keys: table.check(keys)),
    ("check_sorted", lambda table, keys: table.check_sorted(keys)),
    ("sort", lambda table, keys: table.sort(keys)),
    ("merge", lambda table, keys: table.merge(keys)),
    ("merge_condition", lambda table, keys: table.merge(condition=keys)),
    ("clip", lambda table, keys: table.clip((0, 20), keys)),
    ("clip_per_group", lambda table, keys: table.clip(table, keys)),
    ("densify", lambda table, keys: table.densify(keys, defaults={"meta": 0})),
    ("resolve", lambda table, keys: table.resolve("start", group_by=keys)),
    ("aggregate", lambda table, keys: table.aggregate(0, keys)),
    ("partition_by", lambda table, keys: table.partition_by(keys)),
    ("partition_by_sorted", lambda table, keys: table.partition_by_sorted(keys)),
]


@pytest.mark.parametrize("n_rows", [0, 2])
@pytest.mark.parametrize(
    "group",
    [method for _, method in _GROUPING_METHODS],
    ids=[name for name, _ in _GROUPING_METHODS],
)
def test_grouping_methods_raise_the_same_class(
    group: Callable[[QuantizedIntervalTable, list[str]], object], n_rows: int
):
    scalar = QuantizedIntervalTable(_BOUNDS["start"], _BOUNDS["stop"])
    float_column = scalar.with_column("meta", np.array([1.5, 2.5])).slice(0, n_rows)
    store = _store_with_non_scalar_column("meta", IntDType())
    non_scalar = QuantizedIntervalTable.from_view(store.as_view()).slice(0, n_rows)

    with pytest.raises(KeyError, match="absent"):
        _ = group(float_column, ["absent"])
    for table in (float_column, non_scalar):
        with pytest.raises(DTypeError, match="meta"):
            _ = group(table, ["meta"])


@pytest.mark.parametrize("n_rows", [0, 2])
@pytest.mark.parametrize("value", [0, 0.0, "a"])
def test_absent_background_column_raises_key_error(
    value: int | float | str, n_rows: int
):
    table = QuantizedIntervalTable(_BOUNDS["start"], _BOUNDS["stop"])
    with pytest.raises(KeyError, match="absent"):
        _ = table.slice(0, n_rows).aggregate(0, background=("absent", value))


@pytest.mark.parametrize("n_rows", [0, 2])
def test_background_value_of_another_type_raises_type_error(n_rows: int):
    table = QuantizedIntervalTable(_BOUNDS["start"], _BOUNDS["stop"])
    with pytest.raises(TypeError):
        _ = table.slice(0, n_rows).aggregate(0, background=("start", 0.0))


@pytest.mark.parametrize("n_rows", [0, 1, 2])
def test_non_scalar_metadata_column_raises_dtype_error(n_rows: int):
    store = _store_with_non_scalar_column("meta", IntDType())
    table = QuantizedIntervalTable.from_view(store.as_view()).slice(0, n_rows)
    with pytest.raises(DTypeError, match="column 'meta' has shape"):
        _ = table.resolve("start")
    all_defaults: list[dict[str, int | float | str]] = [{"meta": 0}, {"meta": 0.5}, {}]
    for defaults in all_defaults:
        with pytest.raises(DTypeError, match="column 'meta' has shape"):
            _ = table.densify(defaults=defaults)


@pytest.mark.parametrize("value", [0, 0.5, "a"])
def test_default_for_an_absent_column_raises_key_error(value: int | float | str):
    table = QuantizedIntervalTable(_BOUNDS["start"], _BOUNDS["stop"])
    with pytest.raises(KeyError, match="no column 'absent'; the table has"):
        _ = table.densify(defaults={"absent": value})


def _grouped_table(
    **groups: list[int] | tuple[list[str], list[int]],
) -> QuantizedIntervalTable:
    """Two intervals with a group column for each argument.

    A list holds integer ids. A pair holds the categories and the codes.
    """
    table = QuantizedIntervalTable(_BOUNDS["start"], _BOUNDS["stop"])
    for name, values in groups.items():
        if isinstance(values, tuple):
            labels, codes = values
            column = categorical_column(labels, np.array(codes, dtype=np.uint8))
        else:
            column = np.array(values)
        table = table.with_column(name, column)
    return table


_MISTAKES_IN_BOUNDS: list[
    tuple[
        str,
        tuple[int, int] | QuantizedIntervalTable,
        list[str] | None,
        type[Exception],
        str,
    ]
] = [
    ("inverted", (9, 1), None, ValueError, "invalid bounds"),
    ("inverted_and_absent", (9, 1), ["absent"], ValueError, "invalid bounds"),
    ("table_without_group_by", _grouped_table(g=[1, 2]), None, ValueError, "group_by"),
    ("absent", _grouped_table(g=[1, 2]), ["absent"], KeyError, "'absent'"),
    ("absent_in_bounds", _grouped_table(), ["g"], KeyError, "'g'"),
    (
        "repeated_group",
        _grouped_table(g=[1, 1]),
        ["g"],
        ValueError,
        "several rows for g 1",
    ),
    (
        "repeated_group_and_other_categories",
        _grouped_table(g=[1, 1], label=(["b", "a"], [0, 0])),
        ["g", "label"],
        ValueError,
        "categorical column 'label'",
    ),
    (
        "int_against_categorical",
        _grouped_table(label=[1, 2]),
        ["label"],
        ValueError,
        "^group column 'label' is categorical in the table and int64 in the bounds$",
    ),
    (
        "categorical_against_int",
        _grouped_table(g=(["a", "b"], [0, 1])),
        ["g"],
        ValueError,
        "^group column 'g' is int64 in the table and categorical in the bounds$",
    ),
]


@pytest.mark.parametrize("n_rows", [0, 2])
@pytest.mark.parametrize(
    ("bounds", "group_by", "error", "message"),
    [mistake[1:] for mistake in _MISTAKES_IN_BOUNDS],
    ids=[mistake[0] for mistake in _MISTAKES_IN_BOUNDS],
)
def test_clip_and_densify_report_the_same_mistake(
    bounds: tuple[int, int] | QuantizedIntervalTable,
    group_by: list[str] | None,
    error: type[Exception],
    message: str,
    n_rows: int,
):
    table = _grouped_table(g=[1, 2], label=(["a", "b"], [0, 1])).slice(0, n_rows)
    with pytest.raises(error, match=message):
        _ = table.clip(bounds, group_by)
    # The missing default for "label" is a second mistake.
    with pytest.raises(error, match=message):
        _ = table.densify(group_by, within=bounds)


def test_bounds_table_without_group_by_message():
    table = QuantizedIntervalTable(_BOUNDS["start"], _BOUNDS["stop"])
    with pytest.raises(ValueError, match="^bounds given as a table require group_by$"):
        _ = table.clip(table)


def test_to_csv_rejects_a_non_scalar_column_and_leaves_the_file(tmp_path: Path):
    store = _store_with_non_scalar_column("meta", IntDType())
    table = QuantizedIntervalTable.from_view(store.as_view())
    path = tmp_path / "table.csv"
    _ = path.write_text("earlier content")
    with pytest.raises(DTypeError, match="column 'meta' has shape"):
        table.to_csv(path)
    assert path.read_text() == "earlier content"


def test_repr_names_the_shape_of_a_non_scalar_column():
    store = _store_with_non_scalar_column("meta", IntDType())
    text = repr(QuantizedIntervalTable.from_view(store.as_view()))
    assert "int (2, 2)" in text
    assert "\u2026" in text


class TestConstruction:
    def test_new(self):
        t = QuantizedIntervalTable(np.array([0, 10, 20]), np.array([5, 15, 25]))
        assert len(t) == 3

    def test_start_stop(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        np.testing.assert_array_equal(t.start, [0, 10])
        np.testing.assert_array_equal(t.stop, [5, 15])

    def test_invalid_duration(self):
        with pytest.raises(ValueError, match="start.*stop"):
            _ = QuantizedIntervalTable(np.array([10]), np.array([5]))

    def test_length_mismatch(self):
        with pytest.raises(ValueError):
            _ = QuantizedIntervalTable(np.array([0, 10]), np.array([5]))

    def test_empty(self):
        empty = np.array([], dtype=np.int64)
        t = QuantizedIntervalTable(empty, empty)
        assert len(t) == 0

    def test_from_view(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t2 = QuantizedIntervalTable.from_view(t.as_view())
        assert len(t2) == 2


class TestSharedOps:
    def _make(self):
        return QuantizedIntervalTable(np.array([20, 0, 10]), np.array([25, 5, 15]))

    def test_sort(self):
        t = self._make().sort()
        np.testing.assert_array_equal(t.start, [0, 10, 20])

    def test_with_sorted_start(self):
        t = self._make().with_sorted_start()
        np.testing.assert_array_equal(t.start, [0, 10, 20])

    def test_check_valid(self):
        t = QuantizedIntervalTable(np.array([0, 10, 20]), np.array([5, 15, 25]))
        t.check()  # should not raise

    def test_check_overlapping(self):
        t = QuantizedIntervalTable(np.array([0, 3]), np.array([5, 8]))
        with pytest.raises(ValueError, match="overlap"):
            t.check()

    def test_check_sorted_names_an_unsorted_table(self):
        t = QuantizedIntervalTable(np.array([10, 0]), np.array([15, 5]))
        with pytest.raises(ValueError, match="^intervals are not sorted by start: "):
            t.check_sorted()
        t.check()

    def test_merge(self):
        t = QuantizedIntervalTable(np.array([0, 4]), np.array([5, 10]))
        merged = t.merge()
        assert len(merged) == 1

    def test_clip_uniform(self):
        t = QuantizedIntervalTable(np.array([0, 10, 20]), np.array([5, 15, 25]))
        clipped = t.clip(bounds=(5, 20))
        assert all(s >= 5 for s in clipped.start)
        assert all(e <= 20 for e in clipped.stop)

    def test_select_mask(self):
        t = QuantizedIntervalTable(np.array([0, 10, 20]), np.array([5, 15, 25]))
        selected = t.select_mask(np.array([True, False, True]))
        assert len(selected) == 2

    def test_select_indices(self):
        t = QuantizedIntervalTable(np.array([0, 10, 20]), np.array([5, 15, 25]))
        selected = t.select_indices(np.array([2, 0], dtype=np.int64))
        assert len(selected) == 2
        np.testing.assert_array_equal(selected.start, [20, 0])

    def test_column(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        np.testing.assert_array_equal(t.column("start"), [0, 10])

    def test_as_view(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        v = t.as_view()
        assert isinstance(v, CollectionView)
        assert len(v) == 2

    def test_repr(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        assert "QuantizedIntervalTable" in repr(t)


class TestIntegerOnly:
    def test_densify(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        dense = t.densify()
        assert len(dense) >= 2  # gaps filled

    def test_densify_default_wrong_dtype(self):
        """A default names the element type its column wants and the one given."""
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t = t.with_column("score", np.array([100, 200], dtype=np.int64))
        with pytest.raises(
            TypeError,
            match=(
                r"^default for column 'score' has wrong type: "
                r"expected int64, got float64$"
            ),
        ):
            _ = t.densify(defaults={"score": 1.5})

    def test_resolve(self):
        # Create overlapping intervals with priority
        t = QuantizedIntervalTable(np.array([0, 3]), np.array([5, 8]))
        t = t.with_column("priority", np.array([1, 2], dtype=np.int64))
        resolved = t.resolve("priority")
        # Should have no overlaps
        resolved.check()

    @pytest.mark.parametrize("order", ["higher", "lower"])
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_resolve_refuses_a_nan_priority(
        self, order: Literal["higher", "lower"], sign: float
    ):
        t = QuantizedIntervalTable(np.array([0, 3, 4]), np.array([5, 8, 9]))
        nan = np.copysign(np.nan, sign)
        t = t.with_column("p", np.array([1.0, nan, nan]))
        with pytest.raises(
            ValueError, match="^priority column 'p' has NaN, first in row 1$"
        ):
            _ = t.resolve("p", priority_order=order)

    def test_resolve_order_of_rows_with_equal_metadata(self):
        t = QuantizedIntervalTable(np.array([20, 0, 10]), np.array([25, 5, 15]))
        t = t.with_column("p", np.array([1, 1, 0]))
        assert t.resolve("p").start.tolist() == [10, 0, 20]
        assert t.resolve("p", drop_partial=True).start.tolist() == [10, 20, 0]

    def test_aggregate(self):
        t = QuantizedIntervalTable(np.array([0, 2, 10, 12]), np.array([1, 3, 11, 13]))
        bouts, _ = t.aggregate(max_gap=3)
        assert len(bouts) == 2  # two bouts separated by gap > 3

    def test_aggregate_measures_the_gap_from_the_furthest_stop(self):
        # (5, 10) sits inside (0, 100), which reaches to within one uncovered
        # timestamp of (102, 110), so all three intervals form one bout.
        t = QuantizedIntervalTable(np.array([0, 5, 102]), np.array([100, 10, 110]))
        bouts, _ = t.aggregate(max_gap=1)
        np.testing.assert_array_equal(bouts.start, [0])
        np.testing.assert_array_equal(bouts.stop, [110])

    def test_aggregate_all_background_bouts_resolve(self):
        # Every interval is background, so the bouts table comes back empty and
        # must still carry the group column for the resolve that follows.
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t = t.with_column("actor", np.array([0, 0], dtype=np.int64))
        bouts, _ = t.aggregate(max_gap=0, group_by=["actor"], background=("actor", 0))
        assert len(bouts) == 0
        assert len(bouts.resolve("bout_id", group_by=["actor"])) == 0

    def test_aggregate_absent_group_column_message(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        with pytest.raises(KeyError, match="no column 'actor'; the table has"):
            _ = t.aggregate(max_gap=0, group_by=["actor"])

    def test_aggregate_float_group_column_message(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t = t.with_column("actor", np.array([1.5, 2.5]))
        with pytest.raises(
            DTypeError, match="column 'actor' has dtype FloatDType; a discrete"
        ):
            _ = t.aggregate(max_gap=0, group_by=["actor"])

    def test_aggregate_negative_max_gap_admits_only_deep_enough_overlap(self):
        # The second interval runs past the first, so the count the rule
        # measures is the overlap between them.
        for k in (1, 2, 3):
            for overlap, expected in ((k - 1, 2), (k, 1)):
                t = QuantizedIntervalTable(
                    np.array([0, 11 - overlap]), np.array([10, 20])
                )
                bouts, _ = t.aggregate(max_gap=-k)
                assert len(bouts) == expected, f"max_gap={-k}, overlap={overlap}"

    def test_aggregate_negative_max_gap_parts_a_contained_interval(self):
        # (5, 6) sits inside (0, 10), its start six timestamps inside the
        # bout's reach.
        t = QuantizedIntervalTable(np.array([0, 5]), np.array([10, 6]))
        np.testing.assert_array_equal(t.aggregate(max_gap=-6)[0].start, [0])
        np.testing.assert_array_equal(t.aggregate(max_gap=-7)[0].start, [0, 5])

    def test_aggregate_bout_ids_restart_in_each_group(self):
        # Three rows carry bout_id 0 in three different groups, so the pair
        # (group key, bout_id) is what identifies a bout.
        t = QuantizedIntervalTable(
            np.array([0, 10, 0, 10, 0]), np.array([5, 15, 5, 15, 5])
        )
        t = t.with_column("dyad", np.array([0, 0, 1, 1, 0], dtype=np.int64))
        t = t.with_column("kind", np.array([1, 1, 1, 1, 0], dtype=np.int64))
        bouts, tagged = t.aggregate(max_gap=0, group_by=["dyad", "kind"])
        assert tagged.column("bout_id").tolist() == [0, 1, 0, 1, 0]
        assert len(bouts) == 5
        assert sorted(set(bouts.column("bout_id").tolist())) == [0, 1]

    def test_aggregate_tags_background_rows_with_minus_one(self):
        t = QuantizedIntervalTable(np.array([0, 10, 20]), np.array([5, 15, 25]))
        t = t.with_column("kind", np.array([1, 1, 0], dtype=np.int64))
        _, tagged = t.aggregate(max_gap=20, background=("kind", 0))
        assert tagged.column("bout_id").tolist() == [0, 0, -1]

    def test_aggregate_categorical_background_takes_the_label(self):
        dtype = CategoricalDType(["background", "chase"])
        schema = (
            Schema()
            .column("start", int, ())
            .column("stop", int, ())
            .column("category", dtype, ())
        )
        store = DataStore(schema)
        for key, values in [("start", np.array([0, 10])), ("stop", np.array([5, 15]))]:
            buffer = ColumnBuffer(IntDType(), (2,))
            buffer.extend(values)
            store = store.with_column(key, buffer.into_column())
        category = ColumnBuffer(dtype, (2,))
        category.extend(dtype.encode_array(np.array(["background", "chase"])))
        store = store.with_column("category", category.into_column())
        t = QuantizedIntervalTable.from_view(store.as_view())

        bouts, _ = t.aggregate(max_gap=0, background=("category", "background"))
        assert len(bouts) == 1

        with pytest.raises(TypeError, match="expected a category label"):
            _ = t.aggregate(max_gap=0, background=("category", 0))

    def test_aggregate_non_scalar_group_column_message(self):
        # with_column rejects a non-scalar column, so a table can only carry one
        # by way of a store built column by column.
        store = _store_with_non_scalar_column("actor", IntDType())
        t = QuantizedIntervalTable.from_view(store.as_view())
        with pytest.raises(ValueError, match="column 'actor' has shape"):
            _ = t.aggregate(max_gap=0, group_by=["actor"])

    def test_aggregate_non_scalar_background_column_message(self):
        # Each element type reaches the row through its own branch of the
        # background filter.
        for name, dtype, background in [
            ("actor", IntDType(), 0),
            ("score", FloatDType(), 0.0),
            ("label", CategoricalDType(["a", "b"]), "a"),
        ]:
            store = _store_with_non_scalar_column(name, dtype)
            t = QuantizedIntervalTable.from_view(store.as_view())
            with pytest.raises(ValueError, match=f"column '{name}' has shape"):
                _ = t.aggregate(max_gap=0, background=(name, background))

    def test_dequantize(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        from vassi.tabular_intervals import IntervalTable

        ft = t.dequantize(0.1)
        assert isinstance(ft, IntervalTable)
        np.testing.assert_array_almost_equal(ft.start, [0.0, 1.0])


class TestPartitionBy:
    def _grouped(self) -> QuantizedIntervalTable:
        t = QuantizedIntervalTable(
            np.array([0, 10, 20, 30]),
            np.array([5, 15, 25, 35]),
        )
        return t.with_column("g", np.array([0, 0, 1, 1], dtype=np.int64))

    def test_partition_by_accepts_keys_keyword(self):
        parts = self._grouped().partition_by(keys=["g"])
        assert len(parts) == 2

    def test_partition_by_sorted_accepts_keys_keyword(self):
        parts = self._grouped().partition_by_sorted(keys=["g"])
        assert len(parts) == 2


class TestRowRanges:
    _TABLE: QuantizedIntervalTable = QuantizedIntervalTable(
        np.array([0, 10, 20]), np.array([5, 15, 25])
    )

    @pytest.mark.parametrize("bounds", [(2, 1), (-1, 1), (0, -1), (0, 4)])
    def test_invalid_range_raises_value_error(self, bounds: tuple[int, int]):
        with pytest.raises(ValueError):
            _ = self._TABLE.slice(*bounds)
        with pytest.raises(ValueError):
            _ = self._TABLE.select_ranges([(0, 1), bounds])

    def test_ranges_may_overlap_and_come_in_any_order(self):
        picked = self._TABLE.select_ranges([(1, 3), (0, 2)])
        assert picked.start.tolist() == [10, 20, 0, 10]


class TestSelectionDtypeErrors:
    """A rejected selection array names the parameter and what arrived."""

    def test_select_mask_wrong_dtype(self):
        t = QuantizedIntervalTable(np.array([0, 10, 20]), np.array([5, 15, 25]))
        with pytest.raises(
            TypeError,
            match=(
                r"^mask must be a 1-D array of dtype bool, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            _ = t.select_mask(np.array([1, 0, 1], dtype=np.int64))  # pyright: ignore[reportArgumentType]

    def test_select_indices_wrong_dtype(self):
        t = QuantizedIntervalTable(np.array([0, 10, 20]), np.array([5, 15, 25]))
        with pytest.raises(
            TypeError,
            match=(
                r"^indices must be a 1-D array of dtype int64 or uint64, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            _ = t.select_indices(np.array([2.0, 0.0]))
