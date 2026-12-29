"""The texts of the errors, which name the argument, the value and what is allowed."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from vassi.columnar_store import Schema
from vassi.columnar_store.dtype import CategoricalDType, DType
from vassi.columnar_store.store import Column, ColumnBuffer, DataStore
from vassi.columnar_store.view import CollectionView


def column_of(*values: int) -> Column:
    buffer = ColumnBuffer(int, (len(values),))
    buffer.extend(np.array(values, dtype=np.int64))
    return buffer.into_column()


@pytest.fixture
def store() -> DataStore:
    """Three rows of ``x`` and ``y``, and a declared column ``z`` without data."""
    schema = Schema()
    for name in ["x", "y", "z"]:
        schema = schema.column(name, int, None)
    return (
        DataStore(schema)
        .with_column("x", np.array([1, 2, 3]))
        .with_column("y", np.array([4, 5, 6]))
    )


class TestMissingColumns:
    def assert_raises(self, message: str, *calls: Callable[[], object]) -> None:
        for call in calls:
            with pytest.raises(KeyError) as error:
                _ = call()
            assert error.value.args == (message,)

    def test_not_in_the_schema(self, store: DataStore):
        self.assert_raises(
            "no column 'q'; the schema has the columns 'x', 'y', 'z'",
            lambda: store.schema.dtype_for("q"),
            lambda: store.schema.shape_for("q"),
            lambda: store.schema.select_keys(["x", "q"]),
            lambda: store.schema.buffer("q", 3),
            lambda: store.select_columns(["x", "q"]),
            lambda: store.as_view().select_columns(["x", "q"]),
            lambda: store.as_view().partition_by(["q"]),
            lambda: store.as_view().partition_by_sorted(["q"]),
            lambda: store.with_column("q", np.array([1, 2, 3])),
            lambda: store.with_column("q", column_of(1, 2, 3)),
        )

    def test_not_in_the_store(self, store: DataStore):
        self.assert_raises(
            "no column 'q'; the store has the columns 'x', 'y'",
            lambda: store.column("q"),
            lambda: store.as_view().column("q"),
            lambda: store.with_replaced_column("q", np.array([1, 2, 3])),
            lambda: store.with_replaced_column("q", column_of(1, 2, 3)),
        )

    def test_declared_without_data(self, store: DataStore):
        self.assert_raises(
            (
                "no data for column 'z', which the schema declares; "
                "the store has the columns 'x', 'y'"
            ),
            lambda: store.column("z"),
            lambda: store.as_view().column("z"),
            lambda: store.as_view().partition_by(["z"]),
            lambda: store.with_replaced_column("z", np.array([1, 2, 3])),
            lambda: store.with_replaced_column("z", column_of(1, 2, 3)),
            lambda: DataStore.concatenate([store, store]),
        )

    def test_not_in_a_row(self, store: DataStore):
        row = store.as_view().row(0)
        self.assert_raises(
            "no column 'q'; the row has the columns 'x', 'y'", lambda: row.get("q")
        )

    @pytest.mark.parametrize(
        ("count", "listed"),
        [
            (0, "is empty"),
            (1, "has the column 'c00'"),
            (10, "has the columns " + ", ".join(f"'c{i:02}'" for i in range(10))),
            (11, "'c08', 'c09' and 1 other"),
            (13, "'c08', 'c09' and 3 others"),
        ],
    )
    def test_number_of_columns(self, count: int, listed: str):
        schema = Schema()
        for i in range(count):
            schema = schema.column(f"c{i:02}", int, None)
        with pytest.raises(KeyError, match=f"no column 'q'; the schema .*{listed}\"$"):
            _ = schema.dtype_for("q")


class TestColumnData:
    @pytest.mark.parametrize(
        ("labels", "message"),
        [
            (
                ["a", "z"],
                (
                    "column 'side' has other categories: code 1 stands for 'b' in the "
                    "schema and for 'z' in the data"
                ),
            ),
            (
                ["a"],
                (
                    "column 'side' has other categories: code 1 stands for 'b' in the "
                    "schema and for no category in the data"
                ),
            ),
            (
                None,
                (
                    "column 'side' has dtype categorical in the schema and int64 "
                    "in the data"
                ),
            ),
        ],
    )
    def test_column_of_another_dtype(self, labels: list[str] | None, message: str):
        store = DataStore(Schema().column("side", CategoricalDType(["a", "b"]), None))
        dtype = int if labels is None else CategoricalDType(labels)
        data = ColumnBuffer(dtype, (0,)).into_column()
        with pytest.raises(TypeError) as error:
            _ = store.with_column("side", data)
        assert error.value.args == (message,)


def store_of(**columns: NDArray[np.int64] | NDArray[np.float64]) -> DataStore:
    schema = Schema()
    for name, values in columns.items():
        dtype = float if values.dtype == np.float64 else int
        schema = schema.column(name, dtype, values.shape[1:])
    store = DataStore(schema)
    for name, values in columns.items():
        store = store.with_column(name, values)
    return store


def categorical_store(*labels: str) -> DataStore:
    dtype = CategoricalDType(list(labels))
    column = ColumnBuffer(dtype, (0,)).into_column()
    return DataStore(Schema().column("side", dtype, None)).with_column("side", column)


INTEGERS = np.array([1, 2])
SCHEMA_DIFFERENCES = [
    (
        store_of(x=INTEGERS, y=INTEGERS),
        store_of(x=INTEGERS),
        "column 'y' is in {} and not in {}",
    ),
    (
        store_of(x=INTEGERS),
        store_of(x=np.array([1.0, 2.0])),
        "column 'x' has dtype int64 in {} and float64 in {}",
    ),
    (
        store_of(x=INTEGERS),
        store_of(x=np.array([[1, 2, 3]])),
        "column 'x' has the trailing shape () in {} and (3,) in {}",
    ),
    (
        categorical_store("a", "b"),
        categorical_store("b", "a"),
        (
            "column 'side' has other categories: code 0 stands for 'a' in {} "
            "and for 'b' in {}"
        ),
    ),
]


class TestDifferentSchemas:
    @pytest.mark.parametrize(("first", "other", "difference"), SCHEMA_DIFFERENCES)
    def test_concatenate(self, first: DataStore, other: DataStore, difference: str):
        message = (
            "cannot concatenate items with different columns: "
            + difference.format("item 0", "item 2")
        )
        with pytest.raises(ValueError) as error:
            _ = DataStore.concatenate([first, first, other])
        assert error.value.args == (message,)
        with pytest.raises(ValueError) as error:
            _ = CollectionView.concatenate(
                [first.as_view(), first.as_view(), other.as_view()]
            )
        assert error.value.args == (message,)

    def test_concatenate_an_additional_column(self):
        with pytest.raises(
            ValueError, match="column 'y' is in item 1 and not in item 0$"
        ):
            _ = DataStore.concatenate(
                [store_of(x=INTEGERS), store_of(x=INTEGERS, y=INTEGERS)]
            )

    @pytest.mark.parametrize(("store", "other", "difference"), SCHEMA_DIFFERENCES)
    def test_with_schema(self, store: DataStore, other: DataStore, difference: str):
        places = ("the present schema", "the new one")
        with pytest.raises(ValueError) as error:
            _ = store.with_schema(other.schema)
        assert error.value.args == (
            (
                "the new schema must declare every column of the present one: "
                + difference.format(*places)
            ),
        )

    def test_concatenate_nothing(self):
        for concatenate in (DataStore.concatenate, CollectionView.concatenate):
            with pytest.raises(ValueError) as error:
                _ = concatenate([])
            assert error.value.args == (
                "cannot concatenate an empty list, pass at least one item",
            )


class TestRows:
    @pytest.mark.parametrize("rows", [1, 3])
    def test_index_of_a_row_that_is_not_there(self, rows: int):
        store = store_of(x=np.arange(rows))
        view = store.as_view()
        selections: list[Callable[[], object]] = [
            lambda: view.row(rows),
            lambda: view.select_indices(np.array([0, rows])),
            lambda: store.gather(np.array([0, rows])),
            lambda: store.reorder(np.array([0, rows])),
        ]
        noun = "row" if rows == 1 else "rows"
        for select in selections:
            with pytest.raises(ValueError) as error:
                _ = select()
            assert error.value.args == (
                (
                    f"index {rows} is out of range for {rows} {noun}; "
                    f"the last row has the index {rows - 1}"
                ),
            )

    def test_index_without_rows(self):
        with pytest.raises(ValueError, match="^index 0 is out of range for 0 rows$"):
            _ = store_of(x=INTEGERS[:0]).as_view().row(0)

    def test_stop_after_the_last_row(self, store: DataStore):
        view = store.as_view()
        selections: list[Callable[[], object]] = [
            lambda: view.slice(0, 7),
            lambda: store.slice(0, 7),
            lambda: view.select_ranges([(0, 1), (2, 7)]),
            lambda: view.select_composed([[(0, 7)]]),
        ]
        for select in selections:
            with pytest.raises(ValueError) as error:
                _ = select()
            assert error.value.args == (
                "stop 7 is out of range for 3 rows; it can be at most 3",
            )

    def test_mask_of_another_length(self, store: DataStore):
        with pytest.raises(ValueError) as error:
            _ = store.as_view().select_mask(np.ones(2, dtype=np.bool_))
        assert error.value.args == (
            "mask has length 2, expected 3, one value for each row",
        )

    def test_column_of_another_length(self, store: DataStore):
        message = "column '{}' has length 2, expected 3, one value for each row"
        with pytest.raises(ValueError) as error:
            _ = store.with_column("z", INTEGERS)
        assert error.value.args == (message.format("z"),)
        with pytest.raises(ValueError) as error:
            _ = store.with_replaced_column("x", INTEGERS)
        assert error.value.args == (message.format("x"),)

    def test_inner_view_of_another_store(self, store: DataStore):
        with pytest.raises(ValueError) as error:
            _ = store.as_view().relative_selector(store_of(x=INTEGERS).as_view())
        assert error.value.args == (
            "inner is a view of another store; both views must belong to one store",
        )

    @pytest.mark.parametrize("outer", [[(0, 2)], [(0, 1), (1, 2)], [(1, 2), (0, 1)]])
    @pytest.mark.parametrize("inner", [[(0, 3)], [(1, 3)], [(2, 3), (0, 1)]])
    def test_inner_view_with_other_rows(
        self,
        store: DataStore,
        outer: list[tuple[int, int]],
        inner: list[tuple[int, int]],
    ):
        view = store.as_view()
        with pytest.raises(ValueError) as error:
            _ = view.select_ranges(outer).relative_selector(view.select_ranges(inner))
        assert error.value.args == (
            "inner contains row 2 of the store, which is not in this view",
        )

    def test_group_in_two_places(self):
        side = CategoricalDType(["left", "right"])
        schema = Schema().column("side", side, None).column("id", int, None)
        view = (
            DataStore(schema)
            .with_column("side", np.array([0, 1, 1, 0], dtype=np.uint8))
            .with_column("id", np.array([7, 7, 7, 7]))
            .as_view()
        )
        for rows, keys, group in [
            (view, ["side", "id"], "side 'left', id 7"),
            (view.select_indices(np.array([1, 0, 2, 3])), ["side"], "side 'right'"),
        ]:
            with pytest.raises(ValueError) as error:
                _ = rows.partition_by_sorted(keys)
            assert error.value.args == (
                (
                    f"the rows of {group} are not next to each other; "
                    "sort the rows by these columns first, or call partition_by, "
                    "which accepts rows in any order"
                ),
            )


class TestNegativeArguments:
    @pytest.fixture
    def calls(
        self, store: DataStore, tmp_path: Path
    ) -> dict[str, list[Callable[[int], object]]]:
        """The functions with an integer argument, by its name in the message."""
        path = tmp_path / "store.arrow"
        store.to_file(path)
        view = store.as_view()
        schema = store.schema
        return {
            "start": [lambda n: store.slice(n, 2), lambda n: view.slice(n, 2)],
            "stop": [lambda n: store.slice(0, n), lambda n: view.slice(0, n)],
            "index": [view.row],
            "a bound in ranges": [lambda n: view.select_ranges([(0, 1), (n, 2)])],
            "a bound in inner_views": [lambda n: view.select_composed([[(0, n)]])],
            "length": [lambda n: schema.buffer("x", n)],
            "count": [lambda n: ColumnBuffer(int, (3,)).fill_repeating(1, count=n)],
            "a length in shape": [
                lambda n: ColumnBuffer(int, (3, n)),
                lambda n: schema.column("new", int, (n,)),
                lambda n: store.buffer(int, (n,)),
            ],
            "mmap_threshold": [
                lambda n: ColumnBuffer(int, (3,), mmap_threshold=n),
                lambda n: schema.buffer("x", 3, mmap_threshold=n),
                lambda n: DataStore.from_file(path, mmap_threshold=n),
            ],
            "threshold": [store.with_mmap_policy],
        }

    @pytest.mark.parametrize(
        ("value", "message"),
        [(-1, "must not be negative, got -1"), (2**64, f"is too large, got {2**64}")],
    )
    def test_argument_is_named(
        self,
        calls: dict[str, list[Callable[[int], object]]],
        value: int,
        message: str,
    ):
        for argument, functions in calls.items():
            for function in functions:
                with pytest.raises(ValueError) as error:
                    _ = function(value)
                assert error.value.args == (f"{argument} {message}",)


LABELS_NEED = (
    "labels need a CategoricalDType with a list of them, for example "
    "CategoricalDType(['a', 'b'])"
)


class TestCategories:
    @pytest.mark.parametrize(
        ("labels", "allowed"),
        [
            ([], "the list of categories is empty"),
            (["a"], "the only valid code is 0"),
            (["a", "b"], "valid codes are 0 to 1"),
        ],
    )
    def test_code_without_a_category(self, labels: list[str], allowed: str):
        dtype = CategoricalDType(labels)
        message = f"categorical code 5 is not valid; {allowed}"
        codes = np.array([5, 5], dtype=np.uint8)
        calls: list[Callable[[], object]] = [
            lambda: dtype.decode(5),
            lambda: dtype.decode_array(codes),
            lambda: ColumnBuffer(dtype, (1,)).append(5),
            lambda: ColumnBuffer(dtype, (2,)).extend(codes),
        ]
        for call in calls:
            with pytest.raises(ValueError) as error:
                _ = call()
            assert error.value.args == (message,)
        store = DataStore(Schema().column("side", dtype, None))
        with pytest.raises(ValueError) as error:
            _ = store.with_column("side", codes)
        assert error.value.args == (f"column 'side': {message}",)

    @pytest.mark.parametrize(
        ("labels", "got"),
        [
            (["a", "b"], "list"),
            ("a", "str"),
            (None, "NoneType"),
            (np.array([["a"], ["b"]]), "a 2-D array of dtype <U1"),
            (np.array("a"), "a 0-D array of dtype <U1"),
            (np.array([0, 1]), "int at index 0"),
            (np.array(["a", 1.5], dtype=np.object_), "float at index 1"),
        ],
    )
    def test_labels_that_are_not_an_array_of_strings(
        self, labels: NDArray[np.str_], got: str
    ):
        with pytest.raises(TypeError) as error:
            _ = CategoricalDType(["a", "b"]).encode_array(labels)
        assert error.value.args == (
            f"labels must be a 1-D array of strings, got {got}",
        )

    @pytest.mark.parametrize(
        ("categories", "allowed"),
        [
            (["approach", "groom"], "the categories are 'approach', 'groom'"),
            (
                [f"c{i}" for i in range(12)],
                (
                    "the categories are 'c0', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', "
                    "'c7', 'c8', 'c9' and 2 others"
                ),
            ),
            ([], "the list of categories is empty"),
        ],
    )
    def test_label_that_is_no_category(self, categories: list[str], allowed: str):
        dtype = CategoricalDType(categories)
        calls: list[Callable[[], object]] = [
            lambda: dtype.encode("Approach"),
            lambda: dtype.encode_array(np.array([*categories, "Approach"])),
        ]
        for call in calls:
            with pytest.raises(ValueError) as error:
                _ = call()
            assert error.value.args == (f"'Approach' is no category; {allowed}",)

    @pytest.mark.parametrize(
        ("dtype", "got"),
        [
            (str, f"the type str; {LABELS_NEED}"),
            (np.str_, f"the type str_; {LABELS_NEED}"),
            (CategoricalDType, f"the type CategoricalDType; {LABELS_NEED}"),
            (np.float32, "the type float32"),
            (DType, "the type DType"),
            ("float", "str"),
            (None, "NoneType"),
        ],
    )
    def test_dtype_of_another_type(
        self, store: DataStore, dtype: type[float], got: str
    ):
        calls: list[Callable[[], object]] = [
            lambda: Schema().column("x", dtype, None),
            lambda: ColumnBuffer(dtype, (1,)),
            lambda: store.buffer(dtype),
        ]
        for call in calls:
            with pytest.raises(TypeError) as error:
                _ = call()
            assert error.value.args == (
                (
                    "expected a dtype (float, int, FloatDType, IntDType, or "
                    f"CategoricalDType), got {got}"
                ),
            )

    def test_base_class_of_the_dtypes(self):
        for arguments in ([], [float]):
            with pytest.raises(TypeError) as error:
                _ = DType(*arguments)
            assert error.value.args == (
                (
                    "DType is the base class of the dtypes and cannot be created; "
                    "use float, int or CategoricalDType([...])"
                ),
            )


class TestFiles:
    def test_file_that_does_not_exist(self, tmp_path: Path):
        path = tmp_path / "no.arrow"
        message = f"cannot read '{path}': No such file or directory (os error 2)"
        for read in (DataStore.from_file, Schema.from_file):
            with pytest.raises(OSError) as error:
                _ = read(path)
            assert error.value.args == (message,)

    def test_file_of_another_format(self, tmp_path: Path):
        path = tmp_path / "table.csv"
        _ = path.write_text("start,stop\n0,1\n")
        with pytest.raises(OSError) as error:
            _ = DataStore.from_file(path)
        assert str(error.value).startswith(
            f"cannot read '{path}': the file is not a valid Arrow IPC file ("
        )

    def test_directory_that_does_not_exist(self, store: DataStore, tmp_path: Path):
        path = tmp_path / "no" / "store.arrow"
        with pytest.raises(OSError) as error:
            store.to_file(path)
        assert error.value.args == (
            f"cannot write '{path}': No such file or directory (os error 2)",
        )

    def test_store_without_data(self, tmp_path: Path):
        path = tmp_path / "store.arrow"
        for schema in (Schema(), Schema().column("x", int, None)):
            with pytest.raises(OSError) as error:
                DataStore(schema).to_file(path)
            assert error.value.args == (
                (
                    f"cannot write '{path}': the store does not contain data, "
                    "add a column first"
                ),
            )
        assert not path.exists()

    def test_scratch_dir_that_does_not_exist(self, store: DataStore, tmp_path: Path):
        scratch = tmp_path / "no"
        mapped = store.with_mmap_policy(0, scratch_dir=scratch)
        calls: list[Callable[[], object]] = [
            lambda: ColumnBuffer(int, (3,), mmap_threshold=0, scratch_dir=scratch),
            lambda: store.schema.buffer("x", 3, mmap_threshold=0, scratch_dir=scratch),
            lambda: mapped.buffer(int),
            lambda: mapped.gather(np.array([0, 1])),
        ]
        for call in calls:
            with pytest.raises(OSError) as error:
                _ = call()
            assert error.value.args == (
                (
                    f"cannot create a temp file in '{scratch}' for a memory-mapped "
                    "column: No such file or directory (os error 2); "
                    "choose another directory with scratch_dir"
                ),
            )


class TestBuffers:
    @pytest.mark.parametrize(
        ("shape", "written", "more", "message"),
        [
            ((2,), 1, 2, "1 of 2 rows written, cannot add 2 more"),
            ((2, 3, 2), 1, 2, "1 of 2 rows written, cannot add 2 more"),
            ((1, 2), 1, 1, "1 of 1 rows written, cannot add 1 more"),
        ],
    )
    def test_too_many_rows(
        self, shape: tuple[int, ...], written: int, more: int, message: str
    ):
        buffer = ColumnBuffer(float, shape)
        buffer.extend(np.zeros((written, *shape[1:])))
        with pytest.raises(ValueError) as error:
            buffer.extend(np.zeros((more, *shape[1:])))
        assert error.value.args == (f"buffer full: {message}",)

    def test_too_many_values(self):
        buffer = ColumnBuffer(float, (2, 3))
        with pytest.raises(ValueError) as error:
            buffer.fill_repeating(np.zeros(2), count=4)
        assert error.value.args == (
            "buffer full: 0 of 6 values written, cannot add 8 more",
        )

    def test_rows_without_values(self):
        with pytest.raises(ValueError, match="0 of 0 values written"):
            ColumnBuffer(float, (2, 0)).fill_repeating(np.zeros(1), count=1)

    def test_missing_rows(self):
        buffer = ColumnBuffer(CategoricalDType(["a"]), (4, 3))
        buffer.fill_repeating(0, count=6)
        with pytest.raises(ValueError) as error:
            _ = buffer.into_column()
        assert error.value.args == ("buffer incomplete: 2 of 4 rows written",)

    def test_missing_values(self):
        buffer = ColumnBuffer(float, (4, 3))
        buffer.fill_repeating(0.0, count=5)
        with pytest.raises(ValueError) as error:
            _ = buffer.into_column()
        assert error.value.args == ("buffer incomplete: 5 of 12 values written",)
