import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from tests._links import require_links
from tests.tabular_intervals.conftest import (
    FLOAT_TABLE_REJECTS_INT,
    QUANTIZED_TABLE_REJECTS_FLOAT,
    categorical_column,
)
from vassi.columnar_store import Schema
from vassi.columnar_store.dtype import DType
from vassi.columnar_store.store import DataStore
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable


class TestArrowIPC:
    def test_roundtrip_float(self, tmp_path: Path):
        t = IntervalTable(np.array([0.0, 1.0]), np.array([0.5, 1.5]))
        path = tmp_path / "test.arrow"
        t.to_file(path)
        t2 = IntervalTable.from_file(path)
        np.testing.assert_array_equal(t2.start, t.start)
        np.testing.assert_array_equal(t2.stop, t.stop)

    def test_roundtrip_integer(self, tmp_path: Path):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        path = tmp_path / "test.arrow"
        t.to_file(path)
        t2 = QuantizedIntervalTable.from_file(path)
        np.testing.assert_array_equal(t2.start, t.start)
        np.testing.assert_array_equal(t2.stop, t.stop)

    def test_roundtrip_with_metadata(self, tmp_path: Path):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t = t.with_column("score", np.array([100, 200], dtype=np.int64))
        path = tmp_path / "test.arrow"
        t.to_file(path)
        t2 = QuantizedIntervalTable.from_file(path)
        np.testing.assert_array_equal(t2.column("score"), [100, 200])

    def test_roundtrip_with_categorical(self, tmp_path: Path):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t = t.with_column(
            "label", categorical_column(["A", "B"], np.array([0, 1], dtype=np.uint8))
        )
        path = tmp_path / "test.arrow"
        t.to_file(path)
        t2 = QuantizedIntervalTable.from_file(path)
        np.testing.assert_array_equal(t2.column("label"), [0, 1])

    def test_from_file_nonexistent_raises(self):
        with pytest.raises(IOError):
            _ = IntervalTable.from_file("/nonexistent/path.arrow")

    def test_from_file_rejects_nan(self, tmp_path: Path, nan_start_store: DataStore):
        path = tmp_path / "nan.arrow"
        nan_start_store.to_file(path)
        with pytest.raises(
            ValueError,
            match=r"^NaN value at row 0: start and stop must not be NaN$",
        ):
            _ = IntervalTable.from_file(path)


class TestCSV:
    def test_roundtrip_float(self, tmp_path: Path):
        schema = Schema().column("start", float, None).column("stop", float, None)
        t = IntervalTable(np.array([0.0, 1.0]), np.array([0.5, 1.5]))
        path = tmp_path / "test.csv"
        t.to_csv(path)
        t2 = IntervalTable.from_csv(path, schema)
        np.testing.assert_array_almost_equal(t2.start, t.start)
        np.testing.assert_array_almost_equal(t2.stop, t.stop)

    def test_roundtrip_integer(self, tmp_path: Path):
        schema = Schema().column("start", int, None).column("stop", int, None)
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        path = tmp_path / "test.csv"
        t.to_csv(path)
        t2 = QuantizedIntervalTable.from_csv(path, schema)
        np.testing.assert_array_equal(t2.start, t.start)
        np.testing.assert_array_equal(t2.stop, t.stop)

    def test_roundtrip_integer_with_metadata(self, tmp_path: Path):
        schema = (
            Schema()
            .column("start", int, None)
            .column("stop", int, None)
            .column("score", int, None)
        )
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t = t.with_column("score", np.array([100, 200], dtype=np.int64))
        path = tmp_path / "test.csv"
        t.to_csv(path)
        t2 = QuantizedIntervalTable.from_csv(path, schema)
        np.testing.assert_array_equal(t2.start, t.start)
        np.testing.assert_array_equal(t2.column("score"), [100, 200])

    def test_roundtrip_csv_with_categorical(self, tmp_path: Path):
        schema = (
            Schema()
            .column("start", int, None)
            .column("stop", int, None)
            .column("label", DType.categorical(["A", "B"]), None)
        )
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t = t.with_column(
            "label", categorical_column(["A", "B"], np.array([0, 1], dtype=np.uint8))
        )
        path = tmp_path / "test.csv"
        t.to_csv(path)
        t2 = QuantizedIntervalTable.from_csv(path, schema)
        np.testing.assert_array_equal(t2.column("label"), [0, 1])

    @pytest.mark.parametrize(
        ("content", "cause"),
        [
            (b"start,stop\n0\n", "malformed CSV"),
            (b"start,stop\n\xff,1\n", "malformed CSV"),
            (b"start,stop,start\n0,1,2\n", "malformed CSV"),
            (b"start,end\n0,1\n", "CSV header mismatch"),
            (b"start,stop\n3,1\n", "the interval in row 0"),
        ],
        ids=[
            "missing-field",
            "not-utf8",
            "repeated-column",
            "other-column",
            "stop-before-start",
        ],
    )
    def test_from_csv_malformed_content_raises_value_error(
        self, tmp_path: Path, content: bytes, cause: str
    ):
        schema = Schema().column("start", int, None).column("stop", int, None)
        path = tmp_path / "test.csv"
        _ = path.write_bytes(content)
        with pytest.raises(
            ValueError, match=re.escape(f"cannot read '{path}': {cause}")
        ):
            _ = QuantizedIntervalTable.from_csv(path, schema)

    @pytest.mark.parametrize(
        ("row", "suggested"), [("0,5", True), ("0,5.5", False), ("0.5,5", False)]
    )
    def test_quantized_table_is_suggested_for_whole_start_and_stop(
        self, tmp_path: Path, row: str, suggested: bool
    ):
        schema = Schema().column("start", float, None).column("stop", float, None)
        path = tmp_path / "test.csv"
        _ = path.write_text(f"start,stop\n{row}\n")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ = IntervalTable.from_csv(path, schema)
        messages = [str(warning.message) for warning in caught]
        assert any("QuantizedIntervalTable" in m for m in messages) is suggested

    def test_from_csv_nonexistent_raises(self):
        schema = Schema().column("start", float, None).column("stop", float, None)
        with pytest.raises(IOError):
            _ = IntervalTable.from_csv("/nonexistent/path.csv", schema)

    def test_to_csv_nonexistent_dir_raises(self):
        t = IntervalTable(np.array([0.0, 1.0]), np.array([0.5, 1.5]))
        with pytest.raises(IOError):
            t.to_csv("/nonexistent/dir/test.csv")

    def test_to_csv_keeps_the_permissions_and_the_link(self, tmp_path: Path):
        require_links(tmp_path)
        path = tmp_path / "test.csv"
        path.touch(0o600)
        mode = path.stat().st_mode
        link = tmp_path / "link.csv"
        link.symlink_to(path)
        IntervalTable(np.array([0.0]), np.array([0.5])).to_csv(link)
        assert path.read_text() == "start,stop\n0,0.5\n"
        assert path.stat().st_mode == mode
        assert link.is_symlink()

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="Windows does not replace a file that Python has open",
    )
    def test_to_csv_does_not_change_an_open_file(self, tmp_path: Path):
        path = tmp_path / "test.csv"
        _ = path.write_text("old")
        with path.open() as reader:
            IntervalTable(np.array([0.0]), np.array([0.5])).to_csv(path)
            assert reader.read() == "old"
        assert list(tmp_path.iterdir()) == [path]


class TestBoundaryDtypeOnRead:
    """Reading a table whose boundaries have the other class's element type."""

    def test_from_file_float_table_rejects_integer_bounds(self, tmp_path: Path):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 20]))
        path = tmp_path / "test.arrow"
        t.to_file(path)
        with pytest.raises(TypeError, match=f"^{FLOAT_TABLE_REJECTS_INT}$"):
            _ = IntervalTable.from_file(path)

    def test_from_file_quantized_table_rejects_float_bounds(self, tmp_path: Path):
        t = IntervalTable(np.array([0.0, 10.0]), np.array([5.0, 20.0]))
        path = tmp_path / "test.arrow"
        t.to_file(path)
        with pytest.raises(TypeError, match=f"^{QUANTIZED_TABLE_REJECTS_FLOAT}$"):
            _ = QuantizedIntervalTable.from_file(path)

    def test_from_csv_float_table_rejects_integer_schema(self, tmp_path: Path):
        schema = Schema().column("start", int, None).column("stop", int, None)
        path = tmp_path / "test.csv"
        _ = path.write_text("start,stop\n0,5\n10,20\n")
        with pytest.raises(TypeError, match=f"^{FLOAT_TABLE_REJECTS_INT}$"):
            _ = IntervalTable.from_csv(path, schema)

    def test_from_csv_quantized_table_rejects_float_schema(self, tmp_path: Path):
        schema = Schema().column("start", float, None).column("stop", float, None)
        path = tmp_path / "test.csv"
        _ = path.write_text("start,stop\n0,5\n10,20\n")
        with pytest.raises(TypeError, match=f"^{QUANTIZED_TABLE_REJECTS_FLOAT}$"):
            _ = QuantizedIntervalTable.from_csv(path, schema)
