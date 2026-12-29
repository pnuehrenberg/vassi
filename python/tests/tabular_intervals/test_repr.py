import re

import numpy as np

from vassi.columnar_store.dtype import DType
from vassi.columnar_store.store import ColumnBuffer
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable


class TestTextRepr:
    def test_basic_quantized(self):
        t = QuantizedIntervalTable(np.array([0, 10, 20]), np.array([5, 15, 25]))
        r = repr(t)
        assert "QuantizedIntervalTable" in r
        assert "3 rows" in r
        assert "start" in r
        assert "stop" in r
        assert "int" in r

    def test_basic_float(self):
        t = IntervalTable(np.array([0.0, 1.0]), np.array([0.5, 1.5]))
        r = repr(t)
        assert "IntervalTable" in r
        assert "2 rows" in r
        assert "float" in r

    def test_empty(self):
        t = QuantizedIntervalTable(
            np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        )
        r = repr(t)
        assert "0 rows" in r

    def test_with_metadata(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t = t.with_column("score", np.array([1, 2], dtype=np.int64))
        r = repr(t)
        assert "score" in r
        assert "3 columns" in r

    def test_with_categorical(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        dtype = DType.categorical(["alpha", "bravo"])
        buf = ColumnBuffer(dtype, (2,))
        buf.extend(np.array([0, 1], dtype=np.uint8))
        t = t.with_column("label", buf.into_column())
        r = repr(t)
        assert "cat[2]" in r
        assert "alpha" in r
        assert "bravo" in r

    def test_head_tail_large(self):
        n = 100
        t = QuantizedIntervalTable(
            np.arange(0, n * 10, 10, dtype=np.int64),
            np.arange(5, n * 10 + 5, 10, dtype=np.int64),
        )
        r = repr(t)
        assert "100 rows" in r
        assert "\u2026" in r  # ellipsis row
        assert "0" in r  # first row
        assert str((n - 1) * 10) in r  # last row

    def test_box_drawing(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        r = repr(t)
        assert "\u250c" in r  # ┌
        assert "\u2514" in r  # └
        assert "\u2502" in r  # │
        assert "\u255e" in r  # ╞

    def test_start_stop_first(self):
        """start and stop columns appear before other columns."""
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t = t.with_column("aaa", np.array([1, 2], dtype=np.int64))
        r = repr(t)
        lines = r.split("\n")
        # Header row with column names: after title and top border
        header_line = lines[2]
        start_pos = header_line.find("start")
        aaa_pos = header_line.find("aaa")
        assert start_pos < aaa_pos, (
            f"start ({start_pos}) should come before aaa ({aaa_pos})"
        )

    def test_wide_table_elides_only_the_middle_columns(self):
        t = QuantizedIntervalTable(np.array([0]), np.array([5]))
        t = t.with_column("a", np.array([7]))
        for name in "bcdefg":
            t = t.with_column(f"{name}_long_column_name", np.array([1]))
        names = [cell.strip() for cell in repr(t).split("\n")[2].strip("│").split("│")]
        assert names == [
            "start",
            "stop",
            "a",
            "\u2026",
            "e_long_column_n\u2026",
            "f_long_column_n\u2026",
            "g_long_column_n\u2026",
        ]

    def test_values_that_are_not_finite(self):
        t = IntervalTable(np.array([-np.inf]), np.array([np.inf]))
        t = t.with_column("m", np.array([np.nan]))
        cells = [cell.strip() for cell in repr(t).split("\n")[6].strip("│").split("│")]
        assert cells == ["-inf", "inf", "NaN"]

    def test_thousands_separator(self):
        n = 5000
        t = QuantizedIntervalTable(
            np.arange(0, n, dtype=np.int64),
            np.arange(1, n + 1, dtype=np.int64),
        )
        r = repr(t)
        assert "5,000 rows" in r


class TestHtmlRepr:
    def test_basic(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        h = t._repr_html_()
        assert "<table" in h
        assert "QuantizedIntervalTable" in h
        assert "<th" in h
        assert "int" in h

    def test_rows_and_alignment(self):
        starts = np.arange(0, 500, 10, dtype=np.int64)
        t = QuantizedIntervalTable(starts, starts + 5)
        t = t.with_column("a_long_column_name", np.full(50, 0.5))
        dtype = DType.categorical(["a < b"])
        buffer = ColumnBuffer(dtype, (50,))
        buffer.extend(np.zeros(50, dtype=np.uint8))
        html = t.with_column("label", buffer.into_column())._repr_html_()

        rows = [
            re.findall(r"text-align:(\w+)[^>]*>([^<]*)</", row)
            for row in html.split("<tr")[1:]
        ]
        assert [[text for _, text in row] for row in rows] == [
            ["start", "stop", "a_long_column_n…", "label"],
            ["int", "int", "float", "cat[1]"],
            *([str(i), str(i + 5), "0.5", "a &lt; b"] for i in starts[:5]),
            ["…"] * 4,
            *([str(i), str(i + 5), "0.5", "a &lt; b"] for i in starts[-5:]),
        ]
        for row in rows:
            assert [side for side, _ in row] == ["right", "right", "right", "left"]

    def test_a_short_table_shows_every_row(self):
        starts = np.arange(12, dtype=np.int64)
        html = QuantizedIntervalTable(starts, starts)._repr_html_()
        assert "12 rows &times; 2 columns" in html
        assert html.count("<tr") == 14  # with the names and the types

    def test_style_for_light_and_dark_pages(self):
        starts = np.arange(0, 500, 10, dtype=np.int64)
        html = QuantizedIntervalTable(starts, starts + 5)._repr_html_()
        text = ";".join(re.findall(r'style="([^"]*)"', html))
        styles = dict(re.findall(r"([\w-]+):([^;]+)", text))
        assert {name: styles[name] for name in styles if "border" in name} == {
            "border-collapse": "collapse",
            "border-bottom": "1px solid rgba(128,128,128,0.4)",
        }
        # The page sets the font and the colors.
        assert not {"color", "background", "font-family", "font-size"} & set(styles)

    def test_empty_table(self):
        t = QuantizedIntervalTable(
            np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        )
        h = t._repr_html_()
        assert "0 rows" in h
