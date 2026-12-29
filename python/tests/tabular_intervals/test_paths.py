"""Every function that takes a path accepts a ``Path`` and a ``str``."""

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable

FLOAT_TABLE = IntervalTable(np.array([0.5]), np.array([1.5]))
INTEGER_TABLE = QuantizedIntervalTable(np.array([0]), np.array([1]))

# Each function with the name of the file that it uses.
CALLS: list[tuple[str, Callable[[Path | str], object]]] = [
    ("float.arrow", FLOAT_TABLE.to_file),
    ("float.csv", FLOAT_TABLE.to_csv),
    ("float.arrow", IntervalTable.from_file),
    (
        "float.csv",
        lambda path: IntervalTable.from_csv(path, FLOAT_TABLE.as_view().schema),
    ),
    ("integer.arrow", QuantizedIntervalTable.from_file),
    (
        "integer.csv",
        lambda path: QuantizedIntervalTable.from_csv(
            path, INTEGER_TABLE.as_view().schema
        ),
    ),
]


@pytest.mark.parametrize("path_type", [Path, str])
@pytest.mark.parametrize(
    ("name", "call"),
    CALLS,
    ids=[
        "IntervalTableBase.to_file",
        "IntervalTableBase.to_csv",
        "IntervalTable.from_file",
        "IntervalTable.from_csv",
        "QuantizedIntervalTable.from_file",
        "QuantizedIntervalTable.from_csv",
    ],
)
def test_path_types(
    name: str,
    call: Callable[[Path | str], object],
    path_type: type[Path] | type[str],
    tmp_path: Path,
):
    FLOAT_TABLE.to_file(tmp_path / "float.arrow")
    FLOAT_TABLE.to_csv(tmp_path / "float.csv")
    INTEGER_TABLE.to_file(tmp_path / "integer.arrow")
    INTEGER_TABLE.to_csv(tmp_path / "integer.csv")
    _ = call(path_type(tmp_path / name))

    missing = path_type(tmp_path / "missing" / name)
    with pytest.raises(OSError, match=re.escape(f"'{missing}'")):
        _ = call(missing)
