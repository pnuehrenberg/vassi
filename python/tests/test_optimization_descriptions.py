"""How the values of a setting are written to a journal or a file."""

from __future__ import annotations

import json
import subprocess
import sys
from enum import Enum
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from tests._optimization_fixtures import params_with_weight, tiny_factory
from vassi.optimization import ParameterSpace
from vassi.optimization._descriptions import described


def _described(value: object) -> object:
    return described(value, other=lambda other: f"another {type(other).__name__}")


class _Behaviors(Enum):
    SOCIAL = frozenset({"sniff", "groom", "approach"})


@pytest.mark.parametrize(
    ("value", "description"),
    [
        (None, None),
        (True, True),
        ("gini", "gini"),
        (np.int64(3), 3),
        (np.bool_(True), True),
        (np.float64(0.5), 0.5),
        (np.array([[1, 2], [3, 4]]), [[1, 2], [3, 4]]),
        ((1, (2.5, None)), [1, [2.5, None]]),
        ({"a": np.int64(1), 2: (3,)}, {"a": 1, "2": [3]}),
        ({("a", 1): 2}, {'["a", 1]': 2}),
        (set("edcba"), ["a", "b", "c", "d", "e"]),
        (frozenset({(2, 1), (1, 2)}), [[1, 2], [2, 1]]),
        (_Behaviors.SOCIAL, ["_Behaviors.SOCIAL", ["approach", "groom", "sniff"]]),
        (ParameterSpace(source={"depth": 4}).suggest_int("depth", 2, 9), 4),
        (tiny_factory, "tests._optimization_fixtures.tiny_factory"),
        (RandomForestClassifier, "sklearn.ensemble._forest.RandomForestClassifier"),
        (lambda: 1, "another function"),
        ({"nested": [object()]}, {"nested": ["another object"]}),
        (np.longdouble(1), "another longdouble"),
    ],
    ids=repr,
)
def test_a_value_is_described_in_json(value: object, description: object) -> None:
    assert _described(value) == description
    assert json.loads(json.dumps(_described(value))) == description


def test_the_type_of_a_number_is_kept() -> None:
    """A fraction of 1.0 and a count of 1 are different settings of a forest."""
    numbers = _described([1, 1.0, np.float32(1), np.int8(1), True])
    assert repr(numbers) == "[1, 1.0, 1.0, 1, True]"


def test_a_dataclass_and_a_classifier_have_their_class_and_values() -> None:
    description = _described(params_with_weight(0.5))
    assert isinstance(description, dict)
    assert description["class"] == "ContinuousParams"
    assert description["fields"]["weight"] == 0.5
    forest = _described([RandomForestClassifier(max_depth=4)])
    assert isinstance(forest, list)
    assert forest[0]["params"]["max_depth"] == 4


_SCRIPT = """\
from multiprocessing import get_context

from vassi.optimization._descriptions import described


def threshold():
    return 0.5


def describe(_):
    return described(threshold, other=repr)


if __name__ == "__main__":
    with get_context("spawn").Pool(1) as pool:
        print(describe(0), *pool.map(describe, [0]))
"""


def test_a_function_of_the_script_has_one_name_in_all_processes(tmp_path: Path) -> None:
    script = tmp_path / "script.py"
    _ = script.write_text(_SCRIPT)
    printed = subprocess.run(
        [sys.executable, script], capture_output=True, text=True, check=True, timeout=60
    ).stdout
    assert printed.split() == ["__main__.threshold"] * 2
