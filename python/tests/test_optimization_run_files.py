"""The names of the files in which ``compare_settings`` keeps its scores."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from tests._optimization_fixtures import ContinuousParams, params_with_weight
from vassi.optimization import MetricsSpec, OneClassifierPerTarget
from vassi.optimization._run_files import run_file


class _SameFields(ContinuousParams):
    """Parameters with the fields of another class."""


def _name(value: object) -> str:
    return run_file(Path(), {"settings": value}).name


def test_a_class_with_the_same_fields_has_another_file() -> None:
    params = params_with_weight(0.5)
    fields = params.to_dict()
    same = ContinuousParams.init_from(fields)
    assert _name(params) == _name(same) != _name(_SameFields.init_from(fields))


def test_the_order_of_a_mapping_does_not_change_the_file() -> None:
    assert _name({"a": 1, "b": [2, 3]}) == _name({"b": [2, 3], "a": 1})
    assert _name({"a": 1, "b": [2, 3]}) != _name({"a": 1, "b": [3, 2]})


def test_the_file_of_a_classifier_depends_on_its_class_and_parameters() -> None:
    forest = _name(RandomForestClassifier(max_depth=4))
    assert forest == _name(RandomForestClassifier(max_depth=4))
    assert forest != _name(RandomForestClassifier(max_depth=5))
    assert forest != _name(ExtraTreesClassifier(max_depth=4))

    def nested(max_depth: int) -> str:
        return _name(
            OneClassifierPerTarget(RandomForestClassifier(max_depth=max_depth))
        )

    assert nested(4) == nested(4) != nested(5)


def test_a_classifier_has_the_same_file_in_another_process() -> None:
    script = (
        "from pathlib import Path\n"
        "from sklearn.ensemble import RandomForestClassifier\n"
        "from vassi.optimization._run_files import run_file\n"
        "forest = RandomForestClassifier(max_depth=4)\n"
        "print(run_file(Path(), {'settings': forest}).name)\n"
    )
    printed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout
    assert printed.strip() == _name(RandomForestClassifier(max_depth=4))


def test_a_value_is_refused_if_its_description_can_change() -> None:
    with pytest.raises(TypeError, match=r"settings cannot be recorded .* type object"):
        _ = _name({"nested": [MetricsSpec(), object()]})

    class Local(RandomForestClassifier):
        """Another class with this name can have other code."""

    with pytest.raises(TypeError, match="Local"):
        _ = _name(Local())
