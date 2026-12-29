"""An argument of the wrong type is named in the error, with the accepted types."""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import pytest

from tests.containers.conftest import make_quantized
from tests.containers.test_from_view import make_multi_actor_view
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.containers.dyad import Dyad
from vassi.containers.group import Group
from vassi.containers.individual import Individual
from vassi.tabular_intervals import QuantizedIntervalTable

TRACK = make_quantized([1.0, 2.0], [1.0, 2.0])
VIEW = make_multi_actor_view()
TABLE = QuantizedIntervalTable(np.array([1]), np.array([2]))
CONFIG = CategoryConfig(["bg", "a"], "bg")

NEEDS_TRACK = "{} must be a QuantizedTrajectoryView, got {}"
FROM_VIEW = "TimestampedView. The method quantize of a trajectory returns one"
NEEDS_DTYPE = "{} must be int, an IntDType or a CategoricalDType, got {}"


def _group(**arguments: object) -> Group:
    given = {"trajectories": {1: TRACK}, "actor_dtype": int, **arguments}
    return Group.from_trajectories(**given, element_type="individual")  # pyright: ignore[reportArgumentType]


def _dataset(**arguments: object) -> Dataset:
    given = {"trajectories": {1: {1: TRACK}}, "group_dtype": int, "actor_dtype": int}
    return Dataset.from_trajectories(
        **{**given, **arguments},  # pyright: ignore[reportArgumentType]
        element_type="individual",
    )


def _annotated(observations: object, category_config: object) -> object:
    individual = Individual(TRACK)
    return individual.with_annotations(
        observations,  # pyright: ignore[reportArgumentType]
        category_config=category_config,  # pyright: ignore[reportArgumentType]
    )


CASES: list[tuple[Callable[[], object], type[Exception], str]] = [
    (
        lambda: Individual(3),  # pyright: ignore[reportArgumentType]
        TypeError,
        NEEDS_TRACK.format("trajectory", "int"),
    ),
    (
        lambda: Individual(VIEW),  # pyright: ignore[reportArgumentType]
        TypeError,
        NEEDS_TRACK.format("trajectory", FROM_VIEW),
    ),
    (
        lambda: Dyad(3, TRACK),  # pyright: ignore[reportArgumentType]
        TypeError,
        NEEDS_TRACK.format("actor_trajectory", "int"),
    ),
    (
        lambda: Dyad(TRACK, VIEW),  # pyright: ignore[reportArgumentType]
        TypeError,
        NEEDS_TRACK.format("recipient_trajectory", FROM_VIEW),
    ),
    (
        lambda: _group(trajectories={1: TRACK, 2: 5}),
        TypeError,
        NEEDS_TRACK.format("trajectories[2]", "int"),
    ),
    (
        lambda: _dataset(
            trajectories={"cage": {1: 5}}, group_dtype=CategoricalDType(["cage"])
        ),
        TypeError,
        NEEDS_TRACK.format("trajectories['cage'][1]", "int"),
    ),
    (
        lambda: _dataset(trajectories={1: TRACK}),
        TypeError,
        (
            "trajectories[1] must be a dict with one trajectory per individual, got "
            "QuantizedTrajectoryView"
        ),
    ),
    (
        lambda: _group(actor_dtype=float),
        TypeError,
        NEEDS_DTYPE.format("actor_dtype", "<class 'float'>"),
    ),
    (
        lambda: _dataset(group_dtype="cage"),
        ValueError,
        NEEDS_DTYPE.format("group_dtype", "'cage'"),
    ),
    (
        lambda: _dataset(group_dtype=[]),
        ValueError,
        "group_dtype has no labels",
    ),
    (
        lambda: _annotated({"start": [1]}, CONFIG),
        TypeError,
        "observations must be a QuantizedIntervalTable or an IntervalTable, got dict",
    ),
    (
        lambda: _annotated(TABLE, ["bg", "a"]),
        TypeError,
        (
            "category_config must be a CategoryConfig or a pair (CategoricalDType, "
            "background), got list"
        ),
    ),
    (
        lambda: _annotated(TABLE, (["bg", "a"], "bg")),
        TypeError,
        "dtype must be a CategoricalDType, got ['bg', 'a']",
    ),
]


@pytest.mark.parametrize(("call", "error", "message"), CASES)
def test_the_error_names_the_argument(
    call: Callable[[], object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=f"^{re.escape(message)}$"):
        _ = call()
