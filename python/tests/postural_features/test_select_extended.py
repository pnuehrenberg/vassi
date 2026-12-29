"""Tests for extended select functionality on Vector/Scalar types and CacheLoad."""

import re
from collections.abc import Callable
from typing import TypeAlias

import numpy as np
import pytest

from vassi.postural_features import InputData, Layout, concatenate
from vassi.postural_features.expressions.static import (
    StaticPoint,
    StaticScalar,
    StaticVector,
)
from vassi.postural_features.expressions.temporal import (
    Point,
    Scalar,
    ShiftedPoint,
    ShiftedScalar,
    ShiftedVector,
    Vector,
    cached_point,
    cached_scalar,
)
from vassi.postural_features.kernel import Kernel


def make_test_data(t_len: int, n_points: int) -> np.ndarray:
    """Create test data matching Rust's make_test_data pattern."""
    data = np.zeros((t_len, n_points, 2))
    for t in range(t_len):
        for n in range(n_points):
            data[t, n, 0] = t * 0.1 + n * 0.5
            data[t, n, 1] = t * 0.2 - n * 0.3
    return data


# ============================================================================
# Vector.select
# ============================================================================


def test_vector_select() -> None:
    p = Point("pose", 5)
    v = p.to(p, cross=False)
    result = v.select([0, 2])
    assert isinstance(result, Vector)
    assert result.cardinality == 2


def test_vector_select_compute() -> None:
    data = make_test_data(10, 5)
    inputs = InputData().add("pose", data)

    p = Point("pose", 5)
    p1 = p.select([0, 1, 2])
    p2 = p.select([2, 3, 4])
    vecs = p1.to(p2, cross=False)  # 3 vectors

    selected = vecs.select([0, 2])
    full_mag = vecs.magnitude()
    sel_mag = selected.magnitude()

    result = concatenate([full_mag, sel_mag])
    kernel = result.compile()
    output = kernel.compute(inputs)

    assert output.shape == (10, 5, 1)
    # Features 3,4 should match features 0,2
    np.testing.assert_allclose(output[:, 3, :], output[:, 0, :], atol=1e-10)
    np.testing.assert_allclose(output[:, 4, :], output[:, 2, :], atol=1e-10)


def test_vector_select_oob() -> None:
    p = Point("pose", 3)
    v = p.to(p, cross=False)
    with pytest.raises(ValueError, match="out of bounds"):
        _ = v.select([5])


# ============================================================================
# Scalar.select
# ============================================================================


def test_scalar_select() -> None:
    p = Point("pose", 5)
    d = p.to(p, cross=False).magnitude()
    result = d.select([0, 2])
    assert isinstance(result, Scalar)
    assert result.cardinality == 2


def test_scalar_select_compute() -> None:
    data = make_test_data(10, 5)
    inputs = InputData().add("pose", data)

    p = Point("pose", 5)
    p1 = p.select([0, 1, 2])
    p2 = p.select([2, 3, 4])
    dists = p1.to(p2, cross=False).magnitude()  # 3 scalars

    selected = dists.select([1])
    result = concatenate([dists, selected])
    kernel = result.compile()
    output = kernel.compute(inputs)

    assert output.shape == (10, 4, 1)
    # Feature 3 should match feature 1
    np.testing.assert_allclose(output[:, 3, :], output[:, 1, :], atol=1e-10)


# ============================================================================
# ShiftedVector.select
# ============================================================================


def test_shifted_vector_select() -> None:
    p = Point("pose", 5)
    shifted = p.shift([1], cross=False)
    v = shifted.to(p, cross=False)
    result = v.select([0, 2])
    assert isinstance(result, ShiftedVector)
    assert result.cardinality == 2


# ============================================================================
# ShiftedScalar.select
# ============================================================================


def test_shifted_scalar_select() -> None:
    p = Point("pose", 5)
    shifted = p.shift([1], cross=False)
    s = shifted.to(p, cross=False).magnitude()
    result = s.select([0, 2])
    assert isinstance(result, ShiftedScalar)
    assert result.cardinality == 2


# ============================================================================
# StaticVector.select
# ============================================================================


def test_static_vector_select() -> None:
    sp = StaticPoint("ref", 5)
    v = sp.to(sp, cross=False)
    result = v.select([0, 2])
    assert isinstance(result, StaticVector)
    assert result.cardinality == 2


# ============================================================================
# StaticScalar.select
# ============================================================================


def test_static_scalar_select() -> None:
    sp = StaticPoint("ref", 5)
    d = sp.to(sp, cross=False).magnitude()
    result = d.select([0, 2])
    assert isinstance(result, StaticScalar)
    assert result.cardinality == 2


# ============================================================================
# Select on CacheLoad
# ============================================================================


def test_select_on_cached_point() -> None:
    """An entry of a cached expression can be selected and computed."""
    data = make_test_data(10, 5)
    inputs = InputData().add("pose", data)

    p = Point("pose", 5)
    target = p.select([4])

    result = concatenate(
        [
            p.cache("pts").to(target, cross=True).magnitude(),
            cached_point("pts", 5).select([0, 1]).to(target, cross=True).magnitude(),
        ]
    )

    kernel = result.compile()
    assert isinstance(kernel, Kernel)
    output = kernel.compute(inputs)

    # 5 + 2 = 7
    assert output.shape == (10, 7, 1)

    # Features 5,6 should match features 0,1
    np.testing.assert_allclose(output[:, 5, :], output[:, 0, :], atol=1e-10)
    np.testing.assert_allclose(output[:, 6, :], output[:, 1, :], atol=1e-10)


def test_select_on_cached_scalar() -> None:
    data = make_test_data(10, 5)
    inputs = InputData().add("pose", data)

    p = Point("pose", 5)
    target = p.select([4])
    dists = p.to(target, cross=True).magnitude()  # 5 scalars

    result = concatenate(
        [
            dists.cache("d"),
            cached_scalar("d", 5).select([1, 3]),
        ]
    )

    kernel = result.compile()
    output = kernel.compute(inputs)

    assert output.shape == (10, 7, 1)
    np.testing.assert_allclose(output[:, 5, :], output[:, 1, :], atol=1e-10)
    np.testing.assert_allclose(output[:, 6, :], output[:, 3, :], atol=1e-10)


# ============================================================================
# Feature names through select
# ============================================================================


def test_select_names_vector() -> None:
    p = Point("pose", 5)
    v = p.to(p, cross=False)
    selected = v.select([0, 2])
    names = selected.names()
    assert len(names) == 2


def test_select_names_scalar() -> None:
    p = Point("pose", 5)
    d = p.to(p, cross=False).magnitude()
    selected = d.select([0, 2])
    names = selected.names()
    assert len(names) == 2


# ============================================================================
# Selection by layout entry name, across every source kind
# ============================================================================

SelectableSource: TypeAlias = (
    Point
    | ShiftedPoint
    | Vector
    | ShiftedVector
    | Scalar
    | ShiftedScalar
    | StaticPoint
    | StaticVector
    | StaticScalar
)

SOURCE_NAME = "source"

# One factory per source kind a Layout can be attached to, which is every kind.
SOURCE_FACTORIES: dict[str, Callable[[int | Layout], SelectableSource]] = {
    "Point": lambda cardinality: Point(SOURCE_NAME, cardinality),
    "ShiftedPoint": lambda cardinality: Point(SOURCE_NAME, cardinality).shift(
        [-1], cross=False
    ),
    "Vector": lambda cardinality: Vector(SOURCE_NAME, cardinality),
    "ShiftedVector": lambda cardinality: Vector(SOURCE_NAME, cardinality).shift(
        [-1], cross=False
    ),
    "Scalar": lambda cardinality: Scalar(SOURCE_NAME, cardinality),
    "ShiftedScalar": lambda cardinality: Scalar(SOURCE_NAME, cardinality).shift(
        [-1], cross=False
    ),
    "StaticPoint": lambda cardinality: StaticPoint(SOURCE_NAME, cardinality),
    "StaticVector": lambda cardinality: StaticVector(SOURCE_NAME, cardinality),
    "StaticScalar": lambda cardinality: StaticScalar(SOURCE_NAME, cardinality),
}

SOURCE_KINDS = sorted(SOURCE_FACTORIES)


def neighbor_layout() -> Layout:
    return Layout().entry("near_a").entry("near_b").entry("near_c")


def entry_names(source: SelectableSource) -> list[str]:
    """The layout entries the derived feature names were built from."""
    return [
        name.removeprefix(f"{SOURCE_NAME}.").removesuffix(".t(-1)")
        for name in source.names()
    ]


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_select_by_position(kind: str) -> None:
    source = SOURCE_FACTORIES[kind](neighbor_layout())
    selected = source.select([0, 2])
    assert selected.cardinality == 2
    assert entry_names(selected) == ["near_a", "near_c"]


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_select_by_entry_name(kind: str) -> None:
    source = SOURCE_FACTORIES[kind](neighbor_layout())
    selected = source.select(["near_a", "near_c"])
    assert selected.cardinality == 2
    assert entry_names(selected) == ["near_a", "near_c"]


@pytest.mark.parametrize("indices", [[0, "near_c"], ["near_a", 2]])
@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_select_rejects_a_list_mixing_positions_and_names(
    kind: str, indices: list[int | str]
) -> None:
    """A list is written one way throughout, and the refusal says so."""
    source = SOURCE_FACTORIES[kind](neighbor_layout())
    message = "select indices must be all integers or all names, got both"
    with pytest.raises(ValueError, match=re.escape(message)):
        _ = source.select(indices)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_select_rejects_an_index_that_is_neither_a_position_nor_a_name(
    kind: str,
) -> None:
    source = SOURCE_FACTORIES[kind](neighbor_layout())
    message = "select indices must be int or str, got float"
    with pytest.raises(TypeError, match=re.escape(message)):
        _ = source.select([1.5])  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_select_by_entry_name_without_a_layout(kind: str) -> None:
    """A source built from an integer cardinality has no names to select by."""
    source = SOURCE_FACTORIES[kind](3)
    with pytest.raises(ValueError, match="no layout available"):
        _ = source.select(["near_a"])


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_chained_select_by_entry_name(kind: str) -> None:
    """A selection carries the entries it kept, so it can be selected again."""
    source = SOURCE_FACTORIES[kind](neighbor_layout())
    selected = source.select(["near_a", "near_c"]).select(["near_c"])
    assert selected.cardinality == 1
    assert entry_names(selected) == ["near_c"]


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_chained_select_drops_the_entries_it_did_not_keep(kind: str) -> None:
    """An entry left out of a selection is no longer nameable through it."""
    source = SOURCE_FACTORIES[kind](neighbor_layout())
    selected = source.select(["near_b", "near_c"])
    with pytest.raises(ValueError, match="not found"):
        _ = selected.select(["near_a"])


# ============================================================================
# Selection by slice or range, across every source kind
# ============================================================================


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_select_by_slice(kind: str) -> None:
    source = SOURCE_FACTORIES[kind](neighbor_layout())
    selected = source.select(slice(0, 3, 2))
    assert selected.cardinality == 2
    assert entry_names(selected) == ["near_a", "near_c"]


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_select_by_range(kind: str) -> None:
    source = SOURCE_FACTORIES[kind](neighbor_layout())
    selected = source.select(range(0, 3, 2))
    assert selected.cardinality == 2
    assert entry_names(selected) == ["near_a", "near_c"]


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_select_by_slice_rejects_a_zero_step(kind: str) -> None:
    source = SOURCE_FACTORIES[kind](neighbor_layout())
    with pytest.raises(ValueError, match=r"slice\(\) step must not be zero"):
        _ = source.select(slice(None, None, 0))


@pytest.mark.parametrize(
    "bounds",
    [
        slice(None),
        slice(2),
        slice(1, 3),
        slice(0, 4, 2),
        slice(None, None, -1),
        slice(None, None, -2),
        slice(1, None, 2),
        slice(-2, None),
        slice(None, -1),
        slice(-3, -1),
        slice(-10, 10),
        slice(3, 1),
        slice(2, 2),
    ],
    ids=str,
)
def test_select_by_slice_takes_the_entries_the_slice_takes_from_a_list(
    bounds: slice,
) -> None:
    """A slice addresses the feature axis the way it addresses a list."""
    body = Layout().entry("a").entry("b").entry("c").entry("d")
    source = Point(SOURCE_NAME, body)
    positions = list(range(4))[bounds]
    assert source.select(bounds).names() == source.select(positions).names()
