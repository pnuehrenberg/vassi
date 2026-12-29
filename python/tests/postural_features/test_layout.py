"""Tests for Layout Python bindings."""

from enum import IntEnum
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from vassi.postural_features import InputData, Layout
from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.expressions.temporal import Point, Scalar

# ============================================================================
# Layout construction
# ============================================================================


class TestLayoutBasic:
    """Test basic Layout API."""

    def test_empty_layout(self):
        layout = Layout()
        assert layout.cardinality == 0
        assert layout.entry_names == []
        assert len(layout) == 0

    def test_add_entries(self):
        layout = Layout().entry("nose").entry("left_eye").entry("right_eye")
        assert layout.cardinality == 3
        assert len(layout) == 3
        assert layout.entry_names == ["nose", "left_eye", "right_eye"]

    def test_get_index(self):
        layout = Layout().entry("nose").entry("left_eye")
        assert layout.get("nose") == 0
        assert layout.get("left_eye") == 1

    def test_get_not_found(self):
        layout = Layout().entry("nose")
        with pytest.raises(ValueError, match="not found"):
            _ = layout.get("missing")

    def test_duplicate_error(self):
        with pytest.raises(ValueError, match="duplicate"):
            _ = Layout().entry("nose").entry("nose")

    def test_repr(self):
        layout = Layout().entry("a").entry("b")
        assert repr(layout) == "Layout(a, b)"

    def test_repr_empty(self):
        assert repr(Layout()) == "Layout()"

    def test_immutable_builder(self):
        """Layout.entry() returns a new Layout, does not mutate."""
        base = Layout().entry("nose")
        extended = base.entry("left_eye")
        assert base.cardinality == 1
        assert extended.cardinality == 2


# ============================================================================
# Layout.from_enum
# ============================================================================


class TestLayoutFromEnum:
    """Test Layout.from_enum() with IntEnum."""

    def test_from_enum(self):
        class Joint(IntEnum):
            NOSE = 0
            LEFT_EYE = 1
            RIGHT_EYE = 2

        layout = Layout.from_enum(Joint)
        assert layout.cardinality == 3
        assert layout.get("NOSE") == 0
        assert layout.get("LEFT_EYE") == 1
        assert layout.get("RIGHT_EYE") == 2
        assert layout.entry_names == ["NOSE", "LEFT_EYE", "RIGHT_EYE"]

    def test_from_enum_non_consecutive(self):
        class Sparse(IntEnum):
            A = 0
            B = 5  # gap

        with pytest.raises(ValueError, match="consecutive"):
            _ = Layout.from_enum(Sparse)

    @pytest.mark.parametrize("member", ["name", "value"])
    def test_from_enum_without_the_attributes_of_an_enum(self, member: str) -> None:
        other = {"name": "value", "value": "name"}[member]
        members = [SimpleNamespace(**{other: 0 if other == "value" else "NOSE"})]
        with pytest.raises(TypeError, match=member):
            _ = Layout.from_enum(members)  # pyright: ignore[reportArgumentType]


# ============================================================================
# Point with Layout
# ============================================================================


class TestPointWithLayout:
    """Test Point constructor accepting Layout."""

    def test_point_with_int(self):
        p = Point("pose", 3)
        assert p.cardinality == 3

    def test_point_with_layout(self):
        layout = Layout().entry("nose").entry("left_eye").entry("right_eye")
        p = Point("pose", layout)
        assert p.cardinality == 3

    def test_select_by_name_not_found(self):
        layout = Layout().entry("nose")
        p = Point("pose", layout)
        with pytest.raises(ValueError, match="not found"):
            _ = p.select(["missing"])

    def test_select_by_int_oob(self):
        p = Point("pose", 3)
        with pytest.raises(ValueError, match="out of bounds"):
            _ = p.select([5])

    def test_shift_preserves_layout(self):
        """A shifted point can be selected by name."""
        layout = Layout().entry("nose").entry("left_eye")
        p = Point("pose", layout)
        shifted = p.shift([-1], cross=False)
        selected = shifted.select(["nose"])
        assert selected.cardinality == 1

    def test_int_enum_select(self):
        """IntEnum values are ints, should work with integer select."""

        class Joint(IntEnum):
            NOSE = 0
            LEFT_EYE = 1
            RIGHT_EYE = 2

        layout = Layout.from_enum(Joint)
        p = Point("pose", layout)
        # IntEnum values are ints
        selected = p.select([Joint.NOSE, Joint.RIGHT_EYE])
        assert selected.cardinality == 2


# ============================================================================
# StaticPoint with Layout
# ============================================================================


class TestStaticPointWithLayout:
    """Test StaticPoint constructor accepting Layout."""

    def test_static_point_with_int(self):
        sp = StaticPoint("ref", 3)
        assert sp.cardinality == 3

    def test_static_point_with_layout(self):
        layout = Layout().entry("a").entry("b").entry("c")
        sp = StaticPoint("ref", layout)
        assert sp.cardinality == 3

    def test_static_select_by_name(self):
        layout = Layout().entry("a").entry("b").entry("c")
        sp = StaticPoint("ref", layout)
        selected = sp.select(["a", "c"])
        assert selected.cardinality == 2


# ============================================================================
# Scalar sources with Layout
# ============================================================================


class TestScalarWithLayout:
    """Test that non-point source kinds accept a Layout and name their entries."""

    def test_scalar_with_layout(self):
        layout = Layout().entry("near_a").entry("near_b").entry("near_c")
        s = Scalar("neighbor_distance", layout)
        assert s.cardinality == 3
        assert s.names() == [
            "neighbor_distance.near_a",
            "neighbor_distance.near_b",
            "neighbor_distance.near_c",
        ]

    def test_static_scalar_with_layout(self):
        layout = Layout().entry("near_a").entry("near_b")
        s = StaticScalar("neighbor_rank", layout)
        assert s.cardinality == 2
        assert s.names() == ["neighbor_rank.near_a", "neighbor_rank.near_b"]


# ============================================================================
# End-to-end: compile + compute with Layout
# ============================================================================


class TestLayoutEndToEnd:
    """Test Layout integration with compile and compute."""

    def test_point_with_layout_compiles(self):
        layout = Layout().entry("nose").entry("left_eye").entry("right_eye")
        p = Point("pose", layout)
        a = p.select(["nose"])
        b = p.select(["left_eye"])
        dist = a.to(b, cross=False).magnitude()
        kernel = dist.compile()
        assert kernel.num_features == 1

    def test_point_with_layout_computes(self):
        layout = Layout().entry("nose").entry("left_eye").entry("right_eye")
        p = Point("pose", layout)
        a = p.select(["nose"])
        b = p.select(["left_eye"])
        dist = a.to(b, cross=False).magnitude()
        kernel = dist.compile()

        data = np.array(
            [
                [[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]],
                [[1.0, 1.0], [4.0, 5.0], [2.0, 2.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        result = kernel.compute(inputs)
        assert result.shape == (2, 1, 1)
        assert_allclose(result[0, 0, 0], 5.0)
        assert_allclose(result[1, 0, 0], 5.0)

    def test_static_point_with_layout_compiles(self):
        layout = Layout().entry("a").entry("b")
        sp = StaticPoint("ref", layout)
        a = sp.select(["a"])
        b = sp.select(["b"])
        dist = a.to(b, cross=False).magnitude()
        kernel = dist.compile()
        assert kernel.num_features == 1

    def test_layout_shared_across_sources(self):
        """Same layout used for two sources."""
        layout = Layout().entry("nose").entry("left_eye")
        cam1 = Point("camera1", layout)
        cam2 = Point("camera2", layout)
        diff = cam1.select(["nose"]).to(cam2.select(["nose"]), cross=False)
        kernel = diff.magnitude().compile()
        assert kernel.num_features == 1

    def test_cross_product_with_layout(self):
        layout = Layout().entry("a").entry("b").entry("c")
        p = Point("pose", layout)
        ab = p.select(["a", "b"])
        c = p.select(["c"])
        dist = ab.to(c, cross=True).magnitude()
        kernel = dist.compile()
        assert kernel.num_features == 2
