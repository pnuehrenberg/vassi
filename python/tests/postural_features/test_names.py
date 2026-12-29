"""Tests for feature name tracking Python bindings."""

import random
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose

from vassi.postural_features import InputData, Layout, concatenate
from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.expressions.temporal import Point, Scalar

# ============================================================================
# Expression.names()
# ============================================================================


class TestExpressionNames:
    """Test names() on expression objects."""

    def test_input_source_names(self):
        p = Point("pose", 3)
        assert p.names() == ["pose.0", "pose.1", "pose.2"]

    def test_input_source_with_layout(self):
        layout = Layout().entry("nose").entry("left_eye").entry("right_eye")
        p = Point("pose", layout)
        assert p.names() == ["pose.nose", "pose.left_eye", "pose.right_eye"]

    def test_select_names(self):
        p = Point("pose", 3)
        s = p.select([0, 2])
        assert s.names() == ["pose.0", "pose.2"]

    def test_displacement_names(self):
        p = Point("pose", 2)
        a = p.select([0])
        b = p.select([1])
        disp = a.to(b, cross=False)
        assert disp.names() == ["displacement(pose.0, pose.1)"]

    def test_magnitude_names(self):
        p = Point("pose", 2)
        a = p.select([0])
        b = p.select([1])
        mag = a.to(b, cross=False).magnitude()
        assert mag.names() == ["magnitude(displacement(pose.0, pose.1))"]

    def test_cross_product_names(self):
        p = Point("pose", 3)
        a = p.select([0, 1])
        b = p.select([2])
        disp = a.to(b, cross=True)
        assert disp.names() == [
            "displacement(pose.0, pose.2)",
            "displacement(pose.1, pose.2)",
        ]

    def test_shift_names(self):
        p = Point("pose", 2)
        shifted = p.shift([-1], cross=False)
        assert shifted.names() == ["pose.0.t(-1)", "pose.1.t(-1)"]

    def test_concatenate_names(self):
        p = Point("pose", 3)
        d1 = p.select([0]).to(p.select([1]), cross=False).magnitude()
        d2 = p.select([1]).to(p.select([2]), cross=False).magnitude()
        cat = concatenate([d1, d2])
        assert cat.names() == [
            "magnitude(displacement(pose.0, pose.1))",
            "magnitude(displacement(pose.1, pose.2))",
        ]

    def test_names_with_layout_through_ops(self):
        layout = Layout().entry("nose").entry("left_eye").entry("right_eye")
        p = Point("pose", layout)
        dist = p.select(["nose"]).to(p.select(["left_eye"]), cross=False).magnitude()
        assert dist.names() == ["magnitude(displacement(pose.nose, pose.left_eye))"]


# ============================================================================
# Expression.define()
# ============================================================================


class TestDefine:
    """Test define() on expressions."""

    def test_define_basic(self):
        p = Point("pose", 2)
        dist = p.select([0]).to(p.select([1]), cross=False).magnitude()
        named = dist.define("hip_knee_dist")
        assert named.names() == ["hip_knee_dist(<pose.0, pose.1>)"]
        assert named.names(depth=None) == ["magnitude(displacement(pose.0, pose.1))"]

    def test_define_multi_feature(self):
        p = Point("pose", 4)
        from_pts = p.select([0, 1])
        to_pts = p.select([2, 3])
        dists = from_pts.to(to_pts, cross=False).magnitude()
        named = dists.define("dist")
        assert named.names() == [
            "dist(<pose.0, pose.2>)",
            "dist(<pose.1, pose.3>)",
        ]
        assert named.names(depth=None) == [
            "magnitude(displacement(pose.0, pose.2))",
            "magnitude(displacement(pose.1, pose.3))",
        ]

    def test_define_preserves_computation(self):
        data = np.array([[[0.0, 0.0], [3.0, 4.0]], [[1.0, 1.0], [4.0, 5.0]]])
        inputs = InputData().add("pose", data)

        p = Point("pose", 2)
        dist = p.select([0]).to(p.select([1]), cross=False).magnitude()

        # Without define
        k_plain = dist.compile()
        r_plain = k_plain.compute(inputs)

        # With define
        named = dist.define("my_dist")
        k_named = named.compile()
        r_named = k_named.compute(inputs)

        assert_allclose(r_plain, r_named)
        assert_allclose(r_named[0, 0, 0], 5.0)


# ============================================================================
# Kernel.names()
# ============================================================================


class TestKernelNames:
    """Test names() on compiled kernels."""

    def test_kernel_names_basic(self):
        p = Point("pose", 3)
        dist = p.select([0, 1]).to(p.select([2]), cross=True).magnitude()
        kernel = dist.compile()
        assert kernel.names() == [
            "magnitude(displacement(pose.0, pose.2))",
            "magnitude(displacement(pose.1, pose.2))",
        ]
        # Without Named, expand should give same result
        assert kernel.names() == kernel.names(depth=None)

    def test_kernel_names_with_define(self):
        p = Point("pose", 3)
        dist = p.select([0]).to(p.select([1]), cross=False).magnitude()
        named = dist.define("hip_knee")
        kernel = named.compile()
        assert kernel.names() == ["hip_knee(<pose.0, pose.1>)"]
        assert kernel.names(depth=None) == ["magnitude(displacement(pose.0, pose.1))"]

    def test_kernel_names_count_matches_features(self):
        p = Point("pose", 5)
        dist = p.select([0, 1, 2]).to(p.select([3, 4]), cross=True).magnitude()
        kernel = dist.compile()
        assert kernel.num_features == 6
        assert len(kernel.names()) == 6

    def test_kernel_names_with_layout(self):
        layout = Layout().entry("nose").entry("left_eye").entry("right_eye")
        p = Point("pose", layout)
        dist = p.select(["nose"]).to(p.select(["left_eye"]), cross=False).magnitude()
        kernel = dist.compile()
        assert kernel.names() == ["magnitude(displacement(pose.nose, pose.left_eye))"]

    def test_static_kernel_names(self):
        sp = StaticPoint("ref", 3)
        dist = sp.select([0]).to(sp.select([1]), cross=False).magnitude()
        kernel = dist.compile()
        assert kernel.names() == ["magnitude(displacement(ref.0, ref.1))"]

    def test_static_kernel_names_defined(self):
        sp = StaticPoint("ref", 3)
        dist = sp.select([0]).to(sp.select([1]), cross=False).magnitude()
        named = dist.define("ref_dist")
        kernel = named.compile()
        assert kernel.names() == ["ref_dist(<ref.0, ref.1>)"]
        assert kernel.names(depth=None) == ["magnitude(displacement(ref.0, ref.1))"]


# ============================================================================
# Nested arithmetic
# ============================================================================


def _random_arithmetic(rng: random.Random, leaves: list[Scalar], depth: int) -> Scalar:
    """Arithmetic on constants and on leaves, each of which is taken out once."""
    if depth == 0 or rng.random() < 0.1:
        return leaves.pop()
    left = _random_arithmetic(rng, leaves, depth - 1)
    right = (
        StaticScalar.constant([rng.choice([-3.0, -0.5, 0.25, 7.0])])
        if rng.random() < 0.2
        else _random_arithmetic(rng, leaves, depth - 1)
    )
    operation = rng.choice([left.add, left.subtract, left.multiply, left.divide])
    result = operation(right, cross=False)
    return result.define("part") if rng.random() < 0.2 else result


class TestNestedArithmetic:
    """The name of nested arithmetic, read as Python, gives the computed value."""

    def test_a_name_evaluates_to_the_value_of_its_feature(self):
        rng = random.Random(0)
        entries = [f"v{i}" for i in range(16)]
        layout = Layout()
        for entry in entries:
            layout = layout.entry(entry)
        source = Scalar("s", layout)
        leaves = [source.select([entry]) for entry in entries]
        kernel = concatenate(
            [
                _random_arithmetic(rng, rng.sample(leaves, len(leaves)), depth=4)
                for _ in range(200)
            ]
        ).compile()

        values = np.random.default_rng(0).uniform(0.5, 2.0, (5, len(entries)))
        computed = kernel.compute(InputData().add_scalar("s", values))[:, :, 0]
        s = SimpleNamespace(**dict(zip(entries, values.T, strict=True)))
        for feature, name in enumerate(kernel.names(depth=None)):
            assert_allclose(
                eval(name, {"s": s}), computed[:, feature], rtol=1e-9, err_msg=name
            )
