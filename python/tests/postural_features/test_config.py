"""Tests for config file loading and validation."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias

import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests._system_errors import NO_FILE
from vassi.postural_features import (
    ConfigInfo,
    InputData,
    Layout,
    load_config,
    load_config_str,
    validate_config,
    validate_config_str,
)
from vassi.postural_features.common import gradient, speed
from vassi.postural_features.expressions import Expression
from vassi.postural_features.expressions.static import (
    StaticPoint,
    StaticScalar,
    StaticVector,
)
from vassi.postural_features.expressions.temporal import Point, Scalar, Vector
from vassi.postural_features.kernel import Kernel, StaticKernel

# What one surface did with a chain: the feature names, or the error text.
Outcome: TypeAlias = tuple[str, list[str] | str]

# ============================================================================
# load_config and validate_config
# ============================================================================


@pytest.mark.parametrize("path_type", [Path, str])
@pytest.mark.parametrize("read", [load_config, validate_config])
class TestConfigFile:
    def test_reads_the_file(
        self,
        read: Callable[[Path | str], Kernel | StaticKernel | ConfigInfo],
        path_type: Callable[[Path], Path | str],
        tmp_path: Path,
    ):
        path = tmp_path / "features.py"
        _ = path.write_text("""\
from vassi.postural_features.expressions.temporal import Point
Point("pose", 3).to(Point("target", 1), cross=True).magnitude().compile()
""")
        assert read(path_type(path)).num_features == 3

    def test_an_error_shows_the_path_as_text(
        self,
        read: Callable[[Path | str], Kernel | StaticKernel | ConfigInfo],
        path_type: Callable[[Path], Path | str],
        tmp_path: Path,
    ):
        path = tmp_path / "features.py"
        with pytest.raises(
            ValueError, match=re.escape(f'ConfigError in "{path}": {NO_FILE}')
        ):
            _ = read(path_type(path))
        _ = path.write_text("x = (\n")
        with pytest.raises(
            ValueError, match=re.escape(f'ConfigError in "{path}" at line 1: ')
        ):
            _ = read(path_type(path))


# ============================================================================
# load_config_str, basic
# ============================================================================


class TestLoadConfigStr:
    """Test load_config_str produces correct kernels."""

    def test_basic_temporal_kernel(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3
        assert kernel.dimensionality == 1

    def test_leading_docstring_allowed(self):
        # A config file may open with a module docstring, like any Python
        # module; it is skipped before the imports-first rule is applied.
        src = '''\
"""Module docstring describing this config."""
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().compile()
'''
        kernel = load_config_str(src)
        assert kernel.num_features == 3

    def test_leading_comment_allowed(self):
        # Comments are stripped before interpretation, so a config file may even
        # open with a comment.
        src = """\
# a leading comment
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3

    def test_leading_comment_then_docstring_allowed(self):
        # A leading comment followed by a module docstring is fine: the comment
        # is stripped, then the docstring is skipped before the imports check.
        src = '''\
# a leading comment
"""Module docstring after a comment."""
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().compile()
'''
        kernel = load_config_str(src)
        assert kernel.num_features == 3

    def test_static_kernel(self):
        src = """\
from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.common import distance
pts = StaticPoint("pts", 3)
a = pts.select([0])
b = pts.select([1])
distance(a, b, cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 1

    def test_custom_name(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().compile()
"""
        kernel = load_config_str(src, name="my_config.py")
        assert kernel.num_features == 3

    def test_layout_with_named_points(self):
        src = """\
from vassi.postural_features import Layout
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
body = Layout().entry("nose").entry("left_eye").entry("right_eye")
pose = Point("pose", body)
nose = pose.select(["nose"])
eyes = pose.select(["left_eye", "right_eye"])
distance(nose, eyes, cross=True).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 2

    def test_speed_function(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import speed
pose = Point("pose", 5)
speed(pose, windows=[-3], fill="edge", cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 5
        assert kernel.dimensionality == 1

    def test_concatenation(self):
        src = """\
from vassi.postural_features import concatenate
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import speed
pose = Point("pose", 5)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude()
spd = speed(pose.select([0, 1, 2]), windows=[-3], fill="edge", cross=False)
concatenate([d, spd]).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 8  # 5 distances + 3 speeds

    def test_vector_select_and_shift(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 3)
(
    pose.to(target, cross=False)
        .shift([1], cross=False)
        .finalize_shift("edge")
        .select([0, 1])
        .compile()
)
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 2


# ============================================================================
# validate_config_str
# ============================================================================


class TestValidateConfigStr:
    """Test validate_config_str returns correct ConfigInfo."""

    def test_basic_validation(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().compile()
"""
        info = validate_config_str(src)
        assert isinstance(info, ConfigInfo)
        assert info.num_features == 3
        assert info.dimensionality == 1
        assert not info.is_static
        assert "pose" in info.required_sources
        assert "target" in info.required_sources

    def test_static_validation(self):
        src = """\
from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.common import distance
pts = StaticPoint("pts", 3)
a = pts.select([0])
b = pts.select([1])
distance(a, b, cross=False).compile()
"""
        info = validate_config_str(src)
        assert info.is_static
        assert "pts" in info.required_static_sources
        assert info.num_features == 1

    def test_names_populated(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().define("my_dist").compile()
"""
        info = validate_config_str(src)
        assert len(info.names) == 3
        assert all("my_dist" in n for n in info.names)


# ============================================================================
# Error handling
# ============================================================================


class TestConfigErrors:
    """Test that config errors are raised as ValueError."""

    def test_empty_config(self):
        with pytest.raises(ValueError, match="import"):
            _ = load_config_str("")

    def test_missing_compile(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
"""
        with pytest.raises(ValueError, match="compile"):
            _ = load_config_str(src)

    def test_undefined_variable(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
x = undefined_var
"""
        with pytest.raises(ValueError, match="undefined"):
            _ = load_config_str(src)

    def test_forbidden_syntax(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
if True:
    pass
"""
        with pytest.raises(ValueError, match="if"):
            _ = load_config_str(src)

    def test_type_mismatch(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
pose.magnitude().compile()
"""
        with pytest.raises(ValueError, match="magnitude"):
            _ = load_config_str(src)

    def test_fill_non_finite_rejects_a_non_finite_value(self):
        # 1e400 overflows the float literal to inf, the only non-finite value
        # the config syntax can express.
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 2)
pose.fill_non_finite(1e400).compile()
"""
        with pytest.raises(ValueError, match="finite"):
            _ = load_config_str(src)

    @pytest.mark.parametrize("spelling", ["nan", "inf"])
    def test_finalize_shift_rejects_a_fill_string_other_than_edge(self, spelling: str):
        src = f"""\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
shifted = pose.shift([-1], cross=False)
disp = shifted.to(pose, cross=False)
disp.finalize_shift("{spelling}").magnitude().compile()
"""
        message = f"fill must be \"edge\" or a float, got '{spelling}'"
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = load_config_str(src)

    def test_error_includes_source_name(self):
        with pytest.raises(ValueError, match="my_file.py"):
            _ = load_config_str("", name="my_file.py")

    def test_docstring_only_still_requires_import(self):
        # A leading docstring is skipped, but a file that is only a docstring
        # still fails the imports-first rule.
        with pytest.raises(ValueError, match="import"):
            _ = load_config_str('"""only a docstring, no import"""\n')

    def test_comment_only_is_empty(self):
        # Comments are not statements, so a comment-only file is empty.
        with pytest.raises(ValueError, match="import"):
            _ = load_config_str("# just a comment, no statements\n")


# ============================================================================
# End-to-end compute
# ============================================================================


class TestEndToEnd:
    """Test end-to-end: load config, compute, verify output."""

    def test_temporal_compute(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
pose = Point("pose", 4)
a = pose.select([0, 1])
b = pose.select([2, 3])
distance(a, b, cross=False).compile()
"""
        kernel = load_config_str(src)

        data = np.zeros((10, 4, 2))
        # Set up known distances: point 0 at (0,0), point 2 at (3,4) => distance 5
        data[:, 2, 0] = 3.0
        data[:, 2, 1] = 4.0

        inputs = InputData().add("pose", data)
        result = kernel.compute(inputs)
        assert result.shape == (10, 2, 1)
        assert_allclose(result[:, 0, 0], 5.0)

    def test_static_compute(self):
        src = """\
from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.common import distance
pts = StaticPoint("pts", 3)
a = pts.select([0])
b = pts.select([1])
distance(a, b, cross=False).compile()
"""
        kernel = load_config_str(src)

        data = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]])
        inputs = InputData().add_static("pts", data)
        result = kernel.compute(inputs)
        assert result.shape == (1, 1)
        assert_allclose(result[0, 0], 5.0)

    def test_complex_feature_engineering(self):
        """A config with many different features."""
        src = """\
from vassi.postural_features import concatenate
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import speed, segment
pose = Point("pose", 33)
hip = pose.select([0])
knee = pose.select([1])
ankle = pose.select([2])

upper_leg = segment(hip, knee, cross=False)
lower_leg = segment(knee, ankle, cross=False)
knee_angle = upper_leg.direction().angle(
    lower_leg.direction(), cross=False,
).define("knee_angle")
leg_length = upper_leg.magnitude().add(
    lower_leg.magnitude(), cross=False,
).define("leg_length")

joint_speed = speed(pose.select([0, 1, 2]), windows=[-3], fill="edge", cross=False)

concatenate([knee_angle, leg_length, joint_speed]).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 5  # 1 angle + 1 length + 3 speeds

        data = np.random.rand(20, 33, 2)
        inputs = InputData().add("pose", data)
        result = kernel.compute(inputs)
        assert result.shape == (20, 5, 1)

    def test_mixed_temporal_static(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.expressions.static import StaticPoint
pose = Point("pose", 3)
ref_pt = StaticPoint("reference", 1)
d = pose.to(ref_pt, cross=True).magnitude()
d.compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3

        data = np.random.rand(15, 3, 2)
        ref = np.array([[1.0, 2.0]])
        inputs = InputData().add("pose", data).add_static("reference", ref)
        result = kernel.compute(inputs)
        assert result.shape == (15, 3, 1)


# ============================================================================
# Dual-mode: direct submodule imports
# ============================================================================


class TestDirectImports:
    """Test that direct submodule imports work for dual-mode usage."""

    def test_temporal_import(self):
        from vassi.postural_features.common import distance
        from vassi.postural_features.expressions.temporal import Point

        pose = Point("pose", 4)
        d = distance(pose.select([0, 1]), pose.select([2, 3]), cross=False)
        kernel = d.compile()
        assert kernel.num_features == 2

    def test_static_import(self):
        from vassi.postural_features.common import distance
        from vassi.postural_features.expressions.static import StaticPoint

        pts = StaticPoint("pts", 4)
        d = distance(pts.select([0, 1]), pts.select([2, 3]), cross=False)
        kernel = d.compile()
        assert kernel.num_features == 2


# ============================================================================
# Config: segment() and segment methods
# ============================================================================


class TestConfigSegment:
    """Test segment() function and Segment method dispatch in config."""

    def test_segment_direction_magnitude(self):
        """segment().direction() → Vector, .magnitude() → Scalar."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
seg.direction().magnitude().compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 1

    def test_segment_origin_target(self):
        """segment().origin and .target return Point expressions."""
        src = """\
from vassi.postural_features import concatenate
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
seg = segment(pose.select([0, 1]), pose.select([2, 3]), cross=False)
o = seg.origin.flatten()
t = seg.target.flatten()
concatenate([o, t]).compile()
"""
        kernel = load_config_str(src)
        # 2 from × 2 to (cross=False) = 2 segments
        # origin/target each flatten to 2×2=4; total 8
        assert kernel.num_features == 8

    def test_segment_cross(self):
        """segment(cross=True) produces cross product of points."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
seg = segment(pose.select([0, 1]), pose.select([2, 3]), cross=True)
seg.magnitude().compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 4  # 2x2 cross

    def test_segment_define_and_compile(self):
        """segment().define('name').magnitude().compile() works."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
seg.define("my_seg").magnitude().compile()
"""
        _ = load_config_str(src)
        info = validate_config_str("""\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
seg.define("my_seg").magnitude().compile()
""")
        assert "my_seg" in info.names[0]

    def test_segment_compile_error(self):
        """segment().compile() should produce a helpful error."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
seg.compile()
"""
        with pytest.raises(ValueError, match="[Ss]egment"):
            _ = load_config_str(src)


# ============================================================================
# Config: segment_distance() and alignment()
# ============================================================================


class TestConfigSegmentDistanceAlignment:
    """Test segment_distance() and alignment() in config."""

    def test_segment_distance(self):
        """segment_distance(point, segment) compiles to Scalar."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment, segment_distance
pose = Point("pose", 4)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
segment_distance(pose.select([2, 3]), seg, cross=True).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 2  # 2 points × 1 segment
        assert kernel.dimensionality == 1

    def test_alignment_standalone(self):
        """alignment(direction1, direction2) as standalone function."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment, alignment
pose = Point("pose", 4)
s1 = segment(pose.select([0]), pose.select([1]), cross=False)
s2 = segment(pose.select([2]), pose.select([3]), cross=False)
alignment(s1.direction(), s2.direction(), cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 1

    def test_alignment_with_segments(self):
        """alignment() accepts Segment values directly (extracts direction)."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment, alignment
pose = Point("pose", 4)
s1 = segment(pose.select([0]), pose.select([1]), cross=False)
s2 = segment(pose.select([2]), pose.select([3]), cross=False)
alignment(s1, s2, cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 1


# ============================================================================
# Config: updated function signatures
# ============================================================================


class TestConfigSignatures:
    """The arguments of functions in a config."""

    def test_angle_two_directions(self):
        """angle(dir1, dir2) takes two directions."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment, angle
pose = Point("pose", 4)
s1 = segment(pose.select([0]), pose.select([1]), cross=False)
s2 = segment(pose.select([2]), pose.select([3]), cross=False)
angle(s1.direction(), s2.direction(), cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 1

    def test_angle_accepts_segment(self):
        """angle() accepts Segment values directly (extracts direction)."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment, angle
pose = Point("pose", 4)
s1 = segment(pose.select([0]), pose.select([1]), cross=False)
s2 = segment(pose.select([2]), pose.select([3]), cross=False)
angle(s1, s2, cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1

    def test_angular_change_one_direction(self):
        """angular_change(direction, ...) takes one direction."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment, angular_change
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
angular_change(seg.direction(), windows=[-3], fill="edge", cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 1

    def test_angular_velocity_one_direction(self):
        """angular_velocity(direction, ...) takes one direction."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angular_velocity, segment
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
angular_velocity(seg.direction(), windows=[-3], fill="edge", cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1

    def test_angular_speed_one_direction(self):
        """angular_speed(direction, ...) takes one direction."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angular_speed, segment
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
angular_speed(seg.direction(), windows=[-3], fill="edge", cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1

    def test_projected_velocity_point_and_direction(self):
        """projected_velocity(point, direction, ...) takes a point and a direction."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import projected_velocity, segment
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
projected_velocity(
    pose.select([2]), seg.direction(),
    windows=[-3], fill="edge", cross=False,
).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1

    def test_target_angles_segment_and_point(self):
        """target_angles(segment, target, ...) takes a segment and a point."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import target_angles, segment
pose = Point("pose", 4)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
target_angles(seg, pose.select([2, 3]), cross=True).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 2  # 1 segment × 2 targets


# ============================================================================
# Config: Vector methods (project_components, reject)
# ============================================================================


class TestConfigVectorMethods:
    """Test project_components() and reject() as Vector methods."""

    def test_project_components_method(self):
        """vec.project_components(other) → Scalar."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
s1 = segment(pose.select([0]), pose.select([1]), cross=False)
s2 = segment(pose.select([2]), pose.select([3]), cross=False)
s1.direction().project_components(s2.direction(), cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 2  # project_components returns Vector (2D)

    def test_reject_method(self):
        """vec.reject(other) → Vector."""
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
s1 = segment(pose.select([0]), pose.select([1]), cross=False)
s2 = segment(pose.select([2]), pose.select([3]), cross=False)
s1.direction().reject(s2.direction(), cross=False).magnitude().compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 1


# ============================================================================
# Config: removed functions error properly
# ============================================================================


class TestConfigRemovedFunctions:
    """Test that removed/stale function names produce clear errors."""

    def test_edge_import_rejected(self):
        """edge() is not importable."""
        src = """\
from vassi.postural_features.common import edge
"""
        with pytest.raises(ValueError, match="edge"):
            _ = load_config_str(src)

    def test_edge_distance_import_rejected(self):
        """edge_distance() is not importable."""
        src = """\
from vassi.postural_features.common import edge_distance
"""
        with pytest.raises(ValueError, match="edge_distance"):
            _ = load_config_str(src)

    def test_standalone_project_components_import_rejected(self):
        """project_components() is a method and not importable."""
        src = """\
from vassi.postural_features.common import project_components
"""
        with pytest.raises(ValueError, match="project_components"):
            _ = load_config_str(src)

    def test_standalone_reject_import_rejected(self):
        """reject() is a method and not importable."""
        src = """\
from vassi.postural_features.common import reject
"""
        with pytest.raises(ValueError, match="reject"):
            _ = load_config_str(src)


# ============================================================================
# gradient, config interpreter
# ============================================================================


class TestGradientConfig:
    """Config interpreter tests for gradient()."""

    def test_gradient_displacement(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 3)
gradient(pose, "displacement", windows=[-3], fill="edge", cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3
        assert kernel.dimensionality == 2

    def test_gradient_angle(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 2)
direction = pose.select([0]).to(pose.select([1]), cross=False)
gradient(direction, "angle", windows=[-3], fill="edge", cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 1

    def test_gradient_diff_scalar(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 2)
dist = pose.select([0]).to(pose.select([1]), cross=False).magnitude()
gradient(dist, "diff", windows=[-3], fill="edge", cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 1

    def test_gradient_wrapped_diff(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 2)
angle_val = pose.select([0]).to(pose.select([1]), cross=False).magnitude()
gradient(angle_val, "wrapped_diff", windows=[-3], fill="edge", cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 1

    def test_gradient_with_order(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 3)
gradient(
    pose, "displacement", windows=[-3],
    fill="edge", cross=False, order=2,
).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3
        assert kernel.dimensionality == 2

    def test_gradient_change_mode(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 2)
direction = pose.select([0]).to(pose.select([1]), cross=False)
gradient(
    direction, "angle", windows=[-3],
    fill="edge", cross=False, mode="change",
).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 1

    def test_gradient_diff_vector(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 2)
vec = pose.select([0]).to(pose.select([1]), cross=False)
gradient(vec, "diff", windows=[-3], fill="edge", cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 1
        assert kernel.dimensionality == 2


class TestKeywordArguments:
    """Positional-or-keyword parameters accepted by keyword in the config DSL.

    The runtime PyO3 API and the .pyi stubs accept every pre-`*` parameter as
    positional-or-keyword. Each case below builds the same kernel with the
    keyword form and the positional form; both must compile. Negative cases
    cover the binder's duplicate / unknown / missing-required errors. Parameter
    names are the documented .pyi names (``target``, ``shifts``, ``from_``).
    """

    def test_to_target_keyword(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target=target, cross=True).magnitude().compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3

    def test_to_target_positional(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3

    def test_select_indices_keyword(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.select(indices=[0, 1]).to(target, cross=True).magnitude().compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 2

    def test_shift_shifts_keyword(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 2)
target = Point("target", 1)
disp = pose.to(target, cross=True)
disp.shift(shifts=[1], cross=False).finalize_shift("edge").magnitude().compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 2

    def test_distance_from_to_keywords(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
pose = Point("pose", 3)
target = Point("target", 1)
distance(from_=pose, to=target, cross=True).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3

    def test_distance_from_to_positional(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
pose = Point("pose", 3)
target = Point("target", 1)
distance(pose, target, cross=True).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3

    def test_define_name_keyword(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().define(name="d").compile()
"""
        info = validate_config_str(src)
        assert "d" in info.names[0]

    def test_velocity_point_keyword(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import velocity
pose = Point("pose", 3)
velocity(point=pose, windows=[-3], fill="edge", cross=False).magnitude().compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3

    def test_constant_values_keyword(self):
        src = """\
from vassi.postural_features.expressions.static import StaticScalar
StaticScalar.constant(values=[1.0, 2.0, 3.0]).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3

    def test_gradient_metric_keyword(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 3)
gradient(pose, metric="displacement", windows=[-3], fill="edge", cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3

    def test_min_other_keyword(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
a = pose.to(target, cross=True).magnitude()
a.min(other=a, cross=False).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3

    # ------------------------------------------------------------------
    # Negatives: the binder's duplicate / unknown / missing errors.
    # ------------------------------------------------------------------

    def test_duplicate_positional_and_keyword_rejected(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, target=target, cross=True).compile()
"""
        with pytest.raises(ValueError, match="multiple values for argument 'target'"):
            _ = load_config_str(src)

    def test_unknown_keyword_rejected(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(other=target, cross=True).compile()
"""
        with pytest.raises(ValueError, match="unexpected keyword argument 'other'"):
            _ = load_config_str(src)

    def test_missing_required_rejected(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
pose = Point("pose", 3)
target = Point("target", 1)
distance(from_=pose, cross=True).compile()
"""
        with pytest.raises(ValueError, match="missing required argument 'to'"):
            _ = load_config_str(src)


# ============================================================================
# The source constructor set
# ============================================================================


class TestSourceConstructors:
    """Six constructors, one per (geometry, dimensionality) pairing, mirroring
    the six ``cached_*`` cache referencers."""

    def test_scalar_source_computes(self):
        src = """\
from vassi.postural_features.expressions.temporal import Scalar
Scalar("body_length", 3).multiply(2.0).compile()
"""
        kernel = load_config_str(src)
        assert kernel.num_features == 3
        assert kernel.dimensionality == 1

        data = np.arange(12, dtype=np.float64).reshape(4, 3)
        out = kernel.compute(InputData().add_scalar("body_length", data))
        assert_allclose(out[:, :, 0], data * 2.0)

    def test_static_scalar_source_computes(self):
        src = """\
from vassi.postural_features.expressions.static import StaticScalar
StaticScalar("size_prior", 3).multiply(2.0).compile()
"""
        kernel = load_config_str(src)
        data = np.array([1.0, 2.0, 3.0])
        out = kernel.compute(InputData().add_static_scalar("size_prior", data))
        assert_allclose(out[:, 0], data * 2.0)

    def test_vector_source_computes(self):
        src = """\
from vassi.postural_features.expressions.temporal import Vector
Vector("heading", 2).magnitude().compile()
"""
        kernel = load_config_str(src)
        data = np.array([[[3.0, 4.0], [6.0, 8.0]]])
        out = kernel.compute(InputData().add("heading", data))
        assert_allclose(out[0, :, 0], [5.0, 10.0])

    def test_static_vector_source_computes(self):
        src = """\
from vassi.postural_features.expressions.static import StaticVector
StaticVector("arena_axis", 2).magnitude().compile()
"""
        kernel = load_config_str(src)
        data = np.array([[3.0, 4.0], [6.0, 8.0]])
        out = kernel.compute(InputData().add_static("arena_axis", data))
        assert_allclose(out[:, 0], [5.0, 10.0])

    def test_every_source_constructor_is_importable_and_callable(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point, Scalar, Vector
from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.expressions.static import StaticVector
from vassi.postural_features import concatenate
concatenate([
    Point("pose", 1).flatten(),
    Vector("heading", 1).magnitude(),
    Scalar("body_length", 1),
    StaticPoint("arena", 1).flatten(),
    StaticVector("arena_axis", 1).magnitude(),
    StaticScalar("size_prior", 1),
]).compile()
"""
        kernel = load_config_str(src)
        # The two flattened points contribute two features each.
        assert kernel.num_features == 8

    def test_empty_source_name_rejected(self):
        src = """\
from vassi.postural_features.expressions.temporal import Scalar
Scalar("", 3).compile()
"""
        with pytest.raises(ValueError, match="must not be empty"):
            _ = load_config_str(src)


class TestConfigSelectByEntryName:
    """A config file selects by layout entry name exactly as Python source does.

    The config interpreter and the Python bindings are two front ends onto the
    same expression graph, so a source that carries a Layout must name its
    entries the same way through both.
    """

    PREAMBLE: str = """\
from vassi.postural_features import Layout
from vassi.postural_features.expressions.temporal import Point, Scalar
neighbors = Layout().entry("near_a").entry("near_b").entry("near_c")
"""

    def load(self, expression: str):
        """Compile a config whose final expression is `expression`."""
        return load_config_str(f"{self.PREAMBLE}{expression}.compile()\n")

    def test_select_by_entry_name(self):
        kernel = self.load('Scalar("distance", neighbors).select(["near_a"])')
        assert kernel.names() == ["distance.near_a"]

    def test_chained_select_by_entry_name(self):
        kernel = self.load(
            'Scalar("distance", neighbors).select([0, 1]).select(["near_a"])'
        )
        assert kernel.names() == ["distance.near_a"]

    def test_chained_select_by_entry_name_on_a_point(self):
        kernel = self.load(
            'Point("pose", neighbors).select([0, 1]).select(["near_a"]).flatten()'
        )
        assert kernel.names() == ["pose.near_a.x", "pose.near_a.y"]

    def test_chained_select_drops_the_entries_it_did_not_keep(self):
        """An entry left out of a selection is no longer nameable through it."""
        with pytest.raises(ValueError, match="entry 'near_a' not found in layout"):
            _ = self.load(
                'Scalar("distance", neighbors).select([1, 2]).select(["near_a"])'
            )

    def test_chained_select_drops_the_entries_it_did_not_keep_on_a_point(self):
        with pytest.raises(ValueError, match="entry 'near_a' not found in layout"):
            _ = self.load(
                'Point("pose", neighbors).select([1, 2]).select(["near_a"]).flatten()'
            )

    def test_select_by_entry_name_without_a_layout(self):
        message = (
            "cannot select by name 'near_a': no layout available "
            "(use integer indices or provide a Layout)"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = self.load('Scalar("distance", 3).select(["near_a"])')

    def test_out_of_bounds_index_reads_as_it_does_from_python(self):
        """One wording for one condition, whichever surface reported it."""
        message = "select index 5 is out of bounds for cardinality 3"
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = self.load('Scalar("distance", 3).select([5])')
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = Scalar("distance", 3).select([5])

    def test_negative_index_reads_as_it_does_from_python(self):
        """A negative index addresses no position, and both ends say so alike."""
        message = "select index -1 is out of bounds for cardinality 3"
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = self.load('Scalar("distance", 3).select([-1])')
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = Scalar("distance", 3).select([-1])

    def test_mixed_indices_read_as_they_do_from_python(self):
        """A config file is held to the one-way-throughout rule Python is."""
        neighbors = Layout().entry("near_a").entry("near_b").entry("near_c")
        message = "select indices must be all integers or all names, got both"
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = self.load('Scalar("distance", neighbors).select([0, "near_c"])')
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = Scalar("distance", neighbors).select([0, "near_c"])  # pyright: ignore[reportArgumentType]


class TestConfigLayoutSurvivesOnlyWhereTheAxisDoes:
    """A layout reaches a later `select` only where it still describes the axis.

    A layout names positions on the feature axis, so it travels with an
    expression exactly as far as those positions do. An operation carries it
    forward when the call holds no second expression, so there is one layout to
    carry rather than two that may disagree, and the result keeps one feature
    for each entry that layout names: `select` carries the entries it kept, in
    the order it kept them, and the others carry all of them. An operation that
    multiplies the axis, collapses it to a single feature, or pairs the receiver
    against a second expression leaves the entry names addressing positions that
    have moved, and drops it.

    Both surfaces answer by that rule, so a config file and the equivalent
    binding chain reach one answer, whether that answer is a set of names or a
    refusal.

    Seven operations still drop a layout the rule would have let through:
    `magnitude` and the windowed derivatives `gradient`, `velocity`, `speed`,
    `angular_change`, `angular_speed` and `angular_velocity`. Each returns one
    feature per entry in order, and both surfaces drop the layout there, so the
    two answers agree anyway.
    """

    PREAMBLE: str = """\
from vassi.postural_features import Layout
from vassi.postural_features.expressions.temporal import Point, Scalar, Vector
from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.expressions.static import StaticVector
from vassi.postural_features.common import gradient, speed
body = Layout().entry("near_a").entry("near_b").entry("near_c")
solo = Layout().entry("solo")
"""

    @staticmethod
    def outcome(call: Callable[[], list[str]]) -> Outcome:
        """What one surface did: the names it produced, or the error it gave."""
        try:
            return ("names", call())
        except ValueError as error:
            return ("error", str(error))

    def assert_surfaces_agree(
        self, expression: str, binding_chain: Callable[[], Expression]
    ) -> str:
        """The config file and the equivalent binding chain reach one answer.

        Returns the kind of answer both reached, which the two callers below
        check against the outcome the case is named for. Agreement alone is
        too weak on its own: a chain that should resolve a name and a chain
        that should refuse one both agree when the two surfaces refuse.
        """
        from_config = self.outcome(
            lambda: load_config_str(f"{self.PREAMBLE}{expression}.compile()\n").names()
        )
        from_bindings = self.outcome(lambda: binding_chain().compile().names())

        config_kind, config_result = from_config
        binding_kind, binding_result = from_bindings
        detail = (
            f"{expression}\n"
            f"  config   {config_kind}: {config_result}\n"
            f"  bindings {binding_kind}: {binding_result}"
        )

        assert config_kind == binding_kind, detail
        if isinstance(config_result, list):
            assert config_result == binding_result, detail
        else:
            # The config wraps its message in a source location.
            assert isinstance(binding_result, str)
            assert binding_result in config_result, detail
        return config_kind

    def assert_both_resolve(
        self, expression: str, binding_chain: Callable[[], Expression]
    ) -> None:
        """Both surfaces name the feature the entry addresses.

        Agreement between the surfaces cannot show that the entry resolved to
        the right column, because both resolve it through the same
        `select_sub_layout`. The derived feature name is the independent
        witness: it is built from the node graph rather than from the layout,
        so a name resolving to the wrong column comes back carrying a
        different entry's name.
        """
        kind = self.assert_surfaces_agree(expression, binding_chain)
        assert kind == "names", (
            f"{expression}\n  both surfaces refused; the layout was to survive here"
        )
        selected = re.findall(r'select\(\["([^"]+)"\]\)', expression)
        assert selected, f"{expression}\n  no named select to check the column of"
        entry = selected[-1]
        produced = binding_chain().compile().names()
        assert all(entry in name for name in produced), (
            f"{expression}\n  selected {entry!r} and got {produced}"
        )

    def assert_both_refuse(
        self, expression: str, binding_chain: Callable[[], Expression]
    ) -> None:
        """Both surfaces refuse the name, so the layout ended before it."""
        kind = self.assert_surfaces_agree(expression, binding_chain)
        assert kind == "error", (
            f"{expression}\n  both surfaces resolved; the layout was to end here"
        )

    def layout(self) -> Layout:
        return Layout().entry("near_a").entry("near_b").entry("near_c")

    # -- shift: the layout survives unless a cross-shift multiplies the axis --

    def test_a_multi_offset_cross_shift_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            'Point("p", body).shift([-1, -2], cross=True).select(["near_b"])',
            lambda: (
                Point("p", self.layout()).shift([-1, -2], cross=True).select(["near_b"])
            ),
        )

    def test_a_second_shift_over_several_offsets_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            (
                'Point("p", body).shift([-1], cross=False)'
                '.shift([-1, -2], cross=True).select(["near_b"])'
            ),
            lambda: (
                Point("p", self.layout())
                .shift([-1], cross=False)
                .shift([-1, -2], cross=True)
                .select(["near_b"])
            ),
        )

    def test_finalizing_a_multi_offset_cross_shift_does_not_revive_the_layout(
        self,
    ) -> None:
        self.assert_both_refuse(
            (
                'Point("p", body).shift([-1, -2], cross=True)'
                '.finalize_shift("edge").select(["near_b"])'
            ),
            lambda: (
                Point("p", self.layout())
                .shift([-1, -2], cross=True)
                .finalize_shift("edge")
                .select(["near_b"])
            ),
        )

    def test_a_single_entry_layout_ends_with_the_axis_it_named(self) -> None:
        self.assert_both_refuse(
            'Point("p", solo).shift([-1, -2], cross=True).select(["solo"])',
            lambda: (
                Point("p", Layout().entry("solo"))
                .shift([-1, -2], cross=True)
                .select(["solo"])
            ),
        )

    def test_offsets_broadcast_over_one_entry_end_the_layout(self) -> None:
        self.assert_both_refuse(
            'Point("p", solo).shift([-1, -2], cross=False).select(["solo"])',
            lambda: (
                Point("p", Layout().entry("solo"))
                .shift([-1, -2], cross=False)
                .select(["solo"])
            ),
        )

    def test_a_single_offset_cross_shift_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Point("p", body).shift([-1], cross=True).select(["near_b"])',
            lambda: (
                Point("p", self.layout()).shift([-1], cross=True).select(["near_b"])
            ),
        )

    def test_an_element_wise_shift_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Point("p", body).shift([-1], cross=False).select(["near_b"])',
            lambda: (
                Point("p", self.layout()).shift([-1], cross=False).select(["near_b"])
            ),
        )

    # -- flatten: it doubles the axis on a point or a vector, and is the
    # identity on a scalar, so the layout ends on the one and survives the
    # other --

    def test_flattening_a_point_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            'Point("p", body).flatten().select(["near_b"])',
            lambda: Point("p", self.layout()).flatten().select(["near_b"]),
        )

    def test_flattening_a_vector_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            'Vector("v", body).flatten().select(["near_b"])',
            lambda: Vector("v", self.layout()).flatten().select(["near_b"]),
        )

    def test_flattening_a_static_point_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            'StaticPoint("sp", body).flatten().select(["near_b"])',
            lambda: StaticPoint("sp", self.layout()).flatten().select(["near_b"]),
        )

    def test_flattening_a_static_vector_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            'StaticVector("sv", body).flatten().select(["near_b"])',
            lambda: StaticVector("sv", self.layout()).flatten().select(["near_b"]),
        )

    def test_flattening_a_scalar_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Scalar("s", body).flatten().select(["near_b"])',
            lambda: Scalar("s", self.layout()).flatten().select(["near_b"]),
        )

    def test_flattening_a_static_scalar_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'StaticScalar("ss", body).flatten().select(["near_b"])',
            lambda: StaticScalar("ss", self.layout()).flatten().select(["near_b"]),
        )

    def test_flattening_a_shifted_scalar_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Scalar("s", body).shift([-1], cross=False).flatten().select(["near_b"])',
            lambda: (
                Scalar("s", self.layout())
                .shift([-1], cross=False)
                .flatten()
                .select(["near_b"])
            ),
        )

    def test_flattening_a_shifted_point_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            'Point("p", body).shift([-1], cross=False).flatten().select(["near_b"])',
            lambda: (
                Point("p", self.layout())
                .shift([-1], cross=False)
                .flatten()
                .select(["near_b"])
            ),
        )

    # -- absolute: one value per value, in place, on every geometry --

    def test_absolute_on_a_scalar_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Scalar("s", body).absolute().select(["near_b"])',
            lambda: Scalar("s", self.layout()).absolute().select(["near_b"]),
        )

    def test_absolute_on_a_point_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Point("p", body).absolute().select(["near_b"])',
            lambda: Point("p", self.layout()).absolute().select(["near_b"]),
        )

    def test_absolute_on_a_static_vector_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'StaticVector("sv", body).absolute().select(["near_b"])',
            lambda: StaticVector("sv", self.layout()).absolute().select(["near_b"]),
        )

    def test_absolute_over_selected_positions_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Scalar("s", body).absolute([1]).select(["near_b"])',
            lambda: Scalar("s", self.layout()).absolute([1]).select(["near_b"]),
        )

    # -- fill_non_finite: one value per value, in place, on every geometry --

    def test_filling_a_scalar_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Scalar("s", body).fill_non_finite(0.0).select(["near_b"])',
            lambda: Scalar("s", self.layout()).fill_non_finite(0.0).select(["near_b"]),
        )

    def test_filling_a_point_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Point("p", body).fill_non_finite(0.0).select(["near_b"])',
            lambda: Point("p", self.layout()).fill_non_finite(0.0).select(["near_b"]),
        )

    def test_filling_a_static_vector_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'StaticVector("sv", body).fill_non_finite(0.0).select(["near_b"])',
            lambda: (
                StaticVector("sv", self.layout())
                .fill_non_finite(0.0)
                .select(["near_b"])
            ),
        )

    # -- divide_dt: one division per feature, the axis untouched --

    def test_dividing_a_shifted_scalar_by_dt_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Scalar("s", body).shift([-1], cross=False).divide_dt().select(["near_b"])',
            lambda: (
                Scalar("s", self.layout())
                .shift([-1], cross=False)
                .divide_dt()
                .select(["near_b"])
            ),
        )

    def test_dividing_a_shifted_vector_by_dt_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Vector("v", body).shift([-1], cross=False).divide_dt().select(["near_b"])',
            lambda: (
                Vector("v", self.layout())
                .shift([-1], cross=False)
                .divide_dt()
                .select(["near_b"])
            ),
        )

    # -- finalize_shift: it resolves the boundary values and nothing else --

    def test_finalizing_a_shifted_point_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            (
                'Point("p", body).shift([-1], cross=False)'
                '.finalize_shift("edge").select(["near_b"])'
            ),
            lambda: (
                Point("p", self.layout())
                .shift([-1], cross=False)
                .finalize_shift("edge")
                .select(["near_b"])
            ),
        )

    def test_finalizing_a_shifted_scalar_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            (
                'Scalar("s", body).shift([-1], cross=False)'
                '.finalize_shift("edge").select(["near_b"])'
            ),
            lambda: (
                Scalar("s", self.layout())
                .shift([-1], cross=False)
                .finalize_shift("edge")
                .select(["near_b"])
            ),
        )

    # -- a constant operand brings no axis of its own, so the entries stay put --

    def test_adding_a_constant_to_a_scalar_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Scalar("s", body).add(2.0).select(["near_b"])',
            lambda: Scalar("s", self.layout()).add(2.0).select(["near_b"]),
        )

    def test_scaling_a_vector_by_a_constant_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Vector("v", body).multiply(2.0).select(["near_b"])',
            lambda: Vector("v", self.layout()).multiply(2.0).select(["near_b"]),
        )

    def test_adding_a_constant_to_a_static_scalar_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'StaticScalar("ss", body).add(2.0).select(["near_b"])',
            lambda: StaticScalar("ss", self.layout()).add(2.0).select(["near_b"]),
        )

    def test_clamping_a_scalar_against_a_constant_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Scalar("s", body).min(2.0).select(["near_b"])',
            lambda: Scalar("s", self.layout()).min(2.0).select(["near_b"]),
        )

    # -- a second expression brings a layout of its own, so neither survives --

    def test_adding_two_scalars_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            'Scalar("s", body).add(Scalar("t", body), cross=False).select(["near_b"])',
            lambda: (
                Scalar("s", self.layout())
                .add(Scalar("t", self.layout()), cross=False)
                .select(["near_b"])
            ),
        )

    def test_a_displacement_between_two_points_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            'Point("p", body).to(Point("q", body), cross=False).select(["near_b"])',
            lambda: (
                Point("p", self.layout())
                .to(Point("q", self.layout()), cross=False)
                .select(["near_b"])
            ),
        )

    # -- a reduction to one feature leaves the entries nothing to name --

    def test_summing_a_scalar_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            'Scalar("s", body).sum().select(["near_b"])',
            lambda: Scalar("s", self.layout()).sum().select(["near_b"]),
        )

    def test_concatenating_two_scalars_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            'Scalar("s", body).concatenate(Scalar("t", 2)).select(["near_b"])',
            lambda: (
                Scalar("s", self.layout())
                .concatenate(Scalar("t", 2))
                .select(["near_b"])
            ),
        )

    # -- select carries the entries it kept, in the order it kept them --

    def test_selecting_a_subset_by_name_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Point("p", body).select(["near_c", "near_b"]).select(["near_b"])',
            lambda: (
                Point("p", self.layout())
                .select(["near_c", "near_b"])
                .select(["near_b"])
            ),
        )

    def test_selecting_a_subset_by_index_keeps_the_layout(self) -> None:
        self.assert_both_resolve(
            'Point("p", body).select([2, 1]).select(["near_b"])',
            lambda: Point("p", self.layout()).select([2, 1]).select(["near_b"]),
        )

    # -- these leave the axis alone and both surfaces drop the layout anyway --

    def test_the_magnitude_of_a_vector_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            'Vector("v", body).magnitude().select(["near_b"])',
            lambda: Vector("v", self.layout()).magnitude().select(["near_b"]),
        )

    def test_the_gradient_of_a_point_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            (
                'gradient(Point("p", body), "displacement", windows=[3],'
                ' fill="edge", cross=False).select(["near_b"])'
            ),
            lambda: gradient(
                Point("p", self.layout()),
                "displacement",
                windows=[3],
                fill="edge",
                cross=False,
            ).select(["near_b"]),
        )

    def test_the_speed_of_a_point_ends_the_layout(self) -> None:
        self.assert_both_refuse(
            (
                'speed(Point("p", body), windows=[3], fill="edge",'
                ' cross=False).select(["near_b"])'
            ),
            lambda: speed(
                Point("p", self.layout()), windows=[3], fill="edge", cross=False
            ).select(["near_b"]),
        )


class TestConfigCachedReferenceAcceptsALayout:
    """A config file hands a ``Layout`` to every ``cached_*`` door, and the
    entry name selects the feature the cache definition put in that position.

    Each case compiles the cache definition and a name-selected reference into
    one kernel, so the selected feature is read against the definition's own
    output.
    """

    PREAMBLE: str = """\
from vassi.postural_features import Layout, concatenate
from vassi.postural_features.expressions.temporal import (
    Point, Scalar, Vector, cached_point, cached_scalar, cached_vector
)
from vassi.postural_features.expressions.static import (
    StaticPoint, StaticScalar, StaticVector,
    cached_static_point, cached_static_scalar, cached_static_vector,
)
body = Layout().entry("head").entry("middle").entry("tail")
"""

    # The entry the reference selects, and the position the definition put it in.
    PICKED_INDEX: int = 2

    def load(self, expression: str):
        return load_config_str(f"{self.PREAMBLE}{expression}.compile()\n")

    @staticmethod
    def distinct_pairs(n_timestamps: int) -> np.ndarray:
        """A (T, 3, 2) array whose every feature carries its own values."""
        return np.arange(n_timestamps * 6, dtype=np.float64).reshape(n_timestamps, 3, 2)

    def test_cached_scalar_selects_the_named_feature(self):
        kernel = self.load(
            (
                'concatenate([Scalar("values", body).cache("v"),'
                ' cached_scalar("v", body).select(["tail"])])'
            )
        )
        data = np.arange(24, dtype=np.float64).reshape(8, 3)
        output = kernel.compute(InputData().add_scalar("values", data))

        assert kernel.num_features == 4
        assert_allclose(output[:, 3, 0], data[:, self.PICKED_INDEX])
        assert not np.allclose(output[:, 3, 0], data[:, 0])

    def test_cached_vector_selects_the_named_feature(self):
        kernel = self.load(
            (
                'concatenate([Vector("edges", body).cache("e").flatten(),'
                ' cached_vector("e", body).select(["tail"]).flatten()])'
            )
        )
        data = self.distinct_pairs(8)
        output = kernel.compute(InputData().add("edges", data))

        assert kernel.num_features == 8
        assert_allclose(output[:, 6:8, 0], data[:, self.PICKED_INDEX, :])
        assert not np.allclose(output[:, 6:8, 0], data[:, 0, :])

    def test_cached_point_selects_the_named_feature(self):
        kernel = self.load(
            (
                'concatenate([Point("keypoints", body).cache("k").flatten(),'
                ' cached_point("k", body).select(["tail"]).flatten()])'
            )
        )
        data = self.distinct_pairs(8)
        output = kernel.compute(InputData().add("keypoints", data))

        assert kernel.num_features == 8
        assert_allclose(output[:, 6:8, 0], data[:, self.PICKED_INDEX, :])
        assert not np.allclose(output[:, 6:8, 0], data[:, 0, :])

    def test_cached_static_scalar_selects_the_named_feature(self):
        kernel = self.load(
            (
                'concatenate([StaticScalar("sizes", body).cache("s"),'
                ' cached_static_scalar("s", body).select(["tail"])])'
            )
        )
        data = np.array([3.0, 5.0, 7.0])
        output = kernel.compute(InputData().add_static_scalar("sizes", data))

        assert kernel.num_features == 4
        assert_allclose(output[3, 0], data[self.PICKED_INDEX])
        assert output[3, 0] != data[0]

    def test_cached_static_vector_selects_the_named_feature(self):
        kernel = self.load(
            (
                'concatenate([StaticVector("axes", body).cache("a").flatten(),'
                ' cached_static_vector("a", body).select(["tail"]).flatten()])'
            )
        )
        data = np.arange(6, dtype=np.float64).reshape(3, 2)
        output = kernel.compute(InputData().add_static("axes", data))

        assert kernel.num_features == 8
        assert_allclose(output[6:8, 0], data[self.PICKED_INDEX, :])
        assert not np.allclose(output[6:8, 0], data[0, :])

    def test_cached_static_point_selects_the_named_feature(self):
        kernel = self.load(
            (
                'concatenate([StaticPoint("reference", body).cache("r").flatten(),'
                ' cached_static_point("r", body).select(["tail"]).flatten()])'
            )
        )
        data = np.arange(6, dtype=np.float64).reshape(3, 2)
        output = kernel.compute(InputData().add_static("reference", data))

        assert kernel.num_features == 8
        assert_allclose(output[6:8, 0], data[self.PICKED_INDEX, :])
        assert not np.allclose(output[6:8, 0], data[0, :])

    def test_an_integer_leaves_the_reference_without_names(self):
        """The widening is the layout, so an integer still refuses a name."""
        message = (
            "cannot select by name 'tail': no layout available "
            "(use integer indices or provide a Layout)"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = self.load('cached_scalar("v", 3).select(["tail"])')

    def test_a_name_the_layout_does_not_hold_is_refused(self):
        with pytest.raises(ValueError, match="entry 'snout' not found in layout"):
            _ = self.load('cached_point("k", body).select(["snout"])')

    def test_an_empty_layout_is_refused_by_every_door(self):
        """A layout naming nothing resolves to a count of zero.

        The check sits on the cardinality argument, so it covers the integer
        form and the layout form alike. The cache referencers are where that
        placement is observable: a source constructor is guarded a second time
        downstream by the input node, which reports the same text.
        """
        doors = [
            "cached_scalar",
            "cached_vector",
            "cached_point",
            "cached_static_scalar",
            "cached_static_vector",
            "cached_static_point",
        ]
        for door in doors:
            with pytest.raises(ValueError, match="cardinality must be >= 1"):
                _ = self.load(f'{door}("c", Layout())')

    def test_an_empty_layout_is_refused_by_every_source_constructor(self):
        sources = [
            "Scalar",
            "Vector",
            "Point",
            "StaticScalar",
            "StaticVector",
            "StaticPoint",
        ]
        for source in sources:
            with pytest.raises(ValueError, match="cardinality must be >= 1"):
                _ = self.load(f'{source}("s", Layout())')

    def test_a_zero_count_still_reads_the_same(self):
        """The hoisted check leaves the integer form's wording alone."""
        with pytest.raises(ValueError, match="cardinality must be >= 1"):
            _ = self.load('cached_scalar("c", 0)')
        with pytest.raises(ValueError, match="cardinality must be >= 1"):
            _ = self.load('Scalar("s", 0)')

    def test_a_negative_count_reads_the_same(self):
        with pytest.raises(ValueError, match="cardinality must be >= 1"):
            _ = self.load('cached_scalar("c", -3)')

    def test_a_cardinality_that_is_neither_form_names_the_condition(self):
        message = "cardinality must be an integer or Layout, got str"
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = self.load('cached_scalar("c", "three")')


class TestConfigCacheMismatchNamesTheDoor:
    """A config file gets the same report the Python source it mirrors gets:
    a reference that disagrees with its definition names the ``cached_*`` door
    it was written through.

    All six doors reach both checks. The door name is the only part of either
    sentence that varies across them, so a report naming one fixed door fails
    the other five cases.
    """

    PREAMBLE: str = """\
from vassi.postural_features import concatenate
from vassi.postural_features.expressions.temporal import (
    Point, Scalar, Vector, cached_point, cached_scalar, cached_vector
)
from vassi.postural_features.expressions.static import (
    StaticPoint, StaticScalar, StaticVector,
    cached_static_point, cached_static_scalar, cached_static_vector,
)
"""

    def load(self, expression: str):
        return load_config_str(f"{self.PREAMBLE}{expression}.compile()\n")

    def test_a_cardinality_mismatch_names_the_door(self):
        """Each door defines a cache of three features and asks for five."""
        cases = [
            (
                "cached_scalar",
                'concatenate([Scalar("values", 3).cache("c"), cached_scalar("c", 5)])',
            ),
            (
                "cached_vector",
                (
                    'concatenate([Vector("edges", 3).cache("c").magnitude(),'
                    ' cached_vector("c", 5).magnitude()])'
                ),
            ),
            (
                "cached_point",
                (
                    'concatenate([Point("keypoints", 3).cache("c").flatten(),'
                    ' cached_point("c", 5).flatten()])'
                ),
            ),
            (
                "cached_static_scalar",
                (
                    'concatenate([StaticScalar("sizes", 3).cache("c"),'
                    ' cached_static_scalar("c", 5)])'
                ),
            ),
            (
                "cached_static_vector",
                (
                    'concatenate([StaticVector("axes", 3).cache("c").magnitude(),'
                    ' cached_static_vector("c", 5).magnitude()])'
                ),
            ),
            (
                "cached_static_point",
                (
                    'concatenate([StaticPoint("reference", 3).cache("c").flatten(),'
                    ' cached_static_point("c", 5).flatten()])'
                ),
            ),
        ]
        for door, expression in cases:
            message = (
                f"Cache 'c' has cardinality 3 (from .cache()), "
                f'but {door}("c", 5) specifies cardinality 5.'
            )
            with pytest.raises(ValueError, match=re.escape(message)):
                _ = self.load(expression)

    def test_a_dimensionality_mismatch_names_the_door(self):
        """Each door meets a cache stored at the width the other half reads."""
        cases = [
            (
                "cached_scalar",
                2,
                1,
                (
                    'concatenate([Vector("edges", 3).cache("c").magnitude(),'
                    ' cached_scalar("c", 3)])'
                ),
            ),
            (
                "cached_vector",
                1,
                2,
                (
                    'concatenate([Scalar("values", 3).cache("c"),'
                    ' cached_vector("c", 3).magnitude()])'
                ),
            ),
            (
                "cached_point",
                1,
                2,
                (
                    'concatenate([Scalar("values", 3).cache("c"),'
                    ' cached_point("c", 3).flatten()])'
                ),
            ),
            (
                "cached_static_scalar",
                2,
                1,
                (
                    'concatenate([StaticVector("axes", 3).cache("c").magnitude(),'
                    ' cached_static_scalar("c", 3)])'
                ),
            ),
            (
                "cached_static_vector",
                1,
                2,
                (
                    'concatenate([StaticScalar("sizes", 3).cache("c"),'
                    ' cached_static_vector("c", 3).magnitude()])'
                ),
            ),
            (
                "cached_static_point",
                1,
                2,
                (
                    'concatenate([StaticScalar("sizes", 3).cache("c"),'
                    ' cached_static_point("c", 3).flatten()])'
                ),
            ),
        ]
        for door, stored, read_at, expression in cases:
            message = (
                f"Cache 'c' has dimensionality {stored} "
                f"but {door} expects dimensionality {read_at}."
            )
            with pytest.raises(ValueError, match=re.escape(message)):
                _ = self.load(expression)


class TestConfigBuiltins:
    """A config file spells `float`, `range` and `slice` as Python does.

    The grammar is a Python subset, so a config file compiles to the same
    kernel whether it is loaded as data or imported as a module.
    """

    PREAMBLE: str = """\
from vassi.postural_features import Layout
from vassi.postural_features.expressions.temporal import Point
body = Layout().entry("a").entry("b").entry("c").entry("d")
"""

    def names(self, expression: str) -> list[str]:
        """The feature names the config's final expression compiles to."""
        return load_config_str(f"{self.PREAMBLE}{expression}.compile()\n").names()

    def test_a_range_selects_the_run_it_spells(self):
        assert self.names('Point("pose", body).select(range(1, 3)).flatten()') == [
            "pose.b.x",
            "pose.b.y",
            "pose.c.x",
            "pose.c.y",
        ]

    @pytest.mark.parametrize(
        "bounds",
        [slice(1, 3), slice(None, None, -1), slice(-2, None), slice(1, None, 2)],
        ids=str,
    )
    def test_a_slice_selects_what_it_selects_through_the_bindings(self, bounds: slice):
        """One spelling, one selection, whichever surface read it."""
        body = Layout().entry("a").entry("b").entry("c").entry("d")
        spelled = f"slice({bounds.start}, {bounds.stop}, {bounds.step})"
        assert self.names(f'Point("pose", body).select({spelled}).flatten()') == (
            Point("pose", body).select(bounds).flatten().names()
        )

    def test_float_fills_a_boundary_timestamp_with_nan(self):
        src = """\
from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
disp = pose.shift([-1], cross=False).to(pose, cross=False)
disp.finalize_shift(float("nan")).magnitude().compile()
"""
        kernel = load_config_str(src)
        output = kernel.compute(InputData().add("pose", np.zeros((4, 3, 2))))
        assert np.isnan(output[0]).all()
        assert np.isfinite(output[1:]).all()

    def test_float_names_what_it_cannot_convert(self):
        message = "float() could not parse 'abc' as a number"
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = self.names('Point("pose", body).flatten().add(float("abc"))')

    def test_a_builtin_name_cannot_be_reassigned(self):
        expression = 'Point("pose", body).flatten().compile()'
        for name in ("float", "range", "slice"):
            message = f"'{name}' is the name of a function or class"
            with pytest.raises(ValueError, match=re.escape(message)):
                _ = load_config_str(f"{self.PREAMBLE}{name} = 3\n{expression}\n")


def test_layout_entry_names_is_a_property_in_a_config() -> None:
    source = """
from vassi.postural_features import Layout
from vassi.postural_features.expressions.temporal import Scalar

names = Layout().entry("a").entry("b")
Scalar("s", names).select(names.entry_names{call}).compile()
"""
    assert load_config_str(source.format(call="")).names() == ["s.a", "s.b"]
    with pytest.raises(ValueError, match="property"):
        _ = load_config_str(source.format(call="()"))


# ============================================================================
# Shifted operands: the same in a config and in Python
# ============================================================================


class TestShiftedOperand:
    """A config accepts a shifted operand where the Python method does."""

    PREAMBLE: str = """\
from vassi.postural_features.expressions.static import StaticScalar, StaticVector
from vassi.postural_features.expressions.temporal import Scalar, Vector
"""

    def _accepts(self, receiver: str, method: str, operand: str) -> tuple[bool, bool]:
        """Whether Python and whether a config accept the call."""
        shifted = f'{operand}("x", 1).shift([-1], cross=False)'
        result = f"{receiver}.{method}({shifted}, cross=False)"
        source = f'{self.PREAMBLE}result = {result}.finalize_shift(fill="edge")\n'
        try:
            exec(source, {})
            in_python = True
        except TypeError:
            in_python = False
        try:
            _ = validate_config_str(source + "kernel = result.compile()\n")
            in_config = True
        except ValueError:
            in_config = False
        return in_python, in_config

    @pytest.mark.parametrize(
        ("receiver", "method", "operand"),
        [
            *(
                ("Vector", method, "Vector")
                for method in (
                    "add",
                    "subtract",
                    "angle",
                    "alignment",
                    "project",
                    "project_scalar",
                    "project_components",
                    "reject",
                )
            ),
            *(("Vector", method, "Scalar") for method in ("multiply", "divide")),
            *(
                ("Scalar", method, "Scalar")
                for method in (
                    "add",
                    "subtract",
                    "multiply",
                    "divide",
                    "min",
                    "max",
                    "mean",
                )
            ),
        ],
    )
    def test_only_an_unshifted_temporal_expression_refuses_it(
        self, receiver: str, method: str, operand: str
    ):
        temporal = f'{receiver}("a", 1)'
        assert self._accepts(temporal, method, operand) == (False, False)
        shifted = f"{temporal}.shift([0], cross=False)"
        assert self._accepts(shifted, method, operand) == (True, True)
        assert self._accepts(f"Static{temporal}", method, operand) == (True, True)
