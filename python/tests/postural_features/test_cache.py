"""Tests for caching Python bindings."""

import re

import numpy as np
import pytest
from numpy.testing import assert_allclose

from vassi.postural_features import InputData, Layout, concatenate
from vassi.postural_features.expressions.static import (
    StaticPoint,
    StaticScalar,
    StaticVector,
    cached_static_point,
    cached_static_scalar,
    cached_static_vector,
)
from vassi.postural_features.expressions.temporal import (
    Point,
    Scalar,
    Vector,
    cached_point,
    cached_scalar,
    cached_vector,
)


class TestCacheBasic:
    """Test basic cache + cached_x end-to-end."""

    def test_cache_basic_scalar(self):
        """Basic cache + cached_scalar end-to-end."""
        pts = Point("pose", 4).select([1, 2, 3])
        pts_prev = pts.shift([-5], cross=False)
        speed = (
            pts_prev.to(pts, cross=False)
            .magnitude()
            .finalize_shift("edge")
            .cache("speed")
        )
        result = concatenate(
            [
                speed,
                cached_scalar("speed", 3).min(),
                cached_scalar("speed", 3).mean(),
                cached_scalar("speed", 3).max(),
            ]
        )
        kernel = result.compile()
        # 3 features from speed + 1 min + 1 mean + 1 max = 6
        assert kernel.num_features == 6
        assert kernel.dimensionality == 1

        # Compute with test data
        data = np.random.default_rng(42).standard_normal((50, 4, 2))
        inputs = InputData().add("pose", data)
        output = kernel.compute(inputs)
        assert output.shape == (50, 6, 1)

    def test_cache_values_match_non_cached(self):
        """Cached computation produces same numerical results as non-cached."""
        pts = Point("pose", 4).select([0, 1, 2])
        pts_prev = pts.shift([-1], cross=False)
        speed_expr = pts_prev.to(pts, cross=False).magnitude().finalize_shift("edge")

        # Non-cached: compute speed separately
        speed_kernel = speed_expr.compile()

        # Cached: speed + reductions in one kernel
        cached_speed = speed_expr.cache("speed")
        cached_result = concatenate(
            [
                cached_speed,
                cached_scalar("speed", 3).min(),
                cached_scalar("speed", 3).max(),
            ]
        )
        cached_kernel = cached_result.compile()

        data = np.random.default_rng(123).standard_normal((100, 4, 2))
        inputs = InputData().add("pose", data)

        speed_output = speed_kernel.compute(inputs)  # shape (100, 3, 1)
        cached_output = cached_kernel.compute(inputs)  # shape (100, 5, 1)

        # First 3 features of cached output should match speed output
        assert_allclose(cached_output[:, :3, :], speed_output, atol=1e-10)

        # Feature 3 should be min of speed across features per timestep
        for t in range(100):
            speed_vals = speed_output[t, :, 0]
            assert_allclose(cached_output[t, 3, 0], np.min(speed_vals), atol=1e-10)
            assert_allclose(cached_output[t, 4, 0], np.max(speed_vals), atol=1e-10)


class TestCachedTypeVariants:
    """Test all 6 cached_x constructor functions."""

    def test_cached_scalar_type(self):
        """cached_scalar returns Scalar."""
        s = cached_scalar("s", 3)
        assert isinstance(s, Scalar)
        assert s.cardinality == 3

    def test_cached_vector_type(self):
        """cached_vector returns Vector."""
        v = cached_vector("v", 3)
        assert isinstance(v, Vector)
        assert v.cardinality == 3

    def test_cached_point_type(self):
        """cached_point returns Point."""
        p = cached_point("p", 3)
        assert isinstance(p, Point)
        assert p.cardinality == 3

    def test_cached_static_scalar_type(self):
        """cached_static_scalar returns StaticScalar."""
        ss = cached_static_scalar("ss", 2)
        assert isinstance(ss, StaticScalar)
        assert ss.cardinality == 2

    def test_cached_static_vector_type(self):
        """cached_static_vector returns StaticVector."""
        sv = cached_static_vector("sv", 2)
        assert isinstance(sv, StaticVector)
        assert sv.cardinality == 2

    def test_cached_static_point_type(self):
        """cached_static_point returns StaticPoint."""
        sp = cached_static_point("sp", 2)
        assert isinstance(sp, StaticPoint)
        assert sp.cardinality == 2


class TestCacheCardinality:
    """Test cardinality queries on cached expressions."""

    def test_cache_preserves_cardinality(self):
        """cache("x").cardinality returns correct value."""
        pts = Point("pose", 4)
        cached = pts.cache("pts")
        assert cached.cardinality == 4

    def test_cache_select_then_cache(self):
        """Selecting then caching preserves selected cardinality."""
        pts = Point("pose", 10).select([0, 2, 4])
        cached = pts.cache("selected")
        assert cached.cardinality == 3

    def test_cardinality_on_unshifted_types(self):
        """cardinality() is available on all expression types."""
        p = Point("pose", 5)
        assert p.cardinality == 5

        sp = StaticPoint("ref", 3)
        assert sp.cardinality == 3

        c = StaticScalar.constant([1.0])
        assert c.cardinality == 1


class TestCacheErrors:
    """Test compile-time error detection for cache misuse."""

    def test_cache_error_missing(self):
        """CacheLoad without matching Cache raises error at compile time."""
        result = cached_scalar("nonexistent", 3)
        with pytest.raises(RuntimeError, match="nonexistent"):
            _ = result.compile()

    def test_cache_error_duplicate(self):
        """Duplicate cache names with different parents raise error."""
        pts_a = Point("pose", 4)
        pts_b = Point("target", 4)
        a = pts_a.flatten().cache("dup")
        b = pts_b.flatten().cache("dup")
        # Two different Cache nodes with the same name in one compilation
        result = concatenate([a, b])
        with pytest.raises(RuntimeError, match="dup"):
            _ = result.compile()

    def test_cache_error_cardinality_mismatch(self):
        """Wrong cardinality in cached_scalar raises error."""
        pts = Point("pose", 4)
        cached = pts.flatten().cache("pts_flat")  # cardinality 8
        result = concatenate(
            [
                cached,
                cached_scalar("pts_flat", 5).min(),  # wrong: should be 8
            ]
        )
        with pytest.raises(RuntimeError, match="pts_flat"):
            _ = result.compile()

    def test_cache_error_dimensionality_mismatch(self):
        """cached_scalar for a vector cache raises error."""
        pts = Point("pose", 4)
        target = Point("target", 1)
        vec = pts.to(target, cross=True)  # Vector, cardinality 4
        cached_vec = vec.cache("v")
        # Use cached_scalar (dim=1) to reference a vector cache (dim=2)
        result = concatenate(
            [
                cached_vec.magnitude(),
                cached_scalar("v", 4).min(),  # wrong: "v" is vector (dim=2)
            ]
        )
        with pytest.raises(RuntimeError, match="v"):
            _ = result.compile()

    def test_cache_empty_name_error(self):
        """Empty cache name raises ValueError."""
        pts = Point("pose", 4)
        with pytest.raises(ValueError, match="empty"):
            _ = pts.cache("")

    def test_cached_scalar_empty_name_error(self):
        """Empty name in cached_scalar raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            _ = cached_scalar("", 3)

    def test_cached_scalar_zero_cardinality_error(self):
        """Zero cardinality in cached_scalar raises ValueError."""
        with pytest.raises(ValueError, match="cardinality"):
            _ = cached_scalar("x", 0)


class TestCacheShiftedRestriction:
    """Test that shifted types do NOT have .cache() method."""

    def test_shifted_point_has_no_cache(self):
        """ShiftedPoint should not have .cache() method."""
        pts = Point("pose", 4)
        shifted = pts.shift([-1], cross=False)
        assert not hasattr(shifted, "cache")

    def test_shifted_vector_has_no_cache(self):
        """ShiftedVector should not have .cache() method."""
        pts = Point("pose", 4)
        shifted = pts.shift([-1], cross=False)
        shifted_vec = shifted.to(pts, cross=False)
        assert not hasattr(shifted_vec, "cache")

    def test_shifted_scalar_has_no_cache(self):
        """ShiftedScalar should not have .cache() method."""
        pts = Point("pose", 4)
        shifted = pts.shift([-1], cross=False)
        shifted_scalar = shifted.to(pts, cross=False).magnitude()
        assert not hasattr(shifted_scalar, "cache")


class TestCacheAdvanced:
    """Test advanced cache usage patterns."""

    def test_cache_with_cross_product(self):
        """Cache a cross-product result."""
        pts = Point("pose", 3)
        target = Point("target", 2)
        distances = pts.to(target, cross=True).magnitude()  # cardinality 6
        result = concatenate(
            [
                distances.cache("d"),
                cached_scalar("d", 6).min(),
                cached_scalar("d", 6).max(),
            ]
        )
        kernel = result.compile()
        assert kernel.num_features == 8  # 6 + 1 + 1

    def test_cache_vector_then_magnitude(self):
        """Cache vector, reference via cached_vector and compute magnitude."""
        pts = Point("pose", 3)
        target = Point("target", 3)
        vec = pts.to(target, cross=False)  # cardinality 3
        result = concatenate(
            [
                vec.cache("v").magnitude(),
                cached_vector("v", 3).magnitude(),
            ]
        )
        kernel = result.compile()
        assert kernel.num_features == 6  # 3 + 3
        assert kernel.dimensionality == 1

    def test_no_cache_baseline(self):
        """Non-cached expressions work identically to before."""
        pts = Point("pose", 4)
        target = Point("target", 1)
        distances = pts.to(target, cross=True).magnitude()
        result = concatenate([distances, distances.min()])
        kernel = result.compile()
        assert kernel.num_features == 5  # 4 + 1


class TestCacheInAnEdgeFill:
    """A cache that is read below ``finalize_shift("edge")`` and beside it."""

    def test_a_cache_on_both_sides_of_the_fill_changes_no_value(self):
        def lagged_beside_present(expression: Scalar) -> Scalar:
            lagged = expression.shift([-1], cross=True).finalize_shift("edge")
            return lagged.concatenate(expression)

        distance = Point("x", 2).to(Point("y", 2), cross=False).magnitude().sum()
        rng = np.random.default_rng(0)
        inputs = (
            InputData()
            .add("x", rng.normal(size=(9, 2, 2)))
            .add("y", rng.normal(size=(9, 2, 2)))
        )

        cached = lagged_beside_present(distance.cache("h")).compile().compute(inputs)
        bare = lagged_beside_present(distance).compile().compute(inputs)
        assert cached.shape == (9, 2, 1)
        assert cached.tobytes() == bare.tobytes()


class TestFillOfCachedFeatures:
    """A fill replaces only the rows where a feature lacks a sample."""

    @staticmethod
    def computed(expression: Scalar) -> np.ndarray:
        rising = np.arange(1.0, 9.0)[:, np.newaxis]
        inputs = InputData().add_scalar("rising", rising)
        return expression.compile().compute(inputs)[:, :, 0].T

    @pytest.mark.parametrize("fill", [-1.0, np.nan])
    def test_features_of_a_shared_expression(self, fill: float):
        """The compiler makes a cache of the lags, which both features read."""
        following = Scalar("rising", 1).add(1.0)
        before = following.shift([-1, -2, -4], cross=True)
        after = following.shift([1, 2, 4], cross=True)
        features = [
            lags.select([k]).finalize_shift(fill)
            for lags in (before, after)
            for k in (0, 1)
        ]

        np.testing.assert_array_equal(
            self.computed(concatenate(features)),
            [
                [fill, 2, 3, 4, 5, 6, 7, 8],
                [fill, fill, 2, 3, 4, 5, 6, 7],
                [3, 4, 5, 6, 7, 8, 9, fill],
                [4, 5, 6, 7, 8, 9, fill, fill],
            ],
        )

    @pytest.mark.parametrize("fill", [-1.0, np.nan])
    def test_a_number_in_a_cache_by_hand(self, fill: float):
        """A feature that is a number does not lack samples."""
        joined = concatenate([Scalar("rising", 1), 7.0]).cache("joined")
        features = [
            lags.shift([-2], cross=False).finalize_shift(fill)
            for lags in (joined, cached_scalar("joined", 2).multiply(2.0))
        ]

        np.testing.assert_array_equal(
            self.computed(concatenate(features)),
            [
                [fill, fill, 1, 2, 3, 4, 5, 6],
                [7] * 8,
                [fill, fill, 2, 4, 6, 8, 10, 12],
                [14] * 8,
            ],
        )


class TestCachedReferenceAcceptsALayout:
    """A ``Layout`` reaches every ``cached_*`` door, and the name it carries
    selects the feature the cache definition put in that position.

    Each case computes the cache definition and a name-selected reference in
    one kernel, so the selected feature is read against the definition's own
    output.
    """

    ENTRIES: tuple[str, str, str] = ("head", "middle", "tail")
    # The entry the reference selects, and the position the definition put it
    # in. Reading the two against each other is what proves the resolution.
    PICKED: str = "tail"
    PICKED_INDEX: int = 2

    @staticmethod
    def layout() -> Layout:
        body = Layout()
        for entry in TestCachedReferenceAcceptsALayout.ENTRIES:
            body = body.entry(entry)
        return body

    @staticmethod
    def distinct_pairs(n_timestamps: int) -> np.ndarray:
        """A (T, 3, 2) array whose every feature carries its own values."""
        return np.arange(n_timestamps * 6, dtype=np.float64).reshape(n_timestamps, 3, 2)

    def test_cached_scalar_selects_the_named_feature(self):
        body = self.layout()
        values = Scalar("values", body).cache("v")
        picked = cached_scalar("v", body).select([self.PICKED])
        kernel = concatenate([values, picked]).compile()

        data = np.arange(24, dtype=np.float64).reshape(8, 3)
        output = kernel.compute(InputData().add_scalar("values", data))

        assert kernel.num_features == 4
        assert_allclose(output[:, 3, 0], data[:, self.PICKED_INDEX])
        # The three definition features differ, so matching one of them is a
        # statement about which was selected.
        assert not np.allclose(output[:, 3, 0], data[:, 0])
        assert not np.allclose(output[:, 3, 0], data[:, 1])

    def test_cached_vector_selects_the_named_feature(self):
        body = self.layout()
        edges = Vector("edges", body).cache("e")
        picked = cached_vector("e", body).select([self.PICKED]).flatten()
        kernel = concatenate([edges.flatten(), picked]).compile()

        data = self.distinct_pairs(8)
        output = kernel.compute(InputData().add("edges", data))

        assert kernel.num_features == 8
        assert_allclose(output[:, 6:8, 0], data[:, self.PICKED_INDEX, :])
        assert not np.allclose(output[:, 6:8, 0], data[:, 0, :])

    def test_cached_point_selects_the_named_feature(self):
        body = self.layout()
        keypoints = Point("keypoints", body).cache("k")
        picked = cached_point("k", body).select([self.PICKED]).flatten()
        kernel = concatenate([keypoints.flatten(), picked]).compile()

        data = self.distinct_pairs(8)
        output = kernel.compute(InputData().add("keypoints", data))

        assert kernel.num_features == 8
        assert_allclose(output[:, 6:8, 0], data[:, self.PICKED_INDEX, :])
        assert not np.allclose(output[:, 6:8, 0], data[:, 0, :])

    def test_cached_static_scalar_selects_the_named_feature(self):
        body = self.layout()
        values = StaticScalar("sizes", body).cache("s")
        picked = cached_static_scalar("s", body).select([self.PICKED])
        kernel = concatenate([values, picked]).compile()

        data = np.array([3.0, 5.0, 7.0])
        output = kernel.compute(InputData().add_static_scalar("sizes", data))

        assert kernel.num_features == 4
        assert_allclose(output[3, 0], data[self.PICKED_INDEX])
        assert output[3, 0] != data[0]

    def test_cached_static_vector_selects_the_named_feature(self):
        body = self.layout()
        edges = StaticVector("axes", body).cache("a")
        picked = cached_static_vector("a", body).select([self.PICKED]).flatten()
        kernel = concatenate([edges.flatten(), picked]).compile()

        data = np.arange(6, dtype=np.float64).reshape(3, 2)
        output = kernel.compute(InputData().add_static("axes", data))

        assert kernel.num_features == 8
        assert_allclose(output[6:8, 0], data[self.PICKED_INDEX, :])
        assert not np.allclose(output[6:8, 0], data[0, :])

    def test_cached_static_point_selects_the_named_feature(self):
        body = self.layout()
        reference = StaticPoint("reference", body).cache("r")
        picked = cached_static_point("r", body).select([self.PICKED]).flatten()
        kernel = concatenate([reference.flatten(), picked]).compile()

        data = np.arange(6, dtype=np.float64).reshape(3, 2)
        output = kernel.compute(InputData().add_static("reference", data))

        assert kernel.num_features == 8
        assert_allclose(output[6:8, 0], data[self.PICKED_INDEX, :])
        assert not np.allclose(output[6:8, 0], data[0, :])

    def test_an_integer_leaves_the_reference_without_names(self):
        """The widening is the layout, so an integer still refuses a name."""
        with pytest.raises(ValueError, match="no layout"):
            _ = cached_scalar("v", 3).select(["tail"])

    def test_a_name_the_layout_does_not_hold_is_refused(self):
        with pytest.raises(ValueError, match="snout"):
            _ = cached_point("k", self.layout()).select(["snout"])

    def test_a_cardinality_that_is_neither_form_names_the_condition(self):
        """The rejection states the rule, not the binding's own enum.

        The twelve doors that take this argument, the six here and the six
        source constructors, share one extraction, so they share one sentence.
        """
        for door in (
            cached_scalar,
            cached_vector,
            cached_point,
            cached_static_scalar,
            cached_static_vector,
            cached_static_point,
        ):
            with pytest.raises(TypeError) as caught:
                _ = door("c", "three")  # pyright: ignore[reportArgumentType]
            message = str(caught.value)
            assert "cardinality must be an integer or Layout, got str" in message
            assert "PyIntOrLayout" not in message

    def test_a_source_constructor_shares_that_sentence(self):
        with pytest.raises(TypeError) as caught:
            _ = Point("pose", "three")  # pyright: ignore[reportArgumentType]
        assert "cardinality must be an integer or Layout, got str" in str(caught.value)
        assert "PyIntOrLayout" not in str(caught.value)

    def test_an_empty_layout_is_refused_by_every_door(self):
        """A layout naming nothing resolves to a count of zero."""
        for door in (
            cached_scalar,
            cached_vector,
            cached_point,
            cached_static_scalar,
            cached_static_vector,
            cached_static_point,
        ):
            with pytest.raises(ValueError, match="cardinality must be >= 1"):
                _ = door("c", Layout())


class TestCacheMismatchNamesTheDoor:
    """A reference that disagrees with its definition names the ``cached_*``
    door it was written through, so the report points at the caller's own line.

    All six doors reach both checks. The door name is the only part of either
    sentence that varies across them, so a report naming one fixed door fails
    the other five cases.
    """

    def test_a_cardinality_mismatch_names_the_door(self):
        """Each door defines a cache of three features and asks for five."""
        cases = [
            (
                "cached_scalar",
                concatenate([Scalar("values", 3).cache("c"), cached_scalar("c", 5)]),
            ),
            (
                "cached_vector",
                concatenate(
                    [
                        Vector("edges", 3).cache("c").magnitude(),
                        cached_vector("c", 5).magnitude(),
                    ]
                ),
            ),
            (
                "cached_point",
                concatenate(
                    [
                        Point("keypoints", 3).cache("c").flatten(),
                        cached_point("c", 5).flatten(),
                    ]
                ),
            ),
            (
                "cached_static_scalar",
                concatenate(
                    [
                        StaticScalar("sizes", 3).cache("c"),
                        cached_static_scalar("c", 5),
                    ]
                ),
            ),
            (
                "cached_static_vector",
                concatenate(
                    [
                        StaticVector("axes", 3).cache("c").magnitude(),
                        cached_static_vector("c", 5).magnitude(),
                    ]
                ),
            ),
            (
                "cached_static_point",
                concatenate(
                    [
                        StaticPoint("reference", 3).cache("c").flatten(),
                        cached_static_point("c", 5).flatten(),
                    ]
                ),
            ),
        ]
        for door, expression in cases:
            message = (
                f"Cache 'c' has cardinality 3 (from .cache()), "
                f'but {door}("c", 5) specifies cardinality 5.'
            )
            with pytest.raises(RuntimeError, match=re.escape(message)):
                _ = expression.compile()

    def test_a_dimensionality_mismatch_names_the_door(self):
        """Each door meets a cache stored at the width the other half reads."""
        cases = [
            (
                "cached_scalar",
                2,
                1,
                concatenate(
                    [Vector("edges", 3).cache("c").magnitude(), cached_scalar("c", 3)]
                ),
            ),
            (
                "cached_vector",
                1,
                2,
                concatenate(
                    [
                        Scalar("values", 3).cache("c"),
                        cached_vector("c", 3).magnitude(),
                    ]
                ),
            ),
            (
                "cached_point",
                1,
                2,
                concatenate(
                    [Scalar("values", 3).cache("c"), cached_point("c", 3).flatten()]
                ),
            ),
            (
                "cached_static_scalar",
                2,
                1,
                concatenate(
                    [
                        StaticVector("axes", 3).cache("c").magnitude(),
                        cached_static_scalar("c", 3),
                    ]
                ),
            ),
            (
                "cached_static_vector",
                1,
                2,
                concatenate(
                    [
                        StaticScalar("sizes", 3).cache("c"),
                        cached_static_vector("c", 3).magnitude(),
                    ]
                ),
            ),
            (
                "cached_static_point",
                1,
                2,
                concatenate(
                    [
                        StaticScalar("sizes", 3).cache("c"),
                        cached_static_point("c", 3).flatten(),
                    ]
                ),
            ),
        ]
        for door, stored, read_at, expression in cases:
            message = (
                f"Cache 'c' has dimensionality {stored} "
                f"but {door} expects dimensionality {read_at}."
            )
            with pytest.raises(RuntimeError, match=re.escape(message)):
                _ = expression.compile()
