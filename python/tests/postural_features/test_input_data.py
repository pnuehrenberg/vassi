"""Tests for InputData source admission."""

import re
from collections.abc import Callable

import numpy as np
import pytest

from vassi.postural_features import InputData, concatenate, load_config_str


class TestTemporalSourceShape:
    """`add` accepts (T, N, 2) and nothing else."""

    def test_accepts_two_component_source(self):
        inputs = InputData().add("pose", np.zeros((5, 4, 2)))
        assert inputs.source_shape("pose") == (5, 4, 2)

    @pytest.mark.parametrize("trailing", [1, 3])
    def test_rejects_other_trailing_extents(self, trailing: int):
        """A trailing axis other than 2 is read as if it were 2, which runs
        off the end of the caller's buffer."""
        data = np.zeros((5, 4, trailing))
        with pytest.raises(ValueError, match=r"expected \(T, N, 2\)"):
            _ = InputData().add("pose", data)

    @pytest.mark.parametrize("shape", [(5, 4), (5,), (5, 4, 2, 2)])
    def test_rejects_other_ranks(self, shape: tuple[int, ...]):
        with pytest.raises(ValueError, match=r"expected \(T, N, 2\)"):
            _ = InputData().add("pose", np.zeros(shape))

    def test_message_names_both_shapes(self):
        with pytest.raises(ValueError) as excinfo:
            _ = InputData().add("pose", np.zeros((5, 4, 3)))
        assert str(excinfo.value) == (
            "Shape mismatch for source 'pose': expected (T, N, 2), got (5, 4, 3). "
            + "T is the number of timestamps and N the number of points or vectors"
        )

    def test_rejected_source_is_not_registered(self):
        inputs = InputData()
        with pytest.raises(ValueError):
            _ = inputs.add("pose", np.zeros((5, 4, 3)))
        assert inputs.source_names == []


class TestStaticSourceShape:
    """`add_static` accepts (N, 2) and nothing else."""

    def test_accepts_two_component_source(self):
        inputs = InputData().add_static("arena", np.zeros((4, 2)))
        assert inputs.static_source_shape("arena") == (4, 2)

    @pytest.mark.parametrize("trailing", [1, 3])
    def test_rejects_other_trailing_extents(self, trailing: int):
        data = np.zeros((4, trailing))
        with pytest.raises(ValueError, match=r"expected \(N, 2\)"):
            _ = InputData().add_static("arena", data)

    @pytest.mark.parametrize("shape", [(4,), (4, 2, 2)])
    def test_rejects_other_ranks(self, shape: tuple[int, ...]):
        with pytest.raises(ValueError, match=r"expected \(N, 2\)"):
            _ = InputData().add_static("arena", np.zeros(shape))

    def test_message_names_both_shapes(self):
        with pytest.raises(ValueError) as excinfo:
            _ = InputData().add_static("arena", np.zeros((4,)))
        assert str(excinfo.value) == (
            "Shape mismatch for source 'arena': expected (N, 2), got (4,). "
            + "N is the number of points or vectors"
        )


class TestScalarSourceShape:
    """The scalar doors accept (T, N) and (N,) and nothing else."""

    def test_temporal_scalar_round_trips_its_shape(self):
        inputs = InputData().add_scalar("body_length", np.zeros((5, 4)))
        assert inputs.source_shape("body_length") == (5, 4)
        assert inputs.source_names == ["body_length"]

    def test_static_scalar_round_trips_its_shape(self):
        inputs = InputData().add_static_scalar("size_prior", np.zeros(4))
        assert inputs.static_source_shape("size_prior") == (4,)
        assert inputs.static_source_names == ["size_prior"]

    @pytest.mark.parametrize("shape", [(5, 4, 1), (5, 4, 2), (5,)])
    def test_temporal_scalar_rejects_other_shapes(self, shape: tuple[int, ...]):
        with pytest.raises(ValueError, match=r"expected \(T, N\)"):
            _ = InputData().add_scalar("body_length", np.zeros(shape))

    @pytest.mark.parametrize("shape", [(4, 1), (4, 2)])
    def test_static_scalar_rejects_other_shapes(self, shape: tuple[int, ...]):
        with pytest.raises(ValueError, match=r"expected \(N,\)"):
            _ = InputData().add_static_scalar("size_prior", np.zeros(shape))

    def test_scalar_shares_the_name_space_with_point_sources(self):
        inputs = InputData().add("pose", np.zeros((5, 4, 2)))
        with pytest.raises(ValueError, match="Duplicate source name"):
            _ = inputs.add_scalar("pose", np.zeros((5, 4)))

    def test_scalar_source_shares_the_timestamp_count(self):
        inputs = InputData().add("pose", np.zeros((5, 4, 2)))
        with pytest.raises(ValueError, match="has 3 timestamps, but the sources"):
            _ = inputs.add_scalar("body_length", np.zeros((3, 4)))


class TestTemporalAndStaticSourceOfOneName:
    """`InputData` accepts one source per name. A kernel that needs a temporal and
    a static one of the same name is refused."""

    MESSAGE: str = (
        "source 'p' is declared as temporal in one place and as static in another. "
        "A source is one of the two: declare it identically in both places, or give "
        "the two declarations different names."
    )

    def test_the_expression_does_not_compile(self):
        from vassi.postural_features.expressions.static import StaticPoint
        from vassi.postural_features.expressions.temporal import Point

        moving = Point("q", 2).to(StaticPoint("p", 2), cross=False)
        expression = concatenate([Point("p", 2).flatten(), moving.flatten()])
        with pytest.raises(RuntimeError, match=re.escape(self.MESSAGE)):
            _ = expression.compile()

    def test_the_config_does_not_load(self):
        source = """
from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.expressions.temporal import Point
Point("p", 2).to(StaticPoint("p", 2), cross=False).magnitude().compile()
"""
        with pytest.raises(ValueError, match=re.escape(self.MESSAGE)):
            _ = load_config_str(source)


class TestScalarSourceCompute:
    """A scalar source computes through a Scalar expression."""

    def test_temporal_scalar_source_computes(self):
        from vassi.postural_features.expressions.temporal import Scalar

        kernel = Scalar("body_length", 3).multiply(2.0).compile()
        assert kernel.num_features == 3
        assert kernel.dimensionality == 1

        data = np.arange(12, dtype=np.float64).reshape(4, 3)
        out = kernel.compute(InputData().add_scalar("body_length", data))
        assert out.shape == (4, 3, 1)
        assert np.array_equal(out[:, :, 0], data * 2.0)

    def test_static_scalar_source_computes(self):
        from vassi.postural_features.expressions.static import StaticScalar

        kernel = StaticScalar("size_prior", 3).add(1.0).compile()
        data = np.array([2.0, 5.0, 9.0])
        out = kernel.compute(InputData().add_static_scalar("size_prior", data))
        assert out.shape == (3, 1)
        assert np.array_equal(out[:, 0], data + 1.0)

    def test_point_array_supplied_to_a_scalar_expression_is_rejected(self):
        from vassi.postural_features.expressions.temporal import Scalar

        kernel = Scalar("body_length", 3).multiply(2.0).compile()
        inputs = InputData().add("body_length", np.zeros((4, 3, 2)))
        with pytest.raises(
            ValueError, match="wrong number of values per point: the array has 2"
        ):
            _ = kernel.compute(inputs)

    def test_scalar_array_supplied_to_a_point_expression_is_rejected(self):
        from vassi.postural_features.expressions.temporal import Point

        kernel = Point("pose", 3).flatten().compile()
        inputs = InputData().add_scalar("pose", np.zeros((4, 3)))
        with pytest.raises(
            ValueError, match="wrong number of values per point: the array has 1"
        ):
            _ = kernel.compute(inputs)

    def test_source_with_too_few_points_is_rejected(self):
        from vassi.postural_features.expressions.temporal import Point

        kernel = Point("pose", 8).flatten().compile()
        inputs = InputData().add("pose", np.zeros((4, 3, 2)))
        with pytest.raises(ValueError, match="the expression declares 8"):
            _ = kernel.compute(inputs)

    def test_source_with_too_many_points_is_rejected(self):
        from vassi.postural_features.expressions.temporal import Point

        kernel = Point("pose", 3).flatten().compile()
        inputs = InputData().add("pose", np.zeros((4, 5, 2)))
        with pytest.raises(ValueError, match="the expression declares 3"):
            _ = kernel.compute(inputs)


def _strided_last_axis(data: np.ndarray) -> np.ndarray:
    return np.repeat(data, 2, axis=-1)[..., ::2]


class TestSourceMemoryOrder:
    """A source gives the same features in every memory order."""

    @pytest.mark.parametrize("reorder", [np.asfortranarray, _strided_last_axis])
    @pytest.mark.parametrize("cached", [False, True])
    def test_temporal_points(
        self, reorder: Callable[[np.ndarray], np.ndarray], cached: bool
    ):
        from vassi.postural_features.expressions.temporal import Point

        points = Point("pose", 3)
        kernel = (points.cache("p") if cached else points).flatten().compile()
        data = np.arange(24.0).reshape(4, 3, 2)
        out = kernel.compute(InputData().add("pose", reorder(data)))
        assert np.array_equal(out[:, :, 0], data.reshape(4, 6))

    @pytest.mark.parametrize("reorder", [np.asfortranarray, _strided_last_axis])
    def test_static_points(self, reorder: Callable[[np.ndarray], np.ndarray]):
        from vassi.postural_features.expressions.static import StaticPoint

        kernel = StaticPoint("nest", 3).flatten().compile()
        data = np.arange(6.0).reshape(3, 2)
        out = kernel.compute(InputData().add_static("nest", reorder(data)))
        assert np.array_equal(out[:, 0], data.reshape(6))


class TestSourceDtypeErrors:
    """A source array of the wrong element type names the dtype wanted."""

    def test_add_wrong_dtype(self):
        with pytest.raises(
            TypeError,
            match=(
                r"^data for source 'pose' must be an array of dtype float64, "
                r"got a 3-D array of dtype float32$"
            ),
        ):
            _ = InputData().add("pose", np.zeros((5, 4, 2), dtype=np.float32))  # pyright: ignore[reportArgumentType]

    def test_add_scalar_wrong_dtype(self):
        with pytest.raises(
            TypeError,
            match=(
                r"^data for source 'speed' must be an array of dtype float64, "
                r"got a 2-D array of dtype int64$"
            ),
        ):
            _ = InputData().add_scalar("speed", np.zeros((5, 4), dtype=np.int64))  # pyright: ignore[reportArgumentType]

    def test_add_static_wrong_dtype(self):
        with pytest.raises(
            TypeError,
            match=(
                r"^data for source 'anchor' must be an array of dtype float64, "
                r"got a 2-D array of dtype float32$"
            ),
        ):
            _ = InputData().add_static("anchor", np.zeros((4, 2), dtype=np.float32))  # pyright: ignore[reportArgumentType]

    def test_add_static_scalar_wrong_dtype(self):
        with pytest.raises(
            TypeError,
            match=(
                r"^data for source 'mass' must be an array of dtype float64, "
                r"got a 1-D array of dtype float32$"
            ),
        ):
            _ = InputData().add_static_scalar("mass", np.zeros(4, dtype=np.float32))  # pyright: ignore[reportArgumentType]

    def test_add_not_an_array(self):
        with pytest.raises(
            TypeError,
            match=(
                r"^data for source 'pose' must be an array of dtype float64, "
                r"got list$"
            ),
        ):
            _ = InputData().add("pose", [[[0.0, 0.0]]])  # pyright: ignore[reportArgumentType]
