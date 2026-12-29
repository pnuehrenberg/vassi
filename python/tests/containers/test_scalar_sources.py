"""Scalar sources reaching a kernel through a KernelExtractor.

A source of scalars carries one value per point instead of a coordinate pair,
and it has its own shape: ``(T, N)`` for a temporal source and ``(N,)`` for a
static one. The component axis is dropped rather than carried at extent 1, so
``(T, N, 1)`` and ``(N, 1)`` name no source and stay rejected.

These tests cover each accepted shape arriving through a trajectory column, an
additional source, and a static source, and cover the rejected shapes reporting
both shapes their position does accept.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from tests.containers.conftest import keypoint_grid
from vassi.containers.group import AnnotatedGroup
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.containers.scoping.source_scope import Actor, Global
from vassi.postural_features import Layout, concatenate
from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.expressions.temporal import Point, Scalar

# Both fixture actors carry ten rows, so an extraction over every row sees each
# per-row value twice.
ALL_ROWS = np.arange(20, dtype=np.int64)

# The body plan of the fixture's 'pose' column. The kernels below select
# "nose" (index 0) and "neck" (index 3) from it.
POSE_LAYOUT = (
    Layout()
    .entry("nose")
    .entry("left_ear")
    .entry("right_ear")
    .entry("neck")
    .entry("left_hip")
    .entry("right_hip")
    .entry("tail_base")
)

_Array2 = np.ndarray[tuple[int, int], np.dtype[np.float64]]

type _Scope2 = Callable[[_Array2], Global[_Array2] | Actor[_Array2]]


def _global(array: _Array2) -> Global[_Array2]:
    return Global(array)


def _actor(array: _Array2) -> Actor[_Array2]:
    return Actor({1: array})


# One check covers every scope; each rejection runs through an unscoped and a
# scoped wrapper.
SCOPES = [pytest.param(_global, id="global"), pytest.param(_actor, id="actor")]


def _extract_every_row(group: AnnotatedGroup, extractor: KernelExtractor) -> _Array2:
    """Feature rows for every row of `group`, in unspecified row order."""
    features, _sampler = Sampler(group, random_state=0).sample_from(
        ALL_ROWS, len(ALL_ROWS), extractor
    )
    return features


class TestTemporalScalarSource:
    def test_trajectory_column_feeds_a_scalar_kernel_source(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = Scalar("speed", 1).compile()
        extractor = KernelExtractor(kernel, {"speeds": "speed"})

        features = _extract_every_row(
            annotated_individual_group_with_scalar_columns, extractor
        )

        assert features.shape == (20, 1)
        assert sorted(features.ravel()) == sorted([100.0 + i for i in range(10)] * 2)

    def test_additional_source_feeds_a_scalar_kernel_source(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = concatenate([Point("pose", 1).flatten(), Scalar("speed", 1)]).compile()
        speeds = np.array([[200.0 + t] for t in range(10)])
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={"speed": Global(speeds)},
        )

        features = _extract_every_row(
            annotated_individual_group_with_scalar_columns, extractor
        )

        assert features.shape == (20, 3)
        assert sorted(features[:, 2]) == sorted([200.0 + t for t in range(10)] * 2)

    def test_an_individual_can_have_an_array_without_rows(self) -> None:
        lights = np.zeros((10, 2))
        extractor = KernelExtractor(
            Scalar("light", 2).compile(),
            {},
            additional_sources={"light": Actor({1: lights, 2: lights[:0]})},
        )
        assert extractor.num_features == 2

    def test_a_trailing_axis_of_one_is_rejected(self) -> None:
        kernel = concatenate([Point("pose", 1).flatten(), Scalar("speed", 1)]).compile()
        with pytest.raises(
            ValueError,
            match=(
                r"^source 'speed' has shape \(10, 1, 1\), "
                r"expected \(T, 1\): 1 value at each of T timestamps$"
            ),
        ):
            _ = KernelExtractor(
                kernel,
                {"keypoints": "pose"},
                additional_sources={"speed": Global(np.zeros((10, 1, 1)))},
            )

    def test_a_trajectory_column_with_a_trailing_axis_of_one_is_rejected(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = Scalar("speed", 1).compile()
        extractor = KernelExtractor(kernel, {"padded": "speed"})
        sampler = Sampler(
            annotated_individual_group_with_scalar_columns, random_state=0
        )

        with pytest.raises(
            ValueError,
            match=r"^column 'padded' has shape \(10, 1, 1\), expected \(T, 1\): ",
        ):
            _ = sampler.sample_from(ALL_ROWS, len(ALL_ROWS), extractor)

    def test_a_column_without_a_second_axis_is_rejected(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        extractor = KernelExtractor(Scalar("speed", 1).compile(), {"t": "speed"})
        expected = (
            r"^column 't' has shape \(10,\), expected \(T, 1\): 1 value at each of T"
            r" timestamps\. Declare the column with the shape \(1,\)$"
        )
        with pytest.raises(ValueError, match=expected):
            _ = _extract_every_row(
                annotated_individual_group_with_scalar_columns, extractor
            )


class TestStaticScalarSource:
    def test_static_source_feeds_a_static_scalar_kernel_source(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = concatenate(
            [Point("pose", 1).flatten(), StaticScalar("prior", 1)]
        ).compile()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            static_sources={"prior": Global(np.array([7.0]))},
        )

        features = _extract_every_row(
            annotated_individual_group_with_scalar_columns, extractor
        )

        assert features.shape == (20, 3)
        assert np.all(features[:, 2] == 7.0)

    def test_a_trailing_axis_of_one_is_rejected(self) -> None:
        kernel = concatenate(
            [Point("pose", 1).flatten(), StaticScalar("prior", 1)]
        ).compile()
        with pytest.raises(
            ValueError,
            match=r"^source 'prior' has shape \(1, 1\), expected \(1,\): 1 value$",
        ):
            _ = KernelExtractor(
                kernel,
                {"keypoints": "pose"},
                static_sources={"prior": Global(np.zeros((1, 1)))},
            )


class TestSourceWidthAgainstKernel:
    """A position takes two shapes; a kernel's loads of a source take one.

    Which of the two a source may carry is fixed by the expression reading it,
    so an array of the other width is reported rather than reaching the kernel.
    """

    def test_a_scalar_column_aimed_at_a_point_source_is_rejected(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = Point("pose", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"speeds": "pose"})
        sampler = Sampler(
            annotated_individual_group_with_scalar_columns, random_state=0
        )

        with pytest.raises(
            ValueError,
            match=(
                r"^column 'speeds' has shape \(10, 1\), expected \(T, 1, 2\): "
                r"x and y of 1 point at each of T timestamps$"
            ),
        ):
            _ = sampler.sample_from(ALL_ROWS, len(ALL_ROWS), extractor)

    def test_a_point_column_aimed_at_a_scalar_source_is_rejected(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = Scalar("speed", 1).compile()
        extractor = KernelExtractor(kernel, {"keypoints": "speed"})
        sampler = Sampler(
            annotated_individual_group_with_scalar_columns, random_state=0
        )

        with pytest.raises(
            ValueError,
            match=(
                r"^column 'keypoints' has shape \(10, 1, 2\), "
                r"expected \(T, 1\): 1 value at each of T timestamps$"
            ),
        ):
            _ = sampler.sample_from(ALL_ROWS, len(ALL_ROWS), extractor)

    def test_a_scalar_additional_source_aimed_at_a_point_source_is_rejected(
        self,
    ) -> None:
        kernel = concatenate(
            [Point("pose", 1).flatten(), Point("extra", 1).flatten()]
        ).compile()
        with pytest.raises(
            ValueError,
            match=(
                r"^source 'extra' has shape \(10, 1\), expected \(T, 1, 2\): "
                r"x and y of 1 point at each of T timestamps$"
            ),
        ):
            _ = KernelExtractor(
                kernel,
                {"keypoints": "pose"},
                additional_sources={"extra": Global(np.zeros((10, 1)))},
            )

    def test_a_scalar_static_source_aimed_at_a_static_point_source_is_rejected(
        self,
    ) -> None:
        kernel = concatenate(
            [Point("pose", 1).flatten(), StaticPoint("ref", 1).flatten()]
        ).compile()
        with pytest.raises(
            ValueError,
            match=(
                r"^source 'ref' has shape \(1,\), "
                r"expected \(1, 2\): x and y of 1 point$"
            ),
        ):
            _ = KernelExtractor(
                kernel,
                {"keypoints": "pose"},
                static_sources={"ref": Global(np.zeros(1))},
            )

    def test_a_source_spanning_other_timestamps_is_rejected(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = concatenate(
            [Point("pose", 1).flatten(), Point("extra", 1).flatten()]
        ).compile()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={"extra": Global(np.zeros((7, 1, 2)))},
        )
        sampler = Sampler(
            annotated_individual_group_with_scalar_columns, random_state=0
        )

        with pytest.raises(
            ValueError,
            match=(r"source 'extra' spans 7 timestamp\(s\), but the element spans 10"),
        ):
            _ = sampler.sample_from(ALL_ROWS, len(ALL_ROWS), extractor)


class TestSourcePointCountAgainstKernel:
    """A source declares one point count, and an array carries exactly that.

    The count comes from the declaration, not from the points the expressions
    reading it select. An array of any other count is reported rather than
    reaching the kernel.
    """

    def test_a_source_carrying_too_few_points_is_rejected(self) -> None:
        kernel = concatenate([Point("pose", 1).flatten(), Scalar("speed", 3)]).compile()
        with pytest.raises(
            ValueError,
            match=(
                r"^source 'speed' has shape \(10, 2\), "
                r"expected \(T, 3\): 3 values at each of T timestamps$"
            ),
        ):
            _ = KernelExtractor(
                kernel,
                {"keypoints": "pose"},
                additional_sources={"speed": Global(np.zeros((10, 2)))},
            )

    @pytest.mark.parametrize("scope", SCOPES)
    def test_a_source_carrying_too_many_points_is_rejected(
        self, scope: _Scope2
    ) -> None:
        kernel = concatenate([Point("pose", 1).flatten(), Scalar("ratio", 1)]).compile()
        with pytest.raises(
            ValueError,
            match=(r"^source 'ratio' has shape \(10, 3\), expected \(T, 1\): "),
        ):
            _ = KernelExtractor(
                kernel,
                {"keypoints": "pose"},
                additional_sources={"ratio": scope(np.zeros((10, 3)))},
            )

    def test_a_rejection_names_the_declared_count_not_the_points_selected(
        self,
    ) -> None:
        kernel = concatenate(
            [Point("pose", 1).flatten(), Point("body", 5).select([0]).flatten()]
        ).compile()
        with pytest.raises(
            ValueError,
            match=(
                r"^source 'body' has shape \(10, 7, 2\), expected \(T, 5, 2\): "
                r"x and y of 5 points at each of T timestamps$"
            ),
        ):
            _ = KernelExtractor(
                kernel,
                {"keypoints": "pose"},
                additional_sources={"body": Global(np.zeros((10, 7, 2)))},
            )

    def test_a_column_carrying_too_many_points_is_rejected(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = Scalar("speed", 1).compile()
        extractor = KernelExtractor(kernel, {"triples": "speed"})
        sampler = Sampler(
            annotated_individual_group_with_scalar_columns, random_state=0
        )

        with pytest.raises(
            ValueError,
            match=(r"^column 'triples' has shape \(10, 3\), expected \(T, 1\): "),
        ):
            _ = sampler.sample_from(ALL_ROWS, len(ALL_ROWS), extractor)

    def test_a_source_carrying_the_points_declared_is_accepted(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = concatenate([Point("pose", 1).flatten(), Scalar("ratio", 1)]).compile()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={"ratio": Global(np.full((10, 1), 7.0))},
        )

        features = _extract_every_row(
            annotated_individual_group_with_scalar_columns, extractor
        )

        assert features.shape == (20, 3)
        assert np.all(features[:, 2] == 7.0)

    def test_two_expressions_reading_one_declaration_are_accepted(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = concatenate(
            [
                Point("pose", 1).flatten(),
                Scalar("ratio", 2),
                Scalar("ratio", 2).select([0]),
            ]
        ).compile()
        ratios = np.tile(np.array([[3.0, 4.0]]), (10, 1))
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={"ratio": Global(ratios)},
        )

        features = _extract_every_row(
            annotated_individual_group_with_scalar_columns, extractor
        )

        assert features.shape == (20, 5)
        assert np.all(features[:, 2:4] == np.array([3.0, 4.0]))
        assert np.all(features[:, 4] == 3.0)

    def test_a_column_wider_than_the_keypoints_selected_is_accepted(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = Point("pose", POSE_LAYOUT).select(["nose", "neck"]).flatten().compile()
        extractor = KernelExtractor(kernel, {"pose": "pose"})

        features = _extract_every_row(
            annotated_individual_group_with_scalar_columns, extractor
        )

        assert features.shape == (20, 4)
        assert np.all(features[:, 0] == 0.0)
        assert np.all(features[:, 2] == 3.0)
        assert np.all(features[:, 1] == features[:, 3])

    def test_a_scoped_source_wider_than_the_keypoints_selected_is_accepted(
        self, annotated_individual_group_with_scalar_columns: AnnotatedGroup
    ) -> None:
        kernel = concatenate(
            [
                Point("pose", 1).flatten(),
                Point("body", POSE_LAYOUT).select(["nose", "neck"]).flatten(),
            ]
        ).compile()
        body = keypoint_grid(10, 7)
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={"body": Actor({1: body, 2: body})},
        )

        features = _extract_every_row(
            annotated_individual_group_with_scalar_columns, extractor
        )

        assert features.shape == (20, 6)
        assert np.all(features[:, 2] == 0.0)
        assert np.all(features[:, 4] == 3.0)
        assert np.all(features[:, 3] == features[:, 5])
