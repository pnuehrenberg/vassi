"""Validation of the source columns of a KernelExtractor.

A KernelExtractor can name a trajectory column that the elements do not have.
Drawing rows then raises an error that names the column:

- Column missing → `KeyError` (trajectory::Error::Store(MissingKey) passthrough).
- Column wrong ndim → `ValueError` (InvalidColumnShape).

We assert against the tuple `(ValueError, KeyError)` to accept either flavor
depending on which validation branch fires first for the fixture layout.
"""

from __future__ import annotations

import pytest

from tests._columns import make_quantized_with_keypoints
from vassi.containers.group import AnnotatedGroup, Group
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.postural_features import concatenate
from vassi.postural_features.expressions.static import StaticScalar
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.kernel import Kernel
from vassi.postural_features.window import WindowAggregator, WindowedKernel


class TestIndividualMissingActorColumn:
    def test_raises_typed_error_with_column_name(
        self, annotated_individual_group_with_keypoints: AnnotatedGroup
    ) -> None:
        # Kernel source "pose"; actor map says the column is "missing_col"
        # but the real column is "keypoints".
        kernel = Point("pose", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"missing_col": "pose"})

        sampler = Sampler(annotated_individual_group_with_keypoints, random_state=42)
        with pytest.raises((ValueError, KeyError), match="missing_col"):
            _ = sampler.sample_by_categories(
                {"a": 5, "bg": 5}, extractor, background="bg", min_per_stratum=1
            )


class TestDyadMissingActorColumn:
    def test_raises_typed_error_with_column_name(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        kernel = Point("actor_pose", 1).flatten().compile()
        extractor = KernelExtractor(
            kernel,
            {"does_not_exist": "actor_pose"},
            recipient_sources={"keypoints": "recipient_pose"},
        )

        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        with pytest.raises((ValueError, KeyError), match="does_not_exist"):
            _ = sampler.sample_by_categories(
                {"a": 5, "bg": 5}, extractor, background="bg", min_per_stratum=1
            )


class TestIndividualWrongDtype:
    def test_raises_typeerror_with_dtype_hint(
        self, annotated_individual_group_with_i64_column: AnnotatedGroup
    ) -> None:
        # "identity" is a scalar int64 column. The kernel reads "pose" as float64.
        kernel = Point("pose", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"identity": "pose"})
        sampler = Sampler(annotated_individual_group_with_i64_column, random_state=42)
        with pytest.raises(
            TypeError, match="^column 'identity' has dtype int64, expected float64$"
        ):
            _ = sampler.sample_by_categories(
                {"a": 5, "bg": 5}, extractor, background="bg", min_per_stratum=1
            )


class TestDyadMissingRecipientColumn:
    def test_raises_typed_error_with_column_name(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        kernel = Point("actor_pose", 1).flatten().compile()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "actor_pose"},
            recipient_sources={"recipient_missing": "recipient_pose"},
        )

        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        with pytest.raises((ValueError, KeyError), match="recipient_missing"):
            _ = sampler.sample_by_categories(
                {"a": 5, "bg": 5}, extractor, background="bg", min_per_stratum=1
            )


class TestConstructionTimeSourceValidation:
    def test_dyad_missing_recipient_sources_raises_at_construction(self) -> None:
        # Dyad kernel requires actor_pose + recipient_pose; omitting
        # recipient_sources leaves recipient_pose uncovered.
        kernel = (
            Point("actor_pose", 1)
            .to(Point("recipient_pose", 1), cross=False)
            .flatten()
            .compile()
        )
        expected = (
            "^the kernel reads the source 'recipient_pose', which is not supplied. Map"
            " a column to it in actor_sources or recipient_sources, or pass an array in"
            " additional_sources$"
        )
        with pytest.raises(ValueError, match=expected):
            _ = KernelExtractor(kernel, {"keypoints": "actor_pose"})

    def test_a_missing_static_source_names_its_argument(self) -> None:
        features = concatenate([Point("pose", 1).flatten(), StaticScalar("size", 1)])
        with pytest.raises(ValueError, match="Pass an array in static_sources$"):
            _ = KernelExtractor(features.compile(), {"keypoints": "pose"})

    def test_a_mapping_from_sources_to_columns_is_shown_reversed(self) -> None:
        kernel = Point("pose", 1).flatten().compile()
        expected = (
            "reads the source 'pose', which is not supplied. actor_sources maps columns"
            " to sources: {'keypoints': 'pose'}, not {'pose': 'keypoints'}$"
        )
        with pytest.raises(ValueError, match=expected):
            _ = KernelExtractor(kernel, {"pose": "keypoints"})

    def test_two_reversed_mappings_are_shown_reversed(self) -> None:
        kernel = concatenate(
            [Point("actor", 1).flatten(), Point("recipient", 1).flatten()]
        ).compile()
        expected = "actor_sources maps columns to sources: {'keypoints': 'actor'}, not "
        with pytest.raises(ValueError, match=expected):
            _ = KernelExtractor(
                kernel,
                {"actor": "keypoints"},
                recipient_sources={"recipient": "keypoints"},
            )

    def test_a_kernel_without_windows_cannot_write_fortran_order(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        kernel = Point("pose", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"keypoints": "pose"}, order="F")
        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=0)
        with pytest.raises(ValueError, match='^order="F" needs a WindowedKernel, '):
            _ = sampler.sample(2, extractor)

    def test_duplicate_source_within_actor_map_raises_at_construction(self) -> None:
        kernel = Point("pose", 1).flatten().compile()
        expected = "^the source 'pose' is supplied more than once. "
        with pytest.raises(ValueError, match=expected):
            _ = KernelExtractor(kernel, {"keypoints": "pose", "other": "pose"})

    def test_duplicate_source_across_actor_recipient_raises_at_construction(
        self,
    ) -> None:
        kernel = Point("actor_pose", 1).flatten().compile()
        expected = "^the source 'actor_pose' is supplied more than once. "
        with pytest.raises(ValueError, match=expected):
            _ = KernelExtractor(
                kernel,
                {"keypoints": "actor_pose"},
                recipient_sources={"other": "actor_pose"},
            )

    def test_extra_unused_source_name_constructs(self) -> None:
        # An extra entry naming a kernel source the kernel does not require is
        # ignored, not an error.
        kernel = Point("pose", 1).flatten().compile()
        ext = KernelExtractor(kernel, {"keypoints": "pose", "extra": "unused_src"})
        assert ext.num_features == 2

    def test_valid_individual_mapping_constructs(self) -> None:
        kernel = Point("pose", 1).flatten().compile()
        ext = KernelExtractor(kernel, {"keypoints": "pose"})
        assert ext.num_features == 2

    def test_valid_dyad_mapping_constructs(self) -> None:
        kernel = (
            Point("actor_pose", 1)
            .to(Point("recipient_pose", 1), cross=False)
            .flatten()
            .compile()
        )
        ext = KernelExtractor(
            kernel,
            {"keypoints": "actor_pose"},
            recipient_sources={"keypoints": "recipient_pose"},
        )
        assert ext.num_features == 2

    def test_valid_names_nonexistent_column_constructs_raises_only_at_extraction(
        self, annotated_individual_group_with_keypoints: AnnotatedGroup
    ) -> None:
        # Name "pose" is covered; column "missing_col" does not exist.
        # Construction succeeds; the column check fires only at extraction.
        kernel = Point("pose", 1).flatten().compile()
        ext = KernelExtractor(kernel, {"missing_col": "pose"})  # constructs fine
        sampler = Sampler(annotated_individual_group_with_keypoints, random_state=42)
        with pytest.raises((ValueError, KeyError), match="missing_col"):
            _ = sampler.sample_by_categories(
                {"a": 5, "bg": 5}, ext, background="bg", min_per_stratum=1
            )


class TestExtractorContainerElementMismatch:
    def test_dyad_extractor_over_individual_container_raises_valueerror(
        self, annotated_individual_group_with_keypoints: AnnotatedGroup
    ) -> None:
        # Dyad kernel requires actor + recipient sources; recipient is wired,
        # but the container has individual elements with no recipient trajectory.
        kernel = (
            Point("actor", 1).to(Point("recipient", 1), cross=False).flatten().compile()
        )
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "actor"},
            recipient_sources={"keypoints": "recipient"},
        )
        sampler = Sampler(annotated_individual_group_with_keypoints, random_state=42)
        # Catchable as Exception (NOT only BaseException), i.e. not a PanicException.
        with pytest.raises(ValueError, match="recipient"):
            _ = sampler.sample_by_categories(
                {"a": 5, "bg": 5}, extractor, background="bg", min_per_stratum=1
            )

    def test_individual_extractor_over_dyad_container_succeeds(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        # An extractor without recipient sources reads only the trajectory of the
        # actor.
        kernel = Point("pose", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"keypoints": "pose"})
        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        (x, _y, _cc), _s = sampler.sample_by_categories(
            {"a": 5, "bg": 5}, extractor, background="bg", min_per_stratum=1
        )
        assert x.shape[1] == extractor.num_features

    def test_matching_dyad_extractor_over_dyad_container_succeeds(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        kernel = (
            Point("actor", 1).to(Point("recipient", 1), cross=False).flatten().compile()
        )
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "actor"},
            recipient_sources={"keypoints": "recipient"},
        )
        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        (x, _y, _cc), _s = sampler.sample_by_categories(
            {"a": 5, "bg": 5}, extractor, background="bg", min_per_stratum=1
        )
        assert x.shape[1] == extractor.num_features

    def test_unused_recipient_mapping_over_individual_is_ignored(
        self, annotated_individual_group_with_keypoints: AnnotatedGroup
    ) -> None:
        # recipient_sources maps only a source that the kernel does not require.
        kernel = Point("pose", 1).flatten().compile()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            recipient_sources={"keypoints": "unused_recip"},
        )
        sampler = Sampler(annotated_individual_group_with_keypoints, random_state=42)
        (x, _y, _cc), _s = sampler.sample_by_categories(
            {"a": 5, "bg": 5}, extractor, background="bg", min_per_stratum=1
        )
        assert x.shape[1] == extractor.num_features


class TestSourceArrayDtype:
    """A source array of the wrong element type names the source and the dtype."""

    def test_additional_source_wrong_dtype(self) -> None:
        import numpy as np

        from vassi.containers.scoping.source_scope import Global

        kernel = Point("pose", 1).flatten().compile()
        with pytest.raises(
            TypeError,
            match=(
                r"^data for source 'extra' must be an array of dtype float64, "
                r"got a 3-D array of dtype float32$"
            ),
        ):
            _ = KernelExtractor(
                kernel,
                {"keypoints": "pose"},
                additional_sources={
                    "extra": Global(np.zeros((5, 1, 2), dtype=np.float32))  # pyright: ignore[reportArgumentType]
                },
            )

    def test_static_source_wrong_dtype(self) -> None:
        import numpy as np

        from vassi.containers.scoping.source_scope import Global

        kernel = Point("pose", 1).flatten().compile()
        with pytest.raises(
            TypeError,
            match=(
                r"^static data for source 'extra' must be an array of dtype "
                r"float64, got a 2-D array of dtype int64$"
            ),
        ):
            _ = KernelExtractor(
                kernel,
                {"keypoints": "pose"},
                static_sources={
                    "extra": Global(np.zeros((5, 2), dtype=np.int64))  # pyright: ignore[reportArgumentType]
                },
            )

    def test_names_the_offending_source_among_several(self) -> None:
        """The key comes from the mapping, so one bad source of many is named."""
        import numpy as np

        from vassi.containers.scoping.source_scope import Actor, Global

        kernel = Point("pose", 1).flatten().compile()
        good = np.zeros((5, 1, 2), dtype=np.float64)
        with pytest.raises(
            TypeError,
            match=(
                r"^data for source 'speed' must be an array of dtype float64, "
                r"got a 3-D array of dtype float32$"
            ),
        ):
            _ = KernelExtractor(
                kernel,
                {"keypoints": "pose"},
                additional_sources={
                    "extra": Global(good),
                    "speed": Actor({0: np.zeros((5, 1, 2), dtype=np.float32)}),  # pyright: ignore[reportArgumentType]
                },
            )


class TestNonFlatKernelRejected:
    """A kernel of dimensionality above 1 cannot back a flat feature matrix."""

    def test_raw_kernel_of_dimensionality_two_is_rejected(self) -> None:
        kernel = Point("pose", 1).compile()
        assert kernel.dimensionality == 2
        with pytest.raises(
            ValueError,
            match=(
                r"^kernel dimensionality must be 1, one value per feature, "
                r"got 2\. Call \.flatten\(\) on the expression before compiling "
                r"it to spread each component over its own column\.$"
            ),
        ):
            _ = KernelExtractor(kernel, {"keypoints": "pose"})

    def test_windowed_kernel_of_dimensionality_two_is_rejected(self) -> None:
        windowed = WindowedKernel(
            Point("pose", 1).compile(), WindowAggregator(3, ["mean"])
        )
        assert windowed.dimensionality == 2
        with pytest.raises(ValueError, match=r"\.flatten\(\)"):
            _ = KernelExtractor(windowed, {"keypoints": "pose"})

    def test_dimensionality_is_checked_before_the_source_mapping(self) -> None:
        kernel = Point("pose", 1).compile()
        with pytest.raises(ValueError, match=r"\.flatten\(\)"):
            _ = KernelExtractor(kernel, {"wrong": "not_a_source"})

    def test_flat_kernel_constructs_and_counts_one_column_per_name(self) -> None:
        kernel = Point("pose", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"keypoints": "pose"})

        assert extractor.num_features == 2
        assert len(kernel.names()) == extractor.num_features

    def test_flat_windowed_kernel_constructs_and_counts_one_column_per_name(
        self,
    ) -> None:
        windowed = WindowedKernel(
            Point("pose", 1).flatten().compile(), WindowAggregator(3, ["mean"])
        )
        extractor = KernelExtractor(windowed, {"keypoints": "pose"})

        assert extractor.num_features == 2
        assert len(windowed.names()) == extractor.num_features


# Distinct constants, so a column carrying x is distinguishable from one
# carrying y whatever order the kernel emits them in.
_X_VALUE = 7.0
_Y_VALUE = 9.0


def _constant_keypoint_group() -> Group:
    """One individual whose keypoint sits at ``(_X_VALUE, _Y_VALUE)`` throughout."""
    trajectory = make_quantized_with_keypoints(
        [float(t) for t in range(1, 11)], [(_X_VALUE, _Y_VALUE)] * 10
    )
    return Group.from_trajectories(
        {0: trajectory}, actor_dtype=int, element_type="individual"
    )


class TestKernelGetter:
    """The bound kernel is reachable, so a caller can label the columns."""

    def test_raw_kernel_round_trips_with_one_name_per_column(self) -> None:
        kernel = Point("pose", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"keypoints": "pose"})

        bound = extractor.kernel
        assert isinstance(bound, Kernel)
        assert bound.names() == kernel.names()
        assert len(bound.names()) == extractor.num_features

    def test_windowed_kernel_round_trips_with_one_name_per_column(self) -> None:
        windowed = WindowedKernel(
            Point("pose", 1).flatten().compile(), WindowAggregator(3, ["mean"])
        )
        extractor = KernelExtractor(windowed, {"keypoints": "pose"})

        bound = extractor.kernel
        assert isinstance(bound, WindowedKernel)
        assert bound.names() == windowed.names()
        assert len(bound.names()) == extractor.num_features

    def test_each_access_returns_a_new_object_wrapping_the_same_kernel(self) -> None:
        kernel = Point("pose", 1).flatten().compile()
        extractor = KernelExtractor(kernel, {"keypoints": "pose"})

        assert extractor.kernel is not kernel
        assert extractor.kernel is not extractor.kernel

        bound = extractor.kernel
        assert bound.names() == kernel.names()
        assert bound.num_features == kernel.num_features
        assert bound.dimensionality == kernel.dimensionality
        assert bound.output_shape(10) == kernel.output_shape(10)

    def test_windowed_access_returns_a_new_object_wrapping_the_same_kernel(
        self,
    ) -> None:
        windowed = WindowedKernel(
            Point("pose", 1).flatten().compile(), WindowAggregator(3, ["mean"])
        )
        extractor = KernelExtractor(windowed, {"keypoints": "pose"})

        assert extractor.kernel is not windowed
        assert extractor.kernel is not extractor.kernel

        bound = extractor.kernel
        assert bound.names() == windowed.names()
        assert bound.num_features == windowed.num_features
        assert bound.dimensionality == windowed.dimensionality
        assert bound.output_shape(10) == windowed.output_shape(10)

    def test_names_label_the_columns_in_order(self) -> None:
        extractor = KernelExtractor(
            Point("pose", 1).flatten().compile(), {"keypoints": "pose"}
        )

        x, _ = Sampler(_constant_keypoint_group(), random_state=0).sample(6, extractor)

        assert extractor.kernel.names() == ["pose.0.x", "pose.0.y"]
        assert x[0].tolist() == [_X_VALUE, _Y_VALUE]

    def test_windowed_names_label_the_columns_in_order(self) -> None:
        windowed = WindowedKernel(
            Point("pose", 1).flatten().compile(), WindowAggregator(3, ["mean", "max"])
        )
        extractor = KernelExtractor(windowed, {"keypoints": "pose"})

        x, _ = Sampler(_constant_keypoint_group(), random_state=0).sample(6, extractor)

        assert extractor.kernel.names() == [
            "mean[window=3](pose.0.x)",
            "max[window=3](pose.0.x)",
            "mean[window=3](pose.0.y)",
            "max[window=3](pose.0.y)",
        ]
        assert x[0].tolist() == [_X_VALUE, _X_VALUE, _Y_VALUE, _Y_VALUE]
