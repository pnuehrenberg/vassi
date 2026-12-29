from ... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ..._signature_patches import apply_patches
from ...core import (
    BaseSegment,
    Segment,
    ShiftedSegment,
    StaticSegment,
    alignment,
    angle,
    angular_change,
    angular_speed,
    angular_velocity,
    clamped_projection,
    distance,
    gradient,
    projected_velocity,
    segment,
    segment_distance,
    speed,
    target_angles,
    velocity,
)

__all__ = [
    "BaseSegment",
    "Segment",
    "ShiftedSegment",
    "StaticSegment",
    "alignment",
    "angle",
    "angular_change",
    "angular_speed",
    "angular_velocity",
    "clamped_projection",
    "distance",
    "gradient",
    "projected_velocity",
    "segment",
    "segment_distance",
    "speed",
    "target_angles",
    "velocity",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
