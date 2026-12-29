from .... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ...._signature_patches import apply_patches
from ....core import (
    Point,
    Scalar,
    ShiftedPoint,
    ShiftedScalar,
    ShiftedVector,
    Vector,
    cached_point,
    cached_scalar,
    cached_vector,
)

__all__ = [
    "Point",
    "Scalar",
    "ShiftedPoint",
    "ShiftedScalar",
    "ShiftedVector",
    "Vector",
    "cached_point",
    "cached_scalar",
    "cached_vector",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
