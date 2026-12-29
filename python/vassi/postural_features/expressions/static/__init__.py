from .... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ...._signature_patches import apply_patches
from ....core import (
    StaticPoint,
    StaticScalar,
    StaticVector,
    cached_static_point,
    cached_static_scalar,
    cached_static_vector,
)

__all__ = [
    "StaticPoint",
    "StaticScalar",
    "StaticVector",
    "cached_static_point",
    "cached_static_scalar",
    "cached_static_vector",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
