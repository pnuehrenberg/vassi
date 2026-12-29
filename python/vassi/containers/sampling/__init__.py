from ... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ..._signature_patches import apply_patches
from ...core import (
    BaseExtractor,
    CombinedExtractor,
    DistanceMatrix,
    KernelExtractor,
    NeighborExtractor,
    Sampler,
)

__all__: list[str] = [
    "Sampler",
    "BaseExtractor",
    "KernelExtractor",
    "NeighborExtractor",
    "CombinedExtractor",
    "DistanceMatrix",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
