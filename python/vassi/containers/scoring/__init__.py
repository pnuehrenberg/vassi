from ... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ..._signature_patches import apply_patches
from ...core import compute_balanced_weights, f1_score

__all__: list[str] = [
    "compute_balanced_weights",
    "f1_score",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
