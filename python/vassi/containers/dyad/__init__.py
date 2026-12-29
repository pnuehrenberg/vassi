from ... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ..._signature_patches import apply_patches
from ...core import AnnotatedDyad, AnnotatedPredictedDyad, Dyad, PredictedDyad

__all__: list[str] = [
    "Dyad",
    "AnnotatedDyad",
    "PredictedDyad",
    "AnnotatedPredictedDyad",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
