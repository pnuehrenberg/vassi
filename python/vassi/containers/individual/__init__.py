from ... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ..._signature_patches import apply_patches
from ...core import (
    AnnotatedIndividual,
    AnnotatedPredictedIndividual,
    Individual,
    PredictedIndividual,
)

__all__: list[str] = [
    "Individual",
    "AnnotatedIndividual",
    "PredictedIndividual",
    "AnnotatedPredictedIndividual",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
