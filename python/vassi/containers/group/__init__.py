from ... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ..._signature_patches import apply_patches
from ...core import (
    AnnotatedGroup,
    AnnotatedPredictedGroup,
    Group,
    GroupIterator,
    PredictedGroup,
)

__all__: list[str] = [
    "Group",
    "AnnotatedGroup",
    "PredictedGroup",
    "AnnotatedPredictedGroup",
    "GroupIterator",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
