from ... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ..._signature_patches import apply_patches
from ...core import CompleteTrajectoryView, QuantizedTrajectoryView, TrajectoryView

__all__ = [
    "CompleteTrajectoryView",
    "QuantizedTrajectoryView",
    "TrajectoryView",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
