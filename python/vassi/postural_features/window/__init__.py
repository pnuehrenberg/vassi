from ... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ..._signature_patches import apply_patches
from ...core import WindowAggregator, WindowedKernel, sliding_metric

__all__ = ["WindowAggregator", "WindowedKernel", "sliding_metric"]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
