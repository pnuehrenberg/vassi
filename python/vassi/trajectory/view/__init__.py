from ... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ..._signature_patches import apply_patches
from ...core import Instance, SortedTimestampedView, TimestampedView
from ...core import trajectory as _trajectory

__all__ = [
    "Instance",
    "SortedTimestampedView",
    "TimestampedView",
]

# The annotations name `Schema` of the submodule. `core` has another one.
apply_patches(globals(), _core, _trajectory)
del apply_patches, _core, _trajectory


def __dir__() -> list[str]:
    return __all__
