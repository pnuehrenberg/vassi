from .. import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from .._signature_patches import apply_patches
from ..core import DTypeError, Schema
from . import dtype, store, view

__all__ = [
    "DTypeError",
    "Schema",
    "dtype",
    "store",
    "view",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
