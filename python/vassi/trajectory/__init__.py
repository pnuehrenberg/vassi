from .. import columnar_store as _columnar_store
from .. import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from .._signature_patches import NAMESPACE, apply_patches
from ..core import TimestampTransform
from ..core import trajectory as _trajectory

# The compiled module has two classes with the name `Schema`. The one of this
# package extends `columnar_store.Schema` and is in the submodule `core.trajectory`.
Schema = _trajectory.Schema

__all__: list[str] = [
    "Schema",
    "TimestampTransform",
]

NAMESPACE["columnar_store"] = _columnar_store
apply_patches(globals(), _core, _trajectory)
del NAMESPACE, apply_patches, _columnar_store, _core, _trajectory


def __dir__() -> list[str]:
    return __all__
