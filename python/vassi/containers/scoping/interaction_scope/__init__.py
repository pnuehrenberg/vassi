from ...._signature_patches import apply_patches
from ....core import interaction_scope as _scope

AnyDyad = _scope.AnyDyad
ThisDyad = _scope.ThisDyad

__all__: list[str] = [
    "ThisDyad",
    "AnyDyad",
]

apply_patches(globals(), _scope)
del apply_patches, _scope


def __dir__() -> list[str]:
    return __all__
