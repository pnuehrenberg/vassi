from ...._signature_patches import apply_patches
from ....core import selection_scope as _scope

Actor = _scope.Actor
Group = _scope.Group
SpecificActor = _scope.SpecificActor

__all__: list[str] = [
    "Actor",
    "Group",
    "SpecificActor",
]

apply_patches(globals(), _scope)
del apply_patches, _scope


def __dir__() -> list[str]:
    return __all__
