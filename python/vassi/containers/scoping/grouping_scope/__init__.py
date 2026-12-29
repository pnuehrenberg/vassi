from ...._signature_patches import apply_patches
from ....core import grouping_scope as _scope

Actor = _scope.Actor
Dyad = _scope.Dyad
Group = _scope.Group
Recipient = _scope.Recipient

__all__: list[str] = [
    "Actor",
    "Recipient",
    "Dyad",
    "Group",
]

apply_patches(globals(), _scope)
del apply_patches, _scope


def __dir__() -> list[str]:
    return __all__
