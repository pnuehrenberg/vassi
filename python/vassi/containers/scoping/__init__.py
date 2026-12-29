from ..._signature_patches import NAMESPACE, apply_docstrings
from . import selection_scope as selection_scope

# The stubs of grouping_scope and source_scope name this class in annotations.
NAMESPACE["SpecificActor"] = selection_scope.SpecificActor

from . import _docstrings
from . import grouping_scope as grouping_scope
from . import interaction_scope as interaction_scope
from . import source_scope as source_scope

__all__: list[str] = [
    "source_scope",
    "interaction_scope",
    "selection_scope",
    "grouping_scope",
]

# The compiled classes are in the four packages, which patch them. This package has
# only a docstring.
apply_docstrings(globals(), _docstrings.DOCSTRINGS)
del NAMESPACE, apply_docstrings, _docstrings


def __dir__() -> list[str]:
    return __all__
