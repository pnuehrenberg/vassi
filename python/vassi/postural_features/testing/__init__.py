from ... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ..._signature_patches import apply_patches
from ...core import (
    registered_config_function_keywords,
    registered_config_function_params,
    registered_config_functions,
    registered_config_method_keywords,
    registered_config_method_params,
    registered_config_methods,
    registered_config_properties,
)

__all__ = [
    "registered_config_functions",
    "registered_config_methods",
    "registered_config_properties",
    "registered_config_function_params",
    "registered_config_method_params",
    "registered_config_function_keywords",
    "registered_config_method_keywords",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
