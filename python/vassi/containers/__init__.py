from types import EllipsisType as _Ellipsis
from typing import TypeAliasType

from .. import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from .. import postural_features as _postural_features
from .. import tabular_intervals as _tabular_intervals
from .._signature_patches import NAMESPACE, apply_patches
from ..core import CategoryConfig, extract_observations
from . import protocols, scoping

__all__: list[str] = [
    "CategoryConfig",
    "extract_observations",
]

# The class of `...` prints as "ellipsis", and this alias as "EllipsisType".
EllipsisType = TypeAliasType("EllipsisType", _Ellipsis)

# The stubs of this package and of its sub-packages name these in annotations. The
# entries have to exist before a sub-package is imported.
NAMESPACE.update(
    Classifier=protocols.Classifier,
    EllipsisType=EllipsisType,
    MultiTargetClassifier=protocols.MultiTargetClassifier,
    MultiTargetSamplingFn=protocols.MultiTargetSamplingFn,
    OverlapPriority=protocols.OverlapPriority,
    SamplingFn=protocols.SamplingFn,
    WeightingFn=protocols.WeightingFn,
    grouping_scope=scoping.grouping_scope,
    interaction_scope=scoping.interaction_scope,
    postural_features=_postural_features,
    selection_scope=scoping.selection_scope,
    source_scope=scoping.source_scope,
    tabular_intervals=_tabular_intervals,
)

from . import dataset, dyad, group, individual
from . import multi_target as multi_target
from . import sampling as sampling
from . import scoring as scoring

NAMESPACE.update(dataset=dataset, dyad=dyad, group=group, individual=individual)

apply_patches(globals(), _core)
del NAMESPACE, EllipsisType, TypeAliasType, apply_patches
del _core, _Ellipsis, _postural_features, _tabular_intervals


def __dir__() -> list[str]:
    return __all__
