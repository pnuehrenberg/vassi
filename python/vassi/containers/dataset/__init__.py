from ... import core as _core  # pyright: ignore[reportAttributeAccessIssue]
from ..._signature_patches import apply_patches
from ...core import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
    DatasetIterator,
    PredictedDataset,
)

__all__: list[str] = [
    "Dataset",
    "AnnotatedDataset",
    "PredictedDataset",
    "AnnotatedPredictedDataset",
    "DatasetIterator",
]

apply_patches(globals(), _core)
del apply_patches, _core


def __dir__() -> list[str]:
    return __all__
