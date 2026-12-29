"""vassi.core: k_fold_predict forwards a reproducible per-fold seed to sampling_fn."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from sklearn.dummy import DummyClassifier

from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset
from vassi.containers.protocols import ensure_valid_classifier
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.doc_fixtures.containers import (
    annotated_dataset_two_cages,
    keypoint_kernel_extractor,
)


def _run(seed: int) -> list[bytes]:
    ds = annotated_dataset_two_cages()
    extractor = keypoint_kernel_extractor()
    # Draw a genuine random SUBSET (counts below per-fold availability) so the
    # seed actually influences which samples are drawn.
    sizes: dict[str | tuple[str, ...], int | float] = {"approach": 3, "background": 3}
    drawn: list[bytes] = []

    # random_state is REQUIRED (no default): if k_fold_predict fails to forward
    # it, this raises TypeError -> the test fails loudly.
    def sampling_fn(
        dataset: AnnotatedDataset,
        extractor: KernelExtractor,
        *,
        random_state: int | None,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.uint8],
        CategoryConfig,
    ]:
        (X, y, cfg), _ = Sampler(
            dataset, random_state=random_state
        ).sample_by_categories(sizes, extractor, background="background")
        drawn.append(np.ascontiguousarray(X).tobytes())
        return X, y, cfg

    _ = ds.k_fold_predict(
        2,
        ensure_valid_classifier(DummyClassifier(strategy="prior")),
        extractor,
        sampling_fn,
        random_state=seed,
    )
    return drawn


def test_k_fold_predict_reproducible_from_random_state() -> None:
    # Same random_state -> identical per-fold draws (reproducible OOF).
    assert _run(0) == _run(0)
    # Different random_state -> at least one fold's draw differs.
    assert _run(0) != _run(1)
