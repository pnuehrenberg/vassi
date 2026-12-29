"""Self-tests for _optimization_fixtures helpers."""

from __future__ import annotations

from typing import Self, override

import numpy as np
import numpy.typing as npt

from tests._optimization_fixtures import (
    ConstantClassifier,
    StubClassifier,
    seeded_sample,
    tiny_annotated_dataset,
    tiny_classifier_inputs,
    tiny_kernel,
    tiny_kernel_extractor,
)
from vassi.containers.protocols import ensure_valid_classifier


def test_dataset_has_both_categories() -> None:
    ds = tiny_annotated_dataset(seed=0)
    counts = ds.num_samples_by_category()
    assert "a" in counts and counts["a"] > 0
    assert "background" in counts and counts["background"] > 0


def test_dataset_is_deterministic() -> None:
    a = tiny_annotated_dataset(seed=42)
    b = tiny_annotated_dataset(seed=42)
    assert a.num_samples_by_category() == b.num_samples_by_category()


def test_kernel_compiles() -> None:
    k = tiny_kernel()
    assert k.num_features == 2


def test_extractor_num_features() -> None:
    ext = tiny_kernel_extractor()
    assert ext.num_features == 2


def test_stub_classifier_round_trip() -> None:
    clf = StubClassifier(random_state=0)
    X, y, w = tiny_classifier_inputs(n=32, seed=0)
    fitted = clf.fit(X, y, sample_weight=w)
    proba = fitted.predict_proba(X)
    assert proba.shape == (32, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_stub_classifier_has_signal() -> None:
    """Verifies StubClassifier produces above-chance accuracy on its training data.

    Required for integration tests that assert best_value > 0.5.
    Uses argmax of predict_proba (StubClassifier doesn't have a `predict` method
    after the Protocol amendment that dropped `predict`).
    """
    clf = StubClassifier(random_state=0)
    X, y, _ = tiny_classifier_inputs(n=200, seed=0)
    fitted = clf.fit(X, y)
    pred = fitted.predict_proba(X).argmax(axis=1).astype(np.uint8)
    accuracy = float((pred == y).mean())
    assert accuracy > 0.55, f"StubClassifier accuracy {accuracy} below threshold"


class _SeedRecordingStub(StubClassifier):
    """A stub that writes down the seed each fold's copy was fitted under.

    ``k_fold_predict`` fits a fresh copy per fold and keeps it, so the seed
    has to be read inside ``fit``; the instance handed to ``k_fold_predict``
    never sees a fold's seed itself. The list is a class attribute for the
    same reason: none of the copies is reachable from the call site.
    """

    seen: list[int] = []

    @override
    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.int64],
        *,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        _SeedRecordingStub.seen.append(self.random_state)
        return super().fit(X, y, sample_weight=sample_weight)


def test_stub_classifier_reseeds_per_fold() -> None:
    """Each fold's copy is fitted under its own seed, not the constructor's.

    A ``set_params`` that reports ``random_state`` but drops it leaves every
    fold training from the value passed to the constructor, which the folds
    then agree on. Nothing downstream distinguishes that from a run whose
    folds happened to score alike, so it is pinned here.
    """
    _SeedRecordingStub.seen = []
    dataset = tiny_annotated_dataset(seed=0)
    _ = dataset.k_fold_predict(
        3,
        _SeedRecordingStub(random_state=0),
        tiny_kernel_extractor(),
        seeded_sample,
        random_state=0,
    )
    seen = _SeedRecordingStub.seen
    assert len(seen) == 3, f"expected one fit per fold, saw {len(seen)}"
    assert len(set(seen)) == 3, f"folds share a seed: {seen}"
    assert 0 not in seen, f"a fold kept the constructor's seed: {seen}"


def test_both_stub_classifiers_pass_the_boundary_check() -> None:
    """Both fixtures are what ``ensure_valid_classifier`` accepts.

    As a class, because that is how the search takes a classifier, and as an
    instance, because that is how ``k_fold_predict`` takes one. The two
    checks read different things: the constructor, and what ``get_params``
    reports.
    """
    for cls in (StubClassifier, ConstantClassifier):
        assert ensure_valid_classifier(cls) is cls
        instance = cls()
        assert ensure_valid_classifier(instance) is instance
