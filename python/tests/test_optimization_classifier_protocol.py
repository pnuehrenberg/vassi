"""Static + runtime tests for the Classifier Protocol."""

from __future__ import annotations

import numpy as np

from tests._optimization_fixtures import StubClassifier, tiny_classifier_inputs
from vassi import optimization
from vassi.containers.protocols import Classifier


def test_stub_classifier_conforms_statically_and_at_runtime() -> None:
    """Static + runtime conformance: basedpyright pins the type at the
    annotated binding; the body exercises the full fit -> predict_proba
    -> get_params -> set_params contract end-to-end.
    """
    model: Classifier = StubClassifier(random_state=0)
    X, y, w = tiny_classifier_inputs()
    fitted = model.fit(X, y, sample_weight=w)
    proba = fitted.predict_proba(X)
    assert proba.shape == (X.shape[0], 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    params = fitted.get_params()
    assert isinstance(params, dict)
    same = fitted.set_params(**params)
    assert same is fitted


def test_vassi_optimization_exports_the_same_protocol() -> None:
    assert optimization.Classifier is Classifier
