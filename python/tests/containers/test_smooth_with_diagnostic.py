"""``smooth_with(sliding_metric)`` gives the same result as ``smooth()``.

The function receives columns of a matrix, whose values are not contiguous.
"""

from __future__ import annotations

import functools

import numpy as np

from tests.containers.conftest import make_quantized
from vassi.containers import CategoryConfig
from vassi.containers.individual import Individual, PredictedIndividual
from vassi.postural_features.window import sliding_metric


def _make_predicted(n: int = 100, seed: int = 42) -> PredictedIndividual:
    ts = [float(i) for i in range(n)]
    xs = [float(i) for i in range(n)]
    traj = make_quantized(ts, xs)
    individual = Individual(traj)
    cfg = CategoryConfig(["bg", "a", "b"], "bg")
    rng = np.random.default_rng(seed)
    y_proba = rng.random((n, 3))
    y_proba /= y_proba.sum(axis=1, keepdims=True)
    return individual.with_predictions(y_proba, category_config=cfg)


def test_smooth_with_sliding_metric_matches_builtin_smooth() -> None:
    """smooth_with(sliding_metric) matches smooth(31, 'mean')."""
    predicted = _make_predicted(100)

    smoothed_builtin = predicted.smooth(31, "mean")

    smoothed_custom = predicted.smooth_with(
        functools.partial(sliding_metric, window_size=31, aggregation="mean")
    )

    np.testing.assert_allclose(
        smoothed_custom.y_proba,
        smoothed_builtin.y_proba,
        atol=1e-10,
    )
