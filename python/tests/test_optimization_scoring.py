"""Unit tests for vassi.optimization.scoring."""

from __future__ import annotations

import math
import pickle
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pytest

from tests._optimization_fixtures import (
    StubClassifier,
    direct_scores,
    sparsely_labeled_result,
    three_category_annotated_dataset,
    tiny_annotated_dataset,
    tiny_kernel_extractor,
    two_target_result,
)
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.protocols import ensure_valid_classifier
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.optimization.metrics import (
    LEVELS,
    Level,
    MetricsSpec,
    foreground_indices,
)
from vassi.optimization.scoring import (
    macro_f1_all_levels,
    macro_f1_annotations,
    macro_f1_foreground_all_levels,
    macro_f1_foreground_annotations,
    macro_f1_foreground_predictions,
    macro_f1_foreground_timestamp,
    macro_f1_predictions,
    macro_f1_timestamp,
    make_scorer,
)


def _build_predicted():
    """Build an AnnotatedPredictedDataset with a fitted StubClassifier."""
    ds = tiny_annotated_dataset(seed=0)
    ext = tiny_kernel_extractor()
    stub = StubClassifier(random_state=0)
    # Fit on extractor-shaped features (2 features). The stub's predict_proba
    # works on any 2-feature input regardless of training distribution since
    # it computes squared-distance to learned class means.
    rng = np.random.default_rng(0)
    n = 64
    X = rng.standard_normal((n, ext.num_features))
    y = (rng.uniform(size=n) > 0.5).astype(np.int64)
    _ = stub.fit(X, y)
    clf = ensure_valid_classifier(stub)
    return ds.predict(clf, ext, category_config=ds.category_config).discretize()


def test_all_eight_scorers_in_unit_range() -> None:
    pred = _build_predicted()
    for scorer in (
        macro_f1_all_levels,
        macro_f1_foreground_all_levels,
        macro_f1_timestamp,
        macro_f1_foreground_timestamp,
        macro_f1_predictions,
        macro_f1_foreground_predictions,
        macro_f1_annotations,
        macro_f1_foreground_annotations,
    ):
        v = scorer(pred)
        assert (0.0 <= v <= 1.0) or math.isnan(v), f"{scorer}: {v}"


def test_foreground_only_differs_from_all() -> None:
    """The foreground filter applies to each level, before the concatenation.

    For a 2-category dataset (background, a), filtering after
    np.concatenate([t, a, p]) with indices [1] (foreground='a') would only
    address the first level's offsets.
    """
    pred = _build_predicted()
    fg = make_scorer(name="fg", on=None, foreground_only=True)(pred)
    nofg = make_scorer(name="nofg", on=None, foreground_only=False)(pred)
    assert fg != nofg


def test_zero_foreground_yields_nan() -> None:
    """Edge case: no foreground categories → nan (Optuna prunes)."""
    from unittest.mock import MagicMock

    fake = MagicMock(spec=AnnotatedPredictedDataset)
    fake.prediction_category_config.categories = ["only_bg"]
    fake.prediction_category_config.foreground = []
    fake.f1_score_timestamps.return_value = np.array([0.5], dtype=np.float64)
    fake.f1_score_annotations.return_value = np.array([0.5], dtype=np.float64)
    fake.f1_score_predictions.return_value = np.array([0.5], dtype=np.float64)

    v = make_scorer(name="fg", on=None, foreground_only=True)(fake)
    assert math.isnan(v)


def test_foreground_indices_shape() -> None:
    pred = _build_predicted()
    idx = foreground_indices(pred)
    fg = pred.prediction_category_config.foreground
    assert idx.shape == (len(fg),)
    assert idx.dtype == np.intp


def test_foreground_indices_follow_the_prediction_config_order() -> None:
    """A sampled config that omits a category shifts every later position.

    The prediction config is a subsequence of the annotation config, so
    positions taken from the annotation config select the wrong column for
    every category after the omitted one.
    """
    dataset = three_category_annotated_dataset(seed=0)
    extractor = tiny_kernel_extractor()

    def sampling_fn(
        fold_dataset: AnnotatedDataset,
        fold_extractor: KernelExtractor,
        /,
        *,
        random_state: int | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8], CategoryConfig]:
        """Draw only ``"b"`` and the background, leaving ``"a"`` out."""
        (features, labels, config), _ = Sampler(
            fold_dataset, random_state=random_state
        ).sample_by_categories(
            {"b": 20, "background": 20},
            fold_extractor,
            background="background",
            random_state=random_state,
        )
        return features, labels, config

    result = dataset.k_fold_predict(
        3, StubClassifier(), extractor, sampling_fn, random_state=0
    ).discretize()

    assert list(result.category_config.categories) != list(
        result.prediction_category_config.categories
    ), "fixture no longer exercises divergent config order"

    scores = result.f1_score_timestamps()
    expected = result.f1_score_timestamps(categories=["b"])[0]
    selected = scores[foreground_indices(result)][0]
    assert selected == expected


@pytest.mark.parametrize("level", ["timestamp", "annotation"])
def test_an_unlabeled_category_lowers_the_score_until_it_is_ignored(
    level: Level,
) -> None:
    result = sparsely_labeled_result()
    counted = make_scorer(name="counted", on=level, foreground_only=False)
    ignored = make_scorer(
        name="ignored", on=level, foreground_only=False, ignore=["undefined"]
    )
    assert counted(result) == pytest.approx((2 / 3 + 0.8) / 2)
    assert ignored(result) == 1.0


@pytest.mark.parametrize("foreground_only", [False, True])
@pytest.mark.parametrize("ignore", [None, [], ["a"], ["background", "b"]])
def test_a_scorer_averages_the_scores_of_the_direct_calls(
    foreground_only: bool, ignore: list[str] | None
) -> None:
    dataset = three_category_annotated_dataset(seed=0)
    result = dataset.with_predictions(
        np.random.default_rng(0).dirichlet(np.ones(3), dataset.num_samples),
        category_config=dataset.category_config,
    ).discretize()
    kept = slice(1 if foreground_only else 0, None)
    direct: dict[Level, npt.NDArray[np.float64]] = {
        level: scores[kept]
        for level, scores in direct_scores(result, ignore=ignore).items()
    }
    for level, scores in direct.items():
        scorer = make_scorer(
            name="custom", on=level, foreground_only=foreground_only, ignore=ignore
        )
        assert scorer(result) == float(scores.mean()), level
    all_levels = make_scorer(
        name="custom", on=None, foreground_only=foreground_only, ignore=ignore
    )
    assert all_levels(result) == float(np.concatenate(list(direct.values())).mean())


def test_a_scorer_reads_the_ignored_names_once() -> None:
    result = sparsely_labeled_result()
    scorer = make_scorer(
        name="custom",
        on="timestamp",
        foreground_only=False,
        ignore=(name for name in ["undefined"]),
    )
    assert [scorer(result), scorer(result)] == [1.0, 1.0]


def test_scorers_with_equal_settings_are_equal_after_pickling() -> None:
    scorer = make_scorer(
        name="custom", on=None, foreground_only=False, ignore=["undefined"]
    )
    other = make_scorer(name="custom", on=None, foreground_only=False)
    restored = pickle.loads(pickle.dumps(scorer))
    assert restored == scorer
    assert hash(restored) == hash(scorer)
    assert restored(sparsely_labeled_result()) == 1.0
    assert other != scorer
    empty = make_scorer(name="custom", on=None, foreground_only=False, ignore=[])
    assert empty == other
    assert hash(empty) == hash(other)


def test_a_scorer_refuses_a_bare_string_to_ignore() -> None:
    with pytest.raises(TypeError, match="pass a list of names"):
        _ = make_scorer(
            name="custom", on=None, foreground_only=False, ignore="undefined"
        )


def test_an_unknown_ignored_name_raises_when_the_score_is_computed() -> None:
    scorer = make_scorer(
        name="custom", on=None, foreground_only=False, ignore=["missing"]
    )
    with pytest.raises(ValueError, match="missing"):
        _ = scorer(sparsely_labeled_result())


def test_the_builtin_scorers_count_every_category() -> None:
    result = sparsely_labeled_result()
    per_level = [(2 / 3 + 0.8) / 2, (2 / 3 + 0.8) / 2, 1.0]
    foreground_per_level = [0.8, 0.8, 1.0]
    assert [
        macro_f1_timestamp(result),
        macro_f1_annotations(result),
        macro_f1_predictions(result),
        macro_f1_all_levels(result),
        macro_f1_foreground_timestamp(result),
        macro_f1_foreground_annotations(result),
        macro_f1_foreground_predictions(result),
        macro_f1_foreground_all_levels(result),
    ] == pytest.approx(
        [
            *per_level,
            float(np.mean(per_level)),
            *foreground_per_level,
            float(np.mean(foreground_per_level)),
        ]
    )


def test_an_ignored_category_the_classifier_predicts_stays_in_the_average() -> None:
    dataset = three_category_annotated_dataset(seed=0)
    result = dataset.with_predictions(
        np.eye(3)[dataset.y.astype(np.uint8)], category_config=dataset.category_config
    ).discretize()
    ignore = ["a"]
    assert result.f1_score_timestamps(ignore=ignore).tolist() == [1.0, 0.0, 1.0]
    kept = ["background", "b"]
    assert result.f1_score_timestamps(categories=kept, ignore=ignore).tolist() == [
        1.0,
        1.0,
    ]

    every = make_scorer(
        name="every", on="timestamp", foreground_only=False, ignore=ignore
    )
    foreground = make_scorer(
        name="foreground", on="timestamp", foreground_only=True, ignore=ignore
    )
    assert every(result) == pytest.approx(2 / 3)
    assert foreground(result) == pytest.approx(1 / 2)

    recorded = MetricsSpec(per_category=True, ignore=ignore)({"raw": result})
    scores = recorded["raw"]["timestamp"].overall
    assert scores.macro_all == pytest.approx(2 / 3)
    assert scores.macro_foreground == pytest.approx(1 / 2)
    assert scores.per_category == {"background": 1.0, "a": 0.0, "b": 1.0}


def test_a_scorer_refuses_an_unknown_level() -> None:
    with pytest.raises(ValueError, match="on='bogus'"):
        _ = make_scorer(
            name="custom",
            on="bogus",  # pyright: ignore[reportArgumentType]
            foreground_only=False,
        )


type _Ignore = Mapping[str, Sequence[str]]


def _mean_over_targets(
    levels: Sequence[Level], *, foreground_only: bool, ignore: _Ignore | None = None
) -> float:
    """The mean of the F1 methods for :func:`two_target_result`, by target."""
    result = two_target_result()
    by_level = {
        "timestamp": result.f1_score_timestamps(ignore=ignore),
        "annotation": result.f1_score_annotations(ignore=ignore),
        "prediction": result.f1_score_predictions(ignore=ignore),
    }
    means: list[float] = []
    for name in ("state", "contact"):
        config = result.target(name).prediction_category_config
        scores = [
            score
            for level in levels
            for category, score in zip(
                config.categories, by_level[level][name].tolist(), strict=True
            )
            if not (foreground_only and category == config.background)
        ]
        means.append(sum(scores) / len(scores))
    return sum(means) / len(means)


def test_the_builtin_scorers_average_over_the_targets() -> None:
    def expect(*levels: Level, foreground_only: bool = False) -> float:
        return _mean_over_targets(levels, foreground_only=foreground_only)

    expected = {
        macro_f1_timestamp: expect("timestamp"),
        macro_f1_annotations: expect("annotation"),
        macro_f1_predictions: expect("prediction"),
        macro_f1_all_levels: expect(*LEVELS),
        macro_f1_foreground_timestamp: expect("timestamp", foreground_only=True),
        macro_f1_foreground_annotations: expect("annotation", foreground_only=True),
        macro_f1_foreground_predictions: expect("prediction", foreground_only=True),
        macro_f1_foreground_all_levels: expect(*LEVELS, foreground_only=True),
    }
    assert len(set(expected.values())) == len(expected)
    for scorer, score in expected.items():
        assert scorer(two_target_result()) == pytest.approx(score), scorer


@pytest.mark.parametrize("foreground_only", [False, True])
@pytest.mark.parametrize(
    "ignore",
    [None, {}, {"state": ["a"]}, {"contact": ["near/touch"], "state": ["b"]}],
)
def test_ignored_categories_are_given_by_target(
    foreground_only: bool, ignore: _Ignore | None
) -> None:
    scorer = make_scorer(
        name="custom", on=None, foreground_only=foreground_only, ignore=ignore
    )
    expected = _mean_over_targets(
        LEVELS, foreground_only=foreground_only, ignore=ignore
    )
    assert scorer(two_target_result()) == pytest.approx(expected)


def test_a_scorer_reads_the_names_of_every_target_once() -> None:
    scorer = make_scorer(
        name="custom",
        on=None,
        foreground_only=False,
        ignore={"state": (name for name in ["a"])},
    )
    result = two_target_result()
    assert scorer(result) == scorer(result)
    restored = pickle.loads(pickle.dumps(scorer))
    assert restored == scorer
    assert restored(result) == scorer(result)


def test_ignored_names_have_to_fit_the_number_of_targets() -> None:
    names = make_scorer(
        name="custom", on="timestamp", foreground_only=False, ignore=["a"]
    )
    with pytest.raises(TypeError, match="several targets.*mapping"):
        _ = names(two_target_result())
    # "undefined" is a category of the result with one target, too.
    by_target = make_scorer(
        name="custom",
        on="timestamp",
        foreground_only=False,
        ignore={"undefined": ["none"]},
    )
    with pytest.raises(TypeError, match="one target.*list of names"):
        _ = by_target(sparsely_labeled_result())


@pytest.mark.parametrize(
    ("ignore", "message"),
    [({"mood": ["a"]}, "mood"), ({"contact": ["a"]}, "'a' is no category")],
)
def test_unknown_names_raise_for_several_targets(ignore: _Ignore, message: str) -> None:
    scorer = make_scorer(
        name="custom", on="timestamp", foreground_only=False, ignore=ignore
    )
    with pytest.raises(ValueError, match=message):
        _ = scorer(two_target_result())


def test_a_bare_string_is_refused_for_a_target() -> None:
    with pytest.raises(TypeError, match="'state'.*pass a list of names"):
        _ = make_scorer(
            name="custom", on=None, foreground_only=False, ignore={"state": "a"}
        )


def test_a_target_without_a_foreground_yields_nan() -> None:
    result = two_target_result()
    predicted = result.with_predictions(
        {name: np.ones((result.num_samples, 1)) for name in ("state", "contact")},
        category_config={
            "state": CategoryConfig(["background"], "background"),
            "contact": CategoryConfig(["near/touch"], "near/touch"),
        },
    ).discretize()
    assert math.isnan(macro_f1_foreground_timestamp(predicted))
    assert not math.isnan(macro_f1_timestamp(predicted))
