"""``choose_postprocessing``: the score of a choice on actors that did not take part."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
from scipy.stats import ttest_rel

from tests._optimization_fixtures import (
    PLAIN_PARAMS,
    by_animal,
    close_to,
    crowded_individuals,
    label_timestamps,
    rare_category_dataset,
    three_category_annotated_dataset,
    two_target_dataset,
)
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.scoping import grouping_scope
from vassi.optimization import (
    MetricsCollector,
    MetricsSpec,
    PostprocessingChoice,
    choose_postprocessing,
    macro_f1_all_levels,
    macro_f1_timestamp,
    without_postprocessing,
)
from vassi.optimization.metrics import scored_targets

type _Annotated = AnnotatedDataset | MultiTargetDataset
type _Predicted = AnnotatedPredictedDataset | PredictedMultiTargetDataset
type _Options = Sequence[Mapping[str, object]]

_K = 3
_OPTIONS: _Options = [
    {"threshold": threshold, "min_duration": duration}
    for threshold in (0.35, 0.5, 0.65)
    for duration in (1, 3)
]


def individuals() -> AnnotatedDataset:
    dataset = crowded_individuals()
    return dataset.with_annotations(
        close_to(dataset, "close", 0, 3.0),
        category_config=CategoryConfig(["background", "close"], "background"),
    )


def noisy_predictions(dataset: _Annotated, seed: int) -> _Predicted:
    """Probabilities that depend on the labels, more for some actors than for others."""
    generator = np.random.default_rng(seed)

    def probabilities(annotated: AnnotatedDataset) -> npt.NDArray[np.float64]:
        n_categories = len(annotated.category_config.categories)
        noise = generator.dirichlet(np.ones(n_categories), annotated.num_samples)
        signal = np.eye(n_categories)[annotated.y.astype(np.intp)]
        weight = np.empty((annotated.num_samples, 1))
        for _, start, stop in annotated.element_ranges():
            weight[start:stop] = generator.uniform(0.1, 0.6)
        return weight * signal + (1 - weight) * noise

    if isinstance(dataset, MultiTargetDataset):
        configs = dataset.category_configs
        return dataset.with_predictions(
            {name: probabilities(dataset.target(name)) for name in configs},
            category_config=configs,
        )
    return dataset.with_predictions(
        probabilities(dataset), category_config=dataset.category_config
    )


def label(
    result: _Predicted, *, params: object, threshold: float, min_duration: int
) -> _Predicted:
    del params

    def label_target(
        name: str | None, target: AnnotatedPredictedDataset
    ) -> AnnotatedPredictedDataset:
        del name
        background = target.prediction_category_config.background
        labeled = target.discretize({background: threshold})
        return labeled.clean_predictions(min_duration=min_duration)

    if isinstance(result, PredictedMultiTargetDataset):
        return result.map_targets(label_target)
    return label_target(None, result)


def _with_option(result: _Predicted, option: Mapping[str, object]) -> _Predicted:
    function: Callable[..., _Predicted] = label
    return function(result, params=None, **option)


def _choose(
    predictions: Mapping[int, _Predicted] | Iterable[tuple[int, _Predicted]],
    options: _Options = _OPTIONS,
    *,
    function: Callable[..., _Predicted] = label,
    score: Callable[..., float] = macro_f1_all_levels,
    k: int = _K,
    metrics_collector: MetricsCollector | None = None,
    group_by: grouping_scope.Actor | None = None,
    categories: list[str] | None = None,
) -> PostprocessingChoice:
    return choose_postprocessing(
        predictions,
        function,
        options,
        k=k,
        scoring_function=score,
        metrics_collector=metrics_collector,
        group_by=group_by,
        categories=categories,
    )


def _of_score(choice: PostprocessingChoice, column: str) -> float:
    """A value of the row for the scoring function."""
    value = choice.summary.filter(target="score")[column].item()
    assert isinstance(value, float | int)
    return value


# The held-out score


def _direct_choice(others: _Predicted) -> int:
    """The first option with the highest score, from predictions of the other folds."""
    scores = [macro_f1_all_levels(_with_option(others, o)) for o in _OPTIONS]
    return int(np.argmax(scores))


def _confusions(result: _Predicted) -> npt.NDArray[np.int64]:
    """The confusion matrices of all targets and levels, one after the other."""
    return np.concatenate(
        [
            matrix.astype(np.int64).ravel()
            for dataset, _ in scored_targets(result, None).values()
            for matrix in (
                dataset.confusion_timestamps(),
                dataset.confusion_annotations(),
                dataset.confusion_predictions(),
            )
        ]
    )


def _macro_f1(confusions: npt.NDArray[np.int64], sizes: Sequence[int]) -> float:
    """The mean over the targets of the macro F1 at all levels."""
    of_targets: list[float] = []
    for size in sizes:
        matrices, confusions = np.split(confusions, [3 * size**2])
        matrices = matrices.reshape(3, size, size)
        correct = matrices.diagonal(axis1=1, axis2=2)
        total = matrices.sum(axis=1) + matrices.sum(axis=2)
        of_targets.append(float((2 * correct / np.maximum(total, 1)).mean()))
    return float(np.mean(of_targets))


@pytest.mark.parametrize(
    ("dataset", "sizes", "group_by"),
    [
        (individuals(), [2], None),
        (three_category_annotated_dataset(), [3], None),
        (three_category_annotated_dataset(), [3], by_animal()),
        (two_target_dataset(), [3, 2], None),
    ],
    ids=["individuals", "dyads", "blocks of dyads", "two targets"],
)
def test_the_held_out_score_is_that_of_the_summed_confusion_matrices(
    dataset: _Annotated, sizes: Sequence[int], group_by: grouping_scope.Actor | None
) -> None:
    """Each fold is selected first, and then labeled with the choice of the others."""
    different_choices = False
    for seed in range(4):
        predicted = noisy_predictions(dataset, seed)
        folds = predicted.k_fold(_K, group_by=group_by, random_state=seed)
        chosen = [_direct_choice(others) for others, _ in folds]
        different_choices |= len(set(chosen)) > 1
        summed = sum(
            (
                _confusions(_with_option(held_out, _OPTIONS[option]))
                for (_, held_out), option in zip(folds, chosen, strict=True)
            ),
            start=np.zeros(sum(3 * size**2 for size in sizes), dtype=np.int64),
        )
        value = _of_score(_choose({seed: predicted}, group_by=group_by), "value")
        assert value == pytest.approx(_macro_f1(summed, sizes), abs=1e-12)
    assert different_choices


@pytest.mark.parametrize(
    "dataset",
    [individuals(), three_category_annotated_dataset(), two_target_dataset()],
    ids=["individuals", "dyads", "two targets"],
)
def test_equal_options_have_the_scores_of_one(dataset: _Annotated) -> None:
    predictions = {0: noisy_predictions(dataset, 0)}
    collector = MetricsSpec(per_category=True, per_fold=True)
    one, two = (
        _choose(predictions, [_OPTIONS[1]] * n, metrics_collector=collector)
        for n in (1, 2)
    )
    assert one.summary.equals(two.summary)
    assert one.summary["difference"].to_list() == [0.0] * len(one.summary)
    labeled = _with_option(predictions[0], _OPTIONS[1])
    assert _of_score(one, "value") == macro_f1_all_levels(labeled)


def _label_in_reverse_order(
    result: AnnotatedPredictedDataset,
    *,
    params: object,
    threshold: float,
    min_duration: int,
) -> _Predicted:
    """Label with the categories in the reverse order of the predictions."""
    config = result.prediction_category_config
    in_reverse_order = result.with_predictions(
        result.y_proba[:, ::-1],
        category_config=CategoryConfig(config.categories[::-1], config.background),
    )
    return label(
        in_reverse_order, params=params, threshold=threshold, min_duration=min_duration
    )


def test_the_labels_can_have_other_categories_than_the_predictions() -> None:
    predictions = {0: noisy_predictions(three_category_annotated_dataset(), 0)}
    # At the other levels, the first of the categories wins a tie.
    expected, choice = (
        _choose(predictions, function=function, score=macro_f1_timestamp)
        for function in (label, _label_in_reverse_order)
    )
    assert choice.option == expected.option
    assert _of_score(choice, "value") == pytest.approx(_of_score(expected, "value"))


class _LastLabels:
    """A scoring function that keeps the labels that it scored last."""

    def __init__(self) -> None:
        self.labels: npt.NDArray[np.uint8] = np.array([], dtype=np.uint8)

    def __call__(self, result: AnnotatedPredictedDataset, /) -> float:
        assert result.y_pred is not None
        self.labels = result.y_pred
        return macro_f1_all_levels(result)


def _with_reversed_labels(
    predicted: AnnotatedPredictedDataset, actors: set[tuple[int | str, int | str]]
) -> AnnotatedPredictedDataset:
    """Give the timestamps of some individuals their labels in the reverse order."""
    names = list(predicted.category_config.categories)
    rows: list[tuple[int | str, int | str, int, str]] = []
    for (group, animal), start, stop in predicted.element_ranges():
        assert not isinstance(animal, tuple)
        codes = predicted.y[start:stop].astype(np.intp)
        if (group, animal) in actors:
            codes = codes[::-1]
        rows += [(group, animal, t, names[code]) for t, code in enumerate(codes)]
    return predicted.with_annotations(
        label_timestamps(rows, names), category_config=predicted.category_config
    )


def test_the_labels_of_a_fold_do_not_influence_its_option() -> None:
    changed_elsewhere = False
    for seed in range(4):
        predicted = noisy_predictions(individuals(), seed)
        assert isinstance(predicted, AnnotatedPredictedDataset)
        for _, fold in predicted.k_fold(_K, random_state=seed):
            other = _with_reversed_labels(predicted, fold.actors)
            before, after = _LastLabels(), _LastLabels()
            _ = _choose({seed: predicted}, score=before)
            _ = _choose({seed: other}, score=after)
            for (group, animal), start, stop in predicted.element_ranges():
                same = np.array_equal(
                    before.labels[start:stop], after.labels[start:stop]
                )
                if (group, animal) in fold.actors:
                    assert same
                changed_elsewhere |= not same
    assert changed_elsewhere


def test_the_folds_need_only_the_given_categories() -> None:
    predictions = {0: noisy_predictions(rare_category_dataset(), 0)}
    with pytest.raises(ValueError, match="'b'"):
        _ = _choose(predictions)
    choice = _choose(
        predictions,
        metrics_collector=MetricsSpec(per_fold=True),
        categories=["background", "a"],
    )
    assert choice.option in _OPTIONS


# The option


class _Given:
    """A postprocessing and its scoring function, which returns given numbers.

    An option has one score per seed. The first probability is the seed.
    """

    def __init__(self) -> None:
        self.score: float = 0.0

    @staticmethod
    def predictions(n_seeds: int) -> dict[int, _Predicted]:
        dataset = individuals()
        return {
            seed: dataset.with_predictions(
                np.full((dataset.num_samples, 2), float(seed)),
                category_config=dataset.category_config,
            )
            for seed in range(n_seeds)
        }

    def label(
        self,
        result: AnnotatedPredictedDataset,
        *,
        params: object,
        scores: Sequence[float],
    ) -> AnnotatedPredictedDataset:
        del params
        self.score = scores[int(result.y_proba[0, 0])]
        return result.discretize()

    def __call__(self, result: object, /) -> float:
        del result
        return self.score


@pytest.mark.parametrize(
    ("scores", "chosen"),
    [
        ([(0.5,), (0.5,), (0.4,)], 0),
        ([(0.4,), (0.5,), (0.5,)], 1),
        ([(math.nan,), (0.1,), (0.2,)], 2),
        ([(math.nan,), (math.nan,)], 0),
        ([(0.9, 0.1), (0.5, 0.6)], 1),
        ([(0.9, 0.4, 0.4), (0.5, 0.5, 0.5)], 0),
        ([(0.9, math.nan), (0.1, 0.1)], 1),
    ],
)
def test_the_option_has_the_highest_mean_over_the_seeds(
    scores: Sequence[tuple[float, ...]], chosen: int
) -> None:
    given = _Given()
    options = [{"scores": of_option} for of_option in scores]
    predictions = given.predictions(len(scores[0]))
    choice = _choose(predictions, options, function=given.label, score=given)
    assert choice.option == options[chosen]
    np.testing.assert_array_equal(
        choice.option_scores["value"],
        [of_option[seed] for seed in predictions for of_option in scores],
    )


# The tables


def test_a_score_that_is_not_a_number_does_not_have_an_interval() -> None:
    given = _Given()
    choice = _choose(
        given.predictions(2),
        [{"scores": (0.1, math.nan)}, {"scores": (0.2, 0.3)}],
        function=given.label,
        score=given,
    )
    assert choice.summary.select("low", "high").rows() == [(None, None)]


def test_the_interval_is_that_of_a_paired_t_test() -> None:
    predictions = {seed: noisy_predictions(individuals(), seed) for seed in range(4)}
    choice = _choose(predictions)
    held_out = [
        _of_score(_choose({seed: predicted}), "value")
        for seed, predicted in predictions.items()
    ]
    first = choice.option_scores.filter(option=0, target="score")["value"].to_numpy()
    expected = ttest_rel(held_out, first).confidence_interval(0.95)
    difference = np.mean(np.array(held_out) - first)
    assert _of_score(choice, "value") == pytest.approx(np.mean(held_out))
    assert _of_score(choice, "difference") == pytest.approx(difference)
    assert _of_score(choice, "low") == pytest.approx(expected.low)
    assert _of_score(choice, "high") == pytest.approx(expected.high)
    assert _of_score(choice, "seeds") == 4


def test_one_seed_does_not_have_an_interval() -> None:
    summary = _choose({7: noisy_predictions(individuals(), 7)}).summary
    assert summary.select("low", "high", "seeds").rows() == [(None, None, 1)]
    assert summary["difference"].is_finite().all()


def test_the_tables_have_the_metrics_of_the_collector() -> None:
    predictions = {seed: noisy_predictions(individuals(), seed) for seed in (5, 6)}
    choice = choose_postprocessing(
        predictions,
        label,
        _OPTIONS[:2],
        k=_K,
        scoring_function=macro_f1_timestamp,
        params=PLAIN_PARAMS,
    )
    targets = ["macro_all", "macro_foreground", "background", "close"]
    levels = ["timestamp", "annotation", "prediction"]
    rows = [(None, "score"), *((level, t) for level in levels for t in targets)]
    assert choice.summary.select("level", "target").rows() == rows
    assert dict(choice.summary.schema) == {
        "level": pl.String,
        "target": pl.String,
        "value": pl.Float64,
        "difference": pl.Float64,
        "low": pl.Float64,
        "high": pl.Float64,
        "seeds": pl.Int64,
    }
    scores = choice.option_scores
    assert scores.select("seed", "option", "level", "target").rows() == [
        (seed, option, *row) for seed in (5, 6) for option in (0, 1) for row in rows
    ]
    same = scores.filter(level="timestamp", target="macro_all")["value"]
    assert same.to_list() == scores.filter(target="score")["value"].to_list()


def test_without_a_collector_the_tables_have_only_the_score() -> None:
    choice = _choose({0: noisy_predictions(individuals(), 0)})
    assert choice.summary["target"].to_list() == ["score"]


# The predictions


def test_a_generator_is_read_one_dataset_at_a_time() -> None:
    dataset = individuals()

    def pairs() -> Iterator[tuple[int, _Predicted]]:
        for seed in range(3):
            predicted = noisy_predictions(dataset, seed)
            references = sys.getrefcount(predicted)
            yield seed, predicted
            assert sys.getrefcount(predicted) == references

    from_generator = _choose(pairs())
    from_mapping = _choose(
        {seed: noisy_predictions(dataset, seed) for seed in range(3)}
    )
    assert from_generator.option == from_mapping.option
    assert from_generator.summary.equals(from_mapping.summary)
    assert from_generator.option_scores.equals(from_mapping.option_scores)


def test_a_dataset_in_place_of_the_mapping_is_refused() -> None:
    for dataset in (individuals(), two_target_dataset()):
        predicted = noisy_predictions(dataset, 0)
        with pytest.raises(TypeError, match=r"\{seed: predictions\}"):
            _ = _choose(predicted)  # pyright: ignore[reportArgumentType]


def test_wrong_arguments_are_refused() -> None:
    predicted = noisy_predictions(individuals(), 0)
    with pytest.raises(ValueError, match="predictions is empty"):
        _ = _choose({})
    with pytest.raises(ValueError, match="the seed 3 twice"):
        _ = _choose([(3, predicted), (3, predicted)])
    with pytest.raises(TypeError, match="'str' object cannot be interpreted"):
        _ = _choose({"first": predicted})  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match=r"\[0, 2\*\*32\), got -1"):
        _ = _choose({-1: predicted})
    with pytest.raises(ValueError, match="k is 1"):
        _ = _choose({0: predicted}, k=1)
    with pytest.raises(ValueError, match="postprocessing_options is empty"):
        _ = _choose({0: predicted}, [])
    with pytest.raises(ValueError, match="does not use postprocessing_options"):
        _ = _choose({0: predicted}, function=without_postprocessing)
    with pytest.raises(TypeError, match="single string"):
        _ = _choose(
            {0: predicted},
            categories="close",  # pyright: ignore[reportArgumentType]
        )


def test_probabilities_can_be_scored_with_one_option_only() -> None:
    predictions = {0: noisy_predictions(individuals(), 0)}

    def keep(
        result: AnnotatedPredictedDataset, *, params: object, factor: float
    ) -> AnnotatedPredictedDataset:
        del params, factor
        return result

    def confidence(result: AnnotatedPredictedDataset, /) -> float:
        return float(result.y_proba.max(axis=1).mean())

    options = [{"factor": 1.0}, {"factor": 2.0}]
    one = _choose(predictions, options[:1], function=keep, score=confidence)
    assert 0.5 < one.option_scores["value"].item() < 1.0
    with pytest.raises(ValueError, match="discretize") as error:
        _ = _choose(predictions, options, function=keep, score=confidence)
    assert "{'factor': 1.0}" in error.value.__notes__[0]


def test_options_with_different_categories_are_refused() -> None:
    def label_one_in_reverse_order(
        result: AnnotatedPredictedDataset, *, params: object, reverse: bool
    ) -> _Predicted:
        function = _label_in_reverse_order if reverse else label
        return function(result, params=params, threshold=0.5, min_duration=1)

    predictions = {0: noisy_predictions(individuals(), 0)}
    options = [{"reverse": False}, {"reverse": True}]
    with pytest.raises(ValueError, match="other categories") as error:
        _ = _choose(predictions, options, function=label_one_in_reverse_order)
    assert "{'reverse': True}" in error.value.__notes__[0]
