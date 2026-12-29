"""Datasets with several targets."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal, assert_type

import numpy as np
import numpy.typing as npt
import pytest

from tests.containers.conftest import (
    make_categorical_annotations,
    make_proba_with_argmax,
    make_quantized,
)
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import CategoryConfig
from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
)
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.sampling import Sampler
from vassi.tabular_intervals import QuantizedIntervalTable

type _ElementType = Literal["individual", "dyad"]
type _Gaps = Literal["background", "unlabeled"]

GROUPS = [1, 2]
ACTORS = [0, 1]
N_TIMESTAMPS = 8
CONFIGS = {
    "wing": CategoryConfig(["none", "wing"], "none"),
    "chase": CategoryConfig(["chase", "none", "wing"], "none"),
}
#: The start, stop and category of the intervals of every element, by target.
INTERVALS = {
    "wing": [(1, 3, "wing"), (4, 5, "none"), (6, 6, "wing")],
    "chase": [(0, 1, "wing"), (2, 5, "chase")],
}
every_dataset = pytest.mark.parametrize("element_type", ["individual", "dyad"])
every_gap = pytest.mark.parametrize("gaps", ["background", "unlabeled"])


def _dataset(element_type: _ElementType = "dyad") -> Dataset:
    times = [float(t) for t in range(N_TIMESTAMPS)]
    return Dataset.from_trajectories(
        {
            group: {actor: make_quantized(times, times) for actor in ACTORS}
            for group in GROUPS
        },
        group_dtype=int,
        actor_dtype=int,
        element_type=element_type,
    )


def _table(target: str, element_type: _ElementType = "dyad") -> QuantizedIntervalTable:
    elements = [(group, actor) for group in GROUPS for actor in ACTORS]
    rows = [(*interval, *key) for key in elements for interval in INTERVALS[target]]
    starts, stops, labels, groups, actors = zip(*rows, strict=True)
    table = make_categorical_annotations(
        list(starts), list(stops), list(labels), CONFIGS[target].categories
    )
    table = table.with_column("group", np.array(groups, dtype=np.int64))
    table = table.with_column("actor", np.array(actors, dtype=np.int64))
    if element_type == "dyad":
        others = 1 - np.array(actors, dtype=np.int64)
        table = table.with_column("recipient", others)
    return table


def _tables(element_type: _ElementType = "dyad") -> dict[str, QuantizedIntervalTable]:
    return {target: _table(target, element_type) for target in CONFIGS}


def _annotated(
    element_type: _ElementType = "dyad", gaps: _Gaps = "background"
) -> MultiTargetDataset:
    return _dataset(element_type).with_annotations(
        _tables(element_type), category_config=CONFIGS, gaps=gaps
    )


def _probabilities(n_samples: int) -> dict[str, npt.NDArray[np.float64]]:
    return {
        target: make_proba_with_argmax(
            [i // 3 % len(config.categories) for i in range(n_samples)],
            len(config.categories),
        )
        for target, config in CONFIGS.items()
    }


def _predicted(
    element_type: _ElementType = "dyad", gaps: _Gaps = "background"
) -> PredictedMultiTargetDataset:
    annotated = _annotated(element_type, gaps)
    return annotated.with_predictions(
        _probabilities(annotated.num_samples), category_config=CONFIGS
    )


def _alone(
    target: str, element_type: _ElementType = "dyad", gaps: _Gaps = "background"
) -> AnnotatedPredictedDataset:
    """The dataset of one target, from the same table and probabilities."""
    annotated = _dataset(element_type).with_annotations(
        _table(target, element_type), category_config=CONFIGS[target], gaps=gaps
    )
    return annotated.with_predictions(
        _probabilities(annotated.num_samples)[target], category_config=CONFIGS[target]
    )


def _assert_same_table(a: QuantizedIntervalTable, b: QuantizedIntervalTable) -> None:
    np.testing.assert_array_equal(a.start, b.start)
    np.testing.assert_array_equal(a.stop, b.stop)
    np.testing.assert_array_equal(a.column("category"), b.column("category"))


@every_dataset
def test_mappings_give_a_dataset_with_several_targets(
    element_type: _ElementType,
) -> None:
    dataset = _dataset(element_type)
    annotated = dataset.with_annotations(_tables(element_type), category_config=CONFIGS)
    _ = assert_type(annotated, MultiTargetDataset)
    assert type(annotated) is MultiTargetDataset
    assert len(annotated) == len(dataset) == len(GROUPS)
    assert annotated.num_samples == dataset.num_samples
    assert annotated.actors == dataset.actors
    assert annotated.individuals == dataset.individuals
    assert annotated.category_configs == CONFIGS
    assert list(annotated.category_configs) == ["wing", "chase"]

    one = dataset.with_annotations(
        _table("wing", element_type), category_config=CONFIGS["wing"]
    )
    _ = assert_type(one, AnnotatedDataset)
    assert type(one) is AnnotatedDataset


@every_dataset
@every_gap
def test_a_target_is_the_dataset_of_its_table(
    element_type: _ElementType, gaps: _Gaps
) -> None:
    annotated = _annotated(element_type, gaps)
    for column, name in enumerate(CONFIGS):
        target = annotated.target(name)
        alone = _dataset(element_type).with_annotations(
            _table(name, element_type), category_config=CONFIGS[name], gaps=gaps
        )
        assert type(target) is AnnotatedDataset
        assert target.category_config == CONFIGS[name]
        np.testing.assert_array_equal(target.y, alone.y)
        _assert_same_table(target.annotations, alone.annotations)
        np.testing.assert_array_equal(annotated.y[:, column], alone.y)
        np.testing.assert_array_equal(annotated.labeled[:, column], alone.labeled)
    assert annotated.y.shape == annotated.labeled.shape == (annotated.num_samples, 2)
    assert annotated.y.dtype == (np.uint8 if gaps == "background" else np.float32)
    assert annotated.labeled.dtype == np.bool_


def test_the_order_of_the_configurations_is_the_order_of_the_targets() -> None:
    tables = dict(reversed(_tables().items()))
    annotated = _dataset().with_annotations(tables, category_config=CONFIGS)
    assert list(annotated.category_configs) == ["wing", "chase"]
    np.testing.assert_array_equal(annotated.y, _annotated().y)


@every_dataset
def test_a_target_without_a_table_is_unlabeled(element_type: _ElementType) -> None:
    dataset = _dataset(element_type)
    chase = {"chase": _table("chase", element_type)}
    annotated = dataset.with_annotations(
        chase, category_config=CONFIGS, gaps="unlabeled"
    )
    assert annotated.category_configs == CONFIGS
    assert not annotated.labeled[:, 0].any()
    assert len(annotated.target("wing").annotations) == 0
    expected = _annotated(element_type, "unlabeled")
    np.testing.assert_array_equal(annotated.y[:, 1], expected.y[:, 1])

    unlabeled = dataset.with_annotations({}, category_config=CONFIGS, gaps="unlabeled")
    assert unlabeled.y.dtype == np.float32
    assert unlabeled.y.shape == (dataset.num_samples, len(CONFIGS))
    assert np.isnan(unlabeled.y).all()

    with pytest.raises(ValueError, match=r'it names \["bite"\], which are not targets'):
        _ = dataset.with_annotations(
            {"bite": chase["chase"]}, category_config=CONFIGS, gaps="unlabeled"
        )


def test_one_entry_gives_a_dataset_with_one_target() -> None:
    annotated = _dataset().with_annotations(
        {"wing": _table("wing")}, category_config={"wing": CONFIGS["wing"]}
    )
    assert type(annotated) is MultiTargetDataset
    assert annotated.y.shape == (annotated.num_samples, 1)


def test_every_form_of_a_table_and_a_configuration_is_accepted() -> None:
    table = _table("wing").dequantize(1.0)
    pair = (CategoricalDType(CONFIGS["wing"].categories), "none")
    annotated = _dataset().with_annotations(
        {"wing": table}, category_config={"wing": pair}
    )
    np.testing.assert_array_equal(annotated.y[:, 0], _annotated().target("wing").y)


@every_dataset
def test_an_annotated_dataset_takes_other_targets(element_type: _ElementType) -> None:
    config = CONFIGS["chase"]
    earlier = _dataset(element_type).with_annotations(
        _table("chase", element_type), category_config=config, gaps="unlabeled"
    )
    again = earlier.with_annotations(_tables(element_type), category_config=CONFIGS)
    np.testing.assert_array_equal(again.y, _annotated(element_type).y)


def test_annotating_errors_name_the_argument_or_the_target() -> None:
    dataset, tables = _dataset(), _tables()
    empty: dict[str, QuantizedIntervalTable] = {}
    no_config: dict[str, CategoryConfig] = {}
    with pytest.raises(ValueError, match="no target"):
        _ = dataset.with_annotations(empty, category_config=no_config)
    with pytest.raises(ValueError, match="observations .* leaves out .*chase"):
        _ = dataset.with_annotations({"wing": tables["wing"]}, category_config=CONFIGS)
    with pytest.raises(ValueError, match="observations .* names .*chase"):
        _ = dataset.with_annotations(tables, category_config={"wing": CONFIGS["wing"]})
    shown = "expected 'chase', 'none', 'wing', got 'none', 'wing'"
    with pytest.raises(ValueError, match=f'target "chase": .*{shown}'):
        _ = dataset.with_annotations(
            {"wing": tables["wing"], "chase": tables["wing"]}, category_config=CONFIGS
        )
    with pytest.raises(TypeError, match='target "chase": '):
        _ = dataset.with_annotations(
            {"wing": tables["wing"], "chase": None},  # pyright: ignore[reportArgumentType, reportCallIssue]
            category_config=CONFIGS,
        )
    with pytest.raises(TypeError, match='target "chase": '):
        _ = dataset.with_annotations(
            tables,
            category_config={"wing": CONFIGS["wing"], "chase": "none"},  # pyright: ignore[reportArgumentType, reportCallIssue]
        )
    with pytest.raises(TypeError, match="both be mappings"):
        _ = dataset.with_annotations(tables, category_config=CONFIGS["wing"])  # pyright: ignore[reportArgumentType, reportCallIssue]
    with pytest.raises(TypeError, match="both be mappings"):
        _ = dataset.with_annotations(tables["wing"], category_config=CONFIGS)  # pyright: ignore[reportArgumentType, reportCallIssue]


def test_a_dataset_with_predictions_is_refused() -> None:
    probabilities = _probabilities(_dataset().num_samples)["wing"]
    predicted = _dataset().with_predictions(
        probabilities, category_config=CONFIGS["wing"]
    )
    for dataset in (predicted, _alone("wing")):
        with pytest.raises(ValueError, match="predictions"):
            _ = dataset.with_annotations(_tables(), category_config=CONFIGS)  # pyright: ignore[reportArgumentType]


def test_an_unknown_target_is_an_error() -> None:
    with pytest.raises(ValueError, match="approach.*wing.*chase"):
        _ = _annotated().target("approach")


@every_dataset
@every_gap
def test_a_selection_applies_to_every_target(
    element_type: _ElementType, gaps: _Gaps
) -> None:
    annotated = _annotated(element_type, gaps)
    for discard in (False, True):
        selected = annotated.with_selection([(1, 0)], discard=discard)
        assert type(selected) is MultiTargetDataset
        # The tables still list the actors left out.
        subset = _dataset(element_type).with_selection([(1, 0)], discard=discard)
        assert selected.actors == subset.actors
        of_subset = subset.with_annotations(
            _tables(element_type), category_config=CONFIGS, gaps=gaps
        )
        np.testing.assert_array_equal(selected.y, of_subset.y)
        for name in CONFIGS:
            alone = annotated.target(name).with_selection([(1, 0)], discard=discard)
            np.testing.assert_array_equal(selected.target(name).y, alone.y)
    with pytest.raises(KeyError):
        _ = annotated.with_selection([(1, 9)])
    predicted = _predicted(element_type, gaps).with_selection([(1, 0)])
    _ = assert_type(predicted, PredictedMultiTargetDataset)
    assert type(predicted) is PredictedMultiTargetDataset


@every_dataset
@every_gap
def test_scores_are_those_of_each_target_alone(
    element_type: _ElementType, gaps: _Gaps
) -> None:
    thresholds = {"chase": {"none": 0.9}}
    predicted = _predicted(element_type, gaps)
    assert type(predicted) is PredictedMultiTargetDataset
    discretized = predicted.discretize(thresholds)
    assert type(discretized) is PredictedMultiTargetDataset
    alone = {
        name: _alone(name, element_type, gaps).discretize(thresholds.get(name))
        for name in CONFIGS
    }
    for name, one in alone.items():
        target = discretized.target(name)
        _ = assert_type(target, AnnotatedPredictedDataset)
        assert type(target) is AnnotatedPredictedDataset
        np.testing.assert_array_equal(target.y_proba, one.y_proba)
        assert target.y_pred is not None
        np.testing.assert_array_equal(target.y_pred, one.y_pred)
        _assert_same_table(target.predictions, one.predictions)

    # Categories to ignore can come from any iterable, for some of the targets.
    for ignored, zero_division in (({}, 0.0), ({"chase": ["wing"]}, 1.0)):

        def ignore(of: dict[str, list[str]] = ignored) -> dict[str, Iterator[str]]:
            return {name: iter(names) for name, names in of.items()}

        shown = [
            discretized.f1_score_timestamps(
                ignore=ignore(), zero_division=zero_division
            ),
            discretized.f1_score_annotations(
                ignore=ignore(), zero_division=zero_division
            ),
            discretized.f1_score_predictions(
                ignore=ignore(), zero_division=zero_division
            ),
            discretized.confusion_timestamps(ignore=ignore()),
            discretized.confusion_annotations(ignore=ignore()),
            discretized.confusion_predictions(ignore=ignore()),
        ]
        for by_target in shown:
            assert list(by_target) == list(CONFIGS)
        for name, one in alone.items():
            names = ignored.get(name, ())
            expected = [
                one.f1_score_timestamps(ignore=names, zero_division=zero_division),
                one.f1_score_annotations(ignore=names, zero_division=zero_division),
                one.f1_score_predictions(ignore=names, zero_division=zero_division),
                one.confusion_timestamps(ignore=names),
                one.confusion_annotations(ignore=names),
                one.confusion_predictions(ignore=names),
            ]
            for by_target, value in zip(shown, expected, strict=True):
                assert by_target[name].dtype == value.dtype
                np.testing.assert_array_equal(by_target[name], value)


def test_every_score_differs_from_the_others_in_the_test_data() -> None:
    """The comparisons with one target can tell the methods apart."""
    discretized = _predicted(gaps="unlabeled").discretize({"chase": {"none": 0.9}})
    ignore = {"chase": ["wing"]}
    for keywords in ({}, {"ignore": ignore}):
        matrices = [
            discretized.confusion_timestamps(**keywords)["chase"],
            discretized.confusion_annotations(**keywords)["chase"],
            discretized.confusion_predictions(**keywords)["chase"],
        ]
        assert len({matrix.tobytes() for matrix in matrices}) == 3
    for score in (
        discretized.f1_score_timestamps,
        discretized.f1_score_annotations,
        discretized.f1_score_predictions,
    ):
        filled = score(ignore=ignore, zero_division=1.0)["chase"]
        assert filled.tolist() != score(ignore=ignore)["chase"].tolist()
        assert filled.tolist() != score(zero_division=1.0)["chase"].tolist()


def test_a_target_shares_its_tables() -> None:
    discretized = _predicted().discretize()
    first, second = discretized.target("wing"), discretized.target("wing")
    assert np.shares_memory(first.predictions.start, second.predictions.start)
    assert np.shares_memory(first.annotations.start, second.annotations.start)


def test_float32_probabilities_are_stored_as_float64() -> None:
    annotated = _annotated()
    probabilities = {
        name: proba.astype(np.float32)
        for name, proba in _probabilities(annotated.num_samples).items()
    }
    predicted = annotated.with_predictions(probabilities, category_config=CONFIGS)
    for name, proba in probabilities.items():
        stored = predicted.target(name).y_proba
        assert stored.dtype == np.float64
        np.testing.assert_array_equal(stored, proba)


def test_prediction_errors_name_the_argument_or_the_target() -> None:
    annotated = _annotated()
    probabilities = _probabilities(annotated.num_samples)
    with pytest.raises(ValueError, match="y_proba .* leaves out .*chase"):
        _ = annotated.with_predictions(
            {"wing": probabilities["wing"]}, category_config=CONFIGS
        )
    with pytest.raises(ValueError, match="category_config .* leaves out .*chase"):
        _ = annotated.with_predictions(
            probabilities, category_config={"wing": CONFIGS["wing"]}
        )
    with pytest.raises(ValueError, match='target "chase": '):
        _ = annotated.with_predictions(
            {**probabilities, "chase": probabilities["wing"]}, category_config=CONFIGS
        )
    with pytest.raises(TypeError, match="y_proba must be a mapping"):
        _ = annotated.with_predictions(
            probabilities["wing"],  # pyright: ignore[reportArgumentType]
            category_config=CONFIGS,
        )
    predicted = _predicted()
    with pytest.raises(ValueError, match="thresholds .* names .*approach"):
        _ = predicted.discretize({"approach": {"wing": 0.5}})
    with pytest.raises(ValueError, match='target "wing": .*chase'):
        _ = predicted.discretize({"wing": {"chase": 0.5}})
    with pytest.raises(ValueError, match='target "wing": '):
        _ = predicted.f1_score_timestamps()
    # The names of the targets are checked before the values.
    with pytest.raises(ValueError, match="thresholds .* names .*none.*wing.*chase"):
        _ = predicted.discretize({"none": 0.7})  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="thresholds must be strings, got int"):
        _ = predicted.discretize({1: {"none": 0.7}})  # pyright: ignore[reportArgumentType]
    discretized = predicted.discretize()
    with pytest.raises(ValueError, match="ignore .* names .*none"):
        _ = discretized.confusion_annotations(ignore={"none": 1})  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="ignore .* names .*approach"):
        _ = discretized.confusion_annotations(ignore={"approach": []})
    with pytest.raises(TypeError, match='target "wing": .*single string'):
        _ = discretized.confusion_annotations(ignore={"wing": "wing"})


def test_map_targets_applies_a_function_to_each_target() -> None:
    predicted = _predicted().discretize()
    seen: list[str] = []

    def clean(
        name: str, dataset: AnnotatedPredictedDataset
    ) -> AnnotatedPredictedDataset:
        seen.append(name)
        if name == "wing":
            return dataset
        return dataset.smooth(3, "mean").discretize().clean_predictions(min_duration=3)

    mapped = predicted.map_targets(clean)
    assert type(mapped) is PredictedMultiTargetDataset
    assert seen == ["wing", "chase"]
    alone = clean("chase", _alone("chase").discretize())
    np.testing.assert_array_equal(
        mapped.target("wing").y_pred, predicted.target("wing").y_pred
    )
    np.testing.assert_array_equal(mapped.target("chase").y_pred, alone.y_pred)


def test_map_targets_refuses_other_elements_and_other_types() -> None:
    predicted = _predicted().discretize()
    with pytest.raises(ValueError, match='target "wing" has other elements'):
        _ = predicted.map_targets(lambda _, one: one.with_selection([(1, 0)]))
    individuals = _predicted("individual").discretize()
    with pytest.raises(ValueError, match='target "wing" has other elements'):
        _ = predicted.map_targets(lambda name, _: individuals.target(name))
    raw = _dataset()
    with pytest.raises(TypeError, match='AnnotatedPredictedDataset, got .*"wing"'):
        _ = predicted.map_targets(lambda *_: raw)  # pyright: ignore[reportArgumentType]
    annotated = _annotated()
    with pytest.raises(TypeError, match='AnnotatedPredictedDataset, got .*"wing"'):
        _ = predicted.map_targets(lambda name, _: annotated.target(name))  # pyright: ignore[reportArgumentType]


def test_an_exception_in_the_function_of_map_targets_is_raised_unchanged() -> None:
    error = LookupError("not found")

    def fail(
        _name: str, _dataset: AnnotatedPredictedDataset
    ) -> AnnotatedPredictedDataset:
        raise error

    with pytest.raises(LookupError) as raised:
        _ = _predicted().map_targets(fail)
    assert raised.value is error
    assert error.__notes__ == ['raised for target "wing"']


def test_an_actor_selection_gives_matrices_per_group() -> None:
    discretized = _predicted().discretize()
    for group in GROUPS:
        actors = [(group, actor) for actor in ACTORS]
        matrices = discretized.with_selection(actors).confusion_annotations()
        for name in CONFIGS:
            alone = _alone(name).discretize().with_selection(actors)
            np.testing.assert_array_equal(matrices[name], alone.confusion_annotations())


def test_a_sampler_takes_one_target() -> None:
    annotated = _annotated()
    for dataset in (annotated, _predicted()):
        with pytest.raises(TypeError, match=r"target\(name\)"):
            _ = Sampler(dataset)  # pyright: ignore[reportArgumentType]
    sampler = Sampler(annotated.target("wing"), random_state=0)
    indices, config, _ = sampler.subsample_indices_by_categories({"wing": 4, "none": 4})
    assert config.categories == ["none", "wing"]
    assert len(indices) == 8


def test_repr_names_the_targets() -> None:
    assert repr(_annotated()) == (
        "MultiTargetDataset[Dyad](len=2, num_samples=32, targets=['wing', 'chase'])"
    )
    assert repr(_predicted("individual")) == (
        "PredictedMultiTargetDataset[Individual]"
        "(len=2, num_samples=32, targets=['wing', 'chase'])"
    )
