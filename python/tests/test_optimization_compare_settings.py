"""``compare_settings``: settings of a search in new cross-validations."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import Self, final, override

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
from scipy.stats import ttest_rel

from tests._optimization_fixtures import (
    FACTORS,
    WEIGHTS,
    ContinuousParams,
    PerTargetStub,
    SeededSamplerFactory,
    StubClassifier,
    by_group,
    compare_weights,
    constant_scorer,
    label_by_weight,
    no_dataset,
    params_with_weight,
    rare_category_dataset,
    sample_without_b,
    seeded_sample_of_targets,
    tiny_dataset_factory,
    tiny_factory,
    tiny_kernel_extractor,
    two_target_dataset,
)
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.sampling import KernelExtractor
from vassi.containers.scoping import grouping_scope
from vassi.optimization import (
    MetricsSpec,
    MetricsTree,
    ParamsPipeline,
    SettingsComparison,
    Stage,
    StageCallback,
    as_factory,
    choose_postprocessing,
    compare_settings,
    macro_f1_all_levels,
    run_optuna_hyperparameter_search,
    without_postprocessing,
)
from vassi.optimization.distributed import resolve_threads_per_worker

_SEEDS = (3, 4, 5)


def assert_same_tables(one: SettingsComparison, other: SettingsComparison) -> None:
    assert one.options == other.options
    assert one.summary.equals(other.summary)
    assert one.scores.equals(other.scores)
    assert one.option_scores.equals(other.option_scores)


# The scores


def test_a_setting_without_options_has_the_value_of_a_trial() -> None:
    study = run_optuna_hyperparameter_search(
        ContinuousParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=SeededSamplerFactory(),
        scoring_function=macro_f1_all_levels,
        postprocessing_function=label_by_weight,
        random_state=0,
    )
    for trial in study.trials:
        comparison = compare_weights(
            {"trial": trial.params["weight"]},
            seeds=[trial.user_attrs["random_state"], 1],
            postprocessing_options=None,
        )
        assert comparison.scores["value"][0] == trial.value
        assert comparison.options == {"trial": {}}


def test_the_scores_are_those_of_a_choice_on_the_same_predictions() -> None:
    """The third category is shown by two actors, and not required in each fold."""
    collector = MetricsSpec(per_category=True)
    categories = ["background", "a"]
    comparison = compare_weights(
        dataset=rare_category_dataset,
        sampling_function_factory=as_factory(sample_without_b),
        k=3,
        metrics_collector=collector,
        group_by=by_group(),
        categories=categories,
    )
    predictions = {
        seed: rare_category_dataset().k_fold_predict(
            3,
            StubClassifier(),
            tiny_kernel_extractor(),
            sample_without_b,
            group_by=by_group(),
            categories=categories,
            random_state=seed,
        )
        for seed in _SEEDS
    }
    for name, weight in WEIGHTS.items():
        choice = choose_postprocessing(
            predictions,
            label_by_weight,
            FACTORS,
            k=3,
            scoring_function=macro_f1_all_levels,
            params=params_with_weight(weight),
            metrics_collector=collector,
            group_by=by_group(),
            categories=categories,
        )
        assert comparison.options[name] == choice.option
        columns = ["level", "target", "value", "seeds"]
        summary = comparison.summary.filter(setting=name).select(columns)
        assert summary.equals(choice.summary.select(columns))
        scores = comparison.option_scores.filter(setting=name).drop("setting")
        assert scores.equals(choice.option_scores)


def test_a_difference_is_paired_with_the_same_seed_of_the_first_setting() -> None:
    comparison = compare_weights()
    present, lower = (
        comparison.scores.filter(setting=name)["value"].to_numpy() for name in WEIGHTS
    )
    expected = ttest_rel(lower, present).confidence_interval(0.95)
    assert comparison.summary["setting"].to_list() == ["present", "lower"]
    differences = comparison.summary.select("difference", "low", "high")
    assert differences.row(0) == (0.0, 0.0, 0.0)
    assert differences.row(1) == pytest.approx(
        ((lower - present).mean(), expected.low, expected.high)
    )
    assert expected.low < expected.high


def test_the_tables_name_the_setting_and_the_seed() -> None:
    comparison = compare_weights(metrics_collector=MetricsSpec(levels=("timestamp",)))
    rows = [
        (None, "score"),
        ("timestamp", "macro_all"),
        ("timestamp", "macro_foreground"),
    ]
    assert comparison.summary.columns == [
        *("setting", "level", "target", "value"),
        *("difference", "low", "high", "seeds"),
    ]
    names = comparison.summary.select("setting", "level", "target").rows()
    assert names == [(name, *row) for name in WEIGHTS for row in rows]
    scores = comparison.scores
    assert scores.columns == ["setting", "seed", "level", "target", "value"]
    assert scores.select(pl.exclude("value")).rows() == [
        (name, seed, *row) for name in WEIGHTS for seed in _SEEDS for row in rows
    ]
    by_option = comparison.option_scores
    assert by_option.columns == [
        *("setting", "seed", "option", "level", "target", "value")
    ]
    assert by_option.select(pl.exclude("value")).rows() == [
        (name, seed, option, *row)
        for name in WEIGHTS
        for seed in _SEEDS
        for option in range(len(FACTORS))
        for row in rows
    ]


def test_several_targets_have_their_scores() -> None:
    params = params_with_weight(0.5)
    comparison = compare_settings(
        {"present": params},
        two_target_dataset,
        tiny_factory,
        PerTargetStub,
        seeds=[0],
        k=2,
        sampling_function_factory=as_factory(seeded_sample_of_targets),
        scoring_function=macro_f1_all_levels,
    )
    assert "contact/near/touch" in comparison.summary["target"].to_list()
    assert comparison.options == {"present": {}}


# The runs


def _recording_factory(weights: list[float], params: ParamsPipeline) -> KernelExtractor:
    """Append the weight of every run."""
    assert isinstance(params, ContinuousParams)
    weights.append(params.weight)
    return tiny_factory(params)


def test_settings_with_equal_parameters_share_their_runs() -> None:
    runs: list[float] = []
    comparison = compare_weights(
        {**WEIGHTS, "copy": WEIGHTS["present"]},
        extractor_factory=partial(_recording_factory, runs),
    )
    assert runs == [*WEIGHTS.values()] * len(_SEEDS)
    copy = comparison.summary.filter(setting="copy")
    assert copy["difference"].to_list() == [0.0]
    assert comparison.options["copy"] == comparison.options["present"]


def _counted_dataset(directory: Path) -> AnnotatedDataset:
    """Write one file per call, with the name of the process."""
    _ = (directory / f"{os.getpid()}-{len(list(directory.iterdir()))}").touch()
    return tiny_dataset_factory()


def test_workers_give_the_tables_of_one_process(tmp_path: Path) -> None:
    """A partial that is sent twice is not equal to itself."""
    factory = partial(_counted_dataset, tmp_path)
    in_workers = compare_weights(dataset=factory, n_jobs=2)
    processes = [path.name.split("-")[0] for path in tmp_path.iterdir()]
    assert len(processes) == len(set(processes)) <= 2
    assert str(os.getpid()) not in processes
    assert_same_tables(in_workers, compare_weights())


def test_the_dataset_itself_gives_the_tables_of_its_function() -> None:
    comparison = compare_weights(dataset=tiny_dataset_factory())
    assert_same_tables(comparison, compare_weights())


def test_the_workers_get_the_given_number_of_threads(
    caplog: pytest.LogCaptureFixture,
) -> None:
    threads = resolve_threads_per_worker(2, None) + 1
    with caplog.at_level(logging.INFO, logger="vassi.optimization.distributed"):
        _ = compare_weights(seeds=[3], n_jobs=2, threads_per_worker=threads)
    assert f"starting 2 worker processes, {threads} threads each" in caplog.text


def _fails_for_the_lower_weight(params: ParamsPipeline) -> KernelExtractor:
    assert isinstance(params, ContinuousParams)
    if params.weight == WEIGHTS["lower"]:
        raise RuntimeError("no extractor for this weight")
    return tiny_factory(params)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_an_exception_in_one_run_is_raised(n_jobs: int) -> None:
    with pytest.raises(RuntimeError, match="no extractor for this weight") as error:
        _ = compare_weights(
            seeds=[3], extractor_factory=_fails_for_the_lower_weight, n_jobs=n_jobs
        )
    assert "raised for the setting 'lower' with the seed 3" in error.value.__notes__


# Stored runs


@pytest.mark.parametrize("as_argument", [Path, str])
def test_a_second_call_reads_the_scores_of_the_first(
    tmp_path: Path, as_argument: Callable[[Path], Path | str]
) -> None:
    folder = tmp_path / "comparison"
    compare = partial(
        compare_weights,
        storage_path=as_argument(folder),
        metrics_collector=MetricsSpec(per_category=True),
    )
    first = compare(n_jobs=2)
    assert len(list(folder.glob("*.json"))) == len(WEIGHTS) * len(_SEEDS)
    assert len(list(folder.iterdir())) == len(WEIGHTS) * len(_SEEDS)
    assert_same_tables(compare(dataset=no_dataset), first)
    renamed = {f"new {name}": weight for name, weight in WEIGHTS.items()}
    second = compare(renamed, seeds=[5, 3], dataset=no_dataset)
    assert second.scores["value"].to_list() == (
        pl.concat(
            first.scores.filter(setting=name, seed=seed)
            for name in WEIGHTS
            for seed in (5, 3)
        )["value"].to_list()
    )


def test_only_missing_runs_are_computed(tmp_path: Path) -> None:
    runs: list[float] = []
    compare = partial(
        compare_weights,
        storage_path=tmp_path,
        extractor_factory=partial(_recording_factory, runs),
    )
    _ = compare({"lower": WEIGHTS["lower"]}, seeds=[4])
    runs.clear()
    assert_same_tables(compare(), compare_weights())
    present, lower = WEIGHTS.values()
    assert runs == [present, lower, present, present, lower]


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_the_runs_before_an_exception_are_kept(tmp_path: Path, n_jobs: int) -> None:
    compare = partial(compare_weights, storage_path=tmp_path, n_jobs=n_jobs)
    _ = compare({"present": WEIGHTS["present"]}, seeds=[4])
    stored = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(RuntimeError, match="no extractor for this weight"):
        _ = compare(extractor_factory=_fails_for_the_lower_weight)
    assert all(path.read_bytes() == stored[path] for path in stored)
    if n_jobs == 1:
        assert len(list(tmp_path.iterdir())) == 2
    assert_same_tables(compare(), compare_weights())


def test_a_call_that_is_stopped_while_it_writes_can_be_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_text = Path.write_text

    def write_half(path: Path, text: str, encoding: str) -> int:
        _ = write_text(path, text[: len(text) // 2], encoding)
        raise KeyboardInterrupt

    compare = partial(compare_weights, storage_path=tmp_path)
    with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
        patched.setattr(Path, "write_text", write_half)
        _ = compare()
    assert list(tmp_path.iterdir()) == []
    assert_same_tables(compare(), compare_weights())


class _OtherStub(StubClassifier):
    """The same classifier with another name."""


@pytest.mark.parametrize(
    "other",
    [
        {"k": 3},
        {"seeds": [6]},
        {"weights": {"present": 0.7}},
        {"postprocessing_options": FACTORS[::-1]},
        {"scoring_function": constant_scorer},
        {"metrics_collector": MetricsSpec()},
        {"group_by": by_group()},
        {"categories": ["background"]},
        {"classifier_cls": _OtherStub},
    ],
    ids=lambda other: next(iter(other)),
)
def test_other_arguments_do_not_read_the_stored_scores(
    tmp_path: Path, other: Mapping[str, object]
) -> None:
    compare: Callable[..., SettingsComparison] = compare_weights
    arguments: Mapping[str, object] = {
        "weights": {"present": WEIGHTS["present"]},
        "seeds": [3],
        "storage_path": tmp_path,
    }
    _ = compare(**arguments)
    _ = compare(**{**arguments, **other})
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        (
            {"scoring_function": lambda result: 0.5},
            ValueError,
            "scoring_function needs a name",
        ),
        (
            {"metrics_collector": lambda *stages, **folds: {}},
            TypeError,
            "metrics_collector cannot be recorded .* type function",
        ),
        (
            {"metrics_collector": partial(MetricsSpec(), k=2)},
            TypeError,
            "metrics_collector cannot be recorded .* type partial",
        ),
    ],
)
def test_an_argument_without_a_lasting_name_is_refused_with_a_storage_path(
    tmp_path: Path,
    arguments: Mapping[str, object],
    error: type[Exception],
    message: str,
) -> None:
    compare: Callable[..., SettingsComparison] = partial(compare_weights, **arguments)
    with pytest.raises(error, match=message):
        _ = compare(storage_path=tmp_path / "new", dataset=no_dataset)
    assert not list(tmp_path.iterdir())
    _ = compare(seeds=[3])


def test_a_collector_is_recorded_by_its_name(tmp_path: Path) -> None:
    compare = partial(compare_weights, storage_path=tmp_path)
    first = compare(metrics_collector=_collect_nothing)
    second = compare(metrics_collector=_collect_nothing, dataset=no_dataset)
    assert_same_tables(first, second)


def test_the_parent_of_the_folder_has_to_exist(tmp_path: Path) -> None:
    file = tmp_path / "study.log"
    file.touch()
    for storage_path, error in (
        (tmp_path / "missing" / "comparison", FileNotFoundError),
        (file, FileExistsError),
    ):
        with pytest.raises(error):
            _ = compare_weights(storage_path=storage_path, dataset=no_dataset)


# The test run


@final
class _NeverFitted(StubClassifier):
    @override
    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.int64],
        *,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        raise AssertionError("a model was fitted")


def _fails_for_the_last_factor(
    result: AnnotatedPredictedDataset,
    *,
    params: ParamsPipeline,
    on_stage: StageCallback | None = None,
    factor: float = 1.0,
) -> AnnotatedPredictedDataset:
    if factor == FACTORS[-1]["factor"]:
        raise RuntimeError("wrong factor")
    return label_by_weight(result, params=params, on_stage=on_stage, factor=factor)


def _fails_for_some_actors(result: AnnotatedPredictedDataset, /) -> float:
    if result.num_samples < tiny_dataset_factory().num_samples:
        raise RuntimeError("too few actors")
    return 0.5


def _collect_nothing(
    stages: Mapping[Stage, AnnotatedPredictedDataset],
    /,
    *,
    k: int | None = None,
    random_state: int | None = None,
    categories: list[str] | Mapping[str, Iterable[str]] | None = None,
    group_by: object = None,
) -> MetricsTree[Stage]:
    del stages, k, random_state, categories, group_by
    return {}


def _fails_to_collect(
    stages: Mapping[Stage, AnnotatedPredictedDataset], /, **folds: object
) -> MetricsTree[Stage]:
    del stages, folds
    raise RuntimeError("no metrics")


@pytest.mark.parametrize(
    ("compare", "message"),
    [
        (
            partial(
                compare_weights, postprocessing_function=_fails_for_the_last_factor
            ),
            "wrong factor",
        ),
        (
            partial(compare_weights, scoring_function=_fails_for_some_actors),
            "too few actors",
        ),
        (partial(compare_weights, metrics_collector=_fails_to_collect), "no metrics"),
    ],
)
def test_the_functions_are_tested_before_the_first_fit(
    compare: Callable[..., SettingsComparison], message: str
) -> None:
    with pytest.raises(RuntimeError, match=message) as error:
        _ = compare(classifier_cls=_NeverFitted)
    notes = "\n".join(error.value.__notes__)
    assert "in a test run with made-up probabilities" in notes
    assert "raised for the postprocessing option {'factor': " in notes


def test_the_postprocessing_does_not_have_to_accept_on_stage() -> None:
    def label(
        result: AnnotatedPredictedDataset, *, params: ParamsPipeline, factor: float
    ) -> AnnotatedPredictedDataset:
        return label_by_weight(result, params=params, factor=factor)

    collector = MetricsSpec()
    comparison = compare_weights(
        postprocessing_function=label,  # pyright: ignore[reportArgumentType]
        metrics_collector=collector,
    )
    assert_same_tables(comparison, compare_weights(metrics_collector=collector))


# Wrong arguments


@pytest.mark.parametrize(
    ("compare", "error", "message"),
    [
        (partial(compare_weights, {}), ValueError, "settings is empty"),
        (
            partial(
                compare_weights,
                {"present": 0.9, 3: 0.6},  # pyright: ignore[reportArgumentType]
            ),
            TypeError,
            "names in settings have to be strings, got 3",
        ),
        (partial(compare_weights, seeds=[]), ValueError, "seeds is empty"),
        (partial(compare_weights, seeds=[1, 2, 1]), ValueError, "the seed 1 twice"),
        (partial(compare_weights, seeds=[2**32]), ValueError, "random_state must be"),
        (partial(compare_weights, k=1), ValueError, "k is 1"),
        (
            partial(compare_weights, postprocessing_options=[]),
            ValueError,
            "postprocessing_options is empty",
        ),
        (
            partial(compare_weights, postprocessing_function=without_postprocessing),
            ValueError,
            "does not use postprocessing_options",
        ),
        (
            partial(compare_weights, postprocessing_options=[{"factor": (1.0, 0.8)}]),
            TypeError,
            r"postprocessing_options\[0\]\['factor'\] cannot be recorded",
        ),
        (partial(compare_weights, n_jobs=0), ValueError, "n_jobs must be"),
        (
            partial(
                compare_weights,
                extractor_factory=lambda params: tiny_factory(params),
                n_jobs=2,
            ),
            TypeError,
            "extractor_factory cannot be sent to a worker process",
        ),
    ],
)
def test_wrong_arguments_are_refused_before_the_dataset_is_loaded(
    monkeypatch: pytest.MonkeyPatch,
    compare: Callable[..., SettingsComparison],
    error: type[Exception],
    message: str,
) -> None:
    # A pool that fails to send a task can keep the interpreter from exiting.
    monkeypatch.delattr("vassi.optimization.comparison.limited_process_pool")
    with pytest.raises(error, match=message):
        _ = compare(dataset=no_dataset)


def test_workers_do_not_take_the_dataset_itself(tmp_path: Path) -> None:
    folder = tmp_path / "comparison"
    with pytest.raises(
        TypeError, match="dataset is an annotated dataset, which cannot"
    ):
        _ = compare_weights(
            dataset=tiny_dataset_factory(), n_jobs=2, storage_path=folder
        )
    assert not folder.exists()


def test_a_wrong_grouping_is_refused_before_the_dataset_is_loaded() -> None:
    grouping: object = {(0, 0): "first"}
    assert not isinstance(grouping, grouping_scope.Actor)
    with pytest.raises(TypeError, match="group_by must be a grouping_scope"):
        _ = compare_settings(
            {"present": params_with_weight(0.5)},
            no_dataset,
            tiny_factory,
            StubClassifier,
            seeds=[0],
            k=2,
            sampling_function_factory=SeededSamplerFactory(),
            scoring_function=macro_f1_all_levels,
            group_by=grouping,  # pyright: ignore[reportArgumentType]
        )
