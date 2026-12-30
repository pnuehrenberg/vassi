"""The run of the caller's functions on made-up probabilities before the first fit."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
from typing import ClassVar, Self, cast, final, override

import numpy as np
import numpy.typing as npt
import optuna
import pytest

from tests._optimization_fixtures import (
    PLAIN_PARAMS,
    IntParams,
    PerTargetStub,
    SeededSamplerFactory,
    StubClassifier,
    seeded_sample,
    seeded_sample_of_targets,
    tiny_dataset_factory,
    tiny_factory,
)
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.sampling import BaseExtractor, KernelExtractor
from vassi.containers.scoping import grouping_scope
from vassi.doc_fixtures.containers import (
    keypoint_kernel_extractor,
    multi_target_dataset_two_cages,
)
from vassi.optimization import (
    KFoldExperiment,
    MetricsCollector,
    MetricsSpec,
    MetricsTree,
    ParamsPipeline,
    PostprocessingFn,
    SamplingFn,
    SamplingFnFactory,
    ScoringFn,
    Stage,
    StageCallback,
    as_factory,
    default_category_postprocessing,
    macro_f1_all_levels,
    make_scorer,
    run_optuna_hyperparameter_search,
    without_postprocessing,
)
from vassi.optimization._paths import temporary_journal

_K = 2


@final
class Recorder:
    """The parts of a trial for one target. Each call adds its name to ``events``."""

    events: ClassVar[list[str]] = []
    probabilities: ClassVar[list[npt.NDArray[np.float64]]] = []

    @final
    class Model(StubClassifier):
        @override
        def fit(
            self,
            X: npt.NDArray[np.float64],
            y: npt.NDArray[np.int64],
            *,
            sample_weight: npt.NDArray[np.float64] | None = None,
        ) -> Self:
            Recorder.events.append("fit")
            return super().fit(X, y, sample_weight=sample_weight)

    @staticmethod
    def draw(
        dataset: AnnotatedDataset,
        extractor: BaseExtractor,
        /,
        *,
        random_state: int | None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8], CategoryConfig]:
        Recorder.events.append("draw")
        return seeded_sample(dataset, extractor, random_state=random_state)

    @staticmethod
    def postprocess(
        result: AnnotatedPredictedDataset,
        *,
        params: ParamsPipeline,
        on_stage: StageCallback | None = None,
    ) -> AnnotatedPredictedDataset:
        Recorder.events.append("postprocess")
        Recorder.probabilities.append(result.y_proba)
        return without_postprocessing(result, params=params, on_stage=on_stage)

    @staticmethod
    def score(result: AnnotatedPredictedDataset, /) -> float:
        Recorder.events.append("score")
        return macro_f1_all_levels(result)

    @staticmethod
    def collect(
        stages: Mapping[Stage, AnnotatedPredictedDataset],
        /,
        *,
        k: int | None = None,
        random_state: int | None = None,
        categories: list[str] | Mapping[str, Iterable[str]] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
    ) -> MetricsTree[Stage]:
        Recorder.events.append("collect")
        return MetricsSpec.full()(
            stages,
            k=k,
            random_state=random_state,
            categories=categories,
            group_by=group_by,
        )


@pytest.fixture
def recorder() -> type[Recorder]:
    Recorder.events.clear()
    Recorder.probabilities.clear()
    return Recorder


_EVALUATION = ["postprocess", "score", "collect"]
_TRIAL = ["draw", "fit", "draw", "fit", *_EVALUATION]
_TESTED_TRIAL = ["draw", *_EVALUATION, "fit", "draw", "fit", *_EVALUATION]


def _recorded_experiment(random_state: int = 0) -> KFoldExperiment:
    return KFoldExperiment(
        params=PLAIN_PARAMS,
        dataset=tiny_dataset_factory(),
        extractor_factory=tiny_factory,
        classifier_cls=Recorder.Model,
        k=_K,
        sampling_function_factory=as_factory(Recorder.draw),
        scoring_function=Recorder.score,
        postprocessing_function=Recorder.postprocess,
        metrics_collector=Recorder.collect,
        random_state=random_state,
    )


def test_every_run_of_an_experiment_tests_the_functions_before_the_first_fit(
    recorder: type[Recorder],
) -> None:
    experiment = _recorded_experiment()
    _ = experiment.run()
    assert recorder.events == _TESTED_TRIAL
    _ = experiment.run()
    assert recorder.events == _TESTED_TRIAL * 2


def test_a_search_tests_the_functions_in_the_first_trial(
    recorder: type[Recorder],
) -> None:
    _ = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        Recorder.Model,
        num_trials=3,
        k=_K,
        sampling_function_factory=as_factory(Recorder.draw),
        scoring_function=Recorder.score,
        postprocessing_function=Recorder.postprocess,
        metrics_collector=Recorder.collect,
        random_state=0,
    )
    assert recorder.events == [*_TESTED_TRIAL, *_TRIAL, *_TRIAL]


def test_the_made_up_probabilities_are_the_same_in_every_run(
    recorder: type[Recorder],
) -> None:
    np.random.seed(0)
    expected = np.random.random(3)
    np.random.seed(0)
    first = _recorded_experiment(random_state=0).run()
    second = _recorded_experiment(random_state=1).run()
    np.testing.assert_array_equal(np.random.random(3), expected)
    assert first != second
    made_up, _, made_up_again, _ = recorder.probabilities
    assert made_up.shape == (tiny_dataset_factory().num_samples, 2)
    np.testing.assert_allclose(made_up.sum(axis=1), 1.0)
    np.testing.assert_array_equal(made_up, made_up_again)


@final
@dataclass(frozen=True)
class ScorerWithFile:
    """Writes one file per call, in a folder for each process."""

    directory: Path
    __name__: str = "scorer_with_file"

    def __call__(self, result: AnnotatedPredictedDataset, /) -> float:
        folder = self.directory / str(os.getpid())
        folder.mkdir(exist_ok=True)
        _ = (folder / str(len(list(folder.iterdir())))).write_text("")
        return macro_f1_all_levels(result)


def test_every_worker_tests_the_functions_once(tmp_path: Path) -> None:
    calls = tmp_path / "calls"
    calls.mkdir()
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=6,
        k=_K,
        sampling_function_factory=SeededSamplerFactory(),
        scoring_function=ScorerWithFile(calls),
        random_state=0,
        n_jobs=2,
        storage_path=tmp_path / "study.log",
    )
    assert len(study.trials) == 6
    # Two workers with three trials each.
    assert len(list(calls.glob("*/*"))) == 6 + 2


# Errors of the functions


@final
class RecordedStub(PerTargetStub):
    @override
    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.uint8 | np.float32],
        *,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        Recorder.events.append("fit")
        return super().fit(X, y, sample_weight=sample_weight)


def _keypoints(params: ParamsPipeline) -> KernelExtractor:
    del params
    return keypoint_kernel_extractor()


def score_one(result: AnnotatedPredictedDataset, /) -> float:
    return float(result.f1_score_timestamps().mean())


def score_several(result: PredictedMultiTargetDataset, /) -> float:
    return float(np.mean([f1[1] for f1 in result.f1_score_timestamps().values()]))


def score_misspelled(result: PredictedMultiTargetDataset, /) -> float:
    return float(result.f1_score_timestamps()["contcat"].mean())


def score_by_target(result: PredictedMultiTargetDataset, /) -> object:
    return result.f1_score_timestamps()


def score_by_category(result: AnnotatedPredictedDataset, /) -> object:
    return result.f1_score_timestamps()


def score_nothing(result: AnnotatedPredictedDataset, /) -> None:
    del result


def keep_probabilities(
    result: AnnotatedPredictedDataset,
    *,
    params: ParamsPipeline,
    on_stage: StageCallback | None = None,
) -> AnnotatedPredictedDataset:
    del params, on_stage
    return result


def collect_misspelled(
    stages: Mapping[Stage, PredictedMultiTargetDataset],
    /,
    *,
    k: int | None = None,
    random_state: int | None = None,
    categories: list[str] | Mapping[str, Iterable[str]] | None = None,
    group_by: object = None,
) -> MetricsTree[Stage]:
    del k, random_state, categories, group_by
    _ = [result.target("contcat") for result in stages.values()]
    return {}


def collect_numbers(stages: Mapping[Stage, object], /, **folds: object) -> object:
    """One number per stage in place of the scores by level."""
    del folds
    return dict.fromkeys(stages, 0.5)


def collect_nothing(stages: object, /, **folds: object) -> None:
    del stages, folds


@dataclass(frozen=True, kw_only=True)
class Trial:
    """The functions of a trial, for a dataset with one target or with several."""

    several: bool = True
    scoring_function: ScoringFn | Callable[[PredictedMultiTargetDataset], float] = (
        macro_f1_all_levels
    )
    postprocessing_function: (
        PostprocessingFn | Callable[..., PredictedMultiTargetDataset]
    ) = without_postprocessing
    metrics_collector: (
        MetricsCollector
        | Callable[[Mapping[Stage, PredictedMultiTargetDataset]], MetricsTree[Stage]]
        | None
    ) = None
    sampling_function: Callable[..., object] | None = None

    @property
    def sampling_function_factory(self) -> SamplingFnFactory:
        default = seeded_sample_of_targets if self.several else Recorder.draw
        return as_factory(cast(SamplingFn, self.sampling_function or default))

    def run(self) -> None:
        dataset = tiny_dataset_factory()
        _ = KFoldExperiment(
            params=PLAIN_PARAMS,
            dataset=multi_target_dataset_two_cages() if self.several else dataset,
            extractor_factory=_keypoints if self.several else tiny_factory,
            classifier_cls=RecordedStub if self.several else Recorder.Model,
            k=_K,
            sampling_function_factory=self.sampling_function_factory,
            scoring_function=self.scoring_function,
            postprocessing_function=self.postprocessing_function,
            metrics_collector=self.metrics_collector,
            random_state=0,
        ).run()

    def search(self, *, n_jobs: int = 1) -> optuna.Study:
        return run_optuna_hyperparameter_search(
            IntParams,
            multi_target_dataset_two_cages if self.several else tiny_dataset_factory,
            _keypoints if self.several else tiny_factory,
            RecordedStub if self.several else Recorder.Model,
            num_trials=2,
            k=_K,
            sampling_function_factory=self.sampling_function_factory,
            scoring_function=self.scoring_function,
            postprocessing_function=self.postprocessing_function,
            metrics_collector=self.metrics_collector,
            random_state=0,
            n_jobs=n_jobs,
        )


_FAILING = {
    "a scorer for one target on several": (
        Trial(scoring_function=score_one),
        AttributeError,
        "scoring_function 'score_one'",
    ),
    "a scorer for several targets on one": (
        Trial(several=False, scoring_function=score_several),
        AttributeError,
        "scoring_function 'score_several'",
    ),
    "a misspelled target": (
        Trial(scoring_function=score_misspelled),
        KeyError,
        "scoring_function 'score_misspelled'",
    ),
    "one score per target": (
        Trial(scoring_function=cast(ScoringFn, score_by_target)),
        TypeError,
        "scoring_function 'score_by_target'",
    ),
    "one score per category": (
        Trial(several=False, scoring_function=cast(ScoringFn, score_by_category)),
        TypeError,
        "scoring_function 'score_by_category'",
    ),
    "a scorer without a result": (
        Trial(several=False, scoring_function=cast(ScoringFn, score_nothing)),
        TypeError,
        "scoring_function 'score_nothing'",
    ),
    "names to ignore without their target": (
        Trial(
            scoring_function=make_scorer(
                name="without_apart", on=None, foreground_only=False, ignore=["apart"]
            )
        ),
        TypeError,
        "scoring_function 'without_apart'",
    ),
    "the postprocessing for one target on several": (
        Trial(postprocessing_function=default_category_postprocessing),
        TypeError,
        "postprocessing_function 'default_category_postprocessing'",
    ),
    "a postprocessing without labels": (
        Trial(several=False, postprocessing_function=keep_probabilities),
        ValueError,
        "scoring_function 'macro_f1_all_levels'",
    ),
    "a misspelled target in a collector": (
        Trial(metrics_collector=collect_misspelled),
        ValueError,
        "metrics_collector 'collect_misspelled'",
    ),
    "names to ignore in a collector without their target": (
        Trial(metrics_collector=MetricsSpec(ignore=["apart"])),
        TypeError,
        "metrics_collector 'MetricsSpec'",
    ),
    "a collector of numbers without a level": (
        Trial(several=False, metrics_collector=cast(MetricsCollector, collect_numbers)),
        AttributeError,
        "metrics_collector 'collect_numbers'",
    ),
}


def _check_note(error: BaseException, function: str) -> None:
    assert (
        f"raised by {function} in a test run with made-up probabilities, before the"
        " first model was fitted"
    ) in error.__notes__


@pytest.mark.parametrize("run", [Trial.run, Trial.search])
@pytest.mark.parametrize(
    ("trial", "error", "function"), _FAILING.values(), ids=_FAILING.keys()
)
def test_an_error_of_a_function_comes_before_the_first_fit(
    recorder: type[Recorder],
    run: Callable[[Trial], object],
    trial: Trial,
    error: type[Exception],
    function: str,
) -> None:
    with pytest.raises(error) as raised:
        _ = run(trial)
    assert raised.type is error
    _check_note(raised.value, function)
    assert "fit" not in recorder.events


def test_an_error_in_a_worker_names_the_function() -> None:
    with pytest.raises(KeyError, match="contcat") as raised:
        _ = Trial(scoring_function=score_misspelled).search(n_jobs=2)
    _check_note(raised.value, "scoring_function 'score_misspelled'")


def test_a_worker_cannot_write_to_a_temporary_journal_that_is_deleted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A worker that still runs after an error would create the journal again."""
    delete = shutil.rmtree

    def delete_during_a_write(folder: str, **options: object) -> None:
        with pytest.raises(FileNotFoundError):
            _ = journal.open("a")
        cast(Callable[..., None], delete)(folder, **options)

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(shutil, "rmtree", delete_during_a_write)
    with temporary_journal() as journal:
        journal.touch()
    assert not list(tmp_path.iterdir())


def test_an_open_journal_does_not_hide_the_error_of_a_worker() -> None:
    opened: list[TextIOWrapper] = []
    with pytest.raises(KeyError, match="contcat"), temporary_journal() as journal:
        opened.append(journal.open("a"))
        raise KeyError("contcat")
    opened[0].close()


def test_an_error_after_the_folds_does_not_name_a_test_run(
    recorder: type[Recorder],
) -> None:
    def fail_after_the_folds(result: AnnotatedPredictedDataset, /) -> float:
        if "fit" in recorder.events:
            raise RuntimeError("scoring exploded")
        return macro_f1_all_levels(result)

    with pytest.raises(RuntimeError, match="scoring exploded") as raised:
        Trial(several=False, scoring_function=fail_after_the_folds).run()
    assert not hasattr(raised.value, "__notes__")


def test_a_score_of_nan_is_not_an_error(recorder: type[Recorder]) -> None:
    def score_nan(result: AnnotatedPredictedDataset, /) -> float:
        del result
        return float("nan")

    study = Trial(several=False, scoring_function=score_nan).search()
    assert recorder.events.count("fit") == 2 * _K
    assert [trial.state.name for trial in study.trials] == ["FAIL", "FAIL"]


def test_a_collector_can_return_none(recorder: type[Recorder]) -> None:
    collect = cast(MetricsCollector, collect_nothing)
    study = Trial(several=False, metrics_collector=collect).search()
    assert recorder.events.count("fit") == 2 * _K
    assert [trial.state.name for trial in study.trials] == ["COMPLETE"] * 2
    assert all("metrics" not in trial.user_attrs for trial in study.trials)


# Draws that the cross-validation refuses


def _draw_with_sampler(
    dataset: AnnotatedDataset,
    extractor: BaseExtractor,
    /,
    *,
    random_state: int | None,
) -> object:
    """The result of a sampler, in which the draw is the first of two elements."""
    sizes: dict[str | tuple[str, ...], int | float] = {"background": 40, "a": 40}
    return dataset.sampler(random_state=random_state).sample_by_categories(
        sizes, extractor, background="background"
    )


def _draw_with_configs(
    change: Callable[[Mapping[str, CategoryConfig]], object],
) -> Callable[..., object]:
    """A draw for several targets whose configurations go through ``change``."""

    def draw(
        dataset: MultiTargetDataset,
        extractor: BaseExtractor,
        /,
        *,
        random_state: int | None,
    ) -> object:
        features, labels, configs = seeded_sample_of_targets(
            dataset, extractor, random_state=random_state
        )
        return features, labels, change(configs)

    return draw


def _reversed(configs: Mapping[str, CategoryConfig]) -> object:
    return {name: configs[name] for name in reversed([*configs])}


def _one_config(configs: Mapping[str, CategoryConfig]) -> object:
    return configs["contact"]


def _without_a_target(configs: Mapping[str, CategoryConfig]) -> object:
    return {"contact": configs["contact"]}


def _pairs(configs: Mapping[str, CategoryConfig]) -> object:
    return {
        name: (CategoricalDType(config.categories), config.background)
        for name, config in configs.items()
    }


@pytest.mark.parametrize(
    ("several", "draw", "error", "message"),
    [
        (False, _draw_with_sampler, TypeError, "sampling_fn must return a 3-tuple"),
        (True, _draw_with_configs(_reversed), ValueError, "order"),
        (
            True,
            _draw_with_configs(_one_config),
            TypeError,
            "sampling_fn category_config",
        ),
        (True, _draw_with_configs(_without_a_target), ValueError, "in this order, got"),
    ],
)
def test_a_draw_that_does_not_fit_the_dataset_raises_the_error_of_the_draw(
    recorder: type[Recorder],
    several: bool,
    draw: Callable[..., object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message) as raised:
        Trial(several=several, sampling_function=draw).run()
    notes: list[str] = getattr(raised.value, "__notes__", [])
    assert all("test run" not in note for note in notes)
    assert recorder.events == []


def test_a_draw_with_pairs_in_place_of_configurations_has_no_test_run(
    recorder: type[Recorder],
) -> None:
    draw = _draw_with_configs(_pairs)
    Trial(sampling_function=draw, scoring_function=recorder.score).run()
    assert recorder.events == ["fit", "fit", "score"]
