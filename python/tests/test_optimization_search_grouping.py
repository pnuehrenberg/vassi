"""``group_by`` of a search: the folds of its trials, and the record in the study."""

from __future__ import annotations

from collections.abc import Hashable
from pathlib import Path

import numpy as np
import optuna
import pytest
import yaml

from tests._optimization_fixtures import (
    ANIMALS,
    PLAIN_PARAMS,
    FoldRecordingSampler,
    IntParams,
    RankOfTwo,
    SeededSamplerFactory,
    SeedRecordingCollector,
    StubClassifier,
    by_animal,
    recorded_trial_seeds,
    seeded_sample,
    tiny_dataset_factory,
    tiny_factory,
    tiny_kernel_extractor,
    train_actors,
)
from vassi.containers.scoping import grouping_scope, selection_scope
from vassi.optimization._records import (
    GroupingScope,
    StudyRecord,
    grouping_identity,
    grouping_record,
    pin_records,
)
from vassi.optimization.distributed import per_trial_seed
from vassi.optimization.experiment import KFoldExperiment, SamplingFn, SamplingFnFactory
from vassi.optimization.helpers import without_postprocessing
from vassi.optimization.metrics import LEVELS, MetricsCollector, MetricsSpec
from vassi.optimization.pipeline import ParamsPipeline
from vassi.optimization.scoring import macro_f1_foreground_all_levels
from vassi.optimization.search import (
    load_metrics,
    load_study,
    run_optuna_hyperparameter_search,
    summarize_study,
)

_K = 2


def _search(
    group_by: GroupingScope | None,
    *,
    num_trials: int = 2,
    n_jobs: int = 2,
    sampling: SamplingFnFactory | None = None,
    collector: MetricsCollector | None = None,
    storage_path: Path | None = None,
    resume: bool = True,
) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=_K,
        sampling_function_factory=sampling or SeededSamplerFactory(),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=n_jobs,
        storage_path=storage_path,
        resume=resume,
        metrics_collector=collector,
        group_by=group_by,
    )


# The folds of the trials


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_every_fold_of_every_trial_keeps_the_blocks_together(
    tmp_path: Path, n_jobs: int
) -> None:
    sampler = FoldRecordingSampler(tmp_path)
    study = _search(
        by_animal(),
        num_trials=4,
        n_jobs=n_jobs,
        sampling=sampler,
        collector=SeedRecordingCollector(),
    )
    folds = sampler.recorded()
    assert len(folds) == 4 * _K
    for fold in folds:
        trained = {ANIMALS[int(group), int(actor)] for group, actor in fold}
        assert len(fold) == 2 * len(trained), "an animal is on both sides"
    seeds = recorded_trial_seeds(study).values()
    assert folds == train_actors(seeds, k=_K, group_by=by_animal())
    assert folds != train_actors(seeds, k=_K, group_by=None)


def test_a_trial_has_the_folds_of_an_experiment_with_its_seed(tmp_path: Path) -> None:
    searched, ran = tmp_path / "search", tmp_path / "experiment"
    searched.mkdir()
    ran.mkdir()
    _ = _search(
        by_animal(),
        num_trials=1,
        n_jobs=1,
        sampling=FoldRecordingSampler(searched),
    )
    _ = KFoldExperiment(
        params=PLAIN_PARAMS,
        dataset=tiny_dataset_factory(),
        extractor_factory=tiny_factory,
        classifier_cls=StubClassifier,
        k=_K,
        sampling_function_factory=FoldRecordingSampler(ran),
        scoring_function=macro_f1_foreground_all_levels,
        group_by=by_animal(),
        random_state=per_trial_seed(0, 0, 0, 0),
    ).run()
    expected = FoldRecordingSampler(ran).recorded()
    assert FoldRecordingSampler(searched).recorded() == expected


def test_per_fold_metrics_score_the_grouped_folds() -> None:
    study = _search(
        by_animal(), num_trials=1, n_jobs=1, collector=MetricsSpec(per_fold=True)
    )
    (trial,) = study.trials
    seed = per_trial_seed(0, 0, 0, 0)
    predicted = without_postprocessing(
        tiny_dataset_factory().k_fold_predict(
            _K,
            StubClassifier(),
            tiny_kernel_extractor(),
            seeded_sample,
            group_by=by_animal(),
            balance_sample_weights=trial.params["balance_sample_weights"],
            random_state=seed,
        )
    )
    rows = load_metrics(study).drop_nulls("fold")
    assert len(rows) == _K * len(LEVELS) * 2
    folds = predicted.k_fold(_K, group_by=by_animal(), random_state=seed)
    for index, (_, test) in enumerate(folds):
        held_out = predicted.with_selection(sorted(test.actors, key=repr))
        scored = MetricsSpec()({"raw": held_out})["raw"]
        for level in LEVELS:
            values = rows.filter(fold=index, level=level)
            assert dict(zip(values["target"], values["value"], strict=True)) == {
                "macro_all": scored[level].overall.macro_all,
                "macro_foreground": scored[level].overall.macro_foreground,
            }


# The identity of a grouping


def _renamed_and_reversed() -> grouping_scope.Actor:
    """The blocks of :func:`by_animal`, in another order and by other names."""
    names = {name: ("animal", i) for i, name in enumerate(ANIMALS.values())}
    entries = [(actor, names[name]) for actor, name in ANIMALS.items()]
    return grouping_scope.Actor(dict(reversed(entries)))


_PARTITION: dict[tuple[int, int], Hashable] = {(0, 6): "x", (1, 6): "x", (1, 7): "y"}


@pytest.mark.parametrize(
    ("scope", "same"),
    [
        (by_animal(), _renamed_and_reversed()),
        (
            grouping_scope.Actor(_PARTITION),
            grouping_scope.Actor(
                {
                    selection_scope.SpecificActor(group, actor): block
                    for (group, actor), block in _PARTITION.items()
                }
            ),
        ),
        (
            grouping_scope.Actor({1: "x", 2: "y"}),
            grouping_scope.Actor(
                {np.int64(1): "x", np.int64(2): "y"}  # pyright: ignore[reportArgumentType]
            ),
        ),
        (
            grouping_scope.Group(
                {0: grouping_scope.Actor({1: "x", 2: "y"}), 1: "y", 2: "z"}
            ),
            grouping_scope.Group(
                {2: 2, 1: 1, 0: grouping_scope.Actor({2: 1.0, 1: "x"})}
            ),
        ),
    ],
    ids=["order and names", "SpecificActor", "NumPy ids", "nested"],
)
def test_the_same_partition_has_one_identity(
    scope: GroupingScope, same: GroupingScope
) -> None:
    assert grouping_identity(scope) == grouping_identity(same)


def test_an_actor_key_counts_as_the_id_it_wraps() -> None:
    wrapped = {selection_scope.Actor(1): "x", selection_scope.Actor(2): "y"}
    scope = grouping_scope.Actor(wrapped)  # pyright: ignore[reportArgumentType]
    bare = grouping_scope.Actor({1: "x", 2: "y"})
    assert grouping_identity(scope) == grouping_identity(bare)


def test_different_groupings_have_different_identities() -> None:
    inner = grouping_scope.Actor({5: "x"})
    scopes: list[GroupingScope] = [
        grouping_scope.Actor({1: inner, 2: inner}),
        grouping_scope.Actor({1: inner, 2: grouping_scope.Actor({5: "x"})}),
        grouping_scope.Actor({1: "x", 2: "x", 3: "y"}),
        grouping_scope.Actor({1: "x", 2: "y", 3: "y"}),
        grouping_scope.Actor({"1": "x", "2": "x", "3": "y"}),
        grouping_scope.Recipient({1: "x", 2: "x", 3: "y"}),
        grouping_scope.Group({1: "x", 2: "x", 3: "y"}),
        grouping_scope.Actor({(1, 2): "x", (2, 1): "y"}),
        grouping_scope.Dyad({(1, 2): "x", (2, 1): "y"}),
        grouping_scope.Group({1: grouping_scope.Actor({2: "x"}), 3: "x"}),
        grouping_scope.Group({1: grouping_scope.Recipient({2: "x"}), 3: "x"}),
        grouping_scope.Group({1: grouping_scope.Actor({2: "x"}), 3: "y"}),
    ]
    identities = [grouping_identity(scope) for scope in scopes]
    assert all(identities.count(identity) == 1 for identity in identities)


# The record in the study


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_the_study_and_its_summary_record_the_grouping(
    tmp_path: Path, n_jobs: int
) -> None:
    study = _search(by_animal(), n_jobs=n_jobs)
    recorded = study.user_attrs["group_by"]
    assert recorded == grouping_identity(by_animal())
    assert (recorded["scope"], recorded["blocks"]) == ("Actor", 3)
    summary_file = tmp_path / "summary.yaml"
    _ = summarize_study(
        study, summary_file=summary_file, trials_file=tmp_path / "trials.csv"
    )
    assert yaml.safe_load(summary_file.read_text())["group_by"] == recorded


def test_a_search_without_a_grouping_records_none() -> None:
    attributes = _search(None, num_trials=1, n_jobs=1).user_attrs
    assert "group_by" in attributes
    assert attributes["group_by"] is None


def test_a_study_resumes_with_the_same_partition(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    _ = _search(by_animal(), storage_path=path)
    study = _search(_renamed_and_reversed(), num_trials=3, storage_path=path)
    assert len(study.trials) == 3


_WHOLE_GROUPS = grouping_scope.Group({0: "x", 1: "y", 2: "z"})


@pytest.mark.parametrize(
    ("first", "second", "described"),
    [
        (
            by_animal(),
            grouping_scope.Actor({**ANIMALS, (0, 0): "third", (0, 1): "first"}),
            (
                r"the grouping Actor with 3 blocks \(sha256 \w{8}\), "
                r"but group_by is Actor with 3 blocks \(sha256 \w{8}\)"
            ),
        ),
        (
            by_animal(),
            _WHOLE_GROUPS,
            r"the grouping Actor with 3 blocks .* but group_by is Group with 3 blocks",
        ),
        (
            by_animal(),
            None,
            r"the grouping Actor with 3 blocks .* but group_by is None\.",
        ),
        (
            None,
            by_animal(),
            "the grouping None, but group_by is Actor with 3 blocks",
        ),
    ],
    ids=["partition", "scope", "grouped to none", "none to grouped"],
)
def test_a_study_with_completed_trials_refuses_another_grouping(
    tmp_path: Path,
    first: GroupingScope | None,
    second: GroupingScope | None,
    described: str,
) -> None:
    path = tmp_path / "study.log"
    recorded = _search(first, storage_path=path).user_attrs
    with pytest.raises(ValueError, match=described):
        _ = _search(second, num_trials=3, storage_path=path)
    study = load_study(path)
    assert len(study.trials) == 2
    assert study.user_attrs == recorded
    assert recorded["group_by"] == grouping_identity(first)


def test_a_study_without_the_entry_was_run_without_a_grouping() -> None:
    study = optuna.create_study(direction="maximize")
    study.add_trial(optuna.trial.create_trial(value=0.0))
    pin_records(study, [grouping_record(None)])
    assert study.user_attrs == {"group_by": None}
    with pytest.raises(ValueError, match="the grouping None"):
        pin_records(study, [grouping_record(by_animal())])


def test_a_wrong_grouping_can_be_corrected_before_a_trial_completes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "study.log"
    incomplete = dict(ANIMALS)
    del incomplete[0, 0]
    with pytest.raises(ValueError, match="actor 0 of group 0"):
        _ = _search(grouping_scope.Actor(incomplete), storage_path=path)
    failed = load_study(path)
    assert failed.trials
    assert failed.user_attrs["group_by"] == grouping_identity(
        grouping_scope.Actor(incomplete)
    )

    study = _search(by_animal(), storage_path=path)
    completed = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    assert len(completed) == 2
    assert study.user_attrs["group_by"] == grouping_identity(by_animal())


def test_a_restart_accepts_another_grouping(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    _ = _search(None, storage_path=path)
    study = _search(by_animal(), storage_path=path, resume=False)
    assert len(study.trials) == 2
    assert study.user_attrs["group_by"] == grouping_identity(by_animal())


def test_a_trial_refuses_a_grouping_that_the_study_does_not_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def record_none(study: optuna.Study, records: list[StudyRecord]) -> None:
        del records
        pin_records(study, [grouping_record(None)])

    monkeypatch.setattr("vassi.optimization.search.pin_records", record_none)
    with pytest.raises(ValueError, match="the grouping None, but group_by is Actor"):
        _ = _search(by_animal(), n_jobs=1)


def test_a_trial_fails_if_a_worker_divides_a_block() -> None:
    # Equal here, because both sets contain the same NaN object. The worker
    # receives a copy per set.
    blocks = {key: frozenset([name, np.nan]) for key, name in ANIMALS.items()}
    with pytest.raises(ValueError, match="with 3 blocks .* is Actor with 6 blocks"):
        _ = _search(grouping_scope.Actor(blocks), n_jobs=2)


def test_a_trial_fails_if_another_job_records_its_grouping_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    studies: list[optuna.Study] = []

    def record(study: optuna.Study, records: list[StudyRecord]) -> None:
        pin_records(study, records)
        studies.append(study)

    def sampling_of_a_slow_trial(params: ParamsPipeline) -> SamplingFn:
        del params
        pin_records(studies[0], [grouping_record(by_animal())])
        return seeded_sample

    monkeypatch.setattr("vassi.optimization.search.pin_records", record)
    with pytest.raises(ValueError, match="grouping Actor .* but group_by is None"):
        _ = _search(None, n_jobs=1, sampling=sampling_of_a_slow_trial)
    (trial,) = studies[0].trials
    assert trial.state is optuna.trial.TrialState.FAIL


# Wrong arguments


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_a_plain_mapping_is_refused(n_jobs: int) -> None:
    with pytest.raises(TypeError) as raised:
        _ = _search(ANIMALS, n_jobs=n_jobs)  # pyright: ignore[reportArgumentType]
    assert str(raised.value) == (
        "group_by must be a grouping_scope Actor, Recipient, Dyad or Group; got dict"
    )


def test_a_plain_mapping_is_refused_on_a_rank_that_does_not_open_the_journal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "vassi.optimization.search.Environment", lambda: RankOfTwo(rank=1)
    )
    with pytest.raises(TypeError, match="group_by must be a grouping_scope"):
        _ = _search(ANIMALS, n_jobs=1)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("group_by", "message"),
    [
        (ANIMALS, "group_by must be a grouping_scope"),
        (grouping_scope.Actor({(0, 0): lambda: None}), "group_by cannot be sent"),
    ],
    ids=["a mapping", "a block that cannot be pickled"],
)
def test_a_wrong_grouping_does_not_cost_the_old_journal(
    tmp_path: Path, group_by: GroupingScope, message: str
) -> None:
    path = tmp_path / "study.log"
    _ = _search(None, storage_path=path)
    finished = path.read_bytes()
    with pytest.raises((TypeError, ValueError), match=message) as raised:
        _ = _search(group_by, storage_path=path, resume=False)
    assert "top level" not in str(raised.value)
    assert path.read_bytes() == finished
