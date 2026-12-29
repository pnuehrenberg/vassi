"""What a hyperparameter search reproduces, and what it does not.

``run_optuna_hyperparameter_search`` has three runners, and routes to
them on ``(storage_path, n_jobs, MPI size)`` alone:

* ``size == 1 and n_jobs == 1`` without a ``storage_path`` runs
  ``_run_linear``: an in-memory study whose sampler is seeded from
  ``random_state``.
* ``n_jobs > 1`` reaches ``_run_local_parallel``, which spawns ``n_jobs``
  workers against a journal. Without a ``storage_path`` that journal is
  a file in a temporary directory, not a study held in memory: there is
  no in-memory parallel mode. The journal's contents are copied into
  memory only for the study the call returns.
* ``n_jobs == 1`` with a ``storage_path`` or ``size > 1`` runs
  ``_run_optuna_worker`` inline on each rank, again against a journal.

Three properties differ per route, and this module pins them
separately:

* **Suggested parameters.** Every sampler that proposes is seeded: in a
  new search of a single process from ``random_state`` itself, and
  otherwise from ``random_state``, the ``(rank, worker_idx)`` slot and
  the number of earlier trials. A journal does not store the seed of the
  rank that created the study. A proposal follows from the seed of its
  sampler and the trials the journal
  already holds, so the sequence repeats across runs as far as the
  history repeats: in linear mode, and where one worker alone writes
  the journal. Where two workers write one journal they propose from
  different seeds, and neither run's sequence is pinned here, because
  the race between them decides what each proposal sees.
* **Per-trial fold sampling.** A pure function of ``random_state`` and
  the ``(rank, worker_idx, trial.number)`` slot, in every mode. That
  makes it reproducible for a trial landing on the same slot, which
  linear mode guarantees (the slot is always ``(0, 0)``) and the
  parallel modes do not: which worker picks up trial ``n`` is decided by
  the race to the journal.
* **Objective value.** A pure function of the parameters and the trial
  seed, so it inherits the parameter answer: reproducible wherever the
  parameters are. The evaluation itself is deterministic either way,
  which ``test_optimization_experiment.py`` pins.

The divergence assertions here compare a continuous parameter rather
than the objective. Two samplers of this fixture agree on an objective
value whenever they agree on two booleans, which happens by chance
often enough to make such a test flake; two ``float64`` draws from a
uniform distribution repeat with probability on the order of
``2**-53``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, final

import optuna
import pytest
from optuna.distributions import FloatDistribution
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileSymlinkLock

from tests._optimization_fixtures import (
    ContinuousParams,
    RankOfTwo,
    SeededSamplerFactory,
    SeedRecordingCollector,
    StubClassifier,
    recorded_trial_seeds,
    repeat_trial,
    tiny_dataset_factory,
    tiny_factory,
)
from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.optimization.distributed import (
    per_trial_seed,
    per_worker_sampler_seed,
    to_int_seed,
)
from vassi.optimization.scoring import macro_f1_foreground_all_levels
from vassi.optimization.search import load_study, run_optuna_hyperparameter_search

SEARCH_SEED: Final[int] = 12345
"""The ``random_state`` every search in this module runs under."""

_LINEAR_TRIALS: Final[int] = 4
"""Trials per run. Every one is a startup trial, drawn at random."""

# == running the searches ==


def _run_search(
    *,
    num_trials: int = _LINEAR_TRIALS,
    n_jobs: int = 1,
    storage_path: Path | None = None,
    study_name: str | None = None,
) -> optuna.Study:
    """One search over the tiny fixture, instrumented to report its seeds.

    ``SeededSamplerFactory`` is the sampler that respects the per-fold
    seed it is handed, so the whole evaluation is a pure function of the
    parameters and the trial seed. ``SeedRecordingCollector`` puts each
    trial's seed on the trial itself, which is what carries it back
    across a spawned worker and a journal.
    """
    return run_optuna_hyperparameter_search(
        ContinuousParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=2,
        sampling_function_factory=SeededSamplerFactory(),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=SEARCH_SEED,
        n_jobs=n_jobs,
        storage_path=storage_path,
        study_name=study_name,
        metrics_collector=SeedRecordingCollector(),
    )


def _parameters(study: optuna.Study) -> list[dict[str, object]]:
    """Every trial's full parameter set, in trial order."""
    return [dict(trial.params) for trial in study.trials]


def _values(study: optuna.Study) -> list[float | None]:
    """Every trial's objective value, in trial order."""
    return [trial.value for trial in study.trials]


@pytest.fixture(scope="module")
def linear_pair() -> tuple[optuna.Study, optuna.Study]:
    """Two in-memory sequential runs at the same ``random_state``."""
    return _run_search(), _run_search()


@pytest.fixture(scope="module")
def journal_sequential_pair(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[optuna.Study, optuna.Study]:
    """Two runs of one process that writes a journal, at the same ``random_state``."""
    directory = tmp_path_factory.mktemp("journal-sequential")
    return (
        _run_search(storage_path=directory / "first.log"),
        _run_search(storage_path=directory / "second.log"),
    )


@pytest.fixture(scope="module")
def journal_parallel_pair(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[optuna.Study, optuna.Study]:
    """Two two-worker journal-backed runs at the same ``random_state``."""
    directory = tmp_path_factory.mktemp("journal-parallel")
    return (
        _run_search(n_jobs=2, storage_path=directory / "first.log"),
        _run_search(n_jobs=2, storage_path=directory / "second.log"),
    )


# == the routes ==


@final
@dataclass(frozen=True)
class _RunnerCall:
    """One runner invocation, reduced to what decides the route."""

    runner: str
    storage_path: Path | None
    journal_present: bool


def _record_routes(patch: pytest.MonkeyPatch) -> list[_RunnerCall]:
    """Replace the three runners with spies; return the list they fill.

    The spies run no trials, so a search that reaches one returns an
    empty study. Everything around the runner (journal creation, the
    broadcast, the final load) still runs, which is what makes the
    recorded ``storage_path`` the one a worker would have opened.
    """
    calls: list[_RunnerCall] = []

    def record(runner: str, kwargs: dict[str, object]) -> None:
        path = kwargs.get("storage_path")
        assert path is None or isinstance(path, Path)
        calls.append(
            _RunnerCall(
                runner=runner,
                storage_path=path,
                journal_present=path is not None and path.is_file(),
            )
        )

    def spy_linear(**kwargs: object) -> optuna.Study:
        record("linear", kwargs)
        return optuna.create_study(direction="maximize")

    def spy_local_parallel(**kwargs: object) -> None:
        record("local_parallel", kwargs)

    def spy_worker(**kwargs: object) -> None:
        record("worker", kwargs)

    patch.setattr("vassi.optimization.search._run_linear", spy_linear)
    patch.setattr("vassi.optimization.search._run_local_parallel", spy_local_parallel)
    patch.setattr("vassi.optimization.search._run_optuna_worker", spy_worker)
    return calls


def test_one_process_and_one_job_runs_in_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The only route with no journal behind it."""
    calls = _record_routes(monkeypatch)
    _ = _run_search(n_jobs=1)
    assert [call.runner for call in calls] == ["linear"]
    assert calls[0].storage_path is None


def test_a_parallel_run_without_a_storage_path_is_journal_backed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """There is no in-memory parallel mode; the journal moves to a temp file.

    The workers are handed a path under the ``optuna_study_`` temporary
    directory, and the journal exists at that path by the time they are
    handed it. The study the call returns is in memory only because the
    journal is copied into an ``InMemoryStorage`` before the temporary
    directory is torn down.
    """
    calls = _record_routes(monkeypatch)
    _ = _run_search(n_jobs=2)
    assert [call.runner for call in calls] == ["local_parallel"]
    path = calls[0].storage_path
    assert path is not None
    assert path.parents[1].name.startswith("optuna_study_")
    assert calls[0].journal_present


def test_a_parallel_run_uses_the_storage_path_it_was_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A caller-supplied journal is passed through untouched."""
    calls = _record_routes(monkeypatch)
    storage_path = tmp_path / "study.log"
    _ = _run_search(n_jobs=2, storage_path=storage_path)
    assert [call.runner for call in calls] == ["local_parallel"]
    assert calls[0].storage_path == storage_path
    assert calls[0].journal_present


@pytest.mark.parametrize("ranks", [1, 2])
def test_a_rank_with_one_job_runs_the_worker_inline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ranks: int
) -> None:
    """A journal routes to the worker, and one job does not open a process pool."""
    monkeypatch.setattr(
        "vassi.optimization.search.Environment", lambda: RankOfTwo(size=ranks)
    )
    calls = _record_routes(monkeypatch)
    _ = _run_search(n_jobs=1, storage_path=tmp_path / "study.log")
    assert [call.runner for call in calls] == ["worker"]
    assert calls[0].journal_present


# == the sampler the journal does not carry, and the one the worker builds ==


def _suggestion_stream(study: optuna.Study, draws: int = 6) -> tuple[float, ...]:
    """Ask ``study`` for successive values of one continuous parameter."""
    return tuple(
        float(study.ask({"x": FloatDistribution(0.0, 1.0)}).params["x"])
        for _ in range(draws)
    )


def test_reopening_a_journal_takes_its_sampler_from_the_slot(tmp_path: Path) -> None:
    """A journal records trials, never the sampler that proposed them.

    That characterizes optuna's storage layer rather than anything vassi
    does, and it is why the seed has to be applied where the study is
    opened: a reopened study carries whatever sampler its own
    construction gave it, an entropy-seeded default when the argument is
    left out. Reopening the way ``_run_optuna_worker`` does hands it the
    slot's sampler, and the slot is the whole input, so a second slot
    reading the same journal draws elsewhere.

    Each comparison is over six ``float64`` draws, which two samplers
    that do not share a seed repeat with probability on the order of
    ``2**-53``.
    """
    storage_path = tmp_path / "study.log"

    def journal() -> JournalStorage:
        """A fresh handle on the journal, as every worker opens its own."""
        lock = JournalFileSymlinkLock(str(storage_path))
        return JournalStorage(JournalFileBackend(str(storage_path), lock_obj=lock))

    def reopen(sampler: TPESampler | None) -> optuna.Study:
        """Create or reattach the study, as rank 0 and a worker each do."""
        return optuna.create_study(
            study_name="reopened",
            storage=journal(),
            sampler=sampler,
            direction="maximize",
            load_if_exists=True,
        )

    def slot(rank: int, worker_idx: int) -> TPESampler:
        """The sampler a worker on that slot builds for itself."""
        return TPESampler(seed=per_worker_sampler_seed(SEARCH_SEED, rank, worker_idx))

    _ = reopen(None)
    assert _suggestion_stream(reopen(slot(0, 0))) == _suggestion_stream(
        reopen(slot(0, 0))
    )
    assert _suggestion_stream(reopen(slot(0, 0))) != _suggestion_stream(
        reopen(slot(0, 1))
    )
    assert _suggestion_stream(reopen(None)) != _suggestion_stream(reopen(None))


# == in-memory, sequential ==


def test_the_linear_run_suggests_the_same_parameters(
    linear_pair: tuple[optuna.Study, optuna.Study],
) -> None:
    """One seeded sampler proposes every trial, so the sequence repeats."""
    first, second = linear_pair
    assert _parameters(first) == _parameters(second)


def test_the_linear_run_seeds_every_trial_from_its_number(
    linear_pair: tuple[optuna.Study, optuna.Study],
) -> None:
    """Rank and worker are fixed at zero, so the slot is the trial number.

    Asserts the whole mapping rather than its reproducibility: the seed
    is a pure function of ``random_state`` and the slot, which is a
    stronger statement than two runs happening to agree.
    """
    first, _ = linear_pair
    expected = {
        number: per_trial_seed(SEARCH_SEED, 0, 0, number)
        for number in range(_LINEAR_TRIALS)
    }
    assert recorded_trial_seeds(first) == expected


def test_the_linear_run_ends_on_the_same_best_trial(
    linear_pair: tuple[optuna.Study, optuna.Study],
) -> None:
    """Same parameters and same seeds leave the search in the same place."""
    first, second = linear_pair
    assert _values(first) == _values(second)
    assert first.best_trial.number == second.best_trial.number
    assert first.best_value == second.best_value
    assert first.best_params == second.best_params


# == journal, sequential ==


def test_the_sequential_worker_seeds_every_trial_from_its_number(
    journal_sequential_pair: tuple[optuna.Study, optuna.Study],
) -> None:
    """The slot of one worker on one rank is again the trial number."""
    first, _ = journal_sequential_pair
    expected = {
        number: per_trial_seed(SEARCH_SEED, 0, 0, number)
        for number in range(_LINEAR_TRIALS)
    }
    assert recorded_trial_seeds(first) == expected


def test_the_sequential_worker_suggests_the_same_parameters(
    journal_sequential_pair: tuple[optuna.Study, optuna.Study],
) -> None:
    """One seeded sampler proposes every trial, so the sequence repeats.

    The sampler has the seed of the run. One worker writes the whole journal,
    and each proposal observes the same history in both runs.
    """
    first, second = journal_sequential_pair
    assert _parameters(first) == _parameters(second)


def test_a_journal_does_not_change_the_trials_of_a_single_process(
    tmp_path: Path,
) -> None:
    """The first ten trials are drawn at random, and the others use their results."""
    in_memory = _run_search(num_trials=14)
    stored = _run_search(num_trials=14, storage_path=tmp_path / "study.log")
    assert _parameters(stored) == _parameters(in_memory)
    assert _values(stored) == _values(in_memory)
    assert recorded_trial_seeds(stored) == recorded_trial_seeds(in_memory)


def test_the_sequential_worker_derives_the_same_seeds(
    journal_sequential_pair: tuple[optuna.Study, optuna.Study],
) -> None:
    """The seed column repeats whatever the sampler proposed.

    It is derived from the run seed and the slot alone, so it would
    repeat across two runs that disagreed on every parameter: the
    trial's fold split is decided by the slot it lands on, not by what
    the sampler proposed for it.
    """
    first, second = journal_sequential_pair
    assert recorded_trial_seeds(first) == recorded_trial_seeds(second)


# == journal, parallel ==


def _slot_of_each_trial(
    study: optuna.Study, *, ranks: int, workers: int
) -> dict[int, tuple[int, int]]:
    """Recover the ``(rank, worker_idx)`` each trial's seed came from.

    A trial's seed is matched against the slots of its own trial number,
    never against another trial's, so a seed that is derivable but from
    the wrong number fails rather than being attributed to some slot.

    Raises:
        AssertionError: If a trial's seed matches no slot, which means it
            was not derived from ``random_state`` and that trial number.
    """
    slots: dict[int, tuple[int, int]] = {}
    for number, seed in recorded_trial_seeds(study).items():
        candidates = {
            per_trial_seed(SEARCH_SEED, rank, worker, number): (rank, worker)
            for rank in range(ranks)
            for worker in range(workers)
        }
        assert seed in candidates, f"trial {number} ran under an unrelated seed {seed}"
        slots[number] = candidates[seed]
    return slots


def _weights_by_slot(
    study: optuna.Study, *, ranks: int, workers: int
) -> dict[tuple[int, int], list[float]]:
    """Group the continuous dimension of every trial by the slot that ran it.

    Returns:
        The weights each ``(rank, worker_idx)`` slot proposed, sorted,
        because the order the journal recorded them in is a race and
        carries no claim.
    """
    slots = _slot_of_each_trial(study, ranks=ranks, workers=workers)
    grouped: dict[tuple[int, int], list[float]] = {}
    for trial in study.trials:
        weight = float(trial.params["weight"])
        grouped.setdefault(slots[trial.number], []).append(weight)
    return {slot: sorted(values) for slot, values in grouped.items()}


def test_the_parallel_workers_seed_every_trial_from_their_own_slot(
    journal_parallel_pair: tuple[optuna.Study, optuna.Study],
) -> None:
    """Each seed is derivable from ``random_state``, a slot and the number.

    The grid has two slots, so a seed drawn from anywhere else would land
    in it with probability ``2 / 2**32``. Which of the two slots a given
    trial number lands on is decided by the race to the journal and is
    not asserted; that the two workers split the four trials evenly is,
    because each is told how many to run.
    """
    first, _ = journal_parallel_pair
    slots = _slot_of_each_trial(first, ranks=1, workers=2)
    assert sorted(slots) == list(range(_LINEAR_TRIALS))
    assert sorted(slots.values()) == [(0, 0), (0, 0), (0, 1), (0, 1)]


def test_the_parallel_workers_suggest_different_parameters(
    journal_parallel_pair: tuple[optuna.Study, optuna.Study],
) -> None:
    """Two workers of one run propose from two different seeds.

    Each trial is attributed to the worker that ran it by the seed the
    trial recorded, and the two workers' points are compared as sets, so
    the comparison survives the workers finishing in either order. Two
    workers seeded alike would propose the same two points and cover
    half the space they were given; ``float64`` draws from two seeds
    agree by chance with probability on the order of ``2**-53``.

    What two *runs* propose is deliberately not asserted: each worker's
    proposals follow from its seed and the trials the journal held when
    it asked, and the race between the workers decides the latter.
    """
    first, _ = journal_parallel_pair
    by_slot = _weights_by_slot(first, ranks=1, workers=2)
    assert sorted(by_slot) == [(0, 0), (0, 1)]
    assert by_slot[(0, 0)] != by_slot[(0, 1)]


# == the seed the whole grid is derived from ==


def test_the_search_seed_is_the_normalized_random_state() -> None:
    """``random_state`` reaches every worker through ``to_int_seed``.

    The expectations above derive their slots from ``SEARCH_SEED``
    directly, which is only correct because an int in range normalizes
    to itself. Stated here so a change to that normalization fails once,
    here, rather than in every row at once.
    """
    assert to_int_seed(SEARCH_SEED) == SEARCH_SEED


# == the recorded seed of a trial ==


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_an_experiment_with_the_recorded_seed_repeats_a_trial(n_jobs: int) -> None:
    study = _run_search(n_jobs=n_jobs)
    recorded = {t.number: t.user_attrs["random_state"] for t in study.trials}
    assert recorded == recorded_trial_seeds(study)
    for trial in study.trials:
        repeated = repeat_trial(trial, ContinuousParams, macro_f1_foreground_all_levels)
        assert repeated.score == trial.value


def test_a_failed_trial_has_its_seed_too(tmp_path: Path) -> None:
    def failing_scorer(result: AnnotatedPredictedDataset) -> float:
        raise RuntimeError(result.num_samples)

    path = tmp_path / "study.log"
    with pytest.raises(RuntimeError):
        _ = run_optuna_hyperparameter_search(
            ContinuousParams,
            tiny_dataset_factory,
            tiny_factory,
            StubClassifier,
            num_trials=2,
            k=2,
            sampling_function_factory=SeededSamplerFactory(),
            scoring_function=failing_scorer,
            random_state=SEARCH_SEED,
            storage_path=path,
        )
    (trial,) = load_study(path).trials
    assert trial.user_attrs["random_state"] == per_trial_seed(SEARCH_SEED, 0, 0, 0)
