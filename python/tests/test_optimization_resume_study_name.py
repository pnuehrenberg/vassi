"""Which study a resuming run attaches to when the caller named none."""

from __future__ import annotations

from pathlib import Path

import optuna
import pytest

from tests._optimization_fixtures import (
    IntParams,
    StubClassifier,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
)
from vassi.optimization.experiment import as_factory
from vassi.optimization.scoring import macro_f1_foreground_all_levels
from vassi.optimization.search import (
    DEFAULT_LOCK,
    _make_storage,  # pyright: ignore[reportPrivateUsage]
    _resolve_resume_target,  # pyright: ignore[reportPrivateUsage]
    run_optuna_hyperparameter_search,
)


def _journal_with(path: Path, names: list[str]) -> None:
    """Create one study per requested name inside a single journal."""
    storage = _make_storage(path, DEFAULT_LOCK)
    for name in names:
        _ = optuna.create_study(study_name=name, storage=storage, direction="maximize")


def _study_names(path: Path) -> list[str]:
    return optuna.get_all_study_names(storage=_make_storage(path, DEFAULT_LOCK))


def test_an_absent_journal_keeps_the_generated_name(tmp_path: Path) -> None:
    """The first run of a search has nothing to resume.

    Reading a journal that is not there must not bring one into being: a
    mistyped ``storage_path`` stays an immediate failure rather than a
    run that writes somewhere unintended.
    """
    path = tmp_path / "study.log"
    resolved = _resolve_resume_target(path, DEFAULT_LOCK, fallback="generated")
    assert resolved == "generated"
    assert not path.exists()


def test_an_empty_journal_keeps_the_generated_name(tmp_path: Path) -> None:
    """Opening a journal creates the file; that alone is not a study."""
    path = tmp_path / "study.log"
    _journal_with(path, [])
    assert path.is_file()
    resolved = _resolve_resume_target(path, DEFAULT_LOCK, fallback="generated")
    assert resolved == "generated"


def test_the_single_study_is_attached_to_whatever_it_is_named(tmp_path: Path) -> None:
    """The name a previous run generated is unguessable, so it is read back."""
    path = tmp_path / "study.log"
    _journal_with(path, ["vassi-opt-0123456789ab"])
    resolved = _resolve_resume_target(path, DEFAULT_LOCK, fallback="generated")
    assert resolved == "vassi-opt-0123456789ab"


def test_several_studies_raise_and_name_them(tmp_path: Path) -> None:
    """Picking one of several would silently abandon the rest."""
    path = tmp_path / "study.log"
    _journal_with(path, ["alpha", "beta"])
    with pytest.raises(ValueError, match="study_name") as excinfo:
        _ = _resolve_resume_target(path, DEFAULT_LOCK, fallback="generated")
    message = str(excinfo.value)
    assert "contains 2 studies: 'alpha', 'beta'" in message
    assert "resume=False to delete the journal" in message


def _search(
    tmp_path: Path, num_trials: int, *, study_name: str | None = None
) -> optuna.Study:
    """A journal-backed search over the tiny fixture, ``resume`` left on."""
    return run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=2,
        storage_path=tmp_path / "study.log",
        study_name=study_name,
    )


def test_resuming_without_a_name_continues_the_same_study(tmp_path: Path) -> None:
    """The default configuration: one journal, no name carried between runs.

    Asserting the trial count alone would pass on a journal holding two
    unrelated three-trial studies, so the study name and the journal's
    whole study list are checked too.
    """
    first = _search(tmp_path, 2)
    second = _search(tmp_path, 3)
    assert second.study_name == first.study_name
    assert len(second.trials) == 3
    assert _study_names(tmp_path / "study.log") == [first.study_name]


def test_an_explicit_name_wins_over_the_one_in_the_journal(tmp_path: Path) -> None:
    """A named run is unaffected: it creates its own study beside the other."""
    path = tmp_path / "study.log"
    _journal_with(path, ["someone-elses-study"])
    study = _search(tmp_path, 1, study_name="explicit")
    assert study.study_name == "explicit"
    assert sorted(_study_names(path)) == ["explicit", "someone-elses-study"]
