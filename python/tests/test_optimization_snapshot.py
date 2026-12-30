"""The copy of the search space next to the journal."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import optuna
import pytest
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from tests._optimization_fixtures import (
    ContinuousParams,
    IntParams,
    StubClassifier,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
    without_entry,
)
from vassi.optimization._records import params_class_record, pin_records
from vassi.optimization.experiment import as_factory
from vassi.optimization.pipeline import ParamsPipeline
from vassi.optimization.scoring import macro_f1_timestamp
from vassi.optimization.search import run_optuna_hyperparameter_search
from vassi.optimization.snapshot import (
    METADATA_NAME,
    SOURCE_NAME,
    snapshot_search_space,
)


def test_writes_both_files(tmp_path: Path) -> None:
    _ = snapshot_search_space(IntParams, tmp_path)
    assert (tmp_path / "search_space_source.py").is_file()
    assert (tmp_path / "search_space_metadata.json").is_file()


def test_source_is_a_verbatim_copy(tmp_path: Path) -> None:
    """Round-trip: the copy must be byte-identical to the module on disk."""
    import inspect

    _ = snapshot_search_space(IntParams, tmp_path)
    original = Path(inspect.getsourcefile(IntParams) or "").read_bytes()
    assert (tmp_path / "search_space_source.py").read_bytes() == original


def test_returns_the_metadata_it_wrote(tmp_path: Path) -> None:
    metadata = snapshot_search_space(IntParams, tmp_path)
    on_disk = json.loads((tmp_path / "search_space_metadata.json").read_text())
    assert metadata == on_disk


def test_metadata_carries_every_provenance_field(tmp_path: Path) -> None:
    metadata = snapshot_search_space(IntParams, tmp_path)
    assert set(metadata) == {
        "params_class",
        "source_path",
        "source_sha256",
        "vassi_version",
        "git_commit",
        "git_commit_source",
        "captured_at",
    }
    assert metadata["params_class"] == (
        f"{IntParams.__module__}.{IntParams.__qualname__}"
    )
    assert isinstance(metadata["source_sha256"], str)
    assert len(metadata["source_sha256"]) == 64


def test_creates_the_directory_if_absent(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "run"
    _ = snapshot_search_space(IntParams, target)
    assert (target / "search_space_source.py").is_file()


def test_an_unresolvable_version_is_recorded_as_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkout without installed metadata must not stop a run."""

    def _unresolvable(distribution_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(importlib.metadata, "version", _unresolvable)
    metadata = snapshot_search_space(IntParams, tmp_path)
    assert metadata["vassi_version"] is None
    assert metadata["source_sha256"]


def test_a_missing_git_binary_is_recorded_as_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SLURM environment with no ``git`` on ``PATH`` must not stop a run."""
    without_git = tmp_path / "empty_path_entry"
    without_git.mkdir()
    monkeypatch.setenv("PATH", str(without_git))
    metadata = snapshot_search_space(IntParams, tmp_path)
    assert metadata["git_commit"] is None
    assert metadata["git_commit_source"] == "git_unavailable"
    assert metadata["source_sha256"]


def test_a_resolved_commit_names_the_repository_it_came_from(tmp_path: Path) -> None:
    """The params module of this suite is tracked, so ``git`` answers for it."""
    if not (Path(__file__).parents[2] / ".git").exists():
        pytest.skip("the tests are not in a git repository")
    metadata = snapshot_search_space(IntParams, tmp_path)
    assert metadata["git_commit_source"] == "repository"
    commit = metadata["git_commit"]
    assert isinstance(commit, str)
    assert len(commit) == 40


_PARAMS_MODULE_SOURCE = """\
from vassi.optimization.pipeline import ParamsPipeline


class OutsideParams(ParamsPipeline):
    @classmethod
    def define(cls, space):
        space.assign("balance_sample_weights", False)
        space.assign("use_sliding_window_features", False)
"""


def _params_class_in(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    source: str = _PARAMS_MODULE_SOURCE,
) -> type[ParamsPipeline]:
    """Import a params subclass whose source file sits in ``directory``.

    ``getsourcefile`` resolves a class through the module it names, so the
    module is registered in ``sys.modules`` for the length of the test.
    """
    module_path = directory / "search_space_module.py"
    _ = module_path.write_text(source)
    spec = importlib.util.spec_from_file_location("search_space_module", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "search_space_module", module)
    spec.loader.exec_module(module)
    params_cls = module.OutsideParams
    assert issubclass(params_cls, ParamsPipeline)
    return params_cls


def _without_a_module(directory: Path, _: pytest.MonkeyPatch) -> type[ParamsPipeline]:
    """A class whose module is not in ``sys.modules``.

    With ``__main__``, ``getsourcefile`` returns the file of the pytest launcher.
    """
    del directory
    return type("Synthetic", (IntParams,), {"__module__": "not_an_importable_module"})


def _from_a_notebook(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> type[ParamsPipeline]:
    """``__main__`` does not have a file in a notebook or an interactive session."""
    del directory
    monkeypatch.setitem(sys.modules, "__main__", ModuleType("__main__"))
    return type("Typed", (IntParams,), {"__module__": "__main__"})


def _from_bytecode(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> type[ParamsPipeline]:
    """A package with only bytecode names a source file that does not exist."""
    params_cls = _params_class_in(directory, monkeypatch)
    (directory / "search_space_module.py").unlink()
    return params_cls


@pytest.mark.parametrize(
    "make_class", [_without_a_module, _from_a_notebook, _from_bytecode]
)
def test_a_class_without_a_source_file_has_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_class: Callable[[Path, pytest.MonkeyPatch], type[ParamsPipeline]],
) -> None:
    """A copy from an earlier run would belong to another class."""
    copies = tmp_path / "copies"
    _ = snapshot_search_space(IntParams, copies)
    params_cls = make_class(tmp_path, monkeypatch)
    metadata = snapshot_search_space(params_cls, copies)
    assert [path.name for path in copies.iterdir()] == [METADATA_NAME]
    assert metadata["params_class"] == f"{params_cls.__module__}.{params_cls.__name__}"
    assert metadata["vassi_version"]
    assert metadata["git_commit_source"] == "no_source_file"
    for entry in ("source_path", "source_sha256", "git_commit"):
        assert metadata[entry] is None


def test_a_source_outside_a_repository_records_the_git_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``git`` exits nonzero where the params module is in no repository."""
    probe = subprocess.run(
        ["git", "-C", tmp_path, "rev-parse", "HEAD"],
        capture_output=True,
        check=False,
    )
    if probe.returncode == 0:
        pytest.skip("the temporary directory is itself inside a repository")
    metadata = snapshot_search_space(_params_class_in(tmp_path, monkeypatch), tmp_path)
    assert metadata["git_commit"] is None
    assert metadata["git_commit_source"] == "git_failed"


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows does not start a script as git"
)
def test_a_git_that_prints_nothing_is_told_from_one_that_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``git`` exiting zero with no commit records an outcome of its own."""
    shim_directory = tmp_path / "shim"
    shim_directory.mkdir()
    shim = shim_directory / "git"
    _ = shim.write_text("#!/bin/sh\nexit 0\n")
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim_directory))
    metadata = snapshot_search_space(IntParams, tmp_path)
    assert metadata["git_commit"] is None
    assert metadata["git_commit_source"] == "empty_output"


def _search(
    tmp_path: Path,
    *,
    params_cls: type[ParamsPipeline] = IntParams,
    journal: str = "study.log",
    num_trials: int = 1,
    capture: bool = True,
    resume: bool = True,
    n_jobs: int = 2,
) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        params_cls,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_timestamp,
        random_state=0,
        n_jobs=n_jobs,
        storage_path=tmp_path / journal,
        study_name="provenance",
        resume=resume,
        capture_search_space=capture,
    )


def test_a_journal_backed_run_snapshots_beside_its_journal(
    tmp_path: Path,
) -> None:
    _ = _search(tmp_path)
    assert (tmp_path / "search_space_source.py").is_file()
    assert (tmp_path / "search_space_metadata.json").is_file()


def test_the_opt_out_writes_nothing(tmp_path: Path) -> None:
    _ = _search(tmp_path, capture=False)
    assert not (tmp_path / "search_space_source.py").exists()
    assert not (tmp_path / "search_space_metadata.json").exists()


def test_an_auto_temped_journal_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No user storage path means no artifact directory to write into.

    The auto-temped journal lives in a directory torn down on return, so
    a snapshot beside it would be destroyed with it.
    """
    calls: list[Path] = []

    def _recorder(
        params_cls: type[ParamsPipeline], directory: Path
    ) -> dict[str, object]:
        del params_cls
        calls.append(directory)
        return {}

    monkeypatch.setattr("vassi.optimization.search.snapshot_search_space", _recorder)
    _ = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=1,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_timestamp,
        random_state=0,
        n_jobs=2,
    )
    assert calls == []


@pytest.mark.parametrize("capture", [True, False])
def test_a_missing_artifact_directory_fails_the_same_either_way(
    tmp_path: Path, capture: bool
) -> None:
    """Capture must not create the directory a mistyped storage path names.

    Creating it would make the same mistyped cluster path fail or not
    depending on a flag about provenance files.
    """
    absent = tmp_path / "absent"
    with pytest.raises(FileNotFoundError):
        _ = _search(absent, capture=capture)
    assert not absent.exists()


def test_a_search_continues_after_a_change_that_keeps_the_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The files describe the latest run that had trials to run."""
    params_cls = _params_class_in(tmp_path, monkeypatch)
    _ = _search(tmp_path, params_cls=params_cls, n_jobs=1)
    changed = f"# A comment.\n{_PARAMS_MODULE_SOURCE}"
    params_cls = _params_class_in(tmp_path, monkeypatch, source=changed)
    copy = tmp_path / SOURCE_NAME
    _ = _search(tmp_path, params_cls=params_cls, n_jobs=1)
    assert copy.read_text() == _PARAMS_MODULE_SOURCE
    study = _search(tmp_path, params_cls=params_cls, n_jobs=1, num_trials=2)
    assert len(study.trials) == 2
    assert copy.read_text() == changed


@pytest.mark.parametrize("resume", [True, False])
def test_the_files_stay_as_they_are_without_capture(
    tmp_path: Path, resume: bool
) -> None:
    _ = _search(tmp_path)
    copy = tmp_path / SOURCE_NAME
    _ = copy.write_text("# another search space\n")
    study = _search(tmp_path, capture=False, resume=resume, num_trials=2)
    assert len(study.trials) == 2
    assert copy.read_text() == "# another search space\n"


def test_a_class_from_a_notebook_can_be_searched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params_cls = _from_a_notebook(tmp_path, monkeypatch)
    for num_trials in (1, 2):
        study = _search(
            tmp_path, params_cls=params_cls, num_trials=num_trials, n_jobs=1
        )
        assert len(study.trials) == num_trials


def test_two_searches_share_a_directory(tmp_path: Path) -> None:
    """The snapshot describes the later one; each journal knows its own class."""
    _ = _search(tmp_path, journal="real.log")
    _ = _search(
        tmp_path, params_cls=ContinuousParams, journal="smoke.log", resume=False
    )
    study = _search(tmp_path, journal="real.log", num_trials=2)
    assert len(study.trials) == 2
    assert study.user_attrs["params_class"] == "IntParams"


@pytest.mark.parametrize("capture", [True, False])
def test_resuming_with_another_class_of_the_same_module_raises(
    tmp_path: Path, capture: bool
) -> None:
    """The file is unchanged, and the space the trials came from is not in use."""
    _ = _search(tmp_path, capture=capture)
    message = "class 'IntParams', but params_cls is 'ContinuousParams'.*comparable"
    with pytest.raises(ValueError, match=message):
        _ = _search(tmp_path, params_cls=ContinuousParams, num_trials=2)


def test_a_journal_without_a_recorded_class_is_resumed(tmp_path: Path) -> None:
    """Its class is unknown, and the running one is not claimed to be it."""
    _ = _search(tmp_path)
    without_entry(tmp_path / "study.log", "params_class")
    message = "does not record the parameter class of its trials"
    with pytest.warns(UserWarning, match=message):
        study = _search(tmp_path, num_trials=2)
    assert len(study.trials) == 2
    assert "params_class" not in study.user_attrs


def test_a_study_without_trials_takes_another_class(tmp_path: Path) -> None:
    """A run that failed before its first trial has not used its class."""
    journal = tmp_path / "study.log"
    study = optuna.create_study(
        study_name="provenance",
        storage=JournalStorage(JournalFileBackend(str(journal))),
        direction="maximize",
    )
    study.set_user_attr("params_class", "IntParams")
    resumed = _search(tmp_path, params_cls=ContinuousParams)
    assert len(resumed.trials) == 1
    assert resumed.user_attrs["params_class"] == "ContinuousParams"


def test_a_completed_trial_fixes_the_class() -> None:
    study = optuna.create_study(direction="maximize")
    pin_records(study, [params_class_record(IntParams)])
    study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL))
    pin_records(study, [params_class_record(ContinuousParams)])
    study.add_trial(optuna.trial.create_trial(value=0.0))
    message = "class 'ContinuousParams', but params_cls is 'IntParams'"
    with pytest.raises(ValueError, match=message):
        pin_records(study, [params_class_record(IntParams)])
