"""How the functions of the package treat a path that the caller passes."""

from __future__ import annotations

import errno
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path

import optuna
import pytest
from optuna.storages.journal import JournalFileOpenLock, JournalFileSymlinkLock

from tests._links import require_links
from tests._optimization_fixtures import (
    IntParams,
    StubClassifier,
    compare_weights,
    open_journal,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
)
from vassi._document import document
from vassi.optimization.experiment import as_factory
from vassi.optimization.scoring import macro_f1_foreground_all_levels
from vassi.optimization.search import (
    LockKind,
    load_study,
    run_optuna_hyperparameter_search,
    summarize_study,
)
from vassi.optimization.snapshot import (
    METADATA_NAME,
    SOURCE_NAME,
    snapshot_search_space,
)

_SUMMARY = "balance_sample_weights: true\nuse_sliding_window_features: false\n"


def _search(storage_path: Path | str, *, resume: bool = True) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=2,
        storage_path=storage_path,
        resume=resume,
    )


def _compare(storage_path: Path | str) -> None:
    _ = compare_weights(storage_path=storage_path)


def _write_journal(path: Path, *names: str) -> None:
    """Write a journal with these studies, using only Optuna."""
    storage = open_journal(path)
    for name in names:
        _ = optuna.create_study(study_name=name, storage=storage)


def _names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def _write_summary(path: Path | str) -> None:
    _ = summarize_study(optuna.create_study(), summary_file=path, trials_file="t")


def _write_trials(path: Path | str) -> None:
    _ = summarize_study(optuna.create_study(), summary_file="s", trials_file=path)


# == a Path and a str ==


def _check_search(path: Path, argument: Path | str) -> None:
    assert len(_search(argument).trials) == 2
    assert path.is_file()
    assert (path.parent / SOURCE_NAME).is_file()


def _check_load_study(path: Path, argument: Path | str) -> None:
    _write_journal(path, "stored")
    assert load_study(argument).study_name == "stored"


def _check_summary_file(path: Path, argument: Path | str) -> None:
    _write_summary(argument)
    assert "trial: null" in path.read_text()


def _check_trials_file(path: Path, argument: Path | str) -> None:
    _write_trials(argument)
    assert path.read_text() == "trial,value,state\n"


def _check_from_summary(path: Path, argument: Path | str) -> None:
    _ = path.write_text(_SUMMARY)
    assert IntParams.from_summary(argument).balance_sample_weights


def _check_snapshot(path: Path, argument: Path | str) -> None:
    _ = snapshot_search_space(IntParams, argument)
    assert _names(path) == [METADATA_NAME, SOURCE_NAME]


def _check_document(path: Path, argument: Path | str) -> None:
    returned = document("feature_config", output=argument)
    assert path.read_text(encoding="utf-8") == returned


@pytest.mark.parametrize("as_argument", [Path, str])
@pytest.mark.parametrize(
    "check",
    [
        _check_search,
        _check_load_study,
        _check_summary_file,
        _check_trials_file,
        _check_from_summary,
        _check_snapshot,
        _check_document,
    ],
)
def test_a_function_takes_a_path_object_and_a_string(
    check: Callable[[Path, Path | str], None],
    as_argument: Callable[[Path], Path | str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "target"
    check(path, as_argument(path))


# == error messages ==


@pytest.mark.parametrize("as_argument", [Path, str])
@pytest.mark.parametrize(
    ("studies", "message"),
    [
        (None, "no journal at '{path}'"),
        ((), "journal '{path}' does not contain a study"),
        (("a", "b"), "journal '{path}' contains 2 studies: 'a', 'b'"),
    ],
)
def test_an_error_shows_the_path_as_text(
    studies: tuple[str, ...] | None,
    message: str,
    as_argument: Callable[[Path], Path | str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    path = Path("runs") / "study.log"
    path.parent.mkdir()
    if studies is not None:
        _write_journal(path, *studies)
    message = re.escape(message.format(path=path))
    with pytest.raises((FileNotFoundError, ValueError), match=message):
        _ = load_study(as_argument(path))


@pytest.mark.parametrize(
    ("argument", "call"),
    [
        ("storage_path", _search),
        ("storage_path", load_study),
        ("storage_path", _compare),
        ("summary_file", _write_summary),
        ("trials_file", _write_trials),
        ("path", IntParams.from_summary),
    ],
)
def test_an_empty_string_is_not_the_current_directory(
    argument: str,
    call: Callable[[str], object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=f"{argument} is an empty string"):
        _ = call("")
    assert not list(tmp_path.iterdir())


# == the files of a journal ==


@pytest.mark.parametrize("lock", ["symlink", "open"])
@pytest.mark.parametrize(
    "name", ["study.log", "./study.log", "study", "a.b.log", "link.log"]
)
def test_a_journal_and_its_lock_have_the_names_that_optuna_gives_them(
    name: str, lock: LockKind, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search can continue a journal while other processes still write to it."""
    is_link = name == "link.log"
    if is_link or lock == "symlink":
        require_links(tmp_path)
    monkeypatch.chdir(tmp_path)
    if is_link:
        Path(name).symlink_to("target.log")
    _write_journal(Path(name), "running")
    study = load_study(name, lock=lock)
    before = _names(tmp_path)
    during_a_write: list[list[str]] = []
    # Optuna calls fsync while it has the lock.
    monkeypatch.setattr(os, "fsync", lambda _: during_a_write.append(_names(tmp_path)))
    study.set_user_attr("key", "value")
    lock_file = f"{name}.lock".removeprefix("./")
    assert during_a_write == [sorted([*before, lock_file])]


@pytest.mark.skipif(sys.platform != "win32", reason="other systems allow the links")
def test_a_user_who_cannot_create_symbolic_links_can_write_a_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "study.log"
    _write_journal(path, "study")

    def refuse(*_: object, **_kwargs: object) -> None:
        raise OSError(errno.EINVAL, "A required privilege is not held by the client")

    monkeypatch.setattr(os, "symlink", refuse)
    load_study(path).set_user_attr("key", "value")
    assert load_study(path).user_attrs == {"key": "value"}


class _Clock:
    """A clock on which 10 s pass between two looks at it."""

    def __init__(self) -> None:
        self.seconds: int = 0

    def monotonic(self) -> int:
        self.seconds += 10
        if self.seconds > 200:
            raise TimeoutError("the lock was not taken over")
        return self.seconds

    def sleep(self, _seconds: float) -> None:
        pass


@pytest.mark.parametrize("lock", ["symlink", "open"])
def test_the_lock_of_a_process_that_crashed_is_taken_over(
    lock: LockKind, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if lock == "symlink":
        require_links(tmp_path)
    monkeypatch.chdir(tmp_path)
    path = Path("runs", "study.log")
    path.parent.mkdir()
    _write_journal(path, "study")
    with monkeypatch.context() as crash:
        for kind in (JournalFileSymlinkLock, JournalFileOpenLock):
            crash.setattr(kind, "release", lambda _: None)
        load_study(path, lock=lock).set_user_attr("before", 1)
    assert _names(path.parent) == ["study.log", "study.log.lock"]
    monkeypatch.setattr("optuna.storages.journal._file.time", _Clock())
    load_study(path, lock=lock).set_user_attr("after", 2)
    assert _names(path.parent) == ["study.log"]
    assert load_study(path).user_attrs == {"before": 1, "after": 2}


def test_a_search_from_zero_deletes_the_journal_and_a_lock_that_was_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_links(tmp_path)
    journal, lock = tmp_path / "study.log", tmp_path / "study.log.lock"
    _write_journal(journal, "old")
    lock.symlink_to(journal)

    def stop(*_args: object, **_kwargs: object) -> None:
        raise InterruptedError(_names(tmp_path))

    monkeypatch.setattr("vassi.optimization.search._initialize_journal_on_disk", stop)
    with pytest.raises(InterruptedError) as raised:
        _ = _search(journal, resume=False)
    assert raised.value.args == ([],)
