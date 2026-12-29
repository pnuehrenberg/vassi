"""The arguments that a study records, and the refusal of others on resume."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import optuna
import pytest
import yaml

from tests._optimization_fixtures import (
    IntParams,
    SeededSamplerFactory,
    StubClassifier,
    tiny_dataset_factory,
    tiny_factory,
    without_entry,
)
from vassi.optimization import (
    load_study,
    macro_f1_timestamp,
    run_optuna_hyperparameter_search,
    summarize_study,
)


def _search(
    storage_path: Path | None,
    *,
    num_trials: int = 2,
    k: int = 2,
    categories: list[str] | None = None,
    same_folds: bool = False,
    resume: bool = True,
) -> optuna.Study:
    """A search with two workers and a journal, or in one process without a path."""
    return run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=k,
        categories=categories,
        same_folds=same_folds,
        sampling_function_factory=SeededSamplerFactory(),
        scoring_function=macro_f1_timestamp,
        random_state=0,
        n_jobs=1 if storage_path is None else 2,
        storage_path=storage_path,
        resume=resume,
    )


# The number of folds


def test_a_search_in_one_process_records_the_number_of_folds() -> None:
    assert _search(None, num_trials=1, k=3).user_attrs["k"] == 3


def test_a_resumed_study_refuses_another_number_of_folds(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    recorded = _search(path).user_attrs
    assert recorded["k"] == 2
    message = (
        "records the number of folds 2, but k is 3. Trials whose folds are made in "
        "different ways are not comparable. Pass the original k, or start a new study."
    )
    with pytest.raises(ValueError, match=message):
        _ = _search(path, num_trials=4, k=3)
    study = load_study(path)
    assert len(study.trials) == 2
    assert study.user_attrs == recorded
    assert len(_search(path, num_trials=3).trials) == 3


def test_a_wrong_number_of_folds_can_be_corrected_before_a_trial_completes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "study.log"
    with pytest.raises(ValueError, match="k=7"):
        _ = _search(path, k=7)
    assert load_study(path).user_attrs["k"] == 7
    assert _search(path).user_attrs["k"] == 2


def test_a_single_fold_does_not_cost_the_old_journal(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    _ = _search(path)
    finished = path.read_bytes()
    message = "k is 1, but a cross-validation needs at least 2 folds"
    with pytest.raises(ValueError, match=message):
        _ = _search(path, k=1, resume=False)
    assert path.read_bytes() == finished


def test_a_journal_without_the_number_of_folds_is_resumed_with_a_warning(
    tmp_path: Path,
) -> None:
    path = tmp_path / "study.log"
    _ = _search(path)
    without_entry(path, "k")
    message = "does not record the number of folds of its trials.* k is 3"
    with pytest.warns(UserWarning, match=message) as warned:
        study = _search(path, num_trials=3, k=3)
    assert warned[0].filename == _search.__code__.co_filename
    assert len(study.trials) == 3
    assert "k" not in study.user_attrs


# The other arguments


def test_a_study_without_the_entries_was_run_with_the_defaults(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    current = _search(path).user_attrs
    without_entry(path, "categories")
    without_entry(path, "same_folds")
    before = load_study(path).user_attrs
    with pytest.raises(ValueError, match="categories None, but categories is"):
        _ = _search(path, num_trials=3, categories=["a"])
    with pytest.raises(ValueError, match="same_folds False, but same_folds is True"):
        _ = _search(path, num_trials=3, same_folds=True)
    assert load_study(path).user_attrs == before
    study = _search(path, num_trials=3)
    assert len(study.trials) == 3
    assert study.user_attrs == current


def test_numbers_and_names_of_numpy_are_recorded_as_those_of_python(
    tmp_path: Path,
) -> None:
    k = cast(int, cast(object, np.int64(2)))
    names: list[str] = [np.str_("background"), np.str_("a")]
    study = _search(tmp_path / "study.log", k=k, categories=names)
    assert study.user_attrs["k"] == 2
    in_memory = _search(None, k=k, categories=names)
    _ = summarize_study(
        in_memory, summary_file=tmp_path / "a.yaml", trials_file=tmp_path / "a.csv"
    )
    summary = yaml.safe_load((tmp_path / "a.yaml").read_text())
    assert (summary["k"], summary["categories"]) == (2, ["background", "a"])
