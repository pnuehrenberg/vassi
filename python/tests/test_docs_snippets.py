"""Run the code of the landing page, of "Get started" and of the README."""

from __future__ import annotations

import re
from pathlib import Path
from textwrap import dedent
from typing import cast

import numpy as np
import pytest

from tests._docs_source import DOCS_SOURCE
from tests._paths import REPO
from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import DataStore
from vassi.containers import CategoryConfig, extract_observations
from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
    PredictedDataset,
)
from vassi.containers.protocols import SamplingFn
from vassi.containers.sampling import BaseExtractor
from vassi.review import _server
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory import Schema


def _write_chases(folder: Path) -> None:
    """Write ``tracks.arrow``, ``intervals.arrow`` and ``new_tracks.arrow``.

    There are two cages of two animals, and each cage has a group for each of two days.
    The animals are far from each other, except when one chases the other.
    """
    behavior = np.tile(np.repeat([0, 1], 25), 32)
    animal = np.repeat([0, 1, 0, 1, 2, 3, 2, 3], behavior.size // 8)
    group = np.repeat([0, 1, 2, 3], behavior.size // 4)
    group_dtype = CategoricalDType(["a_day1", "a_day2", "b_day1", "b_day2"])
    keypoints = np.random.default_rng(0).standard_normal((behavior.size, 4, 2))
    keypoints[:, :, 0] += (10 * animal * (behavior == 0))[:, None]
    schema = (
        Schema()
        .column("keypoints", float, (4, 2))
        .column("behavior", CategoricalDType(["background", "chase"]), None)
        .column("animal", int, None)
        .with_identity_key("animal")
        .column("group", group_dtype, None)
        .with_group_key("group")
        .column("timestamp", float, None)
        .with_timestamp_key("timestamp")
        .with_timestep(1)
    )
    store = (
        DataStore(schema)
        .with_column("keypoints", keypoints)
        .with_column("behavior", behavior.astype(np.uint8))
        .with_column("animal", animal)
        .with_column("group", group.astype(np.uint8))
        .with_column("timestamp", np.tile(np.arange(behavior.size / 8), 8))
    )
    store.to_file(folder / "tracks.arrow")
    store.to_file(folder / "new_tracks.arrow")
    tracks = Dataset.from_file(folder / "tracks.arrow", element_type="dyad")
    intervals = extract_observations(tracks, column="behavior")
    intervals.to_file(folder / "intervals.arrow")


def test_landing_snippets_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_chases(tmp_path)
    # The card on the review needs a folder with videos and the built page.
    for folder in ("videos", "static"):
        (tmp_path / folder).mkdir()
    (tmp_path / "static" / "review.js").touch()
    monkeypatch.setattr(_server, "STATIC", tmp_path / "static")
    snippets = sorted((DOCS_SOURCE / "_static" / "snippets").glob("*.py"))
    assert len(snippets) == 6
    names: dict[str, object] = {}
    for path in snippets:
        exec(compile(path.read_text(encoding="utf-8"), path.name, "exec"), names)

    train = cast(AnnotatedDataset, names["train"])
    test = cast(AnnotatedDataset, names["test"])
    assert {animal for _, animal in train.actors}.isdisjoint(
        animal for _, animal in test.actors
    )
    labeled = cast(AnnotatedPredictedDataset, names["labeled"])
    assert labeled.f1_score_timestamps().min() > 0.9
    assert f"{labeled.confusion_timestamps()}\n" in capsys.readouterr().out
    new_labeled = cast(PredictedDataset, names["new_labeled"])
    header_and_rows = (tmp_path / "new_intervals.csv").read_text().splitlines()
    assert len(header_and_rows) == 1 + len(new_labeled.predictions)
    corrected = QuantizedIntervalTable.from_file(tmp_path / "corrected_intervals.arrow")
    assert len(corrected) == len(labeled.predictions)


def _assert_no_shared_group(names: dict[str, object]) -> None:
    train = cast(AnnotatedDataset, names["train"])
    test = cast(AnnotatedDataset, names["test"])
    assert {group for group, _ in train.actors}.isdisjoint(
        group for group, _ in test.actors
    )


def test_the_readme_example_prints_intervals_and_scores(
    capsys: pytest.CaptureFixture[str],
) -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    (example,) = re.findall(r"^```python\n(.*?)^```$", readme, re.MULTILINE | re.DOTALL)
    names: dict[str, object] = {}
    exec(compile(example, "README.md", "exec"), names)

    _assert_no_shared_group(names)
    # as many timestamps of each category, as the comment in the example says
    draw = cast(
        SamplingFn[AnnotatedDataset, BaseExtractor, CategoryConfig],
        names["sampling_fn"],
    )
    train = cast(AnnotatedDataset, names["train"])
    extractor = cast(BaseExtractor, names["extractor"])
    _, labels, _ = draw(train, extractor, random_state=0)
    assert np.bincount(labels).tolist() == [8, 8]
    # the text below it: a table, and a score of 1 for each category
    predicted = cast(AnnotatedPredictedDataset, names["predicted"])
    table = predicted.predictions.select_metadata_columns(
        ["actor", "recipient", "category"]
    )
    assert capsys.readouterr().out == f"{table}\n{np.ones(2)}\n"


def test_getting_started_prints_what_the_page_shows(
    capsys: pytest.CaptureFixture[str],
) -> None:
    page = (DOCS_SOURCE / "getting_started.rst").read_text(encoding="utf-8")

    def blocks(language: str) -> list[str]:
        directive = rf"^\.\. code-block:: {language}\n((?:\n| {{3}}.*\n)+)"
        return [dedent(block) for block in re.findall(directive, page, re.MULTILINE)]

    names: dict[str, object] = {}
    exec(compile("".join(blocks("python")), "getting_started.rst", "exec"), names)
    shown = "\n".join(block.strip("\n") for block in blocks("text"))
    assert capsys.readouterr().out == f"{shown}\n"

    _assert_no_shared_group(names)
    test = cast(AnnotatedDataset, names["test"])
    cleaned = cast(AnnotatedPredictedDataset, names["cleaned"])
    assert cleaned.actors == test.actors
    assert cleaned.y_pred is not None
