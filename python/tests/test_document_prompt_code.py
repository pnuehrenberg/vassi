"""Run the Python blocks of worked prompts, and check claims of their prose.

The blocks of a prompt run in order and in one namespace. Most of them run with the
example files of the documentation, and with the files that other prompts make of them.
"""

from __future__ import annotations

import ast
import inspect
import re
import subprocess
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import chdir
from itertools import combinations
from pathlib import Path
from runpy import run_path
from shutil import copyfile
from textwrap import dedent, indent
from traceback import extract_tb
from typing import Literal, cast, override

import numpy as np
import numpy.typing as npt
import optuna
import polars as pl
import pytest
from example_rats import ANNOTATIONS, RATS, SESSIONS, write_files
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from tests._docs_source import DOCS_SOURCE
from tests._paths import SCRIPTS
from tests._rats_fixtures import (
    ETHOGRAM,
    SCORED_CONFIGS,
    actor_keypoint_extractor,
    check_tracks,
    detected_poses,
    dyad_intervals,
    intervals_of,
    invented_poses,
    partly_scored_rats,
    wide_table,
    write_lines,
    write_partly_scored_rats,
    write_rats,
)
from vassi._document.taskmap import prompt_ids, prompts_dir
from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import DataStore
from vassi.containers import CategoryConfig, extract_observations
from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
    PredictedDataset,
)
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.protocols import (
    Classifier,
    MultiTargetSamplingFn,
    SamplingFn,
    ensure_valid_classifier,
)
from vassi.containers.sampling import (
    BaseExtractor,
    KernelExtractor,
    NeighborExtractor,
)
from vassi.containers.scoping import grouping_scope
from vassi.doc_fixtures.containers import (
    annotated_dataset_three_actors,
    dataset_three_actors,
    dataset_two_cages,
    keypoint_kernel_extractor,
    multi_target_dataset_two_cages,
    predicted_multi_target_dataset_two_cages,
    sparsely_annotated_dataset_two_cages,
)
from vassi.optimization import (
    OneClassifierPerTarget,
    ParamsPipeline,
    PostprocessingChoice,
    SettingsComparison,
    SharedTreesClassifier,
    choose_postprocessing,
    macro_f1_foreground_all_levels,
)
from vassi.postural_features import load_config
from vassi.postural_features.common import distance
from vassi.postural_features.expressions.temporal import Point, Scalar
from vassi.postural_features.kernel import Kernel
from vassi.review import Review, _server
from vassi.review._observations import Observations
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView

type _SamplingFn = SamplingFn[AnnotatedDataset, BaseExtractor, CategoryConfig]
# The features, labels and config that a sampling function returns.
type _Drawn = tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8], CategoryConfig]
type _MultiTargetSamplingFn = MultiTargetSamplingFn[
    MultiTargetDataset, BaseExtractor, CategoryConfig
]

_HEADING_OR_BLOCK = re.compile(
    r"^#+ (?P<heading>[^\n]*)$|^```(?P<language>\w+)\n(?P<code>.*?)^```",
    re.MULTILINE | re.DOTALL,
)
# A value that a prompt leaves open, `annotated = ...` or `food = f([[...]])`.
_LEFT_OPEN = re.compile(r"^(\w+) = [^#\n]*\.\.\..*$", re.MULTILINE)
_N_TIMESTAMPS = 120
_CONFIG = CategoryConfig(ETHOGRAM, background="background")
_DYAD = ["group", "actor", "recipient"]
# The code on the page of the guides: the landmarks, and the function `load_my_pose`.
_LANDMARKS, _LOAD_MY_POSE = (
    dedent(block)
    for block in re.findall(
        r"^\.\. code-block:: python\n\n((?: {3}.*\n|\n)+)",
        (DOCS_SOURCE / "guides.rst").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
)
_A_TO_B = ("session_01", "rat_a", "rat_b")
_B_TO_A = ("session_01", "rat_b", "rat_a")


def _prompt_path(prompt_id: str) -> Path:
    return prompts_dir() / f"{prompt_id}.md"


def _blocks(prompt_id: str, *sections: str, without: Collection[str] = ()) -> list[str]:
    """The Python blocks of a prompt, on the line numbers they have in its file.

    ``sections`` selects the blocks below the headings that start with these texts, and
    ``without`` leaves out those below other headings.
    """
    text = _prompt_path(prompt_id).read_text(encoding="utf-8")
    blocks: list[tuple[str, str]] = []
    heading = ""
    for part in _HEADING_OR_BLOCK.finditer(text):
        if part["heading"] is not None:
            heading = part["heading"]
        elif part["language"] == "python":
            above = "\n" * text.count("\n", 0, part.start("code"))
            blocks.append((heading, above + part["code"]))
    for section in (*sections, *without):
        assert any(h.startswith(section) for h, _ in blocks), (
            f"{prompt_id}: no code below a heading that starts with {section!r}"
        )
    return [
        block
        for heading, block in blocks
        if (not sections or heading.startswith(sections))
        and not heading.startswith(tuple(without))
    ]


def _checked_print(code: str) -> Callable[..., None]:
    """A ``print`` for ``code`` that compares a value with the comment after its call.

    The comment is on the last line of the call or on the next one. It starts with the
    value, or has ``...`` in place of a part of it. Values with several lines are not
    compared.
    """
    lines = [*code.splitlines(), ""]

    def checked_print(*values: object) -> None:
        printed = " ".join(map(str, values))
        positions = inspect.stack(context=0)[1].positions
        assert positions is not None
        line = positions.end_lineno
        assert line is not None
        comment = re.search(r"  # (.*)", lines[line - 1]) or re.match(
            r"# (.*)", lines[line]
        )
        if comment is None or "\n" in printed:
            return
        shortened = re.escape(comment[1]).replace(r"\.\.\.", ".*")
        assert re.match(rf"{re.escape(printed)}(?!\.?\w)", comment[1]) or re.fullmatch(
            shortened, printed
        ), f"line {line} prints {printed}, and its comment is {comment[1]}"

    return checked_print


def _run(
    prompt_id: str,
    namespace: dict[str, object],
    *,
    left_open: Collection[str] = (),
    sections: Sequence[str] = (),
    without: Collection[str] = (),
) -> dict[str, object]:
    """Run the blocks of a prompt, or those of some of its sections.

    ``left_open`` lists the names whose value these blocks leave open and
    ``namespace`` supplies.
    """
    blocks = _blocks(prompt_id, *sections, without=without)
    removed = [name for block in blocks for name in _LEFT_OPEN.findall(block)]
    assert sorted(removed) == sorted(left_open)
    for block in blocks:
        program = _LEFT_OPEN.sub("", block)
        namespace["print"] = _checked_print(program)
        exec(compile(program, _prompt_path(prompt_id), "exec"), namespace)
    return namespace


def _definitions(prompt_id: str, *names: str) -> str:
    """The code that defines functions and values of a prompt, with its imports."""
    statements = [s for block in _blocks(prompt_id) for s in ast.parse(block).body]
    defined = {
        name.id if isinstance(name, ast.Name) else name.name: statement
        for statement in statements
        for name in (
            statement.targets if isinstance(statement, ast.Assign) else [statement]
        )
        if isinstance(name, (ast.Name, ast.FunctionDef))
    }
    chosen = [defined[name] for name in names]
    used = {
        node.id
        for statement in chosen
        for node in ast.walk(statement)
        if isinstance(node, ast.Name)
    }
    imports = [
        statement
        for statement in statements
        if isinstance(statement, (ast.Import, ast.ImportFrom))
        and used & {alias.asname or alias.name for alias in statement.names}
    ]
    return "\n\n".join(ast.unparse(statement) for statement in [*imports, *chosen])


def _functions(prompt_id: str, *names: str) -> dict[str, object]:
    """Functions of a prompt, defined without running the rest of its blocks."""
    namespace: dict[str, object] = {}
    exec(_definitions(prompt_id, *names), namespace)
    return {name: namespace[name] for name in names}


def _prose_code(prompt_id: str, start: str) -> str:
    """The code that starts with ``start`` in the prose of a prompt."""
    text = _prompt_path(prompt_id).read_text(encoding="utf-8")
    (code,) = cast(list[str], re.findall(rf"`({re.escape(start)}[^`]*)`", text))
    return code


def _prose_call(prompt_id: str, start: str, namespace: dict[str, object]) -> object:
    """Evaluate the code that starts with ``start`` in the prose of a prompt."""
    return cast(object, eval(_prose_code(prompt_id, start), namespace))


def _shapes(names: Mapping[str, object], *keys: str) -> dict[str, tuple[int, ...]]:
    return {key: cast(npt.NDArray[np.generic], names[key]).shape for key in keys}


def _counts(codes: object) -> list[int]:
    return np.bincount(cast(npt.NDArray[np.uint8], codes)).tolist()


def _recorded(
    sampling_fn: object, draws: list[tuple[AnnotatedDataset, _Drawn]]
) -> _SamplingFn:
    """A sampling function that adds each dataset and its drawn samples to ``draws``."""

    def record(
        dataset: AnnotatedDataset,
        extractor: BaseExtractor,
        *,
        random_state: int | None = None,
    ) -> _Drawn:
        drawn = cast(_SamplingFn, sampling_fn)(
            dataset, extractor, random_state=random_state
        )
        draws.append((dataset, drawn))
        return drawn

    return record


def _animals(dataset: AnnotatedDataset | MultiTargetDataset) -> set[int | str]:
    return {animal for _, animal in dataset.actors}


def _bounds(table: QuantizedIntervalTable) -> list[tuple[int, int]]:
    return list(zip(table.start.tolist(), table.stop.tolist(), strict=True))


def _rows(table: QuantizedIntervalTable) -> list[tuple[str, int, int]]:
    actors = [RATS[code] for code in table.column("actor")]
    return sorted(
        (actor, *bounds) for actor, bounds in zip(actors, _bounds(table), strict=True)
    )


@pytest.fixture
def rats(tmp_path: Path) -> Dataset:
    """The rats as dyads, with two label columns.

    ``behavior`` labels every timestamp. ``review`` is ``"undefined"`` in the
    second half of each session.
    """
    timestamps = np.arange(_N_TIMESTAMPS)
    behavior = timestamps // 10 % len(ETHOGRAM)
    review = np.where(timestamps < _N_TIMESTAMPS // 2, behavior, len(ETHOGRAM))
    path = tmp_path / "rats.arrow"
    write_rats(
        path,
        _N_TIMESTAMPS,
        {
            "behavior": (CategoricalDType(ETHOGRAM), behavior),
            "review": (CategoricalDType([*ETHOGRAM, "undefined"]), review),
        },
    )
    return Dataset.from_file(path, element_type="dyad")


@pytest.fixture(scope="module")
def arena(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with the example files, and the files that the guides make of them.

    The guides write the tracks, the annotations and the config. The tracks have 1440
    samples of dyads.
    """
    folder = tmp_path_factory.mktemp("arena")
    write_files(folder)
    config = "\n".join(_blocks("feature_config"))
    _ = (folder / "arena_config.py").write_text(config, encoding="utf-8")
    tracks = _script_for("import_external_tracks", "Wide CSV")
    new_recording = {
        'SESSIONS = ["session_01", "session_02"]': _prose_code(
            "training_a_classifier", "SESSIONS = "
        ),
        "rats.arrow": "new_rats.arrow",
    }
    with chdir(folder):
        exec(tracks, {})
        exec(_replaced(tracks, new_recording), {})
        _ = _table_from(*_blocks("import_annotations", "Intervals from a CSV"))
    return folder


def _copy_tracks_and_annotations(arena: Path, folder: Path) -> None:
    for name in ("rats.arrow", "observations.arrow"):
        _ = copyfile(arena / name, folder / name)


@pytest.fixture(scope="module")
def landmarks() -> dict[str, object]:
    """The coordinates that the guides leave open."""
    names: dict[str, object] = {}
    exec(_LANDMARKS, names)
    return {name: names[name] for name in ("corners", "food", "shelter")}


@pytest.fixture(scope="module")
def extracted(arena: Path, landmarks: dict[str, object]) -> dict[str, object]:
    """The names that `extraction_pipeline` defines."""
    with chdir(arena):
        return _run("extraction_pipeline", dict(landmarks), left_open=landmarks)


@pytest.fixture(scope="module")
def trained(arena: Path, extracted: dict[str, object]) -> dict[str, object]:
    """The names that `training_a_classifier` defines."""
    given = {name: extracted[name] for name in ("annotated", "extractor")}
    with chdir(arena):
        return _run("training_a_classifier", given)


@pytest.fixture(scope="module")
def refined(trained: dict[str, object]) -> dict[str, object]:
    """The names that `refining_predictions` defines."""
    given = ["train", "test", "by_animal", "extractor", "model", "cfg", "cv"]
    return _run("refining_predictions", {name: trained[name] for name in given})


@pytest.fixture(scope="module")
def several_targets(
    tmp_path_factory: pytest.TempPathFactory, extracted: dict[str, object]
) -> dict[str, object]:
    """The names that `several_targets` defines. Every rat shows a contact."""
    folder = tmp_path_factory.mktemp("several_targets")
    write_partly_scored_rats(folder, without_contact=[])
    write_rats(folder / "new_rats.arrow", 60)
    given = _functions("training_a_classifier", "by_animal")
    with chdir(folder):
        return _run("several_targets", {**given, "extractor": extracted["extractor"]})


def test_every_prompt_runs() -> None:
    """The blocks of prompt ``x`` run in ``test_x_runs``.

    Those of a guide on a script run in `test_import_scripts.py`.
    """
    not_run = [
        prompt_id
        for prompt_id in prompt_ids()
        if prompt_id not in SCRIPTS and f"test_{prompt_id}_runs" not in globals()
    ]
    assert not_run == []


@pytest.mark.parametrize("prompt_id", prompt_ids())
def test_a_prompt_uses_every_name_that_it_imports(prompt_id: str) -> None:
    nodes = [
        node for block in _blocks(prompt_id) for node in ast.walk(ast.parse(block))
    ]
    imported = {
        alias.asname or alias.name
        for node in nodes
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert imported <= {node.id for node in nodes if isinstance(node, ast.Name)}


def test_a_value_that_a_prompt_leaves_open_has_to_be_named() -> None:
    with pytest.raises(AssertionError, match="corners"):
        _ = _run("running_a_kernel", {"corners": None})


@pytest.mark.parametrize(
    "code",
    [
        "print((60, 151))  # (60, 151), float64",
        "print([1, 2])\n# [1, 2]",
        "print('mean(a, b)')  # mean(...)",
    ],
)
def test_a_comment_can_explain_or_shorten_the_printed_value(code: str) -> None:
    exec(code, {"print": _checked_print(code)})


@pytest.mark.parametrize(
    "code",
    [
        "print(60)  # 600 rows",
        "print(0)  # 0.5",
        "print([1, 2])\n# [1, 3]",
        "print('max(a, b)')  # mean(...)",
        "print(\n    60\n)  # 600 rows",
    ],
)
def test_a_comment_with_another_value_is_an_error(code: str) -> None:
    with pytest.raises(AssertionError, match="^line [13] prints"):
        exec(code, {"print": _checked_print(code)})


def test_an_error_names_the_line_of_the_prompt() -> None:
    with pytest.raises(NameError, match="load_my_session") as error:
        sections = ["1. ", "Numpy arrays"]
        _ = _run("import_external_tracks", {}, sections=sections)
    assert "load_my_session" in str(extract_tb(error.tb)[-1].line)


def test_feature_config_runs(arena: Path) -> None:
    kernel = load_config(arena / "arena_config.py")
    assert kernel.num_features == 151


def test_the_landmarks_fit_the_example_files(
    arena: Path, landmarks: dict[str, object]
) -> None:
    rats = Dataset.from_file(arena / "rats.arrow", element_type="individual")
    tracks = [
        rats.get(session).get(rat).trajectory.column("keypoints")
        for session, rat in rats.actors
    ]
    assert [track.shape for track in tracks] == [(_N_TIMESTAMPS, 9, 2)] * 6
    corners, food, shelter = (
        cast(npt.NDArray[np.float64], landmarks[name]) for name in landmarks
    )
    inside = np.concatenate(
        [*(track.reshape(-1, 2) for track in tracks), food, shelter]
    )
    assert (corners.min(axis=0) < inside).all()
    assert (inside < corners.max(axis=0)).all()


def test_running_a_kernel_runs(
    arena: Path, landmarks: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(arena)
    names = dict(landmarks)
    exec(_LOAD_MY_POSE, names)
    names = _run("running_a_kernel", names, left_open=landmarks)

    kernel = names["kernel"]
    assert isinstance(kernel, Kernel)
    assert kernel.required_sources == ["actor", "recipient"]
    assert kernel.required_static_sources == ["corners", "food", "shelter"]
    features = cast(
        dict[tuple[str, str], npt.NDArray[np.float64]], names["dyad_features"]
    )
    assert list(features) == [(a, b) for a in RATS for b in RATS if a != b]
    assert {values.shape for values in features.values()} == {(120, 151, 1)}
    assert len(cast(list[str], names["names"])) == 151
    np.testing.assert_array_equal(
        cast(npt.NDArray[np.float64], names["sparse"]),
        features["rat_a", "rat_b"][[0, 60, 119]],
    )


def test_extraction_pipeline_runs(extracted: dict[str, object]) -> None:
    assert _shapes(extracted, "X", "y", "Xw", "X_both", "X_rats", "X_around") == {
        "X": (60, 151),
        "y": (60,),
        "Xw": (1440, 302),
        "X_both": (1440, 154),
        "X_rats": (720, 180),
        "X_around": (1440, 232),
    }
    config = extracted["cfg"]
    assert isinstance(config, CategoryConfig)
    assert config.categories == ["background", "approach"]

    both, toward_neighbors = extracted["arena_and_distance"], extracted["rat_extractor"]
    assert isinstance(both, BaseExtractor)
    assert isinstance(toward_neighbors, BaseExtractor)
    names = [name.split("(")[0] for name in both.names()]
    assert names[150].startswith("arena: ")
    assert names[151:] == [
        f"distance: {name}[window=31]" for name in ("min", "mean", "max")
    ]
    names = toward_neighbors.names()
    assert [name.rsplit(": ", 1)[0] for name in names[::81]] == [
        "own",
        "nearest: neighbor 0",
        "nearest: neighbor 1",
    ]
    assert names[18] == "nearest: neighbor 0: distance(<actor.0, recipient.0>)"


def test_the_nearest_neighbor_is_chosen_by_the_named_keypoints(
    extracted: dict[str, object],
) -> None:
    individuals = extracted["individuals"]
    from_snout = extracted["nearest_to_snout"]
    assert isinstance(individuals, Dataset)
    assert isinstance(from_snout, BaseExtractor)
    drawn, _ = individuals.sampler(random_state=0).sample(1.0, from_snout)
    body = Point("keypoints", 9)
    distances = [
        matrix.nearest(1)[0][:, i, 0]
        for matrix in individuals.distance_matrix(body.select([0]), body).values()
        for i in matrix.individuals.values()
    ]
    np.testing.assert_allclose(drawn[:, :9].min(axis=1), np.concatenate(distances))

    ranked_by = extracted["snout_to_body"]
    assert isinstance(ranked_by, Scalar)
    feature = KernelExtractor(
        ranked_by.compile(),
        {"keypoints": "actor"},
        recipient_sources={"keypoints": "recipient"},
    )
    nearest = NeighborExtractor(
        feature, keypoint_key=body.select([0]), keypoint_key_other=body, k=1
    )
    column, _ = individuals.sampler(random_state=0).sample(1.0, nearest)
    np.testing.assert_allclose(column[:, 0], np.concatenate(distances))


def test_whole_groups_stay_on_one_side(extracted: dict[str, object]) -> None:
    individuals = extracted["individuals"]
    assert isinstance(individuals, Dataset)
    by_group = cast(Callable[[Dataset], grouping_scope.Group], extracted["by_group"])
    first_session = individuals.get(SESSIONS[0])
    tracks: dict[int | str, QuantizedTrajectoryView] = {
        rat: first_session.get(rat).trajectory for rat in RATS
    }
    sessions = [f"session_{number}" for number in range(4)]
    dataset = Dataset.from_trajectories(
        {session: tracks for session in sessions},
        element_type="individual",
        group_dtype=CategoricalDType(sessions),
        actor_dtype=CategoricalDType(RATS),
    )

    def groups(side: Dataset) -> set[int | str]:
        return {group for group, _ in side.actors}

    train, test = dataset.split(0.5, group_by=by_group(dataset), random_state=0)
    folds = train.k_fold(2, group_by=by_group(train), random_state=0)
    for first, second in [(train, test), *folds]:
        assert not groups(first) & groups(second)
    assert groups(train) | groups(test) == set(sessions)


def test_which_classifiers_accept_missing_neighbors(
    extracted: dict[str, object],
) -> None:
    complete = cast(npt.NDArray[np.float64], extracted["X_rats"])
    missing = complete.copy()
    missing[::2, -81:] = np.nan
    labels = np.arange(len(complete)) % 2
    for classifier in (
        RandomForestClassifier(n_estimators=2),
        ExtraTreesClassifier(n_estimators=2),
        HistGradientBoostingClassifier(max_iter=2),
        XGBClassifier(n_estimators=2),
    ):
        _ = classifier.fit(missing, labels)
        # trained without NaN, it predicts samples with NaN
        proba = classifier.fit(complete, labels).predict_proba(missing)
        assert np.isfinite(proba).all()
    _ = SharedTreesClassifier(n_estimators=2).fit(
        missing, labels[:, None].astype(np.float32)
    )
    with pytest.raises(ValueError, match="NaN"):
        _ = LogisticRegression().fit(missing, labels)


def test_sampling_runs(extracted: dict[str, object]) -> None:
    dataset, extractor = extracted["dataset"], extracted["extractor"]
    annotated = extracted["annotated"]
    assert isinstance(dataset, Dataset)
    assert isinstance(extractor, BaseExtractor)
    assert isinstance(annotated, AnnotatedDataset)
    names = _run(
        "sampling",
        {"dataset": dataset, "extractor": extractor, "annotated": annotated},
    )

    assert _shapes(names, "X_all", "X_count", "X_one", "X_more", "X_r", "X_s") == {
        "X_all": (1440, 151),
        "X_count": (8, 151),
        "X_one": (1, 151),
        "X_more": (1440, 151),
        "X_r": (480, 151),
        "X_s": (240, 151),
    }
    with pytest.raises(ValueError, match="1.5"):
        _ = dataset.sampler(random_state=0).sample(1.5, extractor)
    codes = annotated.category_config.categories
    approach = cast(npt.NDArray[np.uint64], names["approach_idx"])
    np.testing.assert_array_equal(
        approach, np.flatnonzero(annotated.y == codes.index("approach"))
    )
    assert _shapes(names, "neg_idx", "neg_r0", "labels", "forced") == {
        "neg_idx": (60,),
        "neg_r0": (30,),
        "labels": (8,),
        "forced": (8,),
    }

    balanced = names["cfg"]
    assert isinstance(balanced, CategoryConfig)
    assert balanced.categories == ETHOGRAM
    assert _counts(names["y"]) == [40, 40, 40, 40]

    # a tuple key pools the draw of its categories, and each keeps its label
    pooled = names["cfg_pooled"]
    assert isinstance(pooled, CategoryConfig)
    assert pooled.categories == ["background", "approach", "following"]
    counts = _counts(names["y_pooled"])
    assert counts[0] == counts[1] + counts[2] == 60

    # relabeled intervals give one class
    merged = names["cfg_merged"]
    assert isinstance(merged, CategoryConfig)
    assert merged.categories == ["background", "social"]
    assert _counts(names["y_merged"]) == [60, 60]
    social = names["social"]
    assert isinstance(social, AnnotatedDataset)
    np.testing.assert_array_equal(
        social.y == social.category_config.categories.index("social"),
        np.isin(annotated.y, [codes.index("approach"), codes.index("following")]),
    )

    first, again, second, forced = (
        set(cast(npt.NDArray[np.uint64], names[name]).tolist())
        for name in ("first", "again", "second", "forced")
    )
    assert first == again
    assert not first & second
    assert {0, 1, 2} <= forced


def _alternatives(prompt_id: str) -> list[str]:
    """The sections in the table of a prompt with one row for each kind of file."""
    text = _prompt_path(prompt_id).read_text(encoding="utf-8")
    return re.findall(r'^\| .* \| "(.*)" \|$', text, re.MULTILINE)


def _script_for(prompt_id: str, section: str) -> str:
    """The blocks that a reader with one kind of file puts together."""
    others = [name for name in _alternatives(prompt_id) if name != section]
    return _joined(_blocks(prompt_id, without=others))


def _write_wide_csv(session: str, rats: Sequence[str] = RATS) -> None:
    """Write one column per coordinate, with empty cells and a further column."""
    table = wide_table(session, rats)
    times = pl.Series("time", np.arange(len(table)) / 30)
    table.insert_column(0, times).write_csv(f"{session}.csv")


def _write_nothing(_session: str) -> None:
    """The poses come from a function."""


_TRACK_FILES: dict[str, Callable[[str], None]] = {
    "Wide CSV": _write_wide_csv,
    "Numpy arrays": _write_nothing,
}


def test_import_external_tracks_names_the_sections_for_every_kind_of_file() -> None:
    assert _alternatives("import_external_tracks") == list(_TRACK_FILES)


@pytest.mark.parametrize("section", _TRACK_FILES)
def test_import_external_tracks_runs(
    section: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for session in SESSIONS:
        _TRACK_FILES[section](session)

    def load_my_session(session: str) -> dict[str, npt.NDArray[np.float64]]:
        return {rat: detected_poses(session, rat) for rat in RATS}

    names: dict[str, object] = {"load_my_session": load_my_session}
    exec(_script_for("import_external_tracks", section), names)

    check_tracks("rats.arrow", {(s, r) for s in SESSIONS for r in RATS})
    # both directions of three pairs, two of them with `rat_a`
    dataset = names["dataset"]
    assert isinstance(dataset, Dataset)
    assert dataset.num_samples == len(SESSIONS) * 2 * (118 + 118 + 120)


def test_tracks_of_a_single_rat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_wide_csv("session_01", ["rat_b"])
    edits = {
        'RATS = ["rat_a", "rat_b", "rat_c"]': 'RATS = ["rat_b"]',
        'SESSIONS = ["session_01", "session_02"]': 'SESSIONS = ["session_01"]',
        'element_type="dyad"': _prose_code("import_external_tracks", "element_type="),
    }
    names: dict[str, object] = {}
    exec(_replaced(_script_for("import_external_tracks", "Wide CSV"), edits), names)
    dataset = names["dataset"]
    assert isinstance(dataset, Dataset)
    assert dataset.actors == {("session_01", "rat_b")}
    track = dataset.get("session_01").get("rat_b").trajectory
    np.testing.assert_allclose(
        track.column("keypoints")[:, :8], invented_poses("session_01", "rat_b")[:, :8]
    )


def test_sessions_with_different_rats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_wide_csv("session_01", ["rat_a", "rat_b"])
    _write_wide_csv("session_02", ["rat_b", "rat_c"])
    names: dict[str, object] = {}
    exec(_prose_code("import_external_tracks", "IN_SESSION = "), names)
    script = _script_for("import_external_tracks", "Wide CSV")
    exec(
        _replaced(script, {"for rat in RATS:": "for rat in IN_SESSION[session]:"}),
        names,
    )
    dataset = names["dataset"]
    assert isinstance(dataset, Dataset)
    assert dataset.actors == {
        ("session_01", "rat_a"),
        ("session_01", "rat_b"),
        ("session_02", "rat_b"),
        ("session_02", "rat_c"),
    }


def test_rows_with_missing_keypoints_can_be_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for session in SESSIONS:
        _write_wide_csv(session)
    script = _script_for("import_external_tracks", "Wide CSV")
    exec(_replaced(script, {".any(axis=(1, 2))": ".all(axis=(1, 2))"}), {})
    observed = [
        np.setdiff1d(np.arange(_N_TIMESTAMPS), [0, 1, 50, 51, 52]),
        np.arange(110, _N_TIMESTAMPS),
        np.arange(_N_TIMESTAMPS),
    ]
    np.testing.assert_array_equal(
        DataStore.from_file("rats.arrow").column("timestamp"),
        np.tile(np.concatenate(observed), len(SESSIONS)),
    )


def test_a_track_with_missing_rows_is_filled_at_its_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    names = _run("import_external_tracks", {}, sections=["1. "])
    # another number of keypoints than in the example
    names["KEYPOINTS"] = cast(list[str], names["KEYPOINTS"])[:4]
    # every coordinate is its timestamp, and the rows 2 and 3 are missing
    times = np.array([0.0, 1.0, 4.0, 5.0])
    pose = np.broadcast_to(times[:, None, None], (4, 4, 2)).copy()
    pose[1, 3] = np.nan
    names["np"] = np
    names["tracks"] = [("session_01", rat, times, pose.copy()) for rat in RATS]
    _ = _run(
        "import_external_tracks",
        names,
        sections=[
            "3. ",
            "4. ",
            "5. ",
            "6. ",
        ],
    )
    stored = DataStore.from_file("rats.arrow")
    np.testing.assert_array_equal(stored.column("timestamp"), np.tile(times, len(RATS)))
    np.testing.assert_allclose(stored.column("keypoints")[1, 3], [1.0, 1.0])
    individuals = Dataset.from_file("rats.arrow", element_type="individual")
    track = individuals.get("session_01").get("rat_a").trajectory
    np.testing.assert_array_equal(track.column("timestamp"), np.arange(6))
    np.testing.assert_allclose(track.column("keypoints")[:, 3, 0], np.arange(6.0))


def test_import_annotations_runs(
    rats: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_files(tmp_path)
    names = _run("import_annotations", {"tracked": rats})

    both, partly_scored = names["both"], names["partly_scored"]
    assert isinstance(both, MultiTargetDataset)
    assert isinstance(partly_scored, MultiTargetDataset)
    assert list(both.category_configs) == ["approach", "contact"]
    # an approach and a contact at the same timestamps of one dyad
    assert (both.y == 1).all(axis=1).any()
    in_session_01 = np.arange(rats.num_samples) < rats.num_samples // 2
    assert both.labeled.all()
    assert partly_scored.labeled[:, 0].all()
    np.testing.assert_array_equal(partly_scored.labeled[:, 1], in_session_01)
    assert names["counts"] == {
        "approach": {"none": 1379, "approach": 61},
        "contact": {"none": 705, "contact": 15},
    }
    # `several_targets` attaches the files of the two targets
    loaded: dict[str, object] = {}
    exec(_blocks("several_targets", "1. Dataset and test side")[0], loaded)
    labeled = loaded["labeled"]
    assert isinstance(labeled, MultiTargetDataset)
    np.testing.assert_array_equal(labeled.y, partly_scored.y)

    sparse, partly = names["sparse"], names["partly"]
    assert isinstance(sparse, AnnotatedDataset)
    assert isinstance(partly, AnnotatedDataset)
    assert 0 < sparse.labeled.sum() < sparse.num_samples
    # the excluded half of each session is unlabeled, not background
    n_elements = partly.num_samples // _N_TIMESTAMPS
    in_first_half = np.arange(_N_TIMESTAMPS) < _N_TIMESTAMPS // 2
    np.testing.assert_array_equal(partly.labeled, np.tile(in_first_half, n_elements))

    approach_only = {"approach": both.target("approach").annotations}
    unscored = rats.with_annotations(
        approach_only, category_config=both.category_configs, gaps="unlabeled"
    )
    assert unscored.labeled.any(axis=0).tolist() == [True, False]
    with pytest.raises(ValueError, match="contact"):
        _ = rats.with_annotations(approach_only, category_config=both.category_configs)


def _table_from(*intervals: str) -> QuantizedIntervalTable:
    """The table of a script that reads its intervals with these blocks."""
    before = _blocks("import_annotations", "Ids and categories")
    after = _blocks("import_annotations", "Bounds in seconds", "Table of intervals")
    names: dict[str, object] = {}
    exec(_joined([*before, *intervals, *after]), names)
    observations = names["observations"]
    assert isinstance(observations, QuantizedIntervalTable)
    return observations


def test_intervals_in_seconds_become_timestamps(arena: Path) -> None:
    table = QuantizedIntervalTable.from_file(arena / "observations.arrow")
    assert intervals_of(table) == {
        (start, stop, session, *names)
        for session in SESSIONS
        for start, stop, *names in ANNOTATIONS
    }
    # the guide shows the first rows of the file
    text = _prompt_path("import_annotations").read_text(encoding="utf-8")
    (shown,) = cast(
        list[str], re.findall(r"^```text\n(session,.*?)^```", text, re.M | re.S)
    )
    assert (arena / "scores.csv").read_text(encoding="utf-8").startswith(shown)
    # as in most exports, the times are between two timestamps
    seconds = pl.read_csv(arena / "scores.csv").select("start", "stop").to_numpy()
    assert not np.isclose(30 * seconds, np.round(30 * seconds)).any()


@pytest.mark.usefixtures("rats")
def test_the_guides_on_annotations_write_the_same_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    file = Path("observations.arrow")
    _ = _run("cleaning_annotations", {})
    cleaned = file.read_bytes()
    file.unlink()
    rows = [
        ["session", "actor", "recipient", "behavior", "start", "stop"],
        ["session_01", "rat_a", "rat_b", "approach", "1.01", "1.51"],
        ["session_01", "rat_a", "rat_b", "attack", "1.51", "3.04"],
        ["session_01", "rat_b", "rat_c", "approach", "1.99", "3.52"],
    ]
    write_lines(Path("scores.csv"), rows)
    _ = _table_from(*_blocks("import_annotations", "Intervals from a CSV"))
    assert file.read_bytes() == cleaned


@pytest.mark.usefixtures("rats")
def test_a_stop_just_before_the_next_start_is_exclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    # the times of BORIS, with a point event at the end
    rows = [
        ["session", "actor", "recipient", "behavior", "start", "stop"],
        ["session_01", "rat_a", "rat_b", "approach", "1.01", "1.509"],
        ["session_01", "rat_a", "rat_b", "attack", "1.51", "3.02"],
        ["session_01", "rat_b", "rat_c", "attack", "2.0", "2.0"],
    ]
    write_lines(Path("scores.csv"), rows)
    table = _table_from(*_blocks("import_annotations", "Intervals from a CSV"))
    assert intervals_of(table) == {
        (30, 44, "session_01", "rat_a", "rat_b", "approach"),
        (45, 90, "session_01", "rat_a", "rat_b", "attack"),
        (60, 60, "session_01", "rat_b", "rat_c", "attack"),
    }


@pytest.mark.usefixtures("rats")
def test_bounds_in_timestamps_are_not_divided(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (bounds,) = _blocks("import_annotations", "Bounds in seconds")
    division = "\n".join(bounds.strip("\n").splitlines()[:3])
    code = _prose_code("import_annotations", "starts, stops = ")
    names: dict[str, object] = {
        "np": np,
        "table": pl.DataFrame({"start": [30, 45, 60], "stop": [45, 91, 60]}),
    }
    exec(_replaced(bounds, {division: code}), names)
    np.testing.assert_array_equal(
        cast(npt.NDArray[np.int64], names["starts"]), [30, 45, 60]
    )
    np.testing.assert_array_equal(
        cast(npt.NDArray[np.int64], names["stops"]), [44, 90, 60]
    )


def test_cleaning_annotations_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    names = _run("cleaning_annotations", {})

    resolved, bouts, clean = names["resolved"], names["bouts"], names["clean"]
    assert isinstance(resolved, QuantizedIntervalTable)
    assert isinstance(bouts, QuantizedIntervalTable)
    assert isinstance(clean, QuantizedIntervalTable)
    # rat_b acts at the same time as rat_a and loses no timestamp to it
    assert _rows(resolved) == [
        ("rat_a", 30, 44),
        ("rat_a", 45, 90),
        ("rat_b", 60, 105),
    ]
    assert _rows(bouts) == [("rat_a", 30, 90), ("rat_b", 60, 80)]
    assert _rows(clean) == [
        ("rat_a", 30, 44),
        ("rat_a", 45, 90),
        ("rat_b", 60, 105),
    ]
    assert set(clean.columns) == {"start", "stop", *_DYAD, "category"}

    dataset_path = tmp_path / "rats.arrow"
    write_rats(dataset_path, _N_TIMESTAMPS)
    annotated = Dataset.from_file(dataset_path, element_type="dyad").with_annotations(
        clean, category_config=_CONFIG, gaps="unlabeled"
    )
    assert annotated.num_samples_by_category() == {"approach": 61, "attack": 46}


def test_cleaning_keeps_the_time_of_the_higher_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    names = _run("cleaning_annotations", {})
    on_grid = dyad_intervals(
        [
            (0, 10, *_A_TO_B, "approach"),
            (5, 15, *_A_TO_B, "approach"),
            (12, 30, *_A_TO_B, "attack"),
        ]
    ).with_column("priority", np.array([1, 2, 1], dtype=np.int64))
    names["log"] = on_grid.dequantize(cast(float, names["timestep_seconds"]))
    steps = ["2. ", "3. ", "4. ", "5. "]
    clean = _run("cleaning_annotations", names, sections=steps)["clean"]
    assert isinstance(clean, QuantizedIntervalTable)
    assert _bounds(clean) == [(0, 15), (16, 30)]
    assert [ETHOGRAM[code] for code in clean.column("category")] == [
        "approach",
        "attack",
    ]

    # merged on the category alone, the approach has the priority of its first row
    by_label = on_grid.merge(group_by=_DYAD, condition=["category"])
    assert _bounds(by_label.resolve("priority", group_by=_DYAD)) == [(0, 11), (12, 30)]


def test_refining_predictions_runs(
    trained: dict[str, object], refined: dict[str, object]
) -> None:
    names = refined
    shared = trained.keys() & names.keys() - {"__builtins__", "print"}
    assert "cv" in shared
    assert [name for name in shared if names[name] is not trained[name]] == []
    final, choice = names["final"], names["choice"]
    assert isinstance(final, AnnotatedPredictedDataset)
    assert isinstance(choice, PostprocessingChoice)
    assert names["final_macro_f1"] == final.f1_score_timestamps().mean()
    test = trained["test"]
    assert isinstance(test, AnnotatedDataset)
    assert final.actors == test.actors
    # the first of the options has the settings of the steps before
    cleaned = names["cleaned"]
    assert isinstance(cleaned, AnnotatedPredictedDataset)
    label = cast(Callable[..., AnnotatedPredictedDataset], names["label"])
    np.testing.assert_array_equal(
        label(trained["cv"], window=5, threshold=0.4).y_pred, cleaned.y_pred
    )

    smoothed, sensitive, argmax = (
        names[name] for name in ("smoothed", "sensitive", "argmax")
    )
    assert isinstance(smoothed, AnnotatedPredictedDataset)
    assert isinstance(sensitive, AnnotatedPredictedDataset)
    assert isinstance(argmax, AnnotatedPredictedDataset)
    assert argmax.y_pred is not None
    # a behavior wherever the behaviors together are above 0.3
    np.testing.assert_allclose(smoothed.y_proba.sum(axis=1), 1)
    shown = smoothed.y_proba[:, 0] < 1 - 0.3
    np.testing.assert_array_equal(sensitive.y_pred != 0, shown)
    # more often than without a threshold
    assert shown.sum() > np.count_nonzero(argmax.y_pred)


@pytest.fixture
def reviewed(
    arena: Path,
    trained: dict[str, object],
    refined: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, object]:
    """The names that `reviewing_observations` defines, with its files in the folder."""
    _copy_tracks_and_annotations(arena, tmp_path)
    for name in ("videos", "static"):
        (tmp_path / name).mkdir()
    _ = (tmp_path / "static" / "review.js").write_text("")
    monkeypatch.setattr(_server, "STATIC", tmp_path / "static")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    _reviewed_session().to_file(tmp_path / "session_02_reviewed.arrow")
    given = {
        **{name: trained[name] for name in ("test", "classifier", "sampling_fn")},
        **{name: refined[name] for name in ("extractor", "cleaned", "label", "choice")},
    }
    return _run("reviewing_observations", given)


def _reviewed_session() -> QuantizedIntervalTable:
    """Predictions for the second session after a correction in the interface.

    The attack starts 10 timestamps earlier and overlaps the background before it. The
    approach of `rat_c` stops earlier and is a following. Two approaches of `rat_a`
    toward `rat_c` were missed, and the second one replaces the background toward
    `rat_b`. The attack and the background of `rat_c` are checked.
    """
    predictions = dyad_intervals(
        [
            (0, 39, "session_02", "rat_a", "rat_b", "background"),
            (40, 54, "session_02", "rat_a", "rat_b", "attack"),
            (55, 119, "session_02", "rat_a", "rat_b", "background"),
            (0, 119, "session_02", "rat_a", "rat_c", "background"),
            (0, 119, "session_02", "rat_c", "rat_a", "background"),
            (60, 79, "session_02", "rat_c", "rat_b", "approach"),
        ]
    )
    for name in ("mean_probability", "max_probability"):
        predictions = predictions.with_column(name, np.full(len(predictions), 0.5))
    observations = Observations(predictions)
    observations.add_column("checked", "checkbox")
    edits: list[tuple[int, dict[str, int | str]]] = [
        (1, {"start": 30, "checked": "True"}),
        (5, {"category": "following", "stop": 69}),
        (3, {"category": "approach", "start": 20, "stop": 39}),
        (2, {"category": "approach", "recipient": "rat_c", "start": 60, "stop": 69}),
        (4, {"checked": "True"}),
    ]
    for row, values in edits:
        for column, value in values.items():
            observations.set_value(row, column, value)
    return observations.table


def test_reviewing_observations_runs(
    reviewed: dict[str, object], tmp_path: Path
) -> None:
    names = reviewed
    cleaned = names["cleaned"]
    assert isinstance(cleaned, AnnotatedPredictedDataset)
    review, dataset = names["review"], names["dataset"]
    assert isinstance(review, Review)
    assert isinstance(dataset, Dataset)
    first = QuantizedIntervalTable.from_file(tmp_path / "observations.arrow")
    assert _rows(review.tables["annotations"]) == _rows(first)
    assert len(review.tables["predictions"]) == len(cleaned.predictions)
    assert "true_category" in review.tables["predictions"].columns
    session = review._session  # pyright: ignore[reportPrivateUsage]
    view = session.view()
    assert view is not None
    assert (view["table"], list(view["filters"])) == ("predictions", ["category"])
    assert view["order"] == [{"key": "mean_probability", "descending": False}]

    def corrected(column: str, value: str | int) -> QuantizedIntervalTable:
        session.change("annotations", lambda table: table.set_value(0, column, value))
        return review.tables["annotations"]

    # the interval starts one timestamp later
    start, stop = _bounds(first)[0]
    shorter = dataset.with_annotations(
        corrected("start", start + 1), category_config=_CONFIG
    )
    annotated = names["annotated"]
    assert isinstance(annotated, AnnotatedDataset)
    assert np.count_nonzero(shorter.y != annotated.y) == 1
    with pytest.raises(ValueError, match="overlap within its timestamps"):
        _ = dataset.with_annotations(
            corrected("stop", stop + 5), category_config=_CONFIG
        )
    _ = corrected("stop", stop)
    with pytest.raises(ValueError, match="'category' must have the categories of"):
        _ = dataset.with_annotations(
            corrected("category", "chasing"), category_config=_CONFIG
        )


def test_a_second_round_joins_the_annotations_of_both_sessions(
    reviewed: dict[str, object], tmp_path: Path
) -> None:
    first, new = reviewed["first"], reviewed["new"]
    in_full, in_part = reviewed["in_full"], reviewed["in_part"]
    assert isinstance(first, AnnotatedDataset)
    assert isinstance(new, Dataset)
    assert isinstance(in_full, AnnotatedDataset)
    assert isinstance(in_part, AnnotatedDataset)
    assert {session for session, _ in first.actors} == {"session_01"}
    assert {session for session, _ in new.actors} == {"session_02"}

    # the interface adds only the column with the boxes
    predictions = QuantizedIntervalTable.from_file(
        tmp_path / "session_02_predictions.arrow"
    )
    table = QuantizedIntervalTable.from_file(tmp_path / "session_02_reviewed.arrow")
    assert {*predictions.columns, "checked"} == set(table.columns)
    with pytest.raises(ValueError, match="'checked', 'max_probability', 'mean_prob"):
        _ = new.with_annotations(table, category_config=_CONFIG)

    behaviors = {"approach": 20 + 10, "attack": 25, "following": 10}
    background = new.num_samples - sum(behaviors.values())
    assert in_full.num_samples_by_category() == {**behaviors, "background": background}
    # only the checked rows count, also those of the background
    assert in_part.num_samples_by_category() == {"attack": 25, "background": 120}

    corrected = reviewed["corrected"]
    assert isinstance(corrected, QuantizedIntervalTable)
    partly_scored = first.with_annotations(
        corrected, category_config=_CONFIG, gaps="unlabeled"
    )
    assert not partly_scored.labeled.all()
    for old in (first, partly_scored):
        for reviewed_session in (in_full, in_part):
            given = {**reviewed, "first": old, "in_full": reviewed_session}
            names = _run("reviewing_observations", given, sections=["Second model"])
            second, config = names["second"], names["second_config"]
            assert isinstance(second, AnnotatedDataset)
            assert isinstance(config, CategoryConfig)
            for part in (old, reviewed_session):
                labels = second.with_selection(part.actors).y
                np.testing.assert_array_equal(labels, part.y)
            assert config.categories == ETHOGRAM


def test_a_second_round_leaves_the_test_rats_out(reviewed: dict[str, object]) -> None:
    draws: list[tuple[AnnotatedDataset, _Drawn]] = []
    given = {**reviewed, "sampling_fn": _recorded(reviewed["sampling_fn"], draws)}
    sections = ["Predictions for the new session", "Second model"]
    _ = _run("reviewing_observations", given, sections=sections)
    test = reviewed["test"]
    assert isinstance(test, AnnotatedDataset)
    assert _animals(test) == {"rat_b"}
    assert [_animals(dataset) for dataset, _ in draws] == [{"rat_a", "rat_c"}] * 2


def test_training_a_classifier_runs(trained: dict[str, object]) -> None:
    names = trained
    cv, train, extractor = names["cv"], names["train"], names["extractor"]
    assert isinstance(cv, AnnotatedPredictedDataset)
    assert isinstance(train, AnnotatedDataset)
    assert cv.actors == train.actors
    test = names["test"]
    assert isinstance(test, AnnotatedDataset)
    # every rat is in both sessions, and on one side with both
    assert _animals(train) | _animals(test) == set(RATS)
    assert not _animals(train) & _animals(test)
    assert _counts(names["y"]) == [60, 60, 60, 60]
    for config in (names["cfg"], names["final_cfg"]):
        assert isinstance(config, CategoryConfig)
        assert config.categories == ETHOGRAM

    predicted_new = names["predicted_new"]
    assert isinstance(predicted_new, PredictedDataset)
    assert predicted_new.num_samples == 12 * 60
    draw_all_samples = cast(_SamplingFn, names["draw_all_samples"])
    _, labels, _ = draw_all_samples(
        train, cast(BaseExtractor, extractor), random_state=0
    )
    assert _counts(labels) == _counts(train.y)


def test_every_model_is_trained_on_the_same_number_of_samples_of_its_animals(
    arena: Path, trained: dict[str, object]
) -> None:
    draws: list[tuple[AnnotatedDataset, _Drawn]] = []
    given = {**trained, "sampling_fn": _recorded(trained["sampling_fn"], draws)}
    _definition, cross_validation = _blocks("training_a_classifier", "4. Cross")
    exec(cross_validation, given)
    with chdir(arena):
        _ = _run(
            "training_a_classifier", given, sections=["5. Model", "New recordings"]
        )
    # the folds for the probabilities of another model are those of step 4
    folds = cast(
        Sequence[tuple[AnnotatedDataset, AnnotatedDataset]],
        _prose_call("refining_predictions", "train.k_fold(", trained),
    )
    fitted = [part for part, _ in folds]
    fitted += [cast(AnnotatedDataset, trained[name]) for name in ("train", "annotated")]
    assert [(dataset.actors, _counts(y)) for dataset, (_, y, _) in draws] == [
        (dataset.actors, [60, 60, 60, 60]) for dataset in fitted
    ]


def test_fit_gives_the_model_of_a_draw_and_the_classifier(
    trained: dict[str, object],
) -> None:
    """Steps 2 and 3 of `training_a_classifier` give the model of step 5."""
    train = cast(AnnotatedDataset, trained["train"])
    extractor = cast(BaseExtractor, trained["extractor"])
    drawn, codes, _ = cast(_SamplingFn, trained["sampling_fn"])(
        train, extractor, random_state=0
    )
    np.testing.assert_array_equal(drawn, trained["X"])
    np.testing.assert_array_equal(codes, trained["y"])
    np.testing.assert_array_equal(
        cast(RandomForestClassifier, trained["classifier"]).predict_proba(drawn),
        RandomForestClassifier(random_state=0).fit(drawn, codes).predict_proba(drawn),
    )
    draws: list[tuple[AnnotatedDataset, _Drawn]] = []
    sampling_fn = _recorded(trained["sampling_fn"], draws)
    model, _ = train.fit(
        RandomForestClassifier(n_estimators=10), extractor, sampling_fn, random_state=0
    )
    ((_, (features, labels, _)),) = draws
    # `fit` derives the seed, and the weights of the balanced samples are 1
    own = RandomForestClassifier(
        n_estimators=10, random_state=model.get_params()["random_state"]
    ).fit(features, labels)
    np.testing.assert_array_equal(
        own.predict_proba(features), model.predict_proba(features)
    )


def test_a_classifier_without_weights_is_trained_with_a_changed_argument(
    trained: dict[str, object],
) -> None:
    train = cast(AnnotatedDataset, trained["train"])
    sampling_fn = cast(_SamplingFn, trained["sampling_fn"])
    classifier = ensure_valid_classifier(GaussianProcessClassifier())
    extractor = _distances_between_rats()
    with pytest.raises(TypeError, match="unexpected keyword argument 'sample_weight'"):
        _ = train.fit(classifier, extractor, sampling_fn)
    _ = train.fit(classifier, extractor, sampling_fn, balance_sample_weights=False)


def test_weights_and_balanced_class_weights_are_multiplied(
    trained: dict[str, object],
) -> None:
    train = cast(AnnotatedDataset, trained["train"])

    def shares(class_weight: str | None, balance: bool) -> list[float]:
        """The share of each category in the total weight of the samples."""
        model, _ = train.fit(
            ensure_valid_classifier(DecisionTreeClassifier(class_weight=class_weight)),
            _distances_between_rats(),
            _draw_all_samples(),
            balance_sample_weights=balance,
            random_state=0,
        )
        assert isinstance(model, DecisionTreeClassifier)
        return model.tree_.value[0, 0].round(6).tolist()

    assert shares(None, balance=True) == [0.25] * 4
    assert shares("balanced", balance=False) == [0.25] * 4
    # the background has 600 samples, and each behavior has 120
    assert shares("balanced", balance=True) == [0.0625, 0.3125, 0.3125, 0.3125]


def test_several_targets_runs(several_targets: dict[str, object]) -> None:
    labeled, train, test, cv, refined, final = (
        several_targets[name]
        for name in ("labeled", "train", "test", "cv", "refined", "final")
    )
    assert isinstance(labeled, MultiTargetDataset)
    assert isinstance(train, MultiTargetDataset)
    assert isinstance(test, MultiTargetDataset)
    assert isinstance(cv, PredictedMultiTargetDataset)
    assert isinstance(refined, PredictedMultiTargetDataset)
    assert isinstance(final, PredictedMultiTargetDataset)
    assert list(labeled.category_configs) == list(SCORED_CONFIGS)
    in_session_01 = np.arange(labeled.num_samples) < labeled.num_samples // 2
    np.testing.assert_array_equal(labeled.labeled[:, 1], in_session_01)
    assert labeled.labeled[:, 0].all()
    assert _animals(train) | _animals(test) == set(RATS)
    assert not _animals(train) & _animals(test)
    assert cv.actors == train.actors
    assert final.actors == test.actors

    # all samples of a behavior are drawn
    drawn = cast(npt.NDArray[np.float32], several_targets["y"])
    np.testing.assert_array_equal((drawn == 1).sum(axis=0), (train.y == 1).sum(axis=0))

    # chance is around 0.5
    assert min(f1.min() for f1 in cv.discretize().f1_score_timestamps().values()) > 0.7
    expected = {
        "approach": cv.target("approach")
        .smooth(5, "mean")
        .discretize()
        .clean_predictions(min_duration=2, priority="mean_probability"),
        "contact": cv.target("contact")
        .smooth(3, "mean")
        .discretize({"none": 0.7})
        .clean_predictions(max_gap=2, priority=None),
    }
    for name, target in expected.items():
        np.testing.assert_array_equal(refined.target(name).y_pred, target.y_pred)
    assert several_targets["f1"] == {
        name: target.f1_score_annotations()[1] for name, target in expected.items()
    }
    assert several_targets["final_f1"] == {
        name: scores[1] for name, scores in final.f1_score_annotations().items()
    }
    assert several_targets["macro_f1"] == {
        name: target.f1_score_annotations().mean() for name, target in expected.items()
    }


def test_several_targets_labels_a_new_recording(
    several_targets: dict[str, object],
) -> None:
    new, new_labels = several_targets["new"], several_targets["new_labels"]
    assert isinstance(new, Dataset)
    assert isinstance(new_labels, PredictedMultiTargetDataset)
    assert new_labels.num_samples == new.num_samples == 12 * 60
    assert not new_labels.labeled.any()
    assert list(new_labels.category_configs) == list(SCORED_CONFIGS)
    contacts = several_targets["contacts"]
    assert isinstance(contacts, QuantizedIntervalTable)
    assert np.unique(contacts.column("category")).tolist() == [0, 1]
    assert (contacts.stop - contacts.start + 1).sum() == new.num_samples

    # the matrices of the classifier are assigned to the targets by position
    model = cast(SharedTreesClassifier, several_targets["final_model"])
    extractor = several_targets["extractor"]
    assert isinstance(extractor, BaseExtractor)
    straight, swapped = (
        new.with_annotations({}, category_config=configs, gaps="unlabeled").predict(
            model, extractor, category_config=configs
        )
        for configs in (SCORED_CONFIGS, dict(reversed(SCORED_CONFIGS.items())))
    )
    for name, other in (("approach", "contact"), ("contact", "approach")):
        np.testing.assert_array_equal(
            swapped.target(name).y_proba, straight.target(other).y_proba
        )


def test_folds_of_several_targets_can_lack_a_rare_contact(
    several_targets: dict[str, object], tmp_path: Path
) -> None:
    rare = partly_scored_rats(tmp_path)
    by_animal = cast(
        Callable[[MultiTargetDataset], grouping_scope.Actor],
        several_targets["by_animal"],
    )
    classifier = cast(SharedTreesClassifier, several_targets["classifier"])
    sampling_fn = cast(_MultiTargetSamplingFn, several_targets["sampling_fn"])

    def cross_predict(
        categories: Mapping[str, Sequence[str]] | None = None,
    ) -> PredictedMultiTargetDataset:
        return rare.k_fold_predict(
            3,
            classifier,
            actor_keypoint_extractor(),
            sampling_fn,
            categories=categories,
            group_by=by_animal(rare),
            random_state=0,
        )

    with pytest.raises(ValueError, match="category 'contact' of target"):
        _ = cross_predict()
    predicted = cross_predict({"approach": ["none", "approach"]})
    scores = predicted.discretize().f1_score_timestamps()
    assert min(score.min() for score in scores.values()) > 0.8

    # without a contact in the training samples, the fit raises an error
    without = rare.with_selection([(session, "rat_c") for session in SESSIONS])
    message = '^target "contact": sampling_fn did not draw samples of '
    with pytest.raises(ValueError, match=message):
        _ = without.fit(classifier, actor_keypoint_extractor(), sampling_fn)


# A kernel like that of `extraction_pipeline`, with fewer features.
_KERNEL = """
from vassi.postural_features import concatenate
from vassi.postural_features.common import distance
from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.expressions.temporal import Point

actor = Point("actor", 9)
landmarks = [
    distance(actor.select([0]), StaticPoint(name, n), cross=True).flatten()
    for name, n in (("corners", 4), ("food", 1), ("shelter", 1))
]
to_recipient = distance(actor, Point("recipient", 9), cross=False).flatten()
kernel = concatenate([actor.flatten(), to_recipient, *landmarks]).compile()
"""


def _joined(blocks: Sequence[str]) -> str:
    return "\n\n".join(block.strip("\n") for block in blocks)


def _search_steps(*numbers: int) -> str:
    """The blocks of some steps of `searching_for_settings`."""
    steps = [_blocks("searching_for_settings", f"{number}. ") for number in numbers]
    return _joined([block for blocks in steps for block in blocks])


def _parts_before_a_search() -> str:
    """The parts of other guides that `searching_for_settings` names."""
    dataset, annotated, _ = _blocks("extraction_pipeline", "1. ", "5. ")
    return _joined(
        [
            _KERNEL,
            _LANDMARKS,
            _definitions("extraction_pipeline", "build_arena_extractor"),
            dataset,
            annotated,
            *_blocks("training_a_classifier", "1. "),
        ]
    )


def _replaced(text: str, replacements: Mapping[str, str]) -> str:
    for old, new in replacements.items():
        assert old in text, old
        text = text.replace(old, new)
    return text


# One process trains ten trees faster than several threads.
_SMALL_FOREST = {
    '"n_estimators", 100': '"n_estimators", 10',
    '"n_jobs", -1': '"n_jobs", 1',
}
_SHORT_SEARCH = {
    "num_trials=6": "num_trials=2",
    "from_best_trials(study, 2)": "from_best_trials(study, 1)",
    "range(100, 104)": "range(100, 102)",
}


@pytest.fixture
def search_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Change to an empty folder for a script and its files."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run_script(script: str) -> dict[str, object]:
    """Run a script in this process, and return its names."""
    _ = Path("search.py").write_text(script, encoding="utf-8")
    return run_path("search.py", {"print": _checked_print(script)}, "__main__")


def _check_search(
    names: Mapping[str, object], *, trials: int, candidates: int, seeds: int
) -> None:
    """Check the trials, the comparison and the final predictions of a script."""
    study, comparison = names["study"], names["comparison"]
    assert isinstance(study, optuna.Study)
    assert isinstance(comparison, SettingsComparison)
    assert [trial.state.name for trial in study.trials] == ["COMPLETE"] * trials
    assert study.trials[0].params == names["present"]
    # the scores of the trials, with one column per level
    table = pl.read_csv("search/trials.csv")
    assert sorted(table["trial"]) == list(range(trials))
    assert set(study.trials[0].params) <= set(table.columns)
    levels = table.select("^f1_foreground.*$")
    assert levels.width == 3
    np.testing.assert_allclose(table["value"], levels.mean_horizontal())
    # the score and the three levels of each setting
    means = comparison.summary.filter(cast(pl.Expr, names["means"]))
    settings = means["setting"].unique(maintain_order=True).to_list()
    assert settings == list(cast(dict[str, object], names["settings"]))
    assert settings[0] == "present"
    assert len(settings) == 1 + candidates
    assert means.height == 4 * len(settings)
    assert means["seeds"].unique().to_list() == [seeds]

    test, final = names["test"], names["final"]
    assert isinstance(test, AnnotatedDataset | MultiTargetDataset)
    assert isinstance(final, AnnotatedPredictedDataset | PredictedMultiTargetDataset)
    assert final.actors == test.actors


def test_searching_for_settings_runs(arena: Path, search_folder: Path) -> None:
    _copy_tracks_and_annotations(arena, search_folder)
    before = _parts_before_a_search()
    script = _joined([before, _search_steps(1, 2, 3, 4, 5, 6)])
    script = _replaced(script, _SMALL_FOREST)
    names = _run_script(script)
    _check_search(names, trials=6, candidates=2, seeds=4)
    comparison = cast(SettingsComparison, names["comparison"])
    assert set(ETHOGRAM[1:]) <= set(comparison.summary["target"])
    train, test = names["train"], names["test"]
    assert isinstance(train, AnnotatedDataset)
    assert isinstance(test, AnnotatedDataset)
    assert not _animals(train) & _animals(test)

    # a second run reads the trials and the cross-validations
    def written() -> dict[Path, int]:
        return {file: file.stat().st_mtime_ns for file in Path("comparison").iterdir()}

    files = written()
    assert len(files) == 3 * 4
    again = _run_script(script)
    _check_search(again, trials=6, candidates=2, seeds=4)
    repeated = cast(SettingsComparison, again["comparison"])
    assert repeated.scores.equals(comparison.scores)
    assert written() == files

    # a wider range and more trials continue the search, another fixed value does not
    search = _joined([before, _search_steps(1, 2, 3)])
    longer = {
        '"min_samples_leaf", 1, 20': '"min_samples_leaf", 1, 40',
        "num_trials=6": "num_trials=7",
    }
    study = _run_script(_replaced(search, {**_SMALL_FOREST, **longer}))["study"]
    assert isinstance(study, optuna.Study)
    assert len(study.trials) == 7
    with pytest.raises(ValueError, match="^trial 0 .* no longer gives the settings"):
        _ = _run_script(search)

    # the function of a trial also works for a choice without new models
    probabilities = np.random.default_rng(0).dirichlet(np.ones(4), train.num_samples)
    predicted = train.with_predictions(
        probabilities, category_config=train.category_config
    )
    options = cast(list[dict[str, object]], names["options"])
    choice = choose_postprocessing(
        {0: predicted, 1: predicted},
        cast(Callable[..., AnnotatedPredictedDataset], names["label"]),
        options,
        k=2,
        scoring_function=macro_f1_foreground_all_levels,
        params=cast(ParamsPipeline, names["params"]),
        group_by=cast(
            Callable[[AnnotatedDataset], grouping_scope.Actor], names["by_animal"]
        )(train),
    )
    assert choice.option in options


def _keywords(script: str, function: str) -> dict[str | None, str]:
    """The keyword arguments with which a script calls a function."""
    (call,) = [
        node
        for node in ast.walk(ast.parse(script))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == function
    ]
    return {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}


def test_the_comparison_of_settings_has_the_arguments_of_the_search() -> None:
    script = _search_steps(3, 5)
    search = _keywords(script, "run_optuna_hyperparameter_search")
    comparison = _keywords(script, "compare_settings")
    for argument in (
        "k",
        "group_by",
        "sampling_function_factory",
        "postprocessing_function",
        "postprocessing_options",
        "scoring_function",
    ):
        assert search[argument] == comparison[argument]


@pytest.mark.parametrize("sections", [("1. ", "2. "), ("Several targets",)])
def test_a_search_uses_every_setting(sections: tuple[str, ...]) -> None:
    """The search reads the classifier and the weights itself. Step 6 has to do it."""
    blocks = _blocks("searching_for_settings", *sections, "6. ")
    script = ast.parse(_joined(blocks))
    (search_params,) = [
        node
        for node in script.body
        if isinstance(node, ast.ClassDef) and node.name == "SearchParams"
    ]
    added = {
        ast.unparse(field.target)
        for field in search_params.body
        if isinstance(field, ast.AnnAssign)
    }
    read = {
        node.attr
        for node in ast.walk(script)
        if isinstance(node, ast.Attribute) and ast.unparse(node.value) == "params"
    }
    assert added
    assert read >= {"params_classifier", "balance_sample_weights", *added}


def test_a_search_with_several_worker_processes_runs(
    arena: Path, search_folder: Path
) -> None:
    _copy_tracks_and_annotations(arena, search_folder)
    (loading_function,) = _blocks("searching_for_settings", "Several worker processes")
    guard, workers = (
        _prose_code("searching_for_settings", start) for start in ("if ", "n_jobs=2")
    )
    # the changes that the guide lists
    calls = _replaced(
        _search_steps(3, 4, 5, 6),
        {
            **_SHORT_SEARCH,
            "    train,\n": "    load_train,\n",
            "    k=2,\n": f"    k=2,\n    {workers},\n",
        },
    )
    for argument in ("load_train,", f"{workers},"):
        assert calls.count(argument) == 2
    script = _joined(
        [
            _parts_before_a_search(),
            _replaced(_search_steps(1, 2), _SMALL_FOREST),
            loading_function,
            f"{guard}\n{indent(calls, '    ')}",
        ]
    )
    _ = Path("search.py").write_text(script, encoding="utf-8")
    # A separate process, because the workers import the script. On Windows, the default
    # encoding of a pipe lacks the lines of the printed tables.
    done = subprocess.run(
        [sys.executable, "-X", "utf8", "search.py"],
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    # the same script reads the results
    _check_search(_run_script(script), trials=2, candidates=1, seeds=2)


@pytest.mark.parametrize("one_model_per_target", [False, True])
def test_searching_for_settings_of_several_targets_runs(
    search_folder: Path, one_model_per_target: bool
) -> None:
    write_partly_scored_rats(search_folder, without_contact=[])
    settings, *functions = _blocks("searching_for_settings", "Several targets")
    script = _joined(
        [
            _KERNEL,
            _LANDMARKS,
            _definitions("extraction_pipeline", "build_arena_extractor"),
            _definitions("training_a_classifier", "by_animal"),
            *_blocks("several_targets", "1. "),
            _definitions("several_targets", "SIZES", "sampling_fn", "clean"),
            settings,
            *functions,
            _definitions("searching_for_settings", "build_extractor"),
            _search_steps(3, 4, 5, 6),
        ]
    )
    changes = {
        **_SHORT_SEARCH,
        "sklearn.ensemble": "vassi.optimization",
        "RandomForestClassifier": "SharedTreesClassifier",
    }
    if one_model_per_target:
        # the changes that `several_targets` lists
        (class_for_one_target,) = _blocks("several_targets", "Search for better")
        changes |= {
            "SharedTreesClassifier": "OneClassifierPerTarget",
            "trees-max_depth": "trees-forest-max_depth",
            settings.strip("\n"): class_for_one_target,
        }
    names = _run_script(_replaced(script, changes))
    _check_search(names, trials=2, candidates=1, seeds=2)
    comparison = cast(SettingsComparison, names["comparison"])
    assert {"approach/approach", "contact/contact"} <= set(comparison.summary["target"])
    of_model = OneClassifierPerTarget if one_model_per_target else SharedTreesClassifier
    assert isinstance(names["model"], of_model)


def test_an_animal_in_two_groups_is_on_both_sides_without_a_grouping(
    rats: Dataset,
) -> None:
    annotated = rats.with_annotations(
        extract_observations(rats, column="behavior"), category_config=_CONFIG
    )
    train, test = annotated.split(0.67, random_state=0)
    assert _animals(train) & _animals(test)


def test_samples_toward_a_held_out_rat_leak_labels_alike_in_both_directions(
    rats: Dataset,
) -> None:
    extractor = _distances_between_rats()
    draw_all_samples = _draw_all_samples()
    annotated = rats.with_annotations(
        _random_mutual_labels(ETHOGRAM, seed=0), category_config=_CONFIG
    )
    names = _run(
        "training_a_classifier", {"annotated": annotated}, sections=["1. Split"]
    )
    train, test = names["train"], names["test"]
    assert isinstance(train, AnnotatedDataset)
    assert isinstance(test, AnnotatedDataset)

    def select(dataset: AnnotatedDataset) -> AnnotatedDataset:
        selected = _prose_call(
            "training_a_classifier", "train.with_selection(", {"train": dataset}
        )
        assert isinstance(selected, AnnotatedDataset)
        return selected

    def draw_selected_samples(
        dataset: AnnotatedDataset,
        extractor: BaseExtractor,
        *,
        random_state: int | None = None,
    ) -> _Drawn:
        return draw_all_samples(select(dataset), extractor, random_state=random_state)

    def cross_validated_score(sampling_fn: _SamplingFn) -> float:
        predicted = annotated.k_fold_predict(
            3,
            ensure_valid_classifier(DecisionTreeClassifier()),
            extractor,
            sampling_fn,
            group_by=grouping_scope.Actor({rat: rat for rat in RATS}),
            random_state=0,
        )
        return float(predicted.discretize().f1_score_timestamps().mean())

    assert select(train).num_samples == train.num_samples / 2
    # the labels are random: chance is 1 of 4
    assert _test_score(train, test, extractor, draw_all_samples) == 1.0
    assert _test_score(train, test, extractor, draw_selected_samples) < 0.35
    assert cross_validated_score(draw_all_samples) == 1.0
    assert cross_validated_score(draw_selected_samples) < 0.35


def test_the_selection_of_several_targets_leaves_out_samples_toward_held_out_rats(
    tmp_path: Path,
) -> None:
    write_rats(tmp_path / "rats.arrow", _N_TIMESTAMPS)
    for seed, (name, config) in enumerate(SCORED_CONFIGS.items()):
        table = _random_mutual_labels(config.categories, seed=seed)
        table.to_file(tmp_path / f"{name}.arrow")
    names = _functions("training_a_classifier", "by_animal")
    with chdir(tmp_path):
        _ = _run("several_targets", names, sections=["1. Dataset and test side"])
    labeled, train, test = names["labeled"], names["train"], names["test"]
    assert isinstance(labeled, MultiTargetDataset)
    assert isinstance(train, MultiTargetDataset)
    assert isinstance(test, MultiTargetDataset)
    extractor = _distances_between_rats()
    # a full tree repeats the label of a sample with the same distance
    classifier = OneClassifierPerTarget(
        ensure_valid_classifier(DecisionTreeClassifier(random_state=0))
    )
    draws = _definitions("several_targets", "SIZES", "sampling_fn")
    selection = _prose_code("several_targets", "dataset.with_selection(")

    def scores(draws: str) -> list[float]:
        """The macro-F1 of a cross-validation and of the final model."""
        exec(draws, names)
        sampling_fn = cast(_MultiTargetSamplingFn, names["sampling_fn"])
        cv = labeled.k_fold_predict(
            3,
            classifier,
            extractor,
            sampling_fn,
            group_by=grouping_scope.Actor({rat: rat for rat in RATS}),
            random_state=0,
        )
        model, configs = train.fit(classifier, extractor, sampling_fn, random_state=0)
        final = test.predict(model, extractor, category_config=configs)
        return [
            float(of_target.mean())
            for predicted in (cv, final)
            for of_target in predicted.discretize().f1_score_timestamps().values()
        ]

    # the labels are random: chance is 1 of 2
    assert min(scores(draws)) > 0.9
    selected = draws.replace("return dataset.", f"return {selection}.")
    assert selected != draws
    assert max(scores(selected)) < 0.6


def test_a_held_out_neighbor_leaks_labels_unless_groups_stay_whole(
    arena: Path,
) -> None:
    individuals = Dataset.from_file(arena / "rats.arrow", element_type="individual")
    codes = np.random.default_rng(0).integers(0, 4, (len(SESSIONS), _N_TIMESTAMPS, 4))
    matrices = individuals.distance_matrix("keypoints")
    # two rats that are nearest to each other have the same random label
    rows = [
        (t, t, session, rat, rat, ETHOGRAM[codes[s, t, i + neighbor]])
        for s, session in enumerate(SESSIONS)
        for rat, i in cast(dict[str, int], matrices[session].individuals).items()
        for t, neighbor in enumerate(matrices[session].nearest(1)[1][:, i, 0])
    ]
    observations = dyad_intervals(rows).select_metadata_columns(
        ["group", "actor", "category"]
    )
    annotated = individuals.with_annotations(observations, category_config=_CONFIG)
    extractor = NeighborExtractor(
        _distances_between_rats(), keypoint_key="keypoints", k=1
    )

    def score(group_by: grouping_scope.Actor | grouping_scope.Group) -> float:
        train, test = annotated.split(0.67, group_by=group_by, random_state=0)
        return _test_score(train, test, extractor, _draw_all_samples())

    assert score(grouping_scope.Actor({rat: rat for rat in RATS})) > 0.6
    by_group = grouping_scope.Group({group: group for group, _ in annotated.actors})
    assert score(by_group) < 0.35


def _random_mutual_labels(
    categories: Sequence[str], *, seed: int
) -> QuantizedIntervalTable:
    """A random label at each timestamp, the same in both directions of a dyad."""
    pairs = [(session, a, b) for session in SESSIONS for a, b in combinations(RATS, 2)]
    codes = np.random.default_rng(seed).integers(
        0, len(categories), (len(pairs), _N_TIMESTAMPS)
    )
    rows = [
        (t, t, session, actor, recipient, categories[int(code)])
        for (session, a, b), series in zip(pairs, codes, strict=True)
        for actor, recipient in ((a, b), (b, a))
        for t, code in enumerate(series)
    ]
    return dyad_intervals(rows, categories)


def _distances_between_rats() -> KernelExtractor:
    kernel = distance(Point("actor", 9), Point("recipient", 9), cross=False).compile()
    return KernelExtractor(
        kernel,
        actor_sources={"keypoints": "actor"},
        recipient_sources={"keypoints": "recipient"},
    )


def _draw_all_samples() -> _SamplingFn:
    """The function of `training_a_classifier` that draws every sample."""
    functions = _functions("training_a_classifier", "all_samples", "draw_all_samples")
    return cast(_SamplingFn, functions["draw_all_samples"])


def _test_score(
    train: AnnotatedDataset,
    test: AnnotatedDataset,
    extractor: BaseExtractor,
    sampling_fn: _SamplingFn,
) -> float:
    """The macro-F1 on ``test`` of a tree that is trained on ``train``."""
    classifier = ensure_valid_classifier(DecisionTreeClassifier())
    model, config = train.fit(classifier, extractor, sampling_fn, random_state=0)
    predicted = test.predict(model, extractor, category_config=config).discretize()
    return float(predicted.f1_score_timestamps().mean())


def test_a_category_without_samples_is_skipped_by_a_draw(
    tmp_path: Path,
) -> None:
    labeled = partly_scored_rats(tmp_path)
    unscored = labeled.with_selection([("session_02", "rat_a")])
    _, labels, _ = unscored.sample_by_categories(
        {"approach": {"approach": 5}, "contact": {"contact": 1.0, "none": 5}},
        actor_keypoint_extractor(),
        random_state=0,
    )
    assert labels.shape == (5, 2)
    assert np.isnan(labels[:, 1]).all()
    assert len(unscored.target("contact").num_samples_by_category()) < 2


def test_a_model_has_the_categories_of_its_training_samples(
    rats: Dataset,
) -> None:
    observations = dyad_intervals([(0, 9, *_A_TO_B, "approach")])
    annotated = rats.with_annotations(observations, category_config=_CONFIG)
    extractor = actor_keypoint_extractor()

    def fit(*categories: str) -> tuple[Classifier, CategoryConfig]:
        def draw(
            dataset: AnnotatedDataset,
            extractor: BaseExtractor,
            *,
            random_state: int | None,
        ) -> _Drawn:
            drawn, _ = dataset.sampler(random_state=random_state).sample_by_categories(
                dict.fromkeys(categories, 5), extractor
            )
            return drawn

        classifier = ensure_valid_classifier(DecisionTreeClassifier())
        return annotated.fit(classifier, extractor, draw, random_state=0)

    with pytest.raises(
        ValueError, match="^sampling_fn did not draw samples of 'attack'"
    ):
        _ = fit("background", "approach", "attack")
    model, config = fit("background", "approach")
    with pytest.raises(ValueError, match="^the result of predict_proba has shape "):
        _ = annotated.predict(model, extractor, category_config=_CONFIG)
    predicted = annotated.predict(model, extractor, category_config=config)
    assert predicted.num_samples == annotated.num_samples


def test_probabilities_of_other_actors_or_targets_attach_without_an_error() -> None:
    both = multi_target_dataset_two_cages()
    configs = both.category_configs
    exact = np.eye(2)[both.with_selection([("cage_1", "resident")]).y.astype(np.int64)]
    other = both.with_selection([("cage_2", "intruder")]).with_predictions(
        {name: exact[:, column] for column, name in enumerate(configs)},
        category_config=configs,
    )
    assert other.actors == {("cage_2", "intruder")}

    class Swapped(OneClassifierPerTarget):
        @override
        def predict_proba(
            self, X: npt.NDArray[np.float64]
        ) -> list[npt.NDArray[np.float64]]:
            return super().predict_proba(X)[::-1]

    extractor = keypoint_kernel_extractor()
    X, y, _ = both.sample_by_categories(
        {
            name: dict.fromkeys(config.categories, 1.0)
            for name, config in configs.items()
        },
        extractor,
        random_state=0,
    )
    straight, swapped = (
        both.predict(
            build(ensure_valid_classifier(DecisionTreeClassifier(random_state=0))).fit(
                X, y
            ),
            extractor,
            category_config=configs,
        )
        for build in (OneClassifierPerTarget, Swapped)
    )
    approach, contact = (straight.target(name).y_proba for name in configs)
    assert not np.array_equal(approach, contact)
    np.testing.assert_array_equal(swapped.target("approach").y_proba, contact)
    np.testing.assert_array_equal(swapped.target("contact").y_proba, approach)


def test_sampling_draws_labeled_samples() -> None:
    annotated = sparsely_annotated_dataset_two_cages()
    names = _run(
        "sampling",
        {"np": np, "annotated": annotated},
        sections=["Unlabeled timestamps"],
    )

    idx = names["idx"]
    assert isinstance(idx, np.ndarray)
    assert idx.size == 8
    assert annotated.labeled[idx].all()


def test_undefined_rows_become_a_category_if_the_ethogram_lists_them(
    rats: Dataset,
) -> None:
    categories = [*ETHOGRAM, "undefined"]
    rows = [(5, 12, *_A_TO_B, "approach"), (30, 40, *_A_TO_B, "undefined")]
    listed = rats.with_annotations(
        dyad_intervals(rows, categories),
        category_config=CategoryConfig(categories, background="background"),
        gaps="unlabeled",
    )
    dropped = rats.with_annotations(
        dyad_intervals(rows[:1]), category_config=_CONFIG, gaps="unlabeled"
    )
    assert listed.num_samples_by_category() == {"approach": 8, "undefined": 11}
    assert dropped.num_samples_by_category() == {"approach": 8}


def test_densify_fills_a_scored_window(rats: Dataset) -> None:
    observations = dyad_intervals(
        [
            (5, 12, *_A_TO_B, "approach"),
            (30, 40, *_A_TO_B, "attack"),
            (60, 70, *_B_TO_A, "following"),
        ]
    )
    defaults: dict[str, int | float | str] = {"category": "background"}
    # the interval that crosses the window is cut, and the dyad outside has no row
    filled = observations.densify(_DYAD, within=(10, 49), defaults=defaults)
    assert _bounds(filled) == [(10, 12), (13, 29), (30, 40), (41, 49)]
    annotated = rats.with_annotations(filled, category_config=_CONFIG, gaps="unlabeled")
    assert annotated.num_samples_by_category() == {
        "background": 26,
        "approach": 3,
        "attack": 11,
    }

    # the categories of a table of windows are not read
    windows = dyad_intervals(
        [(10, 49, *_A_TO_B, "background"), (0, 20, *_B_TO_A, "background")]
    ).select_metadata_columns(_DYAD)
    per_dyad = observations.densify(_DYAD, within=windows, defaults=defaults)
    assert _bounds(per_dyad) == [*_bounds(filled), (0, 20)]


def test_attached_bouts_label_unscored_time_and_have_no_background(
    rats: Dataset,
) -> None:
    observations = dyad_intervals(
        [
            (0, 12, *_A_TO_B, "approach"),
            (13, 20, *_A_TO_B, "background"),
            (30, 40, *_A_TO_B, "approach"),
        ]
    )
    columns = [*_DYAD, "category"]
    bouts, _ = observations.aggregate(
        20, columns, background=("category", "background")
    )
    with pytest.raises(ValueError, match="bout_id"):
        _ = rats.with_annotations(bouts, category_config=_CONFIG, gaps="unlabeled")
    annotated = rats.with_annotations(
        bouts.select_metadata_columns(columns),
        category_config=_CONFIG,
        gaps="unlabeled",
    )
    # 0 to 40 in one piece, with the unscored 21 to 29
    assert annotated.num_samples_by_category() == {"approach": 41}


def test_actors_of_one_target_select_the_same_samples_in_all() -> None:
    both = predicted_multi_target_dataset_two_cages()
    for side in both.target("approach").split(0.5, random_state=0):
        selected = both.with_selection(side.actors)
        assert selected.actors == side.actors
        # all targets have one matrix, and no two of its rows are equal
        for name in both.category_configs:
            np.testing.assert_array_equal(selected.target(name).y_proba, side.y_proba)


def test_resolving_one_target_leaves_overlaps_in_the_other() -> None:
    single = annotated_dataset_three_actors()
    config = single.category_config
    observations = single.annotations.select_metadata_columns([*_DYAD, "category"])
    names = ["approach", "contact"]
    # every actor is predicted toward both others all the time
    foreground = np.tile([0.1, 0.9], (single.num_samples, 1))
    predicted = (
        dataset_three_actors()
        .with_annotations(
            dict.fromkeys(names, observations),
            category_config=dict.fromkeys(names, config),
        )
        .with_predictions(
            dict.fromkeys(names, foreground),
            category_config=dict.fromkeys(names, config),
        )
        .discretize()
    )
    resolved = predicted.map_targets(
        lambda name, target: target.clean_predictions(
            priority="duration" if name == "approach" else None
        )
    )
    counts = {
        name: resolved.target(name).num_samples_by_predicted_category()["approach"]
        for name in names
    }
    assert counts == {"approach": 24, "contact": 48}


def test_a_target_without_labels_scores_zero_division() -> None:
    dense = multi_target_dataset_two_cages()
    configs = dense.category_configs
    tables = {
        name: dense.target(name).annotations.select_metadata_columns(
            [*_DYAD, "category"]
        )
        for name in configs
    }
    in_cage_1 = np.flatnonzero(tables["contact"].column("group") == 0)
    tables["contact"] = tables["contact"].select_indices(in_cage_1)
    exact = {
        name: np.eye(2)[dense.y[:, column].astype(np.int64)]
        for column, name in enumerate(configs)
    }
    cage_2 = (
        dataset_two_cages()
        .with_annotations(tables, category_config=configs, gaps="unlabeled")
        .with_predictions(exact, category_config=configs)
        .discretize()
        .with_selection([("cage_2", "resident"), ("cage_2", "intruder")])
    )
    assert cage_2.labeled.any(axis=0).tolist() == [True, False]
    for score in (
        cage_2.f1_score_timestamps,
        cage_2.f1_score_annotations,
        cage_2.f1_score_predictions,
    ):
        assert score()["approach"].tolist() == [1.0, 1.0]
        assert score()["contact"].tolist() == [0.0, 0.0]
        assert score(zero_division=1.0)["contact"].tolist() == [1.0, 1.0]


@pytest.mark.parametrize(
    "mode,n_behaviors,keeps_sum",
    [
        ("mean", 1, True),
        ("mean", 3, True),
        ("median", 1, True),
        ("median", 3, False),
        ("min", 1, False),
        ("max", 1, False),
        (("quantile", 0.25), 1, False),
    ],
)
def test_background_threshold_needs_probabilities_that_sum_to_one(
    mode: Literal["mean", "median", "min", "max"] | tuple[Literal["quantile"], float],
    n_behaviors: int,
    keeps_sum: bool,
) -> None:
    dataset = dataset_two_cages()
    background = np.random.default_rng(0).random((dataset.num_samples, 1))
    shares = np.random.default_rng(1).dirichlet(
        np.ones(n_behaviors), dataset.num_samples
    )
    smoothed = dataset.with_predictions(
        np.hstack([background, (1 - background) * shares]),
        category_config=CategoryConfig(
            ETHOGRAM[: n_behaviors + 1], background="background"
        ),
    ).smooth(5, mode)
    predicted = smoothed.discretize({"background": 1 - 0.3}).y_pred
    assert predicted is not None
    behaviors = smoothed.y_proba[:, 1:].sum(axis=1)
    assert np.allclose(behaviors + smoothed.y_proba[:, 0], 1) == keeps_sum
    assert np.array_equal(predicted != 0, behaviors > 0.3) == keeps_sum
