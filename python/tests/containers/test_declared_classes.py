"""The class a method returns is the class its stub declares.

Every call in `CALLS` runs on a container of every class that has the method.
Basedpyright infers the class of the same expression. A call that the container
refuses at runtime has to be a type error.
"""

from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast, get_args

import numpy as np
import numpy.typing as npt
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier

from tests._columns import build_dyad_annotations, make_quantized_with_keypoints
from tests._paths import PYTHON
from tests.containers.conftest import make_track_view
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, Dataset, DatasetIterator
from vassi.containers.dyad import Dyad
from vassi.containers.group import Group, GroupIterator
from vassi.containers.individual import Individual
from vassi.containers.multi_target import MultiTargetDataset
from vassi.containers.protocols import Classifier, MultiTargetClassifier
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.postural_features.expressions.temporal import Point
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView
from vassi.trajectory.view import TimestampedView

type ElementType = Literal["individual", "dyad"]
type Container = Individual | Dyad | Group | Dataset | MultiTargetDataset

CONFIG = CategoryConfig(["bg", "a", "b"], "bg")
CONFIGS = {"first": CONFIG, "second": CONFIG}
SIZES: dict[str | tuple[str, ...], int | float] = {"bg": 1.0, "a": 1.0, "b": 1.0}
EXTRACTOR = KernelExtractor(
    Point("actor", 1).flatten().compile(), {"keypoints": "actor"}
)
FEATURES, CODES = np.zeros((3, 2)), np.arange(3)
MODEL = cast(Classifier, cast(object, DummyClassifier().fit(FEATURES, CODES)))
MULTI_TARGET_MODEL = cast(
    MultiTargetClassifier,
    cast(
        object,
        DecisionTreeClassifier().fit(FEATURES, np.stack([CODES, CODES], axis=1)),
    ),
)
ELEMENT_TYPES: tuple[ElementType, ...] = ("individual", "dyad")
GROUPS = range(4)
ACTORS = range(2)

CONTAINER_MODULES = tuple(
    f"vassi.containers.{name}"
    for name in ("individual", "dyad", "group", "dataset", "multi_target")
)

#: Calls on a container with one target. `given` holds the `Arguments` that fit it.
CALLS = (
    "receiver.with_annotations(given.table, category_config=CONFIG)",
    "receiver.with_annotations(given.tables, category_config=CONFIGS)",
    "receiver.with_predictions(given.proba, category_config=CONFIG)",
    "receiver.predict(MODEL, EXTRACTOR, category_config=CONFIG)",
    "receiver.k_fold_predict(2, MODEL, EXTRACTOR, draw)",
    "receiver.fit(MODEL, EXTRACTOR, draw)[1]",
    "receiver.with_selection([0])",
    "receiver.split(0.5, random_state=0)[0]",
    "receiver.split(0.5, random_state=0)[1]",
    "receiver.k_fold(2, random_state=0)[0][0]",
    "receiver.k_fold(2, random_state=0)[0][1]",
    "receiver.get(next(iter(receiver))[0])",
    "next(iter(receiver))[1]",
    "receiver.smooth(3, 'mean')",
    "receiver.smooth_with(np.sqrt)",
    "receiver.discretize()",
    "receiver.clean_predictions(max_gap=1)",
    "receiver.resolve_overlapping_predictions('duration')",
    "receiver.from_view(given.view, element_type=given.element_type)",
    "receiver.from_file(given.path, element_type=given.element_type)",
    (
        "receiver.from_trajectories("
        "given.trajectories, actor_dtype=int, element_type=given.element_type)"
    ),
    (
        "receiver.from_trajectories({0: given.trajectories}, group_dtype=int, "
        "actor_dtype=int, element_type=given.element_type)"
    ),
)

MULTI_TARGET_CALLS = (
    "receiver.target('first')",
    "receiver.with_predictions(given.probas, category_config=CONFIGS)",
    "receiver.predict(MULTI_TARGET_MODEL, EXTRACTOR, category_config=CONFIGS)",
    (
        "receiver.k_fold_predict(2, MULTI_TARGET_MODEL, EXTRACTOR, "
        "draw_targets, balance_sample_weights=False, random_state=0)"
    ),
    (
        "receiver.fit(MULTI_TARGET_MODEL, EXTRACTOR, draw_targets, "
        "balance_sample_weights=False)[1]['first']"
    ),
    "receiver.with_selection([0])",
    "receiver.split(0.5, random_state=0)[0]",
    "receiver.split(0.5, random_state=0)[1]",
    "receiver.k_fold(2, random_state=0)[0][0]",
    "receiver.k_fold(2, random_state=0)[0][1]",
    "receiver.map_targets(lambda name, dataset: dataset)",
    "receiver.discretize()",
)


@dataclass(frozen=True)
class Arguments:
    table: QuantizedIntervalTable
    proba: npt.NDArray[np.float64]
    element_type: ElementType
    trajectories: dict[int | str, QuantizedTrajectoryView]
    view: TimestampedView
    path: Path

    @property
    def tables(self) -> dict[str, QuantizedIntervalTable]:
        return dict.fromkeys(CONFIGS, self.table)

    @property
    def probas(self) -> dict[str, npt.NDArray[np.float64]]:
        return dict.fromkeys(CONFIGS, self.proba)


type _Call = tuple[str, str]
type _Received = tuple[Container, Arguments]


def draw(
    train: AnnotatedDataset,
    extractor: KernelExtractor,
    /,
    *,
    random_state: int | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8], CategoryConfig]:
    drawn, _ = Sampler(train, random_state=random_state).sample_by_categories(
        SIZES, extractor
    )
    return drawn


def draw_targets(
    train: MultiTargetDataset,
    extractor: KernelExtractor,
    /,
    *,
    random_state: int | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.uint8 | np.float32],
    Mapping[str, CategoryConfig],
]:
    sizes = dict.fromkeys(CONFIGS, SIZES)
    return train.sample_by_categories(sizes, extractor, random_state=random_state)


def _trajectories() -> dict[int | str, QuantizedTrajectoryView]:
    timestamps = [float(t) for t in range(9)]
    return {
        actor: make_quantized_with_keypoints(
            timestamps, [(t, actor) for t in timestamps]
        )
        for actor in ACTORS
    }


def _labels(element_type: ElementType) -> QuantizedIntervalTable:
    """Every category for every element."""
    rows: list[tuple[int | str, int | str, int, int, str]] = [
        (actor, 1 - actor, *interval)
        for actor in ACTORS
        for interval in [(0, 2, "a"), (3, 5, "b")]
    ]
    table = build_dyad_annotations(
        rows * len(GROUPS),
        ["bg", "a", "b"],
        group_values=[group for group in GROUPS for _ in rows],
    )
    if element_type == "dyad":
        return table
    # An actor has one recipient. Its intervals are those of its one dyad.
    return table.select_metadata_columns(["category", "group", "actor"])


def _receivers(
    element_type: ElementType, view: TimestampedView, path: Path
) -> list[_Received]:
    """A container of every class, with arguments that fit it."""
    trajectories = _trajectories()
    dataset = Dataset.from_trajectories(
        dict.fromkeys(GROUPS, trajectories),
        group_dtype=int,
        actor_dtype=int,
        element_type=element_type,
    )
    table = _labels(element_type)
    labeled = dataset.with_annotations(table, category_config=CONFIG)
    key = next(iter(dataset.get(0)))[0]
    levels = [
        (dataset, labeled),
        (dataset.get(0), labeled.get(0)),
        (dataset.get(0).get(key), labeled.get(0).get(key)),
    ]
    received: list[_Received] = []
    for raw, annotated in levels:
        given = Arguments(
            table=annotated.annotations,
            proba=np.full((annotated.num_samples, 3), 1 / 3),
            element_type=element_type,
            trajectories=trajectories,
            view=view,
            path=path,
        )
        for container in (raw, annotated):
            predicted = container.with_predictions(given.proba, category_config=CONFIG)
            received += [(container, given), (predicted.discretize(), given)]
        if isinstance(raw, Dataset):
            targets = raw.with_annotations(given.tables, category_config=CONFIGS)
            scored = targets.with_predictions(given.probas, category_config=CONFIGS)
            received += [(targets, given), (scored, given)]
    return received


def _runtime_class(call: str, receiver: Container, given: Arguments) -> set[str]:
    """The class that ``call`` returns, or nothing if ``receiver`` refuses it."""
    names = {"receiver": receiver, "given": given}
    try:
        return {type(eval(call, globals(), names)).__name__}
    except (TypeError, ValueError):
        return set()


def _declared_classes(calls: list[_Call], directory: Path) -> dict[_Call, set[str]]:
    """The classes basedpyright infers, or nothing where it reports an error."""
    lines = [
        *(f"from {module} import *" for module in (__name__, *CONTAINER_MODULES)),
        *(
            f"def _(receiver: {receiver}, given: Arguments): reveal_type({call})"
            for receiver, call in calls
        ),
    ]
    first_call = len(lines) - len(calls)
    script = directory / "calls.py"
    _ = script.write_text("\n".join(lines))
    settings = {
        "extraPaths": [str(PYTHON)],
        "typeCheckingMode": "standard",
    }
    _ = (directory / "pyrightconfig.json").write_text(json.dumps(settings))
    command: list[Path | str] = [sys.executable, "-m", "basedpyright", "--outputjson"]
    command += ["--pythonpath", sys.executable, "--project", directory]
    output = subprocess.run(command, capture_output=True, text=True, check=False).stdout

    declared: dict[_Call, set[str]] = {}
    refused: set[_Call] = set()
    for diagnostic in json.loads(output)["generalDiagnostics"]:
        line = diagnostic["range"]["start"]["line"]
        assert line >= first_call, diagnostic["message"]
        call = calls[line - first_call]
        if diagnostic["severity"] == "error":
            refused.add(call)
        elif revealed := re.match(r'Type of ".*" is "(.*)"', diagnostic["message"]):
            declared[call] = set(revealed[1].split(" | "))
    return declared | dict.fromkeys(refused, set[str]())


def _method(call: str) -> str:
    """The method of the receiver that ``call`` is about."""
    method = re.match(r"receiver\.(\w+)", call)
    return method[1] if method else "__iter__"


def test_methods_return_the_declared_class(tmp_path: Path) -> None:
    path = tmp_path / "view.arrow"
    view = make_track_view([(0, actor, [0.0, 1.0, 2.0]) for actor in ACTORS])
    view.as_collection().to_store().to_file(path)

    returned: dict[_Call, set[str]] = defaultdict(set)
    transitions: set[tuple[str, str]] = set()
    for element_type in ELEMENT_TYPES:
        for receiver, given in _receivers(element_type, view, path):
            container = type(receiver)
            transitions |= {
                (container.__name__, name)
                for name, member in inspect.getmembers(container, callable)
                if name == "__iter__"
                or (not name.startswith("_") and _returns_a_container(member))
            }
            has_targets = isinstance(receiver, MultiTargetDataset)
            for call in MULTI_TARGET_CALLS if has_targets else CALLS:
                if hasattr(container, _method(call)):
                    classes = _runtime_class(call, receiver, given)
                    returned[container.__name__, call] |= classes

    assert len({receiver for receiver, _ in returned}) == 18
    assert transitions <= {(receiver, _method(call)) for receiver, call in returned}
    accepted = {call for (_, call), classes in returned.items() if classes}
    assert accepted == {*CALLS, *MULTI_TARGET_CALLS}
    assert _declared_classes(list(returned), tmp_path) == returned


def test_iterators_are_generic_at_runtime() -> None:
    assert get_args(DatasetIterator[Group]) == (Group,)
    assert get_args(GroupIterator[Individual]) == (Individual,)


def _returns_a_container(method: Callable[..., object]) -> bool:
    returns = str(inspect.signature(method).return_annotation)
    return re.search(r"(Individual|Dyad|Group|Dataset|Self)\b", returns) is not None
