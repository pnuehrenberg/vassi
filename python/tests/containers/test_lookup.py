"""Ids that a group or dataset does not have."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

from tests.containers.conftest import CHASE_CONFIG, make_quantized
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers.dataset import Dataset
from vassi.containers.group import Group
from vassi.containers.multi_target import MultiTargetDataset
from vassi.containers.scoping import interaction_scope, selection_scope
from vassi.trajectory.trajectory import QuantizedTrajectoryView


def _dataset(
    ids: tuple[int | str, ...], listed: type[int] | CategoricalDType
) -> Dataset:
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        actor: make_quantized([0.0, 1.0], [0.0, 0.0]) for actor in ids
    }
    return Dataset.from_trajectories(
        {ids[0]: trajectories},
        group_dtype=listed,
        actor_dtype=listed,
        element_type="dyad",
    )


#: "spare" is a label of the ids that names nothing in the data.
LABELED = _dataset(("mouse", "rat"), CategoricalDType(["mouse", "rat", "spare"]))
NUMBERED = _dataset((1, 2), int)


def _targets() -> MultiTargetDataset:
    uniform = np.zeros((LABELED.num_samples, 2))
    table = LABELED.with_predictions(uniform, category_config=CHASE_CONFIG).discretize()
    observations = table.predictions.select_metadata_columns(
        ["category", "group", "actor", "recipient"]
    )
    return LABELED.with_annotations(
        {"chase": observations}, category_config={"chase": CHASE_CONFIG}
    )


@pytest.mark.parametrize("key", ["nope", "spare"])
def test_get_with_a_label_that_nothing_has(key: str) -> None:
    group = LABELED.get("mouse")
    calls: list[tuple[Callable[[], object], object]] = [
        (lambda: LABELED.get(key), key),
        (lambda: group.get(("mouse", key)), ("mouse", key)),
        (lambda: group.get((key, "rat")), (key, "rat")),
    ]
    for call, written in calls:
        with pytest.raises(KeyError) as raised:
            _ = call()
        assert raised.value.args == (written,)


def test_get_with_an_integer_that_nothing_has() -> None:
    for call in (lambda: NUMBERED.get(7), lambda: NUMBERED.get(1).get((1, 7))):
        with pytest.raises(KeyError, match="7"):
            _ = call()


def test_a_numpy_integer_is_an_id() -> None:
    first, second = cast("list[int]", list(np.unique(np.array([2, 1, 2]))))
    assert NUMBERED.get(first).get((first, second)).num_samples == 2
    assert NUMBERED.with_selection([(first, second)]).num_samples == 2


@pytest.mark.parametrize("key", [True, np.True_, 1.0, np.float64(1.0)])
def test_a_value_that_is_no_integer_is_not_an_id(key: object) -> None:
    with pytest.raises(TypeError) as raised:
        _ = NUMBERED.get(cast("int", key))
    expected = f"key: {key!r} is no group id; the group ids are integers"
    assert str(raised.value) == expected


def test_get_in_a_group_of_individuals() -> None:
    group = Group.from_trajectories(
        {"mouse": make_quantized([0.0, 1.0], [0.0, 0.0])},
        actor_dtype=CategoricalDType(["mouse", "spare"]),
        element_type="individual",
    )
    assert group.get("mouse").num_samples == 2
    for key in ("nope", "spare"):
        with pytest.raises(KeyError, match=key):
            _ = group.get(key)


def test_get_with_a_key_of_another_kind() -> None:
    listed = "the group ids are 'mouse', 'rat', 'spare'"
    with pytest.raises(TypeError, match=f"^key: 1 is no group id; {listed}$"):
        _ = LABELED.get(1)
    with pytest.raises(TypeError, match="'mouse' is no group id"):
        _ = NUMBERED.get("mouse")
    with pytest.raises(TypeError, match="^key: '2' is no recipient id"):
        _ = NUMBERED.get(1).get((1, "2"))
    with pytest.raises(TypeError, match="tuple"):
        _ = NUMBERED.get(1).get(1)
    with pytest.raises(ValueError, match="exactly 2"):
        _ = NUMBERED.get(1).get((1, 2, 3))  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "actors",
    [
        ["nope"],
        ["mouse", "nope"],
        [selection_scope.Actor("nope")],
        [("mouse", "nope")],
        [("nope", "mouse")],
        [selection_scope.SpecificActor("mouse", "nope")],
        [selection_scope.Group({"nope": ["mouse"]})],
        [selection_scope.Group({"mouse": ["nope"]})],
    ],
    ids=repr,
)
def test_a_selection_refuses_an_unknown_label(actors: list[str]) -> None:
    for container in (LABELED, _targets()):
        with pytest.raises(KeyError) as raised:
            _ = container.with_selection(actors)
        message = str(raised.value.args[0])
        listed = (
            r"'nope' is no (actor|group) id; the \1 ids are 'mouse', 'rat', 'spare'"
        )
        assert re.fullmatch(rf"[\w.]+: {listed}", message), message


def test_a_selection_in_a_group_refuses_an_unknown_label() -> None:
    group = LABELED.get("mouse")
    for actor in ("nope", selection_scope.Actor("nope")):
        with pytest.raises(KeyError, match="'nope' is no actor id; the actor ids are"):
            _ = group.with_selection(["mouse", actor])


def test_a_selection_skips_an_id_that_the_type_can_hold() -> None:
    assert len(LABELED.with_selection(["mouse", "spare"])) == 1
    assert len(NUMBERED.with_selection([1, 7])) == 1
    assert len(NUMBERED.get(1).with_selection([1, 7])) == 1


@pytest.mark.parametrize("within", ["dataset", "group"])
def test_a_selection_without_elements_says_why(within: str) -> None:
    labeled = LABELED if within == "dataset" else LABELED.get("mouse")
    numbered = NUMBERED if within == "dataset" else NUMBERED.get(1)
    available = "The property actors has the ids that can be selected$"
    for container, actor in ((labeled, "spare"), (numbered, 7)):
        message = (
            "^none of the given actors is the actor of an element, for example "
            f"{actor!r}. "
        )
        with pytest.raises(ValueError, match=message + available):
            _ = container.with_selection([actor])
    message = "^actors has the actor of every element, and discard=True removes all"
    for container, actors in ((labeled, ["mouse", "rat"]), (numbered, [1, 2])):
        with pytest.raises(ValueError, match=message):
            _ = container.with_selection(actors, discard=True)


@pytest.mark.parametrize("discard", [False, True])
def test_a_selector_that_names_a_group_has_to_match(discard: bool) -> None:
    for selector, group, actor in (
        (("mouse", "spare"), "mouse", "spare"),
        (("spare", "mouse"), "spare", "mouse"),
        (selection_scope.SpecificActor("mouse", "spare"), "mouse", "spare"),
        (selection_scope.Group({"spare": ["mouse"]}), "spare", "mouse"),
    ):
        expected = f"actor '{actor}' not found in group '{group}'"
        with pytest.raises(KeyError, match=expected):
            _ = LABELED.with_selection(["mouse", selector], discard=discard)


def test_a_selection_needs_a_selector() -> None:
    for container in (LABELED, LABELED.get("mouse")):
        with pytest.raises(ValueError, match="^actors is empty. Name at least one"):
            _ = container.with_selection([])


@pytest.mark.parametrize("actors", [selection_scope.Actor("mouse"), 3, None], ids=repr)
def test_a_selection_without_a_list_asks_for_one(actors: object) -> None:
    message = (
        f"actors must be an iterable of ids, got {actors!r}. Pass a list, also for a "
        "single actor"
    )
    for container in (LABELED, LABELED.get("mouse")):
        with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
            _ = container.with_selection(cast("list[str]", actors))


def test_a_selection_names_the_value_that_is_no_id() -> None:
    labeled: list[object] = [interaction_scope.ThisDyad("chase"), 1]
    for value in labeled:
        for container in (LABELED, LABELED.get("mouse")):
            with pytest.raises(TypeError) as raised:
                _ = container.with_selection(cast("list[str]", [value]))
            assert str(raised.value) == (
                f"{type(container).__name__}.with_selection: {value!r} is no actor id;"
                " the actor ids are 'mouse', 'rat', 'spare'"
            )
    nested = selection_scope.Group({"1": [1]})
    expected = "^Dataset.with_selection: '1' is no group id; the group ids are integers"
    with pytest.raises(TypeError, match=expected):
        _ = NUMBERED.with_selection([nested])


def test_trajectories_name_the_key_that_is_no_id() -> None:
    track = make_quantized([0.0, 1.0], [0.0, 0.0])
    expected = "^trajectories: 'a' is no actor id; the actor ids are integers$"
    with pytest.raises(TypeError, match=expected):
        _ = Group.from_trajectories(
            {"a": track}, actor_dtype=int, element_type="individual"
        )
    with pytest.raises(ValueError, match="'b' is no group id; the group ids are 'a'$"):
        _ = Dataset.from_trajectories(
            {"b": {0: track}},
            group_dtype=CategoricalDType(["a"]),
            actor_dtype=int,
            element_type="individual",
        )
