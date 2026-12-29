"""``group_by``: the blocks a split, a k-fold and a cross-prediction keep together."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from collections.abc import Callable, Hashable
from decimal import Decimal
from random import Random
from typing import override

import numpy as np
import pytest

from tests._columns import build_dyad_annotations
from tests._paths import PYTHON
from tests.containers.conftest import CHASE_CONFIG, make_quantized
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import CategoryConfig
from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
)
from vassi.containers.multi_target import MultiTargetDataset
from vassi.containers.protocols import SamplingFn, ensure_valid_classifier
from vassi.containers.sampling import KernelExtractor
from vassi.containers.scoping import grouping_scope, selection_scope


class _Missing:
    """A missing value like ``pandas.NA``: a comparison with it has no truth value."""

    @override
    def __eq__(self, other: object) -> _Missing:  # pyright: ignore[reportIncompatibleMethodOverride]
        return self

    def __bool__(self) -> bool:
        raise TypeError("the truth value of <NA> is ambiguous")

    @override
    def __hash__(self) -> int:
        return 0

    @override
    def __str__(self) -> str:
        return "<NA>"


#: A key that every scope takes. Its ids are encoded at use.
_Key = tuple[str, str]

SCOPES = [
    grouping_scope.Actor,
    grouping_scope.Recipient,
    grouping_scope.Dyad,
    grouping_scope.Group,
]


def _two_cohorts() -> grouping_scope.Actor:
    """Actors 0 and 1 as one block, actors 2 and 3 as another."""
    return grouping_scope.Actor({0: "left", 1: "left", 2: "right", 3: "right"})


def _blocks_of_folds(
    folds: list[tuple[AnnotatedDataset, AnnotatedDataset]],
) -> list[set[tuple[int | str, int | str]]]:
    return [set(test.actors) for _, test in folds]


class TestBlocksStayWhole:
    def test_actor_grouping_puts_a_block_in_one_fold(
        self, annotated: AnnotatedDataset
    ) -> None:
        by_cohort = _two_cohorts()
        folds = annotated.k_fold(2, group_by=by_cohort, random_state=0)

        left = {(0, 0), (0, 1)}
        right = {(1, 2), (1, 3)}
        for test_actors in _blocks_of_folds(list(folds)):
            assert test_actors in (left, right)

    def test_group_grouping_holds_a_whole_group_out(
        self, annotated: AnnotatedDataset
    ) -> None:
        by_group = grouping_scope.Group({0: "morning", 1: "afternoon"})
        folds = annotated.k_fold(2, group_by=by_group, random_state=0)

        for test_actors in _blocks_of_folds(list(folds)):
            groups = {group for group, _ in test_actors}
            assert len(groups) == 1, "a fold holds out one whole group"

    def test_recipient_grouping_reads_the_partner_side(
        self, annotated_dyad_dataset_with_named_groups: AnnotatedDataset
    ) -> None:
        # Each actor takes the block its only partner names, so "alice" lands
        # in bob's block and "bob" in alice's.
        by_partner = grouping_scope.Recipient({"alice": "p", "bob": "q"})
        folds = annotated_dyad_dataset_with_named_groups.k_fold(
            2, group_by=by_partner, random_state=0
        )

        for test_actors in _blocks_of_folds(list(folds)):
            actors = {actor for _, actor in test_actors}
            assert len(actors) == 1, "one block holds one actor across both sessions"
            assert len(test_actors) == 2

    def test_dyad_grouping_reads_the_ordered_pair(
        self, annotated_dyad_dataset_with_named_groups: AnnotatedDataset
    ) -> None:
        by_pair = grouping_scope.Dyad({("alice", "bob"): "p", ("bob", "alice"): "q"})
        folds = annotated_dyad_dataset_with_named_groups.k_fold(
            2, group_by=by_pair, random_state=0
        )

        for test_actors in _blocks_of_folds(list(folds)):
            actors = {actor for _, actor in test_actors}
            assert len(actors) == 1
            assert len(test_actors) == 2

    def test_split_meets_the_size_only_as_closely_as_blocks_allow(
        self, annotated: AnnotatedDataset
    ) -> None:
        by_cohort = _two_cohorts()
        train, _ = annotated.split(3, group_by=by_cohort, random_state=0)

        assert len(set(train.actors)) == 2, "two-actor blocks cannot reach three"

    def test_split_takes_whole_blocks(self, annotated: AnnotatedDataset) -> None:
        by_cohort = _two_cohorts()
        train, test = annotated.split(2, group_by=by_cohort, random_state=0)

        assert set(train.actors) in ({(0, 0), (0, 1)}, {(1, 2), (1, 3)})
        assert set(train.actors).isdisjoint(set(test.actors))


class TestRejectedGroupings:
    def test_recipient_scope_needs_a_dyadic_dataset(
        self, annotated: AnnotatedDataset
    ) -> None:
        by_partner = grouping_scope.Recipient({0: "left", 1: "left"})
        with pytest.raises(ValueError, match="Recipient"):
            _ = annotated.k_fold(2, group_by=by_partner, random_state=0)

    def test_dyad_scope_needs_a_dyadic_dataset(
        self, annotated: AnnotatedDataset
    ) -> None:
        by_pair = grouping_scope.Dyad({(0, 1): "left", (1, 0): "left"})
        with pytest.raises(ValueError, match="Dyad"):
            _ = annotated.k_fold(2, group_by=by_pair, random_state=0)

    def test_an_unmapped_actor_is_rejected(self, annotated: AnnotatedDataset) -> None:
        partial = grouping_scope.Actor({0: "left", 1: "left", 2: "right"})
        with pytest.raises(ValueError, match="has no block for actor 3 of group 1"):
            _ = annotated.k_fold(2, group_by=partial, random_state=0)

    def test_a_key_the_dataset_does_not_hold_is_rejected(
        self, annotated: AnnotatedDataset
    ) -> None:
        stray = grouping_scope.Actor(
            {0: "left", 1: "left", 2: "right", 3: "right", 9: "right"}
        )
        with pytest.raises(ValueError, match="does not contain"):
            _ = annotated.k_fold(2, group_by=stray, random_state=0)

    @pytest.mark.parametrize("scope", SCOPES, ids=lambda s: s.__name__)
    def test_a_nan_block_is_rejected_by_the_constructor(
        self, scope: Callable[[dict[_Key, Hashable]], object]
    ) -> None:
        key = ("a", "b")
        with pytest.raises(
            ValueError,
            match=r"^mapping has nan as the block of \('a', 'b'\)\. Name the block",
        ):
            _ = scope({("b", "a"): "x", key: np.nan})

    def test_a_nan_block_of_an_inner_scope_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="nan as the block of 1"):
            _ = grouping_scope.Group({0: grouping_scope.Actor({0: "x", 1: np.nan})})

    @pytest.mark.parametrize(
        ("missing", "written"),
        [
            (float("nan"), "nan"),
            (np.float32("nan"), "nan"),
            (np.datetime64("NaT"), "NaT"),
            (Decimal("NaN"), "NaN"),
            (_Missing(), "<NA>"),
            (("x", np.nan), r"\('x', nan\)"),
            ((("x", np.nan), 1), r"\(\('x', nan\), 1\)"),
        ],
        ids=[
            "float",
            "float32",
            "NaT",
            "decimal",
            "without a truth value",
            "tuple",
            "nested tuple",
        ],
    )
    def test_a_block_that_is_not_equal_to_itself_is_rejected(
        self, missing: Hashable, written: str
    ) -> None:
        with pytest.raises(ValueError, match=f"has {written} as the block of 1"):
            _ = grouping_scope.Actor({0: "x", 1: missing, 2: "y", 3: "y"})

    @pytest.mark.parametrize("scope", SCOPES, ids=lambda s: s.__name__)
    @pytest.mark.parametrize("block", [["x"], np.zeros(2)], ids=["list", "array"])
    def test_an_unhashable_block_is_rejected_by_the_constructor(
        self, scope: Callable[[dict[_Key, object]], object], block: object
    ) -> None:
        with pytest.raises(TypeError, match="unhashable"):
            _ = scope({("a", "b"): block})

    def test_one_actor_pulled_into_two_blocks_is_rejected(
        self, annotated_three_actor_dataset_with_named_groups: AnnotatedDataset
    ) -> None:
        # "alice" acts toward both "bob" and "carol", so a mapping that puts
        # those two dyads in different blocks cannot place her.
        split_alice = grouping_scope.Dyad(
            {
                ("alice", "bob"): "p",
                ("alice", "carol"): "q",
                ("bob", "alice"): "p",
                ("bob", "carol"): "p",
                ("carol", "alice"): "q",
                ("carol", "bob"): "q",
            }
        )
        expected = (
            r"^group_by gives the dyads of actor 'alice' of group 'session_a' different"
            r" blocks \('p', 'q'\)\. A split does not divide the dyads of an actor$"
        )
        with pytest.raises(ValueError, match=expected):
            _ = annotated_three_actor_dataset_with_named_groups.k_fold(
                2, group_by=split_alice, random_state=0
            )

    def test_a_recipient_scope_names_the_recipient_it_lacks(
        self, annotated_three_actor_dataset_with_named_groups: AnnotatedDataset
    ) -> None:
        # A unit takes the block its partners name, so a partner the mapping
        # skips is what the error has to report.
        short = grouping_scope.Recipient({"alice": "p", "bob": "p"})
        with pytest.raises(ValueError) as raised:
            _ = annotated_three_actor_dataset_with_named_groups.k_fold(
                2, group_by=short, random_state=0
            )

        message = str(raised.value)
        assert "grouping_scope.Recipient" in message
        assert "recipient 'carol'" in message
        assert "Every recipient of the dataset needs one" in message

    def test_a_dyad_scope_names_the_pair_it_lacks(
        self, annotated_three_actor_dataset_with_named_groups: AnnotatedDataset
    ) -> None:
        short = grouping_scope.Dyad(
            {
                ("alice", "bob"): "p",
                ("bob", "alice"): "p",
                ("bob", "carol"): "p",
                ("carol", "alice"): "p",
                ("carol", "bob"): "p",
            }
        )
        with pytest.raises(ValueError) as raised:
            _ = annotated_three_actor_dataset_with_named_groups.k_fold(
                2, group_by=short, random_state=0
            )

        message = str(raised.value)
        assert "grouping_scope.Dyad" in message
        assert "dyad ('alice', 'carol')" in message
        assert "Every dyad of the dataset needs one" in message

    def test_a_key_outside_a_categorical_id_space_is_rejected(
        self, annotated_dyad_dataset_with_named_groups: AnnotatedDataset
    ) -> None:
        # A categorical dtype rejects the label before the key can be compared
        # against the dataset's actors, and the report is the same either way.
        stray = grouping_scope.Actor({"alice": "p", "bob": "q", "dave": "r"})
        with pytest.raises(ValueError) as raised:
            _ = annotated_dyad_dataset_with_named_groups.k_fold(
                2, group_by=stray, random_state=0
            )

        message = str(raised.value)
        assert "grouping_scope.Actor" in message
        assert "'dave'" in message
        assert "does not contain" in message

    def test_a_category_the_blocks_cannot_cover_is_reported(
        self, annotated_with_scarce_b: AnnotatedDataset
    ) -> None:
        # "b" reaches actors 0 and 1, enough to fill two folds on their own,
        # and one block holds them both.
        by_cohort = _two_cohorts()
        assert len(annotated_with_scarce_b.k_fold(2, random_state=0)) == 2, (
            "ungrouped, the two actors carrying 'b' fill both folds"
        )

        with pytest.raises(ValueError) as raised:
            _ = annotated_with_scarce_b.k_fold(2, group_by=by_cohort, random_state=0)

        expected = (
            "category 'b' occurs only in 1 block of group_by ('left'),"
            " but each of the 2 parts needs it. "
        )
        assert str(raised.value).startswith(expected)

    def test_fewer_blocks_than_folds_is_rejected(
        self, annotated: AnnotatedDataset
    ) -> None:
        two_blocks = _two_cohorts()
        with pytest.raises(ValueError) as raised:
            _ = annotated.k_fold(4, group_by=two_blocks, random_state=0)

        message = str(raised.value)
        assert "group_by has 2 blocks, fewer than the 4 folds" in message

    def test_one_block_cannot_be_split_in_two(
        self, annotated: AnnotatedDataset
    ) -> None:
        one_block = grouping_scope.Group({0: "everyone", 1: "everyone"})
        with pytest.raises(ValueError) as raised:
            _ = annotated.split(2, group_by=one_block, random_state=0)

        assert str(raised.value) == (
            "group_by has 1 block, fewer than the 2 sides of a split. The actors of a"
            " block stay together"
        )

    def test_a_split_size_no_block_fits_under_is_rejected(
        self, annotated: AnnotatedDataset
    ) -> None:
        by_cohort = _two_cohorts()
        with pytest.raises(ValueError) as raised:
            _ = annotated.split(1, group_by=by_cohort, random_state=0)

        message = str(raised.value)
        assert message == (
            "size gives the first part 1 actor, but the smallest block of group_by has"
            " 2 actors. The actors of a block stay together"
        )

    def test_an_empty_mapping_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            _ = grouping_scope.Actor({})


class TestGroupQualifiedKeys:
    def test_a_pair_key_tells_two_same_numbered_actors_apart(
        self, annotated_repeated_actors: AnnotatedDataset
    ) -> None:
        crossed = grouping_scope.Actor(
            {(0, 6): "x", (0, 7): "y", (1, 6): "y", (1, 7): "x"}
        )
        folds = annotated_repeated_actors.k_fold(2, group_by=crossed, random_state=0)

        for test_actors in _blocks_of_folds(list(folds)):
            assert test_actors in ({(0, 6), (1, 7)}, {(0, 7), (1, 6)})

    def test_a_specific_actor_key_reads_as_the_pair_it_names(
        self, annotated_repeated_actors: AnnotatedDataset
    ) -> None:
        crossed = grouping_scope.Actor(
            {
                selection_scope.SpecificActor(0, 6): "x",
                selection_scope.SpecificActor(0, 7): "y",
                selection_scope.SpecificActor(1, 6): "y",
                selection_scope.SpecificActor(1, 7): "x",
            }
        )
        folds = annotated_repeated_actors.k_fold(2, group_by=crossed, random_state=0)

        for test_actors in _blocks_of_folds(list(folds)):
            assert test_actors in ({(0, 6), (1, 7)}, {(0, 7), (1, 6)})

    def test_a_group_takes_a_nested_scope_beside_a_block(
        self, annotated_repeated_actors: AnnotatedDataset
    ) -> None:
        mixed = grouping_scope.Group(
            {0: grouping_scope.Actor({6: "x", 7: "y"}), 1: "whole"}
        )
        folds = annotated_repeated_actors.k_fold(3, group_by=mixed, random_state=0)

        blocks = {frozenset(block) for block in _blocks_of_folds(list(folds))}
        assert blocks == {
            frozenset({(0, 6)}),
            frozenset({(0, 7)}),
            frozenset({(1, 6), (1, 7)}),
        }

    def test_a_dyad_scope_nests_in_a_group(
        self, annotated_dyad_dataset_with_named_groups: AnnotatedDataset
    ) -> None:
        per_session = grouping_scope.Group(
            {
                "session_a": grouping_scope.Dyad(
                    {("alice", "bob"): "p", ("bob", "alice"): "q"}
                ),
                "session_b": "r",
            }
        )
        folds = annotated_dyad_dataset_with_named_groups.k_fold(
            3, group_by=per_session, random_state=0
        )

        blocks = {frozenset(block) for block in _blocks_of_folds(list(folds))}
        assert blocks == {
            frozenset({("session_a", "alice")}),
            frozenset({("session_a", "bob")}),
            frozenset({("session_b", "alice"), ("session_b", "bob")}),
        }

    def test_a_mapping_mixing_the_two_key_spellings_is_rejected(
        self, annotated_repeated_actors: AnnotatedDataset
    ) -> None:
        mixed = grouping_scope.Actor({6: "x", (1, 7): "y"})
        with pytest.raises(TypeError) as raised:
            _ = annotated_repeated_actors.k_fold(2, group_by=mixed, random_state=0)

        assert str(raised.value) == (
            "grouping_scope.Actor has keys with and without a group, for example 6"
            " without one. Write every key the same way"
        )

    def test_a_pair_key_the_dataset_does_not_hold_names_both_parts(
        self, annotated_repeated_actors: AnnotatedDataset
    ) -> None:
        stray = grouping_scope.Actor(
            {(0, 6): "x", (0, 7): "y", (1, 6): "y", (1, 7): "x", (0, 99): "z"}
        )
        with pytest.raises(ValueError) as raised:
            _ = annotated_repeated_actors.k_fold(2, group_by=stray, random_state=0)

        message = str(raised.value)
        assert "grouping_scope.Actor" in message
        assert "(0, 99)" in message
        assert "does not contain" in message

    def test_a_qualified_key_inside_a_group_is_rejected(
        self, annotated_repeated_actors: AnnotatedDataset
    ) -> None:
        doubly_qualified = grouping_scope.Group(
            {0: grouping_scope.Actor({(0, 6): "x", (0, 7): "y"}), 1: "whole"}
        )
        with pytest.raises(TypeError) as raised:
            _ = annotated_repeated_actors.k_fold(
                3, group_by=doubly_qualified, random_state=0
            )

        assert str(raised.value) == (
            "grouping_scope.Actor inside Group takes actor ids without a group,"
            " got (0, 6). Pass the actor id alone"
        )

    def test_a_nested_scope_reports_what_it_must_cover(
        self, annotated_repeated_actors: AnnotatedDataset
    ) -> None:
        partial = grouping_scope.Group({0: grouping_scope.Actor({6: "x"}), 1: "whole"})
        with pytest.raises(ValueError) as raised:
            _ = annotated_repeated_actors.k_fold(2, group_by=partial, random_state=0)

        assert str(raised.value) == (
            "group_by scope grouping_scope.Group has no block for actor 7 of group 0."
            " Every actor of the dataset needs one"
        )

    def test_a_nested_key_the_dataset_does_not_hold_names_its_group(
        self, annotated_repeated_actors: AnnotatedDataset
    ) -> None:
        stray = grouping_scope.Group(
            {0: grouping_scope.Actor({6: "x", 7: "y", 99: "z"}), 1: "whole"}
        )
        with pytest.raises(ValueError) as raised:
            _ = annotated_repeated_actors.k_fold(2, group_by=stray, random_state=0)

        assert str(raised.value) == (
            "group_by scope grouping_scope.Group maps 99 of group 0,"
            " which the dataset does not contain"
        )

    def test_a_group_inside_a_group_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="nests one level"):
            _ = grouping_scope.Group({0: grouping_scope.Group({0: "x"})})


class TestCrossPrediction:
    def test_k_fold_predict_takes_a_grouping(
        self,
        annotated: AnnotatedDataset,
        keypoint_extractor_and_sampling_fn: tuple[
            KernelExtractor,
            SamplingFn[AnnotatedDataset, KernelExtractor, CategoryConfig],
        ],
    ) -> None:
        from sklearn.tree import DecisionTreeClassifier

        extractor, sampling_fn = keypoint_extractor_and_sampling_fn

        predicted = annotated.k_fold_predict(
            2,
            ensure_valid_classifier(DecisionTreeClassifier(random_state=42)),
            extractor,
            sampling_fn,
            group_by=grouping_scope.Group({0: "morning", 1: "afternoon"}),
            random_state=42,
        )
        assert isinstance(predicted, AnnotatedPredictedDataset)
        assert predicted.y_proba.shape[0] == annotated.num_samples


_ACTOR_KEYS: dict[int, int] = {0: 1, 1: 1, 2: 2}
_RECIPIENT_KEYS: dict[int, int] = {0: 1, 1: 1, 2: 2}
_GROUP_KEYS: dict[int, int] = {0: 1, 1: 2}
_DYAD_KEYS: dict[tuple[int, int], int] = {(0, 1): 1, (1, 2): 2}

_ACTOR_PAIRS: dict[tuple[int, int], int] = {(0, 6): 1, (1, 6): 2}
_ACTOR_SPECIFIC: dict[selection_scope.SpecificActor, int] = {
    selection_scope.SpecificActor(0, 6): 1,
    selection_scope.SpecificActor(1, 6): 2,
}

_ACTOR_LABELS: dict[str, int] = {"alice": 1, "bob": 1, "carol": 2}
_RECIPIENT_LABELS: dict[str, int] = {"alice": 1, "bob": 1, "carol": 2}
_GROUP_LABELS: dict[str, int] = {"session_a": 1, "session_b": 2}
_DYAD_LABELS: dict[tuple[str, str], int] = {("alice", "bob"): 1, ("bob", "carol"): 2}


class TestKeyTyping:
    @pytest.mark.parametrize(
        "build",
        [
            lambda: grouping_scope.Actor(_ACTOR_KEYS),
            lambda: grouping_scope.Recipient(_RECIPIENT_KEYS),
            lambda: grouping_scope.Group(_GROUP_KEYS),
            lambda: grouping_scope.Dyad(_DYAD_KEYS),
            lambda: grouping_scope.Actor(_ACTOR_LABELS),
            lambda: grouping_scope.Recipient(_RECIPIENT_LABELS),
            lambda: grouping_scope.Group(_GROUP_LABELS),
            lambda: grouping_scope.Dyad(_DYAD_LABELS),
            lambda: grouping_scope.Actor(_ACTOR_PAIRS),
            lambda: grouping_scope.Recipient(_ACTOR_PAIRS),
            lambda: grouping_scope.Actor(_ACTOR_SPECIFIC),
            lambda: grouping_scope.Recipient(_ACTOR_SPECIFIC),
        ],
        ids=[
            "Actor",
            "Recipient",
            "Group",
            "Dyad",
            "Actor-str",
            "Recipient-str",
            "Group-str",
            "Dyad-str",
            "Actor-pair",
            "Recipient-pair",
            "Actor-specific",
            "Recipient-specific",
        ],
    )
    def test_accepts_a_dict_without_widening_the_key_to_int_or_str(
        self,
        build: Callable[
            [],
            grouping_scope.Actor
            | grouping_scope.Recipient
            | grouping_scope.Group
            | grouping_scope.Dyad,
        ],
    ) -> None:
        # a module-level constant carries its own declared type into the
        # call, so basedpyright checks that type against the parameter
        # instead of inferring a type from an inline literal.
        assert len(build()) > 0


type _Scope = (
    grouping_scope.Actor
    | grouping_scope.Recipient
    | grouping_scope.Dyad
    | grouping_scope.Group
)
type _Entries[K] = list[tuple[K, str]]

#: Six cages of two mice.
CAGES = [f"cage_{i}" for i in range(6)]
MICE = {cage: (f"mouse_{i}", f"mouse_{11 - i}") for i, cage in enumerate(CAGES)}
NAMES = sorted(name for mice in MICE.values() for name in mice)
PAIRS = [pair for a, b in MICE.values() for pair in ((a, b), (b, a))]


def _mice() -> tuple[AnnotatedDataset, MultiTargetDataset]:
    """Dyads in which every mouse chases the other one of its cage."""
    track = make_quantized([0.0, 1.0, 2.0], [0.0, 0.0, 0.0])
    dataset = Dataset.from_trajectories(
        {cage: dict.fromkeys(mice, track) for cage, mice in MICE.items()},
        group_dtype=CategoricalDType(CAGES),
        actor_dtype=CategoricalDType(NAMES),
        element_type="dyad",
    )
    table = build_dyad_annotations(
        [(actor, recipient, 1, 1, "chase") for actor, recipient in PAIRS],
        CHASE_CONFIG.categories,
        group_values=[cage for cage in CAGES for _ in range(2)],
    )
    targets = ("first", "second")
    return (
        dataset.with_annotations(table, category_config=CHASE_CONFIG),
        dataset.with_annotations(
            dict.fromkeys(targets, table),
            category_config=dict.fromkeys(targets, CHASE_CONFIG),
        ),
    )


def _test_sides(group_by: _Scope) -> list[list[tuple[int | str, int | str]]]:
    """The actors on every test side of splits and folds, under several seeds."""
    sides: list[list[tuple[int | str, int | str]]] = []
    for dataset in _mice():
        for seed in range(4):
            _, test = dataset.split(0.5, group_by=group_by, random_state=seed)
            folds = dataset.k_fold(3, group_by=group_by, random_state=seed)
            tests = [test, *(test for _, test in folds)]
            sides.extend(sorted(part.actors) for part in tests)
    return sides


def _shuffled[K](entries: _Entries[K], rng: Random) -> dict[K, str]:
    return dict(rng.sample(entries, len(entries)))


def _by_cage(rng: Random) -> grouping_scope.Group:
    """Every second cage as a block, and the mice of the others one by one."""
    cages: list[tuple[str, str | grouping_scope.Actor]] = [
        (
            cage,
            grouping_scope.Actor(_shuffled([(name, name) for name in mice], rng))
            if i % 2
            else cage,
        )
        for i, (cage, mice) in enumerate(MICE.items())
    ]
    return grouping_scope.Group(dict(rng.sample(cages, len(cages))))


#: Every scope, written in the order that a generator gives.
WRITTEN: dict[str, Callable[[Random], _Scope]] = {
    "Actor": lambda rng: grouping_scope.Actor(
        _shuffled([(name, name) for name in NAMES], rng)
    ),
    "Actor by pair": lambda rng: grouping_scope.Actor(
        _shuffled([((c, name), name) for c in CAGES for name in MICE[c]], rng)
    ),
    "Actor by SpecificActor": lambda rng: grouping_scope.Actor(
        _shuffled(
            [
                (selection_scope.SpecificActor(c, name), name)
                for c in CAGES
                for name in MICE[c]
            ],
            rng,
        )
    ),
    "Recipient": lambda rng: grouping_scope.Recipient(
        _shuffled([(name, name) for name in NAMES], rng)
    ),
    "Dyad": lambda rng: grouping_scope.Dyad(
        _shuffled([(pair, pair[0]) for pair in PAIRS], rng)
    ),
    "Group": lambda rng: grouping_scope.Group(
        _shuffled([(cage, cage) for cage in CAGES], rng)
    ),
    "Group with nested scopes": _by_cage,
}


@pytest.mark.parametrize("written", WRITTEN.values(), ids=WRITTEN)
def test_the_order_of_a_mapping_has_no_effect(
    written: Callable[[Random], _Scope],
) -> None:
    expected = _test_sides(written(Random(0)))
    for seed in range(1, 5):
        assert _test_sides(written(Random(seed))) == expected


def test_the_names_of_the_blocks_have_no_effect() -> None:
    by_number = grouping_scope.Actor({name: i // 2 for i, name in enumerate(NAMES)})
    by_tuple = grouping_scope.Actor(
        {name: ("block", -(i // 2)) for i, name in enumerate(NAMES)}
    )
    assert _test_sides(by_tuple) == _test_sides(by_number)


@pytest.mark.parametrize("written", WRITTEN.values(), ids=WRITTEN)
def test_a_pickled_scope_splits_the_same_way(
    written: Callable[[Random], _Scope],
) -> None:
    scope = written(Random(0))
    loaded: object = pickle.loads(pickle.dumps(scope))
    assert isinstance(loaded, type(scope))
    assert _test_sides(loaded) == _test_sides(scope)


_NESTED: dict[str, Hashable | grouping_scope.Actor] = {
    "cage_0": grouping_scope.Actor({"mouse_0": 0}),
    "cage_1": 1,
}


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        (grouping_scope.Actor(_ACTOR_SPECIFIC), _ACTOR_SPECIFIC),
        (grouping_scope.Recipient(_ACTOR_PAIRS), _ACTOR_PAIRS),
        (grouping_scope.Dyad(_DYAD_KEYS), _DYAD_KEYS),
        (grouping_scope.Group(_NESTED), _NESTED),
    ],
    ids=["Actor", "Recipient", "Dyad", "Group"],
)
def test_mapping_returns_a_new_dict(
    scope: _Scope, expected: dict[object, object]
) -> None:
    mapping = scope.mapping
    assert mapping == expected
    mapping.clear()
    assert scope.mapping == expected


def print_sides_by_set() -> None:
    """Print the sides for a mapping in the order of a set of strings."""
    animals = {name: name for _, name in _mice()[0].actors}
    print(_test_sides(grouping_scope.Actor(animals)))


def test_the_hash_seed_has_no_effect() -> None:
    call = f"from {__name__} import print_sides_by_set as call; call()"
    printed = {
        subprocess.run(
            [sys.executable, "-c", call],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            cwd=PYTHON,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        for seed in range(3)
    }
    assert len(printed) == 1
