"""Tests for source_scope, interaction_scope, selection_scope types."""

from __future__ import annotations

import pickle
import types
from collections.abc import Iterable
from typing import final, override

import numpy as np
import pytest

from vassi.containers.sampling import KernelExtractor
from vassi.containers.scoping import grouping_scope
from vassi.containers.scoping.interaction_scope import AnyDyad, ThisDyad
from vassi.containers.scoping.selection_scope import Actor as SelectionActor
from vassi.containers.scoping.selection_scope import Group as SelectionGroup
from vassi.containers.scoping.selection_scope import SpecificActor
from vassi.containers.scoping.source_scope import Actor, Dyad, Global, Group, Recipient
from vassi.postural_features.expressions.temporal import Point

_Array3 = np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
_Array2 = np.ndarray[tuple[int, int], np.dtype[np.float64]]
_Array1 = np.ndarray[tuple[int], np.dtype[np.float64]]

# Evaluated at import, like a consumer's module-level type alias over the five
# source scopes.
_SOURCE_SCOPE_UNION: types.UnionType = (
    Global[_Array2]
    | Actor[_Array2]
    | Recipient[_Array2]
    | Dyad[_Array2]
    | Group[_Array2]
)

type _GroupingScopeClass = (
    type[grouping_scope.Actor]
    | type[grouping_scope.Recipient]
    | type[grouping_scope.Dyad]
    | type[grouping_scope.Group]
)

type _SelectionScopeClass = (
    type[SelectionActor] | type[SpecificActor] | type[SelectionGroup]
)


class TestSourceScope:
    def test_global(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        g = Global(data)
        assert isinstance(g, Global)
        assert "Global" in repr(g)

    def test_actor(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        a = Actor({0: data, 1: data})
        assert isinstance(a, Actor)
        assert "Actor" in repr(a)

    def test_recipient(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        r = Recipient({0: data})
        assert isinstance(r, Recipient)
        assert "Recipient" in repr(r)

    def test_dyad(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        d = Dyad({(0, 1): data})
        assert isinstance(d, Dyad)
        assert "Dyad" in repr(d)

    def test_group(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        g = Group({0: Global(data)})
        assert isinstance(g, Group)
        assert "Group" in repr(g)

    # --- identity-eq and hashability ---

    def test_identity_eq_global(self) -> None:
        """Global compares by identity: an instance equals itself."""
        data = np.zeros((10, 5, 3), dtype=np.float64)
        g = Global(data)
        assert g == g

    def test_identity_neq_global(self) -> None:
        """Separately-constructed Global instances with the same data are not equal."""
        data = np.zeros((10, 5, 3), dtype=np.float64)
        assert Global(data) != Global(data)

    def test_identity_eq_actor(self) -> None:
        """Actor compares by identity."""
        data = np.zeros((10, 5, 3), dtype=np.float64)
        a = Actor({0: data})
        assert a == a

    def test_identity_neq_actor(self) -> None:
        """Separately-constructed Actor instances with equal contents are not equal."""
        data = np.zeros((10, 5, 3), dtype=np.float64)
        assert Actor({0: data}) != Actor({0: data})

    def test_identity_eq_recipient(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        r = Recipient({0: data})
        assert r == r

    def test_identity_neq_recipient(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        assert Recipient({0: data}) != Recipient({0: data})

    def test_identity_eq_dyad(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        d = Dyad({(0, 1): data})
        assert d == d

    def test_identity_neq_dyad(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        assert Dyad({(0, 1): data}) != Dyad({(0, 1): data})

    def test_identity_eq_group(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        g = Group({0: Global(data)})
        assert g == g

    def test_identity_neq_group(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        assert Group({0: Global(data)}) != Group({0: Global(data)})

    def test_hashable_global(self) -> None:
        """Two distinct Global instances with equal content land as two set entries."""
        data = np.zeros((10, 5, 3), dtype=np.float64)
        g1 = Global(data)
        g2 = Global(data)
        assert hash(g1) != 0 or hash(g2) != 0  # smoke: hash() does not raise
        s: set[Global[_Array3]] = {g1, g2}
        assert len(s) == 2
        assert g1 in s and g2 in s

    def test_hashable_actor(self) -> None:
        """Two distinct Actor instances with equal content land as two set entries."""
        data = np.zeros((10, 5, 3), dtype=np.float64)
        a1 = Actor({0: data})
        a2 = Actor({0: data})
        assert hash(a1) != 0 or hash(a2) != 0
        s: set[Actor[_Array3]] = {a1, a2}
        assert len(s) == 2
        assert a1 in s and a2 in s

    def test_hashable_recipient(self) -> None:
        """Two distinct Recipient instances with equal content land as two entries."""
        data = np.zeros((10, 5, 3), dtype=np.float64)
        r1 = Recipient({0: data})
        r2 = Recipient({0: data})
        assert hash(r1) != 0 or hash(r2) != 0
        s: set[Recipient[_Array3]] = {r1, r2}
        assert len(s) == 2
        assert r1 in s and r2 in s

    def test_hashable_dyad(self) -> None:
        """Two distinct Dyad instances with equal content land as two set entries."""
        data = np.zeros((10, 5, 3), dtype=np.float64)
        d1 = Dyad({(0, 1): data})
        d2 = Dyad({(0, 1): data})
        assert hash(d1) != 0 or hash(d2) != 0
        s: set[Dyad[_Array3]] = {d1, d2}
        assert len(s) == 2
        assert d1 in s and d2 in s

    def test_hashable_group(self) -> None:
        """Two distinct Group instances with equal content land as two set entries."""
        data = np.zeros((10, 5, 3), dtype=np.float64)
        g1 = Group({0: Global(data)})
        g2 = Group({0: Global(data)})
        assert hash(g1) != 0 or hash(g2) != 0
        s: set[Group[_Array3]] = {g1, g2}
        assert len(s) == 2
        assert g1 in s and g2 in s

    # --- len ---

    def test_len_actor(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        assert len(Actor({0: data, 1: data})) == 2

    def test_len_recipient(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        assert len(Recipient({0: data})) == 1

    def test_len_dyad(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        assert len(Dyad({(0, 1): data, (1, 2): data})) == 2

    def test_len_group(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        assert len(Group({0: Global(data), 1: Global(data)})) == 2

    # --- non-dict mapping constructors ---

    def test_actor_from_mapping_proxy(self) -> None:
        """Actor accepts a MappingProxyType (non-dict Mapping)."""
        data = np.zeros((10, 5, 3), dtype=np.float64)
        d: dict[int | str, _Array3] = {0: data, 1: data}
        proxy = types.MappingProxyType(d)
        a = Actor(proxy)
        assert isinstance(a, Actor)
        assert len(a) == 2

    def test_recipient_from_mapping_proxy(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        d: dict[int | str, _Array3] = {0: data}
        proxy = types.MappingProxyType(d)
        r = Recipient(proxy)
        assert isinstance(r, Recipient)
        assert len(r) == 1

    def test_dyad_from_mapping_proxy(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        d: dict[tuple[int | str, int | str], _Array3] = {(0, 1): data}
        proxy = types.MappingProxyType(d)
        dyad = Dyad(proxy)
        assert isinstance(dyad, Dyad)
        assert len(dyad) == 1

    def test_group_from_mapping_proxy(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        d: dict[
            int | str,
            Global[_Array3] | Actor[_Array3] | Recipient[_Array3] | Dyad[_Array3],
        ] = {0: Global(data)}
        proxy = types.MappingProxyType(d)
        g = Group(proxy)
        assert isinstance(g, Group)
        assert len(g) == 1

    def test_actor_custom_mapping(self) -> None:
        """Actor accepts a genuine non-dict collections.abc.Mapping subclass."""
        import collections.abc

        @final
        class PairMapping(collections.abc.Mapping[int | str, _Array3]):
            """Mapping backed by a list of (key, value) pairs, not a dict subclass."""

            _pairs: list[tuple[int | str, _Array3]]

            def __init__(self, pairs: list[tuple[int | str, _Array3]]) -> None:
                self._pairs = pairs

            @override
            def __getitem__(self, key: int | str) -> _Array3:
                for k, v in self._pairs:
                    if k == key:
                        return v
                raise KeyError(key)

            @override
            def __iter__(self) -> collections.abc.Iterator[int | str]:
                return (k for k, _ in self._pairs)

            @override
            def __len__(self) -> int:
                return len(self._pairs)

        data = np.zeros((10, 5, 3), dtype=np.float64)
        m = PairMapping([(0, data), (1, data)])
        a = Actor(m)
        assert isinstance(a, Actor)
        assert len(a) == 2

    def test_actor_plain_dict(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        a = Actor({0: data, 1: data})
        assert isinstance(a, Actor)
        assert len(a) == 2

    def test_recipient_plain_dict(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        r = Recipient({0: data})
        assert isinstance(r, Recipient)
        assert len(r) == 1

    def test_dyad_plain_dict(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        d = Dyad({(0, 1): data, (1, 2): data})
        assert isinstance(d, Dyad)
        assert len(d) == 2

    def test_group_plain_dict(self) -> None:
        data = np.zeros((10, 5, 3), dtype=np.float64)
        g = Group({0: Global(data)})
        assert isinstance(g, Group)
        assert len(g) == 1

    def test_actor_empty_mapping_raises(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            _ = Actor({})

    def test_recipient_empty_mapping_raises(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            _ = Recipient({})

    def test_dyad_empty_mapping_raises(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            _ = Dyad({})

    def test_group_empty_mapping_raises(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            _ = Group({})


class TestInteractionScope:
    def test_this_dyad(self) -> None:
        td = ThisDyad("a", "b")
        assert isinstance(td, ThisDyad)
        assert "ThisDyad" in repr(td)

    def test_any_dyad(self) -> None:
        ad = AnyDyad("a", "b")
        assert isinstance(ad, AnyDyad)
        assert "AnyDyad" in repr(ad)


class TestSelectionScope:
    def test_actor(self) -> None:
        a = SelectionActor(0)
        assert isinstance(a, SelectionActor)
        assert "Actor" in repr(a)

    def test_specific_actor(self) -> None:
        sa = SpecificActor(0, 1)
        assert isinstance(sa, SpecificActor)
        assert "SpecificActor" in repr(sa)

    def test_the_ids_can_be_read(self) -> None:
        assert SelectionActor("resident").actor == "resident"
        specific = SpecificActor("cage_1", 6)
        assert (specific.group, specific.actor) == ("cage_1", 6)

    @pytest.mark.parametrize(
        "scope", [SelectionActor("resident"), SpecificActor("cage_1", 6)], ids=repr
    )
    def test_a_pickled_scope_compares_equal(
        self, scope: SelectionActor | SpecificActor
    ) -> None:
        loaded: object = pickle.loads(pickle.dumps(scope))
        assert loaded == scope


_QUALIFIED_SOURCES: dict[tuple[int, int], _Array3] = {
    (0, 6): np.zeros((5, 1, 2), dtype=np.float64),
    (1, 6): np.zeros((5, 1, 2), dtype=np.float64),
}


class TestSelectionGroup:
    def test_a_generator_builds_the_scope_its_list_builds(self) -> None:
        listed = SelectionGroup({0: [1, 2], 1: "resident"})
        generated = SelectionGroup({0: (i for i in (1, 2)), 1: "resident"})
        # Comparing reads the ids and leaves them in place.
        for _ in range(2):
            assert generated == listed
            assert listed == generated
        assert generated != SelectionGroup({0: [1], 1: "resident"})
        assert SelectionGroup({0: [1], 1: "resident"}) != generated
        assert repr(generated) == repr(listed) == "Group({...} 2 groups)"
        assert hash(generated) == hash(listed)
        assert len(generated) == 2

    @pytest.mark.parametrize(
        "ids", [[2, 1], (1, 2), {1, 2}, dict.fromkeys([2, 1]).keys()]
    )
    def test_the_ids_of_an_entry_compare_in_any_order(self, ids: Iterable[int]) -> None:
        assert SelectionGroup({0: ids}) == SelectionGroup({0: [1, 2]})

    def test_one_id_equals_an_iterable_of_it(self) -> None:
        assert SelectionGroup({0: "resident"}) == SelectionGroup({0: ["resident"]})

    @pytest.mark.parametrize(
        "ids", [SelectionActor(1), [SelectionActor(1)], [1, SelectionActor(1)]]
    )
    def test_an_actor_equals_the_id_it_wraps(
        self, ids: SelectionActor | list[int | SelectionActor]
    ) -> None:
        wrapped = SelectionGroup({0: ids})
        assert wrapped == SelectionGroup({0: [1]})
        assert SelectionGroup({0: [1]}) == wrapped
        assert wrapped != SelectionGroup({0: [2]})

    def test_int_and_str_ids_of_one_entry_stay_distinct(self) -> None:
        mixed = SelectionGroup({0: [1, "1"]})
        assert mixed == SelectionGroup({0: ["1", 1]})
        assert mixed != SelectionGroup({0: [1]})
        assert mixed != SelectionGroup({0: ["1"]})

    def test_an_unhashable_id_raises_at_construction(self) -> None:
        with pytest.raises(TypeError, match="unhashable"):
            _ = SelectionGroup({0: [[0]]})  # pyright: ignore[reportArgumentType]

    def test_an_error_raised_while_iterating_reaches_the_constructor(self) -> None:
        def ids() -> Iterable[int]:
            yield 1
            raise LookupError("no more ids")

        with pytest.raises(LookupError, match="no more ids"):
            _ = SelectionGroup({0: ids()})


class TestSourceScopeGenerics:
    """Verify that source_scope classes accept every source array rank.

    source_scope classes are generic over the array shape so that
    additional_sources (``(T, N, 2)`` or ``(T, N)``) and static_sources
    (``(N, 2)`` or ``(N,)``) can each be typed precisely. These tests confirm
    that a 2-D and a 1-D wrapper construct and that KernelExtractor accepts
    each in the mapping it belongs to.
    """

    def test_actor_accepts_2d_array(self) -> None:
        data: _Array2 = np.zeros((5, 2), dtype=np.float64)
        a: Actor[_Array2] = Actor({0: data})
        assert isinstance(a, Actor)
        assert len(a) == 1

    def test_actor_accepts_a_declared_group_qualified_mapping(self) -> None:
        # A module-level constant carries its own declared type into the call,
        # so basedpyright checks that type against the parameter rather than
        # inferring one from an inline literal.
        a = Actor(_QUALIFIED_SOURCES)
        assert len(a) == 2

    def test_global_accepts_2d_array(self) -> None:
        data: _Array2 = np.zeros((5, 2), dtype=np.float64)
        g: Global[_Array2] = Global(data)
        assert isinstance(g, Global)

    def test_global_accepts_1d_array(self) -> None:
        data: _Array1 = np.zeros(5, dtype=np.float64)
        g: Global[_Array1] = Global(data)
        assert isinstance(g, Global)

    def test_kernel_extractor_static_sources_accepts_2d_actor(self) -> None:
        """basedpyright accepts ``static_sources`` with values of ``Actor[_Array2]``."""
        kernel = Point("pose", 1).flatten().compile()
        data: _Array2 = np.zeros((5, 2), dtype=np.float64)
        static: Actor[_Array2] = Actor({0: data})
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            static_sources={"extra": static},
        )
        assert extractor is not None

    def test_kernel_extractor_static_sources_accepts_1d_actor(self) -> None:
        """A static source of scalars is ``(N,)``, one value per point."""
        kernel = Point("pose", 1).flatten().compile()
        data: _Array1 = np.zeros(5, dtype=np.float64)
        static: Actor[_Array1] = Actor({0: data})
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            static_sources={"extra": static},
        )
        assert extractor is not None

    def test_kernel_extractor_additional_sources_accepts_2d_actor(self) -> None:
        """A temporal source of scalars is ``(T, N)``, one value per point per step."""
        kernel = Point("pose", 1).flatten().compile()
        data: _Array2 = np.zeros((5, 2), dtype=np.float64)
        additional: Actor[_Array2] = Actor({0: data})
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={"extra": additional},
        )
        assert extractor is not None


class TestSourceScopeSubscription:
    """Each source-scope class is subscriptable and yields a generic alias."""

    # The subscription sits in the parameter table: a type checker specializes a
    # class only where it is named, not through a variable.
    @pytest.mark.parametrize(
        ("alias", "scope"),
        [
            pytest.param(Global[_Array2], Global, id="Global"),
            pytest.param(Actor[_Array2], Actor, id="Actor"),
            pytest.param(Recipient[_Array2], Recipient, id="Recipient"),
            pytest.param(Dyad[_Array2], Dyad, id="Dyad"),
            pytest.param(Group[_Array2], Group, id="Group"),
        ],
    )
    def test_scope_subscripts_to_an_alias(self, alias: object, scope: type) -> None:
        assert isinstance(alias, types.GenericAlias)
        assert alias.__origin__ is scope
        assert alias.__args__ == (_Array2,)

    def test_union_alias_holds_the_five_scopes(self) -> None:
        assert _SOURCE_SCOPE_UNION.__args__ == (
            Global[_Array2],
            Actor[_Array2],
            Recipient[_Array2],
            Dyad[_Array2],
            Group[_Array2],
        )


class TestSelectionScopeSubscription:
    """The selection-scope classes carry no type parameter."""

    @pytest.mark.parametrize(
        "scope",
        [SelectionActor, SpecificActor, SelectionGroup],
    )
    def test_selection_scope_rejects_subscripting(
        self, scope: _SelectionScopeClass
    ) -> None:
        with pytest.raises(TypeError):
            _ = scope[int]  # pyright: ignore[reportInvalidTypeArguments]


class TestGroupingScopeSubscription:
    """The grouping-scope classes carry no type parameter."""

    @pytest.mark.parametrize(
        "scope",
        [
            grouping_scope.Actor,
            grouping_scope.Recipient,
            grouping_scope.Dyad,
            grouping_scope.Group,
        ],
    )
    def test_grouping_scope_rejects_subscripting(
        self, scope: _GroupingScopeClass
    ) -> None:
        with pytest.raises(TypeError):
            _ = scope[int]  # pyright: ignore[reportInvalidTypeArguments]
