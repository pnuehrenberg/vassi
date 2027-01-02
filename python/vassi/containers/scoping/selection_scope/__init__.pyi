"""Choose the actors that a selection keeps or removes.

A selection :term:`scope <Scope>` is an object that names one or more actors,
for example the resident of every cage.
:meth:`~vassi.containers.dataset.Dataset.with_selection` takes a list of scopes
as ``actors`` and returns a dataset with the :term:`samples <Sample>` of these
actors, or without them if ``discard=True``. A sample is one timestamp of an
individual or a dyad. In a dataset of dyads, each sample belongs to the actor of
its dyad. Everything that is computed from the returned dataset, such as
features, draws and scores, has only the remaining samples. The other animals are
still read as recipients of the remaining dyads, and as neighbors by a
:class:`~vassi.containers.sampling.NeighborExtractor`.

The list can contain scopes, actor ids and ``(group_id, actor_id)`` tuples in
any combination, and it selects all actors that match at least one of them. An
id without a group matches in every :term:`group <Group>`, a set of individuals
observed together. Name the group as well if two groups use the same id for
different animals. :meth:`~vassi.containers.group.Group.with_selection` works within
one group. It takes only actor ids and
:class:`~vassi.containers.scoping.selection_scope.Actor`.

:class:`~vassi.containers.scoping.selection_scope.Actor` matches an actor id in every
group. Use it to follow an individual through all groups in which it occurs, for
example to build training data from some of the individuals.
:class:`~vassi.containers.scoping.selection_scope.SpecificActor` matches an actor id
in one group. Use it if the id stands for different individuals in different
groups, or to select from one group only.
:class:`~vassi.containers.scoping.selection_scope.Group` matches several actors of a
group and contains the group id only once.

New users can start with :class:`~vassi.containers.scoping.selection_scope.Actor` if
an id names the same individual in every group, and with
:class:`~vassi.containers.scoping.selection_scope.SpecificActor` if ids are unique
only within a group.

The scopes in :mod:`~vassi.containers.scoping.source_scope` and
:mod:`~vassi.containers.scoping.grouping_scope` name an individual in the same three
ways, by its id, by a tuple with the group, or by a
:class:`~vassi.containers.scoping.selection_scope.SpecificActor`.
:mod:`~vassi.containers.scoping` describes all four kinds of scopes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import override

class Actor:
    """An actor id that is selected in every group.

    Put it into the list that you pass as ``actors`` to
    :meth:`~vassi.containers.dataset.Dataset.with_selection` or
    :meth:`~vassi.containers.group.Group.with_selection`. The list can also
    contain other scopes and plain ids. The scope matches every sample whose
    actor has this id, in any :term:`group <Group>`, a set of individuals
    observed together. A plain id has the same effect.

    ``Actor(actor)`` takes the actor id. Write an id as :class:`int` for integer
    ids and as :class:`str` for categorical ids, which are names from a fixed
    list. ``with_selection`` raises :exc:`TypeError` for another type.

    Instances cannot be changed. Two instances are equal if their ids are equal,
    and they can be members of a set or keys of a :class:`dict`.
    ``print(scope)`` shows ``Actor(actor='resident')``.

    Note:
        The id is stored as it was passed. ``with_selection`` compares it with
        the ids of the data, and an instance can be created before the dataset
        is loaded.

    Example:
        >>> from vassi.containers.scoping import selection_scope
        >>> resident = selection_scope.Actor("resident")
        >>> resident == selection_scope.Actor("resident")
        True
        >>> {resident, selection_scope.Actor("resident")} == {resident}
        True
    """

    def __init__(self, actor: int | str) -> None: ...
    @property
    def actor(self) -> int | str:
        """Actor id, as it was passed."""
        ...

    @override
    def __repr__(self) -> str: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...

class SpecificActor:
    """One actor of one group.

    Put it into the list that you pass as ``actors`` to
    :meth:`~vassi.containers.dataset.Dataset.with_selection` if an actor id occurs in
    several :term:`groups <Group>`, sets of individuals observed together, and
    you want the actor of only one of them. An example is a subject of one
    cohort whose id is also used in other cohorts. The tuple ``(group, actor)``
    has the same effect. Both can be combined with
    :class:`~vassi.containers.scoping.selection_scope.Actor` and plain ids in one
    call.

    ``SpecificActor(group, actor)`` takes the group id and the actor id within
    this group. The two can have different types. Write an id as :class:`int`
    for integer ids and as :class:`str` for categorical ids, which are names
    from a fixed list. ``with_selection`` raises :exc:`TypeError` for another
    type.

    Two instances are equal if both of their ids are equal, and they can be
    members of a set or keys of a :class:`dict`. ``print(scope)`` shows
    ``SpecificActor(group=12, actor='resident')``.

    Note:
        The ids are stored as they were passed. ``with_selection`` compares them
        with the ids of the data, and an instance can be created before the
        dataset is loaded.

    Example:
        >>> from vassi.containers.scoping import selection_scope
        >>> target = selection_scope.SpecificActor(12, "resident")
        >>> target == selection_scope.SpecificActor(12, "resident")
        True
        >>> target != selection_scope.SpecificActor(13, "resident")
        True
    """

    def __init__(self, group: int | str, actor: int | str) -> None: ...
    @property
    def group(self) -> int | str:
        """Group id, as it was passed."""
        ...

    @property
    def actor(self) -> int | str:
        """Actor id, as it was passed."""
        ...

    @override
    def __repr__(self) -> str: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...

class Group:
    """Actors to select, listed by group.

    Put it into the list that you pass as ``actors`` to
    :meth:`~vassi.containers.dataset.Dataset.with_selection` to select several actors
    of a :term:`group <Group>`, a set of individuals observed together, and
    write the group id only once. The scope maps group ids to actors.
    ``Group({"cage_1": ["a", "b"]})`` selects the same samples as
    ``SpecificActor("cage_1", "a")`` and ``SpecificActor("cage_1", "b")``.

    A key is a group id. A value is one actor id, an
    :class:`~vassi.containers.scoping.selection_scope.Actor`, or an iterable of
    either. A :class:`str` is read as one id. An iterable is read once, when the
    scope is created. Another :class:`~vassi.containers.scoping.selection_scope.Group`
    raises :exc:`TypeError` when the scope is created.

    :meth:`~vassi.containers.dataset.Dataset.with_selection` compares the ids with
    those of the dataset. Write an id as :class:`int` for integer ids and as
    :class:`str` for categorical ids, which are names from a fixed list. Another
    type raises :exc:`TypeError`.
    :meth:`~vassi.containers.group.Group.with_selection` selects within a single group
    and raises :exc:`TypeError` for this scope.

    ``Group(mapping)`` accepts any type of mapping, such as a :class:`dict`. A
    mapping without any actor, such as ``{}`` or ``{"cage_1": []}``, raises
    :exc:`ValueError`.

    Two instances are equal if they name the same actors for the same groups, in
    any order. The hash depends on the group ids only. ``print(scope)`` shows
    ``Group({...} 2 groups)``, and ``len(scope)`` is the number of groups.

    Example:
        >>> from vassi.containers.scoping import selection_scope
        >>> cohort = selection_scope.Group(
        ...     {"cage_1": ["resident", "intruder"], "cage_2": ["resident"]}
        ... )
        >>> repr(cohort)
        'Group({...} 2 groups)'
        >>> cohort == selection_scope.Group(
        ...     {"cage_2": ["resident"], "cage_1": ["resident", "intruder"]}
        ... )
        True
    """

    def __init__(
        self,
        mapping: Mapping[
            int | str,
            int | str | Actor | Iterable[int | str | Actor],
        ],
    ) -> None: ...
    @override
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
