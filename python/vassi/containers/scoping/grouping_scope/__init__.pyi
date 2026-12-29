"""Choose the animals that stay together when a dataset is split.

An actor is one individual in one group. A fish that was tracked in two groups
is two actors, and a split can put one of them into the training data and the
other into the test data. The test then does not show how well a classifier
works on a new fish. To prevent this, put the two actors into one block with a
grouping :term:`scope <Scope>`, an object that assigns each actor to a block.
All actors of a block are on the same side of a split. In a cross-validation
they are in the test data of the same :term:`fold <Fold>`, one train-test
partition of the data.

Pass the scope as ``group_by`` to :meth:`~vassi.containers.dataset.Dataset.split`,
:meth:`~vassi.containers.dataset.Dataset.k_fold` or
:meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`. In a dataset of
:term:`dyads <Dyad>`, ordered pairs of an actor and a recipient, an animal can
still be the recipient of an actor on the other side. With a
:class:`~vassi.containers.sampling.NeighborExtractor`, an animal can also be a
neighbor of an actor on the other side, in a dataset of individuals too.
:meth:`~vassi.containers.dataset.Dataset.split` describes the groupings that prevent
this.

A scope is created from a mapping of ids to block values, and equal values name
the same block. In a mapping such as ``{1: "cage_a"}``, the ``1`` could be an
actor or a group. The class of the scope decides this.

The keys of :class:`~vassi.containers.scoping.grouping_scope.Actor` are actor ids. Use
it if an animal occurs in several groups or has several ids, or if litters,
tanks or cohorts must not be divided between training and test data. The keys of
:class:`~vassi.containers.scoping.grouping_scope.Group` are group ids. Use it to test
on whole groups that are not in the training data.
:class:`~vassi.containers.scoping.grouping_scope.Recipient` and
:class:`~vassi.containers.scoping.grouping_scope.Dyad` are for datasets of dyads.
Their keys are recipient ids and pairs ``(actor, recipient)``. Each actor is in
the block of its recipients or dyads, which have to agree on one block.

New users can start with :class:`~vassi.containers.scoping.grouping_scope.Actor`. A
split assigns whole actors, and blocks of individuals fit most designs. Take
:class:`~vassi.containers.scoping.grouping_scope.Group` if a result has to generalize
across groups, and one of the other two if the block depends on the pair.

A scope can be pickled if its block values can be pickled.

:meth:`~vassi.containers.dataset.AnnotatedDataset.split`,
:meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold` and
:meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` of an annotated
dataset also make sure that the parts have the required categories, as their
pages describe. The scopes in :mod:`~vassi.containers.scoping.selection_scope` and
:mod:`~vassi.containers.scoping.source_scope` name an individual in the same three
ways, by its id, by a tuple with the group, or by a
:class:`~vassi.containers.scoping.selection_scope.SpecificActor`.
:mod:`~vassi.containers.scoping` describes all four kinds of scopes.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import TypeVar, override

from ..selection_scope import SpecificActor

_IdT = TypeVar("_IdT", bound=int | str)
_SubjectKeyT = TypeVar(
    "_SubjectKeyT", bound=int | str | tuple[int | str, int | str] | SpecificActor
)

class Actor:
    """Blocks of actors, given by the actor id.

    The scope maps actor ids to blocks and is passed as ``group_by``, for
    example to :meth:`~vassi.containers.dataset.Dataset.split`. All actors of a block
    stay on one side of a split or :term:`fold <Fold>`, one train-test partition
    of the data. A fish that was tracked in two groups under one id is two
    actors. The mapping ``{"fish_1": 1, "fish_2": 2}`` puts the two actors of
    each fish into one block.

    Any hashable value can name a block, for example a string. ``NaN`` and
    ``NaT`` raise :exc:`ValueError` when the scope is created, and a value that
    is not hashable raises :exc:`TypeError`. Equal values name the same block.

    A key is an actor id, which stands for this id in every
    :term:`group <Group>`, a set of individuals observed together. If two groups
    use the same id for different animals, write each key as a
    ``(group_id, actor_id)`` tuple or as a
    :class:`~vassi.containers.scoping.selection_scope.SpecificActor`. Either all keys
    of a mapping name a group or none of them does. A mixture raises
    :exc:`TypeError` when the scope is used, and the message names one of the
    keys. A
    :class:`selection_scope.Actor <vassi.containers.scoping.selection_scope.Actor>`
    counts as the id that it contains.

    The method that the scope is passed to compares the keys with the ids of the
    dataset. Write an id as :class:`int` for integer ids and as :class:`str` for
    categorical ids, which are names from a fixed list. Another type raises
    :exc:`TypeError`. Every actor of the dataset needs an entry, and every key
    has to match an actor of the dataset. Otherwise the method raises
    :exc:`ValueError`. The group id in a key needs the type of the group ids of
    the dataset.

    ``Actor(mapping)`` accepts any type of mapping, such as a :class:`dict`. An
    empty mapping raises :exc:`ValueError`.

    Scopes compare and hash by identity. Two scopes built from the same mapping
    are not equal. ``print(scope)`` shows ``Actor({...} 2 entries)``, and
    ``len(scope)`` is the number of entries.

    Example:
        >>> from vassi.containers.scoping import grouping_scope
        >>> by_cohort = grouping_scope.Actor(
        ...     {1: "cohort_a", 2: "cohort_a", 3: "cohort_b", 4: "cohort_b"}
        ... )
        >>> repr(by_cohort)
        'Actor({...} 4 entries)'
        >>> per_session = grouping_scope.Actor(
        ...     {("cage_1", 1): "cohort_a", ("cage_2", 1): "cohort_b"}
        ... )
        >>> repr(per_session)
        'Actor({...} 2 entries)'
    """

    def __init__(
        self,
        mapping: Mapping[_SubjectKeyT, Hashable],
    ) -> None: ...
    @property
    def mapping(
        self,
    ) -> dict[int | str | tuple[int | str, int | str] | SpecificActor, Hashable]:
        """Mapping from keys to blocks, as a new :class:`dict`."""
        ...

    @override
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...

class Recipient:
    """Blocks of actors, given by the ids of their recipients.

    The scope maps recipient ids to blocks and is passed as ``group_by``, for
    example to :meth:`~vassi.containers.dataset.Dataset.split`. This scope needs a
    dataset of :term:`dyads <Dyad>`, ordered pairs of an actor and a recipient.
    For a dataset of individuals the method raises :exc:`ValueError`.

    A split assigns whole actors. Each actor takes the block of its recipients,
    and the mapping has to give all of them the same block. If it does not, the
    method raises :exc:`ValueError`, and the message names the actor and the
    blocks.

    Any hashable value can name a block, for example a string. ``NaN`` and
    ``NaT`` raise :exc:`ValueError` when the scope is created, and a value that
    is not hashable raises :exc:`TypeError`. Equal values name the same block.

    A key is a recipient id, which stands for this id in every
    :term:`group <Group>`, a set of individuals observed together. If two groups
    use the same id for different animals, write each key as a
    ``(group_id, recipient_id)`` tuple or as a
    :class:`~vassi.containers.scoping.selection_scope.SpecificActor` with the
    recipient as its actor. Either all keys of a mapping name a group or none of
    them does. A mixture raises :exc:`TypeError` when the scope is used, and the
    message names one of the keys. A
    :class:`selection_scope.Actor <vassi.containers.scoping.selection_scope.Actor>`
    counts as the id that it contains.

    The method that the scope is passed to compares the keys with the ids of the
    dataset. Write an id as :class:`int` for integer ids and as :class:`str` for
    categorical ids, which are names from a fixed list. Another type raises
    :exc:`TypeError`. Every recipient of the dataset needs an entry, and every
    key has to match a recipient of the dataset. Otherwise the method raises
    :exc:`ValueError`. The group id in a key needs the type of the group ids of
    the dataset.

    ``Recipient(mapping)`` accepts any type of mapping, such as a :class:`dict`.
    An empty mapping raises :exc:`ValueError`.

    Scopes compare and hash by identity. Two scopes built from the same mapping
    are not equal. ``print(scope)`` shows ``Recipient({...} 2 entries)``, and
    ``len(scope)`` is the number of entries.

    Example:
        >>> from vassi.containers.scoping import grouping_scope
        >>> by_recipient = grouping_scope.Recipient(
        ...     {1: "cohort_a", 2: "cohort_a", 3: "cohort_b", 4: "cohort_b"}
        ... )
        >>> repr(by_recipient)
        'Recipient({...} 4 entries)'
        >>> per_session = grouping_scope.Recipient(
        ...     {("cage_1", 1): "cohort_a", ("cage_2", 1): "cohort_b"}
        ... )
        >>> repr(per_session)
        'Recipient({...} 2 entries)'
    """

    def __init__(
        self,
        mapping: Mapping[_SubjectKeyT, Hashable],
    ) -> None: ...
    @property
    def mapping(
        self,
    ) -> dict[int | str | tuple[int | str, int | str] | SpecificActor, Hashable]:
        """Mapping from keys to blocks, as a new :class:`dict`."""
        ...

    @override
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...

class Dyad:
    """Blocks of actors, given by ordered pairs of an actor and a recipient.

    The scope maps pairs of ids to blocks and is passed as ``group_by``, for
    example to :meth:`~vassi.containers.dataset.Dataset.split`. This scope needs a
    dataset of :term:`dyads <Dyad>`, ordered pairs of an actor and a recipient.
    For a dataset of individuals the method raises :exc:`ValueError`.

    A split assigns whole actors. Each actor takes the block of its dyads, and
    the mapping has to give all of them the same block. If it does not, the
    method raises :exc:`ValueError`, and the message names the actor and the
    blocks.

    Any hashable value can name a block, for example a string. ``NaN`` and
    ``NaT`` raise :exc:`ValueError` when the scope is created, and a value that
    is not hashable raises :exc:`TypeError`. Equal values name the same block.

    A key is the tuple ``(actor_id, recipient_id)``. It cannot contain a group,
    because a tuple of two integer ids looks the same as
    ``(group_id, actor_id)``. If the same pair of ids needs different entries in
    two groups, put a scope for each :term:`group <Group>`, a set of individuals
    observed together, into a :class:`~vassi.containers.scoping.grouping_scope.Group`.
    A key that is not a tuple of two raises :exc:`TypeError` when the scope is
    created.

    The method that the scope is passed to compares both ids of a key with the
    actor ids of the dataset. Write an id as :class:`int` for integer ids and as
    :class:`str` for categorical ids, which are names from a fixed list. Another
    type raises :exc:`TypeError`. Every dyad of the dataset needs an entry, and
    every key has to match a dyad of the dataset. Otherwise the method raises
    :exc:`ValueError`.

    ``Dyad(mapping)`` accepts any type of mapping, such as a :class:`dict`. An
    empty mapping raises :exc:`ValueError`.

    Scopes compare and hash by identity. Two scopes built from the same mapping
    are not equal. ``print(scope)`` shows ``Dyad({...} 2 entries)``, and
    ``len(scope)`` is the number of entries.

    Example:
        >>> from vassi.containers.scoping import grouping_scope
        >>> by_pair = grouping_scope.Dyad({
        ...     (1, 2): "cohort_a",
        ...     (2, 1): "cohort_a",
        ...     (3, 4): "cohort_b",
        ...     (4, 3): "cohort_b",
        ... })
        >>> repr(by_pair)
        'Dyad({...} 4 entries)'
        >>> per_session = grouping_scope.Group({
        ...     "cage_1": grouping_scope.Dyad({(1, 2): "cohort_a", (2, 1): "cohort_a"}),
        ...     "cage_2": grouping_scope.Dyad({(3, 4): "cohort_b", (4, 3): "cohort_b"}),
        ... })
        >>> repr(per_session)
        'Group({...} 2 groups)'
    """

    def __init__(
        self,
        mapping: Mapping[tuple[_IdT, _IdT], Hashable],
    ) -> None: ...
    @property
    def mapping(self) -> dict[tuple[int | str, int | str], Hashable]:
        """Mapping from ordered pairs to blocks, as a new :class:`dict`."""
        ...

    @override
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...

class Group:
    """Blocks of actors, given by the group id.

    The scope maps the ids of :term:`groups <Group>`, each a set of individuals
    observed together, to blocks and is passed as ``group_by``, for example to
    :meth:`~vassi.containers.dataset.Dataset.split`. All actors of a block stay on one
    side of a split or :term:`fold <Fold>`, one train-test partition of the
    data. With a different block value for each group, every group stays whole.
    With one value for several groups, these groups stay together as well.

    A key is a group id. A value is a block, or an
    :class:`~vassi.containers.scoping.grouping_scope.Actor`,
    :class:`~vassi.containers.scoping.grouping_scope.Recipient` or
    :class:`~vassi.containers.scoping.grouping_scope.Dyad` scope for the actors of
    this group. The keys of such a scope are ids without a group. Another
    :class:`~vassi.containers.scoping.grouping_scope.Group` raises :exc:`TypeError`
    when the scope is created.

    Any hashable value can name a block, for example a string. ``NaN`` and
    ``NaT`` raise :exc:`ValueError` when the scope is created, and a value that
    is not hashable raises :exc:`TypeError`. Equal values name the same block,
    also if one of them is in an inner scope.

    The method that the scope is passed to compares the keys with the group ids
    of the dataset. Write an id as :class:`int` for integer ids and as
    :class:`str` for categorical ids, which are names from a fixed list. Another
    type raises :exc:`TypeError`. Every group of the dataset needs an entry, and
    every key has to match a group of the dataset. Otherwise the method raises
    :exc:`ValueError`.

    ``Group(mapping)`` accepts any type of mapping, such as a :class:`dict`. An
    empty mapping raises :exc:`ValueError`.

    Scopes compare and hash by identity. Two scopes built from the same mapping
    are not equal. ``print(scope)`` shows ``Group({...} 2 groups)``, and
    ``len(scope)`` is the number of groups.

    Example:
        >>> from vassi.containers.scoping import grouping_scope
        >>> by_group = grouping_scope.Group(
        ...     {"cage_1": "morning", "cage_2": "afternoon"}
        ... )
        >>> repr(by_group)
        'Group({...} 2 groups)'
        >>> nested = grouping_scope.Group(
        ...     {
        ...         "cage_1": grouping_scope.Actor({1: "morning", 2: "afternoon"}),
        ...         "cage_2": "afternoon",
        ...     }
        ... )
        >>> repr(nested)
        'Group({...} 2 groups)'
    """

    def __init__(
        self,
        mapping: Mapping[_IdT, Hashable | Actor | Recipient | Dyad],
    ) -> None: ...
    @property
    def mapping(self) -> dict[int | str, Hashable | Actor | Recipient | Dyad]:
        """Mapping from groups to blocks or inner scopes, as a new :class:`dict`."""
        ...

    @override
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...
