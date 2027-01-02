"""Choose the animals that additional data belongs to.

A :term:`Kernel`, the compiled computation of the features, reads columns of the
trajectories. It can also read arrays with other data, such as the position of a
nest or the body length of each fish. You pass these arrays to a
:class:`~vassi.containers.sampling.KernelExtractor`, in ``additional_sources`` if they
have a row for each timestamp and in ``static_sources`` if they do not change
over time. A source :term:`scope <Scope>` is an object that assigns one array to
all animals, or one array to each actor, recipient, dyad or group.

:class:`~vassi.containers.scoping.source_scope.Global` is one array for every actor
and recipient. Use it for data that does not depend on the individual, for
example the geometry of the arena or a shared reference trajectory.
:class:`~vassi.containers.scoping.source_scope.Actor` has an array for each actor, for
example with its body length, and the extractor looks the array up by the actor
id.
:class:`~vassi.containers.scoping.source_scope.Recipient` does the same with the id of
the recipient. :class:`~vassi.containers.scoping.source_scope.Dyad` has an array for
each ordered pair ``(actor, recipient)``, for example a precomputed distance.
:class:`~vassi.containers.scoping.source_scope.Group` has an array or one of the other
four scopes for each group. Use it for a dataset whose groups have different
reference trajectories or different arrays per actor.

New users can start with :class:`~vassi.containers.scoping.source_scope.Global`, which
is enough for many features relative to the arena. If an array belongs to one
individual, use :class:`~vassi.containers.scoping.source_scope.Actor` or, for the
recipient, :class:`~vassi.containers.scoping.source_scope.Recipient`.
:class:`~vassi.containers.scoping.source_scope.Group` is always the outermost scope
and contains the others. :class:`~vassi.containers.scoping.source_scope.Dyad` is
rarely needed. It is for data that exists only for an ordered pair.

The ids in a scope are those of the dataset or group that the extractor is
applied to. A single :class:`~vassi.containers.individual.Individual` or
:class:`~vassi.containers.dyad.Dyad` that you take from a group has the ids of this
group. One that you create from trajectories does not have an id. Its
``predict`` takes :class:`~vassi.containers.scoping.source_scope.Global` only and
raises :exc:`ValueError` for the others.
:class:`~vassi.containers.scoping.source_scope.Group` and keys with a group id need a
:class:`~vassi.containers.dataset.Dataset`.

The scopes in :mod:`~vassi.containers.scoping.selection_scope` and
:mod:`~vassi.containers.scoping.grouping_scope` name an individual in the same three
ways, by its id, by a tuple with the group, or by a
:class:`~vassi.containers.scoping.selection_scope.SpecificActor`.
:mod:`~vassi.containers.scoping` describes all four kinds of scopes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Generic, TypeVar, override

import numpy as np

from ..selection_scope import SpecificActor

_SubjectKeyT = TypeVar(
    "_SubjectKeyT", bound=int | str | tuple[int | str, int | str] | SpecificActor
)

# Covariant, because a scope only reads its array. A scope of one array shape is
# then accepted where a scope of several shapes is expected. `KernelExtractor`
# needs this for a mapping with arrays of different shapes.
_ArrayT_co = TypeVar(
    "_ArrayT_co",
    bound=np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
    | np.ndarray[tuple[int, int], np.dtype[np.float64]]
    | np.ndarray[tuple[int], np.dtype[np.float64]],
    covariant=True,
)

class Global(Generic[_ArrayT_co]):
    """One array that every actor and recipient reads.

    Use it for data that is the same for all animals, such as the position of a
    nest. Pass the scope to a :class:`~vassi.containers.sampling.KernelExtractor`, in
    ``additional_sources`` for an array with a row for each timestamp or in
    ``static_sources`` for an array without a time axis. An array that is passed
    without a scope has the same effect. The :term:`scope <Scope>`, an object
    that assigns arrays to animals, makes this visible. It is useful if other
    entries of the same mapping use
    :class:`~vassi.containers.scoping.source_scope.Actor`,
    :class:`~vassi.containers.scoping.source_scope.Recipient`,
    :class:`~vassi.containers.scoping.source_scope.Dyad` or
    :class:`~vassi.containers.scoping.source_scope.Group`.

    ``Global(data)`` takes a :class:`np.float64 <numpy.float64>` array. In
    ``additional_sources`` its shape is ``(T, N, 2)`` for points or vectors and
    ``(T, N)`` for scalars. In ``static_sources`` it is ``(N, 2)`` for points or
    vectors and ``(N,)`` for scalars. ``T`` is the number of timestamps of the
    element that reads the array. A dyad has the timestamps that both of its
    trajectories cover. ``N`` is the number of points that the expression
    declares, also if it selects only some of them. The last axis of size ``2``
    has the ``(x, y)`` coordinates of each point. Scalars do not have this axis,
    and the shapes ``(T, N, 1)`` and ``(N, 1)`` are rejected.

    Building the extractor copies the array, and raises :exc:`TypeError` for
    another element type. See the warning of
    :class:`~vassi.containers.sampling.KernelExtractor` for elements that start at
    different timestamps.

    Scopes compare and hash by identity. Two scopes built from the same array
    are not equal. ``print(scope)`` shows ``Global(...)``.

    Example:
        >>> import numpy as np
        >>> from vassi.containers.scoping import source_scope
        >>> arena_xy = np.zeros((200, 1, 2))
        >>> arena_xy[:, 0, 0] = np.linspace(0.0, 4.0, 200)
        >>> shared = source_scope.Global(arena_xy)
        >>> repr(shared)
        'Global(...)'
    """

    def __init__(
        self,
        data: _ArrayT_co,
    ) -> None: ...
    @override
    def __repr__(self) -> str: ...

class Actor(Generic[_ArrayT_co]):
    """An array for each actor, chosen by the actor id.

    Use it for data that belongs to one animal, such as its speed or its body
    length. The scope maps actor ids to arrays and is an entry of
    ``additional_sources`` or ``static_sources`` in a
    :class:`~vassi.containers.sampling.KernelExtractor`. A single number for each
    animal, such as the body length, is an array of shape ``(1,)`` in
    ``static_sources``. For each sample, the :term:`extractor <Extractor>`, the
    configured kernel with its sources, reads the array of the actor. In data of
    :term:`dyads <Dyad>`, ordered pairs of an actor and a recipient, all dyads
    of an actor read the same array.

    A key is an actor id, which stands for this id in every
    :term:`group <Group>`, a set of individuals observed together. If two groups
    use the same id for different animals, write each key as a
    ``(group_id, actor_id)`` tuple or as a
    :class:`~vassi.containers.scoping.selection_scope.SpecificActor`. Either all keys
    of a mapping name a group or none of them does. A mixture raises
    :exc:`TypeError` when the extractor is used, and the message names one of
    the keys. A
    :class:`selection_scope.Actor <vassi.containers.scoping.selection_scope.Actor>`
    counts as the id that it contains.

    The extractor compares the keys with the ids of the dataset or group that it
    is applied to. Write an id as :class:`int` for integer ids and as
    :class:`str` for categorical ids, which are names from a fixed list. Another
    type raises :exc:`TypeError`. An actor without an entry raises
    :exc:`ValueError`, and so does a name that is not in this list. Other
    entries that do not match an actor are ignored. The group id in a key needs
    the type of the group ids of the dataset.

    ``Actor(mapping)`` accepts any type of mapping, such as a :class:`dict`. An
    empty mapping raises :exc:`ValueError`.
    :class:`~vassi.containers.scoping.source_scope.Global` lists the shapes and the
    element type of the arrays. See the warning of
    :class:`~vassi.containers.sampling.KernelExtractor` for dyads of one actor that
    start at different timestamps.

    Scopes compare and hash by identity. Two scopes built from the same mapping
    are not equal. ``print(scope)`` shows ``Actor({...} 2 entries)``, and
    ``len(scope)`` is the number of entries.

    Example:
        >>> import numpy as np
        >>> from vassi.containers.sampling import KernelExtractor, Sampler
        >>> from vassi.containers.scoping import source_scope
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> from vassi.postural_features.expressions.temporal import Scalar
        >>> slow, fast = np.full((8, 1), 0.5), np.full((8, 1), 2.0)
        >>> speed = source_scope.Actor({"resident": slow, "intruder": fast})
        >>> repr(speed)
        'Actor({...} 2 entries)'
        >>> extractor = KernelExtractor(
        ...     Scalar("speed", 1).compile(), {}, additional_sources={"speed": speed}
        ... )
        >>> features, _ = Sampler(dataset_two_cages()).sample(1.0, extractor)
        >>> features[[0, 8]].tolist()
        [[0.5], [2.0]]
        >>> per_cage = source_scope.Actor(
        ...     {("cage_1", "resident"): slow, ("cage_2", "resident"): fast}
        ... )
        >>> repr(per_cage)
        'Actor({...} 2 entries)'
    """

    def __init__(
        self,
        mapping: Mapping[
            _SubjectKeyT,
            _ArrayT_co,
        ],
    ) -> None: ...
    @override
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...

class Recipient(Generic[_ArrayT_co]):
    """An array for each recipient, chosen by the recipient id.

    Use it for data that belongs to the second individual of a
    :term:`dyad <Dyad>`, an ordered pair of an actor and a recipient. The scope
    maps recipient ids to arrays and is an entry of ``additional_sources`` or
    ``static_sources`` in a :class:`~vassi.containers.sampling.KernelExtractor`.
    For each sample, the :term:`extractor <Extractor>`, the configured kernel
    with its sources, reads the array of the recipient.

    This scope needs dyads. Applying the extractor to a dataset or group of
    individuals raises :exc:`ValueError`, unless the extractor is inside a
    :class:`~vassi.containers.sampling.NeighborExtractor`. The recipient is then the
    neighbor.

    A key is a recipient id, which stands for this id in every
    :term:`group <Group>`, a set of individuals observed together. If two groups
    use the same id for different animals, write each key as a
    ``(group_id, recipient_id)`` tuple or as a
    :class:`~vassi.containers.scoping.selection_scope.SpecificActor` with the
    recipient as its actor. Either all keys of a mapping name a group or none of
    them does. A mixture raises :exc:`TypeError` when the extractor is used, and
    the message names one of the keys. A
    :class:`selection_scope.Actor <vassi.containers.scoping.selection_scope.Actor>`
    counts as the id that it contains.

    The extractor compares the keys with the ids of the dataset or group that it
    is applied to. Write an id as :class:`int` for integer ids and as
    :class:`str` for categorical ids, which are names from a fixed list. Another
    type raises :exc:`TypeError`. A recipient without an entry raises
    :exc:`ValueError`, and so does a name that is not in this list. Other
    entries that do not match a recipient are ignored. The group id in a key
    needs the type of the group ids of the dataset.

    ``Recipient(mapping)`` accepts any type of mapping, such as a :class:`dict`.
    An empty mapping raises :exc:`ValueError`.
    :class:`~vassi.containers.scoping.source_scope.Global` lists the shapes and the
    element type of the arrays. See the warning of
    :class:`~vassi.containers.sampling.KernelExtractor` for dyads of one recipient
    that start at different timestamps.

    Scopes compare and hash by identity. Two scopes built from the same mapping
    are not equal. ``print(scope)`` shows ``Recipient({...} 2 entries)``, and
    ``len(scope)`` is the number of entries.

    Example:
        >>> import numpy as np
        >>> from vassi.containers.scoping import source_scope
        >>> track_1 = np.full((200, 1, 2), 0.3)
        >>> track_2 = np.full((200, 1, 2), 0.7)
        >>> per_recipient = source_scope.Recipient({1: track_1, 2: track_2})
        >>> repr(per_recipient)
        'Recipient({...} 2 entries)'
        >>> per_session = source_scope.Recipient(
        ...     {("cage_1", 1): track_1, ("cage_2", 1): track_2}
        ... )
        >>> repr(per_session)
        'Recipient({...} 2 entries)'
    """

    def __init__(
        self,
        mapping: Mapping[
            _SubjectKeyT,
            _ArrayT_co,
        ],
    ) -> None: ...
    @override
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...

class Dyad(Generic[_ArrayT_co]):
    """An array for each ordered pair of an actor and a recipient.

    Use it for data that belongs to a :term:`dyad <Dyad>`, an ordered pair of an
    actor and a recipient, such as a precomputed distance. The scope maps pairs
    of ids to arrays and is an entry of ``additional_sources`` or
    ``static_sources`` in a :class:`~vassi.containers.sampling.KernelExtractor`.
    For each sample, the :term:`extractor <Extractor>`, the configured kernel
    with its sources, reads the array of the pair. ``(1, 2)`` and ``(2, 1)`` are
    two dyads with an entry each.

    This scope needs dyads. Applying the extractor to a dataset or group of
    individuals raises :exc:`ValueError`, unless the extractor is inside a
    :class:`~vassi.containers.sampling.NeighborExtractor`. The recipient is then the
    neighbor.

    A key is the tuple ``(actor_id, recipient_id)``. It cannot contain a group,
    because a tuple of two integer ids looks the same as
    ``(group_id, actor_id)``. If the same pair of ids needs different entries in
    two groups, put a scope for each :term:`group <Group>`, a set of individuals
    observed together, into a :class:`~vassi.containers.scoping.source_scope.Group`. A
    key that is not a tuple of two raises :exc:`TypeError` when the scope is
    created.

    The extractor compares both ids of a key with the actor ids of the dataset
    or group that it is applied to. Write an id as :class:`int` for integer ids
    and as :class:`str` for categorical ids, which are names from a fixed list.
    Another type raises :exc:`TypeError`. A dyad without an entry raises
    :exc:`ValueError`, and so does a name that is not in this list. Other
    entries that do not match a dyad are ignored.

    ``Dyad(mapping)`` accepts any type of mapping, such as a :class:`dict`. An
    empty mapping raises :exc:`ValueError`.
    :class:`~vassi.containers.scoping.source_scope.Global` lists the shapes and the
    element type of the arrays.

    Scopes compare and hash by identity. Two scopes built from the same mapping
    are not equal. ``print(scope)`` shows ``Dyad({...} 2 entries)``, and
    ``len(scope)`` is the number of entries.

    Example:
        >>> import numpy as np
        >>> from vassi.containers.scoping import source_scope
        >>> pair_12 = np.full((200, 1, 2), 0.10)
        >>> pair_21 = np.full((200, 1, 2), 0.15)
        >>> per_dyad = source_scope.Dyad({(1, 2): pair_12, (2, 1): pair_21})
        >>> repr(per_dyad)
        'Dyad({...} 2 entries)'
        >>> per_session = source_scope.Group({
        ...     "cage_1": source_scope.Dyad({(1, 2): pair_12}),
        ...     "cage_2": source_scope.Dyad({(2, 1): pair_21}),
        ... })
        >>> repr(per_session)
        'Group({...} 2 groups)'
    """

    def __init__(
        self,
        mapping: Mapping[
            tuple[int | str, int | str],
            _ArrayT_co,
        ],
    ) -> None: ...
    @override
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...

class Group(Generic[_ArrayT_co]):
    """An array or another source scope for each group.

    Use it if the :term:`groups <Group>` of a dataset, each a set of individuals
    observed together, need different arrays. The scope maps group ids to arrays
    or scopes and is an entry of ``additional_sources`` or ``static_sources`` in
    a :class:`~vassi.containers.sampling.KernelExtractor`. For each sample, the
    :term:`extractor <Extractor>`, the configured kernel with its sources, reads
    the entry of the group that the sample belongs to.

    A key is a group id. A value is an array, or a
    :class:`~vassi.containers.scoping.source_scope.Global`,
    :class:`~vassi.containers.scoping.source_scope.Actor`,
    :class:`~vassi.containers.scoping.source_scope.Recipient` or
    :class:`~vassi.containers.scoping.source_scope.Dyad` :term:`scope <Scope>`, an
    object that assigns arrays to animals. The keys of such a scope are ids
    without a group. An array has the same effect as a
    :class:`~vassi.containers.scoping.source_scope.Global` with this array. Another
    :class:`~vassi.containers.scoping.source_scope.Group` or a value of another type
    raises :exc:`TypeError` when the scope is created.

    The extractor compares the keys with the group ids of the dataset that it is
    applied to. Write an id as :class:`int` for integer ids and as :class:`str`
    for categorical ids, which are names from a fixed list. Another type raises
    :exc:`TypeError`. A group without an entry raises :exc:`ValueError`, and so
    does a name that is not in this list. Other entries that do not match a
    group are ignored. Applying the extractor to a
    :class:`~vassi.containers.group.Group` raises :exc:`ValueError`, because the id of
    a group is stored only in its dataset.

    ``Group(mapping)`` accepts any type of mapping, such as a :class:`dict`. An
    empty mapping raises :exc:`ValueError`.
    :class:`~vassi.containers.scoping.source_scope.Global` lists the shapes and the
    element type of the arrays. See the warning of
    :class:`~vassi.containers.sampling.KernelExtractor` for elements of one group that
    start at different timestamps.

    Scopes compare and hash by identity. Two scopes built from the same mapping
    are not equal. ``print(scope)`` shows ``Group({...} 2 groups)``, and
    ``len(scope)`` is the number of groups.

    Example:
        >>> import numpy as np
        >>> from vassi.containers.scoping import source_scope
        >>> track_1 = np.full((200, 1, 2), 5.5)
        >>> track_2 = np.full((200, 1, 2), 6.2)
        >>> arena_xy = np.zeros((200, 1, 2))
        >>> arena_xy[:, 0, 0] = np.linspace(0.0, 4.0, 200)
        >>> per_group = source_scope.Group({
        ...     100: source_scope.Actor({1: track_1, 2: track_2}),
        ...     200: source_scope.Global(arena_xy),
        ... })
        >>> repr(per_group)
        'Group({...} 2 groups)'
        >>> bare_arrays = source_scope.Group({100: track_1, 200: arena_xy})
        >>> repr(bare_arrays)
        'Group({...} 2 groups)'
    """

    def __init__(
        self,
        mapping: Mapping[
            int | str,
            _ArrayT_co
            | Global[_ArrayT_co]
            | Actor[_ArrayT_co]
            | Recipient[_ArrayT_co]
            | Dyad[_ArrayT_co],
        ],
    ) -> None: ...
    @override
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...
