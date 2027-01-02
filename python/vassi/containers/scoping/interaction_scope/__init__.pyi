"""Choose whose annotations count when timestamps are filtered by category.

:meth:`~vassi.containers.sampling.Sampler.where` selects the timestamps of dyads at
which given categories are annotated. Its ``category`` argument is an
interaction :term:`scope <Scope>`, an object with the names of the categories.
The class of the scope defines the dyads whose annotations count. If fish A
chases fish B while fish C is in the same tank, the chase is annotated in the
dyad ``(A, B)``.
``ThisDyad("chase")`` keeps these timestamps of ``(A, B)``. ``AnyDyad("chase")``
also keeps them for ``(A, C)``, because the actor A is chasing at that time.

:class:`~vassi.containers.scoping.interaction_scope.ThisDyad` matches a timestamp if
the dyad itself is annotated with one of the categories. Use it for questions
about the pair, such as when these two animals fight.
:class:`~vassi.containers.scoping.interaction_scope.AnyDyad` matches a timestamp if
one of the dyads with the same actor is annotated with one of the categories.
Use it for questions about the actor, such as when it fights with anyone.
Neither of them uses the behavior of another actor. To draw
:term:`samples <Sample>` of fish A while fish C attacks fish B, find their indices
from the annotations yourself and pass them to
:meth:`~vassi.containers.sampling.Sampler.sample_from`. A sample is one timestamp
of one dyad.

New users can start with
:class:`~vassi.containers.scoping.interaction_scope.ThisDyad`, and take
:class:`~vassi.containers.scoping.interaction_scope.AnyDyad` if the recipient of
the behavior does not matter. To draw a number of samples for each category,
call :meth:`~vassi.containers.sampling.Sampler.sample_by_categories`, which
takes the names of the categories without a scope.

:mod:`~vassi.containers.scoping.selection_scope` selects the actors of a dataset, and
:mod:`~vassi.containers.scoping.source_scope` assigns arrays to them.
:mod:`~vassi.containers.scoping` describes all four kinds of scopes.
"""

from __future__ import annotations

from typing import override

class ThisDyad:
    """Match timestamps by the annotations of the dyad itself.

    Pass it to :meth:`~vassi.containers.sampling.Sampler.where` as ``category`` to
    keep the timestamps at which a :term:`dyad <Dyad>`, an ordered pair of an
    actor and a recipient, is annotated with one of the categories. Timestamps
    of this dyad that are :term:`unlabeled <Unlabeled>`, without a known
    category, do not match. To use the annotations of the actor in all of its
    dyads, take :class:`~vassi.containers.scoping.interaction_scope.AnyDyad`.

    ``ThisDyad(*categories)`` takes the names of one or more categories, which
    can include the background. A timestamp matches if the dyad is annotated
    with any of them. A call without a name raises :exc:`ValueError`. The names
    are checked when the sampler uses the scope. A name that is not in the
    :class:`~vassi.containers.CategoryConfig` of the data raises :exc:`ValueError`
    from the sampler.

    Two instances are equal if they have the same names in the same order.
    ``ThisDyad("a", "b")`` does not equal ``ThisDyad("b", "a")``. Instances are
    not hashable. ``print(scope)`` shows
    ``ThisDyad(["attack", "investigation", "mount"])``.

    Example:
        >>> from vassi.containers.scoping.interaction_scope import ThisDyad
        >>> foreground = ThisDyad("attack", "investigation", "mount")
        >>> foreground
        ThisDyad(["attack", "investigation", "mount"])
        >>> ThisDyad("attack") == ThisDyad("attack")
        True
    """

    def __init__(self, *categories: str) -> None: ...
    @override
    def __repr__(self) -> str: ...
    @override
    def __eq__(self, other: object) -> bool: ...

class AnyDyad:
    """Match timestamps by the annotations of all dyads with the same actor.

    Pass it to :meth:`~vassi.containers.sampling.Sampler.where` as ``category`` to
    keep the timestamps at which the actor of a :term:`dyad <Dyad>`, an ordered
    pair of an actor and a recipient, shows one of the categories toward any
    recipient, including the one of this dyad. A timestamp of this dyad that is
    :term:`unlabeled <Unlabeled>`, without a known category, can match through
    another dyad. To use only the annotations of this dyad, take
    :class:`~vassi.containers.scoping.interaction_scope.ThisDyad`.

    ``AnyDyad(*categories)`` takes the names of one or more categories, which
    can include the background. A timestamp matches if the actor shows any of
    them toward any recipient. A call without a name raises :exc:`ValueError`.
    The names are checked when the sampler uses the scope. A name that is not in
    the :class:`~vassi.containers.CategoryConfig` of the data raises :exc:`ValueError`
    from the sampler.

    Two instances are equal if they have the same names in the same order.
    ``AnyDyad("a", "b")`` does not equal ``AnyDyad("b", "a")``. Instances are
    not hashable. ``print(scope)`` shows ``AnyDyad(["attack"])``.

    Example:
        >>> from vassi.containers.scoping.interaction_scope import AnyDyad
        >>> actor_attacking = AnyDyad("attack")
        >>> actor_attacking
        AnyDyad(["attack"])
        >>> AnyDyad("attack", "mount") == AnyDyad("attack", "mount")
        True
    """

    def __init__(self, *categories: str) -> None: ...
    @override
    def __repr__(self) -> str: ...
    @override
    def __eq__(self, other: object) -> bool: ...
