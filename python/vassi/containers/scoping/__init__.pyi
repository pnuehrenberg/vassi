"""Choose the data that an operation applies to.

A :term:`scope <Scope>` is passed to a method as an argument and names the
arrays, animals, annotations or blocks of animals that the method uses. There is
one module for each of these four. Several modules have classes with the same
names, such as ``Actor`` and ``Group``. Import the module and write
``grouping_scope.Actor`` to keep them apart.

:mod:`~vassi.containers.scoping.source_scope` assigns arrays to animals.
A :term:`Kernel`, the compiled computation of the features, can read arrays that
are not in the trajectories, such as the position of a nest or the body length
of each fish. :class:`~vassi.containers.scoping.source_scope.Global` gives one array
to every actor and recipient. :class:`~vassi.containers.scoping.source_scope.Actor`,
:class:`~vassi.containers.scoping.source_scope.Recipient` and
:class:`~vassi.containers.scoping.source_scope.Dyad` take a mapping with an array for
each individual or pair. :class:`~vassi.containers.scoping.source_scope.Group` takes
an array or one of the other scopes for each group.

:mod:`~vassi.containers.scoping.selection_scope` names the animals that a selection
keeps or removes. :class:`~vassi.containers.scoping.selection_scope.Actor` selects an actor
id in all groups, for example the resident of every cage.
:class:`~vassi.containers.scoping.selection_scope.SpecificActor` selects an id in one
group, and :class:`~vassi.containers.scoping.selection_scope.Group` lists several
actors of one group. :meth:`~vassi.containers.dataset.Dataset.with_selection` takes a
list of them as ``actors``, which can also contain plain actor ids and
``(group, actor)`` tuples.
:meth:`~vassi.containers.group.Group.with_selection` takes only
:class:`~vassi.containers.scoping.selection_scope.Actor` and plain actor ids.

:mod:`~vassi.containers.scoping.interaction_scope` defines the dyads whose annotations
count when a :class:`~vassi.containers.sampling.Sampler` filters timestamps by category.
:class:`~vassi.containers.scoping.interaction_scope.ThisDyad` uses the annotations of
the dyad itself. :class:`~vassi.containers.scoping.interaction_scope.AnyDyad` uses
those of all dyads with the same actor, for example to find the timestamps at
which a fish chases any other fish.

:mod:`~vassi.containers.scoping.grouping_scope` defines the animals that stay together
when a dataset is split. A fish that was tracked in two groups is two actors, and a
grouping can keep both on one side of the split. The scopes are passed as
``group_by`` to :meth:`~vassi.containers.dataset.Dataset.split`,
:meth:`~vassi.containers.dataset.Dataset.k_fold` and
:meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`.
:class:`~vassi.containers.scoping.grouping_scope.Actor` and
:class:`~vassi.containers.scoping.grouping_scope.Group` form blocks from actor ids and
from group ids. For a dataset of dyads,
:class:`~vassi.containers.scoping.grouping_scope.Recipient` and
:class:`~vassi.containers.scoping.grouping_scope.Dyad` form them from recipient ids
and from pairs of an actor and a recipient.

New users can start with :class:`~vassi.containers.scoping.selection_scope.Actor`, the
most common way to select a part of the data by individual. For a
cross-validation, use :class:`~vassi.containers.scoping.grouping_scope.Actor`. It fits
most designs in which a result has to generalize across litters, tanks or
cohorts. If the features come from a
:class:`~vassi.containers.sampling.NeighborExtractor`, use
:class:`~vassi.containers.scoping.grouping_scope.Group`, which keeps all neighbors of
an animal on its side. For arrays, read
:class:`~vassi.containers.scoping.source_scope.Global` first and then
:class:`~vassi.containers.scoping.source_scope.Actor`. These two cover most cases, and
:class:`~vassi.containers.scoping.source_scope.Group` is only needed for a dataset
whose groups have different arrays. To filter by the categories of a pair, use
:class:`~vassi.containers.scoping.interaction_scope.ThisDyad`.
"""

from . import grouping_scope as grouping_scope
from . import interaction_scope as interaction_scope
from . import selection_scope as selection_scope
from . import source_scope as source_scope
