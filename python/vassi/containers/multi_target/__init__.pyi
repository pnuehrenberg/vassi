"""Datasets with labels for several targets.

A :term:`target <Target>` is a set of categories that exclude each other, one of
them the background, such as chasing and its absence. Categories of different
targets can occur at the same timestamp. A fly can chase another fly and extend
a wing at the same time.

:meth:`~vassi.containers.dataset.Dataset.with_annotations` returns a
:class:`~vassi.containers.multi_target.MultiTargetDataset` if it is called with a
table and a configuration for each target. After predictions are added, the
result is a :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset`. This
class computes scores and confusion matrices for each target. All targets have
the same elements, and
:meth:`~vassi.containers.multi_target.MultiTargetDataset.target` returns the dataset
of one of them.

New users can start with :class:`~vassi.containers.multi_target.MultiTargetDataset`,
whose example builds a dataset with two targets. If one set of exclusive
categories describes the behavior, use the classes in
:mod:`~vassi.containers.dataset`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Self, TypeVar, overload, override

import numpy as np

from ...columnar_store.dtype import CategoricalDType
from .. import CategoryConfig
from ..dataset import AnnotatedDataset, AnnotatedPredictedDataset
from ..protocols import MultiTargetClassifier, MultiTargetSamplingFn, WeightingFn
from ..sampling import BaseExtractor
from ..scoping import grouping_scope, selection_scope

_ClassifierT = TypeVar("_ClassifierT", bound=MultiTargetClassifier)
_ExtractorT = TypeVar("_ExtractorT", bound=BaseExtractor)

class MultiTargetDataset:
    """A dataset annotated for several targets.

    A :term:`target <Target>` is a set of categories that exclude each other,
    with one background.
    :meth:`~vassi.containers.dataset.Dataset.with_annotations` returns this class for
    a mapping of tables and a mapping of configurations. The targets have the
    order of the configurations, in the columns of
    :attr:`~vassi.containers.multi_target.MultiTargetDataset.y` and in every mapping
    that this class returns.

    Every target has the same elements and trajectories. :term:`Sample <Sample>`
    ``i`` is the same timestamp of the same element in all of them.
    :meth:`~vassi.containers.multi_target.MultiTargetDataset.target` returns the
    :class:`~vassi.containers.dataset.AnnotatedDataset` of one target, with
    which you can iterate over the groups and read the table of annotations.
    :meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold_predict`
    trains one classifier per fold for all targets, and
    :meth:`~vassi.containers.multi_target.MultiTargetDataset.fit` trains the
    final one on the whole dataset. The length of this dataset is its number of
    :term:`groups <Group>`, each a set of individuals observed together.
    ``print(dataset)`` shows
    ``MultiTargetDataset[Dyad](len=2, num_samples=32, targets=[...])``.

    If some groups were scored for only a part of the targets, annotate with
    ``gaps="unlabeled"``. The tables then also need intervals of the background,
    for the scored time in which no other category occurred. A target without a
    table is unlabeled everywhere. By default, every target needs a table, and
    time without intervals is background.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig, extract_observations
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.columnar_store.store import ColumnBuffer
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> dataset = dataset_two_cages()
        >>> approach = extract_observations(dataset, column="annotation")
        >>> configs = {
        ...     "approach": CategoryConfig(["background", "approach"], "background"),
        ...     "contact": CategoryConfig(["apart", "contact"], "apart"),
        ... }
        >>> dtype = CategoricalDType(["apart", "contact"])
        >>> codes = ColumnBuffer(dtype, (len(approach),))
        >>> codes.extend((approach.start == 7).astype(np.uint8))
        >>> identity = approach.select_metadata_columns(["group", "actor", "recipient"])
        >>> contact = identity.with_column("category", codes.into_column())
        >>> annotated = dataset.with_annotations(
        ...     {"approach": approach, "contact": contact}, category_config=configs
        ... )
        >>> annotated
        MultiTargetDataset[Dyad](len=2, num_samples=32, targets=['approach', 'contact'])
        >>> annotated.y[4:8].tolist()
        [[0, 0], [0, 0], [1, 1], [1, 1]]
    """

    def __len__(self) -> int: ...
    @property
    def num_samples(self) -> int:
        """Number of timestamps, summed over all elements.

        Every target has the same timestamps, which are counted once. A dyad has
        only the timestamps that its two individuals share, and they are counted
        for ``(a, b)`` and for ``(b, a)``.
        """
        ...

    @property
    def actors(self) -> set[tuple[int | str, int | str]]:
        """Ids of the individuals that are the actor of an element, as pairs
        ``(group_id, actor_id)``.

        In a dataset of dyads, these are the actors of the dyads.
        :attr:`~vassi.containers.multi_target.MultiTargetDataset.individuals` also
        contains the recipients.
        """
        ...

    @property
    def individuals(self) -> set[tuple[int | str, int | str]]:
        """Ids of all individuals, actors and recipients, as pairs
        ``(group_id, individual_id)``.

        In a dataset of individuals, this is the same set as
        :attr:`~vassi.containers.multi_target.MultiTargetDataset.actors`.
        """
        ...

    @property
    def category_configs(self) -> dict[str, CategoryConfig]:
        """Categories and background of each target, in the order of the targets."""
        ...

    @property
    def y(self) -> np.ndarray[tuple[int, int], np.dtype[np.uint8 | np.float32]]:
        """Category code of each timestamp, one column per target.

        The shape is ``(num_samples, n_targets)``. A code is the position of a
        category in the configuration of the target in
        :attr:`~vassi.containers.multi_target.MultiTargetDataset.category_configs`.
        The rows are in the order of the groups in the dataset, and within a
        group in the order of its elements.

        The element type is :class:`np.uint8 <numpy.uint8>`. If the dataset was
        annotated with ``gaps="unlabeled"``, it is
        :class:`np.float32 <numpy.float32>`. ``NaN`` then stands for
        :term:`unlabeled <Unlabeled>`, a timestamp at which the category of the
        target is not known.

        Warning:
            Select the labeled timestamps of a column before you compare or
            convert its codes. For ``NaN``, ``y != code`` is ``True`` with every
            ``code``, and a conversion to :class:`np.uint8 <numpy.uint8>` can
            give the code of a category.

        Note:
            Every access computes a new matrix. Store it in a variable before a
            loop.
        """
        ...

    @property
    def labeled(self) -> np.ndarray[tuple[int, int], np.dtype[np.bool_]]:
        """Boolean mask of the timestamps that have a label, one column per target.

        All entries are ``True`` unless the dataset was annotated with
        ``gaps="unlabeled"``.
        """
        ...

    @overload
    def target(
        self: PredictedMultiTargetDataset, name: str
    ) -> AnnotatedPredictedDataset: ...
    @overload
    def target(self, name: str) -> AnnotatedDataset:
        """Return the dataset of one target.

        It contains the labels of this target and, for a
        :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset`, the
        predictions. The returned dataset shares its data and its computed
        tables and scores with this one.

        Args:
            name: Name of the target, a key of
                :attr:`~vassi.containers.multi_target.MultiTargetDataset.category_configs`.

        Returns:
            An :class:`~vassi.containers.dataset.AnnotatedDataset`, or an
            :class:`~vassi.containers.dataset.AnnotatedPredictedDataset` if this
            dataset has predictions.

        Raises:
            ValueError: If ``name`` is not a target.

        Example:
            >>> from vassi.doc_fixtures.containers import multi_target_dataset_two_cages
            >>> annotated = multi_target_dataset_two_cages()
            >>> annotated.target("contact").num_samples_by_category()
            {'apart': 24, 'contact': 8}

        Warning:
            To split the actors, use the methods of the dataset with all
            targets.
            :meth:`AnnotatedDataset.k_fold <vassi.containers.dataset.AnnotatedDataset.k_fold>`
            and
            :meth:`AnnotatedDataset.split <vassi.containers.dataset.AnnotatedDataset.split>`
            require only the categories of this target in each part. The folds
            of one target can differ from the folds of another, and from those
            of
            :meth:`MultiTargetDataset.k_fold <vassi.containers.multi_target.MultiTargetDataset.k_fold>`
            and
            :meth:`MultiTargetDataset.k_fold_predict <vassi.containers.multi_target.MultiTargetDataset.k_fold_predict>`.
            To evaluate the folds of a cross-prediction, create them again with
            :meth:`MultiTargetDataset.k_fold <vassi.containers.multi_target.MultiTargetDataset.k_fold>`
            and select the actors of each fold with
            :meth:`MultiTargetDataset.with_selection <vassi.containers.multi_target.MultiTargetDataset.with_selection>`.
        """
        ...

    def with_selection(
        self,
        actors: Iterable[
            int
            | str
            | tuple[int | str, int | str]
            | selection_scope.Actor
            | selection_scope.SpecificActor
            | selection_scope.Group
        ],
        *,
        discard: bool = False,
        include_recipients: bool = False,
    ) -> Self:
        """Keep or remove the elements of the given actors in every target.

        :meth:`Dataset.with_selection <vassi.containers.dataset.Dataset.with_selection>`
        describes how actors are selected. The remaining elements keep their
        labels and predictions.

        Args:
            actors: The actors to select. Each entry is an actor id, a
                ``(group_id, actor_id)`` tuple or a scope from
                :mod:`~vassi.containers.scoping.selection_scope`.
            discard: With the default ``False``, the elements of the given
                actors are kept and the others are removed. With ``True``, it is
                the other way around.
            include_recipients: With the default ``False``, only the actor of a
                dyad counts. With ``True``, the dyads whose actor and recipient
                are both in ``actors`` are kept. Together with ``discard=True``,
                the dyads whose actor or recipient is in ``actors`` are removed.
                An entry can then also name an individual that is only a
                recipient.
                :meth:`Dataset.split <vassi.containers.dataset.Dataset.split>`
                describes when a train part needs this.

        Returns:
            A new object of the same class with the remaining elements.

        Raises:
            KeyError: If an entry names a group that is not in the dataset, or
                an actor that is not in this group. For an id without a group,
                only a string that is not in the categories of the ids raises
                it. Any other id without a matching actor is skipped.
            TypeError: If an id is a string in a dataset with integer ids, or an
                integer in a dataset with string ids. Also if an entry is of
                another type, for example a
                :class:`~vassi.containers.scoping.interaction_scope.ThisDyad`.
            TypeError: If ``actors`` is a single string or another value that is
                not an iterable. Pass a list for one id.
            ValueError: If ``actors`` is empty, or if no element remains.
            ValueError: If ``include_recipients`` is ``True`` in a dataset of
                individuals.

        Example:
            >>> from vassi.doc_fixtures.containers import multi_target_dataset_two_cages
            >>> annotated = multi_target_dataset_two_cages()
            >>> selected = annotated.with_selection([("cage_1", "resident")])
            >>> selected.actors
            {('cage_1', 'resident')}
            >>> selected.y.shape
            (8, 2)
        """
        ...

    def split(
        self,
        size: int | float,
        *,
        categories: Mapping[str, Iterable[str]] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[Self, Self]:
        """Split the actors into train and test, with the same actors in every
        target.

        Works like
        :meth:`AnnotatedDataset.split <vassi.containers.dataset.AnnotatedDataset.split>`,
        with the categories of all targets. Each side has at least one timestamp
        of every required category of every target. The sides depend on the
        order of the targets.

        An animal that was tracked in two groups, is the recipient of a dyad or
        is a neighbor for a :class:`~vassi.containers.sampling.NeighborExtractor` can
        be on both sides.
        :meth:`Dataset.split <vassi.containers.dataset.Dataset.split>` describes a
        ``group_by`` for each case, and a selection without recipients of the
        other side.

        Args:
            size: Size of the train side, which is returned first. An
                :class:`int` is a number of actors. A :class:`float` in
                ``(0, 1)`` is a fraction of the actors, rounded to the nearest
                whole number, and up in case of a tie. The remaining actors form
                the test side. Because of the required categories, the train
                side can end up with more or fewer actors than ``size``.
            categories: For each target, the categories that both sides must
                have. A target that is left out is not checked. Defaults to
                ``None``, which requires every category of every target,
                including the backgrounds.
            group_by: A scope from :mod:`~vassi.containers.scoping.grouping_scope`
                that assigns every actor of the dataset to a block. A block
                always stays together. The order of the mapping does not matter.
                The blocks are taken in random order, and each one is added to
                the train side if this side then has at most ``size`` actors.
                The train side can end up smaller than ``size``. Defaults to
                ``None``, which assigns each actor separately.
            random_state: Seed or :class:`numpy.random.Generator`. The same
                integer gives the same split of a dataset again. Defaults to
                ``None``, which takes a random seed from the system.

        Returns:
            A pair ``(train, test)`` of datasets with all targets.

        Raises:
            ValueError: If ``size`` does not split the actors into two non-empty
                sides, as in
                :meth:`Dataset.split <vassi.containers.dataset.Dataset.split>`.
            ValueError: If no split of the actors, or of the blocks of
                ``group_by``, has every required category on both sides. The
                message names the category and its target.
            ValueError: If the search for an assignment stops before it finds
                one. The message names the category that the fewest actors or blocks
                show. Another ``random_state`` can succeed.
            ValueError: If ``categories`` contains a name that is not a target,
                or not a category of its target.
            ValueError: If all targets together have more than 256 categories,
                also when ``categories`` requires fewer.
            ValueError: If ``group_by`` leaves out an actor, recipient, dyad or
                group of the dataset, or has an entry for an id that is not in
                the dataset. Also if it assigns the elements of one actor to
                different blocks, or needs recipients in a dataset of
                individuals.
            ValueError: If ``group_by`` has fewer than two blocks, or if every
                block has more actors than ``size``.

        Example:
            >>> from vassi.doc_fixtures.containers import multi_target_dataset_two_cages
            >>> annotated = multi_target_dataset_two_cages()
            >>> train, test = annotated.split(0.5, random_state=0)
            >>> len(train.actors), len(test.actors)
            (2, 2)
        """
        ...

    def k_fold(
        self,
        k: int,
        *,
        categories: Mapping[str, Iterable[str]] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> Sequence[tuple[Self, Self]]:
        """Split the actors into ``k`` folds, with the same actors in every target.

        Works like
        :meth:`AnnotatedDataset.k_fold <vassi.containers.dataset.AnnotatedDataset.k_fold>`,
        with the categories of all targets. The test part of every
        :term:`fold <Fold>`, one train-test partition of the actors, has at
        least one timestamp of every required category of every target. The
        folds depend on the order of the targets.

        If too few actors or blocks show a category, an assignment does not
        exist. List the other categories in ``categories``.

        An animal that was tracked in two groups, is the recipient of a dyad or
        is a neighbor for a :class:`~vassi.containers.sampling.NeighborExtractor` can
        be on both sides of a fold.
        :meth:`Dataset.split <vassi.containers.dataset.Dataset.split>` describes a
        ``group_by`` for each case, and a selection without recipients of the
        other side.

        Args:
            k: Number of folds. Must be at least 2.
            categories: For each target, the categories that the test part of
                every fold must have. A target that is left out is not checked.
                Defaults to ``None``, which requires every category of every
                target, including the backgrounds.
            group_by: A scope from :mod:`~vassi.containers.scoping.grouping_scope`
                that assigns every actor of the dataset to a block. A block
                always stays together. The order of the mapping does not matter.
                Defaults to ``None``, which assigns each actor separately.
            random_state: Seed or :class:`numpy.random.Generator`. The same
                integer gives the same folds of a dataset again. Defaults to
                ``None``, which takes a random seed from the system.

        Returns:
            A list of ``k`` pairs ``(train, test)`` of datasets with all
            targets.

        Raises:
            ValueError: If ``k`` is below 2 or larger than the number of actors.
            ValueError: If no assignment of the actors, or of the blocks of
                ``group_by``, has every required category in every fold. The
                message names the category and its target.
            ValueError: If the search for an assignment stops before it finds
                one. The message names the category that the fewest actors or blocks
                show. Another ``random_state`` can succeed.
            ValueError: If ``categories`` contains a name that is not a target,
                or not a category of its target.
            ValueError: If all targets together have more than 256 categories,
                also when ``categories`` requires fewer.
            ValueError: If ``group_by`` leaves out an actor, recipient, dyad or
                group of the dataset, or has an entry for an id that is not in
                the dataset. Also if it assigns the elements of one actor to
                different blocks, or needs recipients in a dataset of
                individuals.
            ValueError: If ``group_by`` has fewer blocks than ``k``.

        Example:
            >>> from vassi.doc_fixtures.containers import multi_target_dataset_two_cages
            >>> annotated = multi_target_dataset_two_cages()
            >>> folds = annotated.k_fold(2, random_state=0)
            >>> [len(test.actors) for _, test in folds]
            [2, 2]
        """
        ...

    def sample_by_categories(
        self,
        category_sizes: Mapping[
            str,
            Mapping[str, int | float] | Mapping[str | tuple[str, ...], int | float],
        ],
        extractor: BaseExtractor,
        *,
        pinned: np.ndarray[tuple[int], np.dtype[np.integer]] | None = None,
        min_per_stratum: int = 1,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[
        np.ndarray[tuple[int, int], np.dtype[np.float64]],
        np.ndarray[tuple[int, int], np.dtype[np.uint8 | np.float32]],
        dict[str, CategoryConfig],
    ]:
        """Draw training samples by the categories of the targets.

        A :term:`sample <Sample>` is one timestamp of an individual or a dyad.
        The targets are drawn one after the other, in the order of the dataset.
        Samples that are drawn for one target count toward the sizes of the
        next, and a sample with a category of two targets counts for both. A
        size is therefore a minimum, and samples for another target can add to
        it. The drawn samples depend on the order of the targets.

        A drawn sample has the labels of every target. It can have a category
        that ``category_sizes`` does not list. A category without samples is
        skipped without an error.
        :meth:`~vassi.containers.multi_target.MultiTargetDataset.fit` and
        :meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold_predict`
        raise an error if the drawn samples lack a category. If you fit a
        classifier to the samples yourself, check the drawn labels for missing
        categories.

        Args:
            category_sizes: For each target, a mapping from category name, or
                tuple of names, to a size, as in
                :meth:`Sampler.sample_by_categories <vassi.containers.sampling.Sampler.sample_by_categories>`.
                An :class:`int` is a number of samples. If fewer samples have
                this category, all of them are drawn without an error. A
                :class:`float` in ``(0, 1]`` is a fraction of the samples with
                this category. A tuple gives its categories one shared size, and
                each sample keeps the label of its category. The method does not
                draw samples for a target that is left out, but the drawn
                samples also have its labels.
            extractor: The :term:`extractor <Extractor>` for the elements of
                this dataset, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`.
            pinned: Indices of samples to return in any case. They count toward
                the sizes and can be unlabeled. Defaults to ``None``.
            min_per_stratum: Number of samples that each size reserves for each
                interval with the category. Defaults to ``1``.
            random_state: Seed or :class:`numpy.random.Generator`. Defaults to
                ``None``, which takes a random seed from the system.

        Returns:
            A tuple ``(X, y, category_configs)`` with the samples in ascending
            order of their index. ``X`` has shape ``(n_samples, n_features)``.
            ``y`` has shape ``(n_samples, n_targets)`` and the element type of
            :attr:`~vassi.containers.multi_target.MultiTargetDataset.y`. The
            configurations are those of the dataset, with every category.

        Raises:
            ValueError: If ``category_sizes`` contains a name that is not a
                target, or not a category of its target. Also if a size is
                negative, a fraction is above 1, or a size is too small to give
                a sample of a category that has samples.
            KeyError: If ``extractor`` reads a column that the trajectories do
                not have. :class:`~vassi.containers.sampling.KernelExtractor`
                describes the other errors of an extractor that does not fit.
            IndexError: If an index in ``pinned`` is past the last sample.
            ValueError: If an index in ``pinned`` is negative.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     keypoint_kernel_extractor,
            ...     multi_target_dataset_two_cages,
            ... )
            >>> annotated = multi_target_dataset_two_cages()
            >>> features, labels, configs = annotated.sample_by_categories(
            ...     {"contact": {"contact": 1.0}, "approach": {"background": 6}},
            ...     keypoint_kernel_extractor(),
            ...     random_state=0,
            ... )
            >>> features.shape, labels.shape
            ((14, 2), (14, 2))
            >>> labels.sum(axis=0).tolist()
            [8, 8]
        """
        ...

    def predict(
        self,
        model: MultiTargetClassifier,
        extractor: BaseExtractor,
        *,
        category_config: Mapping[str, CategoryConfig | tuple[CategoricalDType, str]],
    ) -> PredictedMultiTargetDataset:
        """Predict the probabilities of all targets with one classifier.

        ``predict_proba`` is called once for each element that has timestamps,
        with one row per timestamp. The features of an element are extracted
        once for all targets. If this dataset already has predictions, the new
        ones replace them.

        To predict data without annotations, annotate a dataset without tables,
        as in the example. All of its timestamps are
        :term:`unlabeled <Unlabeled>`, which means that their categories are not
        known.

        Args:
            model: Fitted classifier with the methods of
                :class:`~vassi.containers.protocols.MultiTargetClassifier` and a
                ``classes_`` attribute, for example from
                :meth:`~vassi.containers.multi_target.MultiTargetDataset.fit`. Its
                ``predict_proba`` returns a list with one matrix per target.
                With one target it can return the matrix itself. The matrices
                have to be in the order of the targets of this dataset. If the
                classifier was trained with the targets in another order, the
                probabilities are assigned to the wrong targets. This raises an
                error only if ``category_config`` has the targets in this other
                order too, or if the targets have different numbers of
                categories.
            extractor: The :term:`extractor <Extractor>` for the elements of
                this dataset, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`.
            category_config: For each target, in the order of the targets, the
                categories of the columns of its matrix, as a
                :class:`~vassi.containers.CategoryConfig` or as a pair
                ``(CategoricalDType, background_name)``. Pass the configurations
                of the training labels.
                :meth:`~vassi.containers.multi_target.MultiTargetDataset.fit` returns
                them with the model. If one has the same number of categories in
                another order, the probabilities are assigned to the wrong
                categories without an error.

        Returns:
            A new :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset`.

        Raises:
            TypeError: If ``model`` is a class instead of an instance.
            ValueError: If ``model`` is not fitted.
            ValueError: If the names in ``category_config`` are not those of the
                targets, or are in another order.
            ValueError: If the number of matrices is not the number of targets,
                or if a matrix contains ``NaN`` or does not have one row per
                timestamp and one column per category. The message names the
                target of such a matrix.
            TypeError: If ``predict_proba`` returns one array for several
                targets.
            KeyError: If ``extractor`` reads a column that the trajectories do
                not have. :class:`~vassi.containers.sampling.KernelExtractor`
                describes the other errors of an extractor that does not fit.

        Example:
            >>> from sklearn.tree import DecisionTreeClassifier
            >>> from vassi.doc_fixtures.containers import (
            ...     dataset_two_cages,
            ...     keypoint_kernel_extractor,
            ...     multi_target_dataset_two_cages,
            ... )
            >>> def draw(dataset, extractor, *, random_state):
            ...     sizes = {"approach": {"background": 1.0, "approach": 1.0}}
            ...     return dataset.sample_by_categories(
            ...         sizes, extractor, random_state=random_state
            ...     )
            >>> extractor = keypoint_kernel_extractor()
            >>> model, configs = multi_target_dataset_two_cages().fit(
            ...     DecisionTreeClassifier(),
            ...     extractor,
            ...     draw,
            ...     balance_sample_weights=False,
            ...     random_state=0,
            ... )
            >>> unlabeled = dataset_two_cages().with_annotations(
            ...     {}, category_config=configs, gaps="unlabeled"
            ... )
            >>> predicted = unlabeled.predict(model, extractor, category_config=configs)
            >>> predicted.target("contact").y_proba.shape
            (32, 2)
        """
        ...

    def k_fold_predict(
        self,
        k: int,
        model: MultiTargetClassifier,
        extractor: _ExtractorT,
        sampling_fn: MultiTargetSamplingFn[
            MultiTargetDataset, _ExtractorT, CategoryConfig
        ],
        *,
        categories: Mapping[str, Iterable[str]] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
        balance_sample_weights: bool | WeightingFn[CategoryConfig] = True,
        random_state: int | np.random.Generator | None = None,
    ) -> PredictedMultiTargetDataset:
        """Predict each actor with a model that was trained on other actors.

        This is a ``k``-fold cross-validation of all targets in one call. The
        actors are divided into ``k`` folds. For each :term:`fold <Fold>`, one
        train-test partition of the actors, ``sampling_fn`` draws
        :term:`samples <Sample>`, single timestamps of individuals or dyads,
        from the other folds. A copy of ``model`` is fitted to these samples and
        predicts all targets for the actors of the fold. Every element therefore
        gets its probabilities from a model that was trained without the elements
        of its actor.

        The result does not contain the models of the folds. When you have
        chosen all settings, train the final model on all actors of this dataset
        with :meth:`~vassi.containers.multi_target.MultiTargetDataset.fit`.

        By default, every fold needs every category of every target. If too few
        actors or blocks show a category, list the others in ``categories``. If
        at least two of them show it, the train part of every fold still has it,
        with the rare exception that
        :meth:`AnnotatedDataset.k_fold <vassi.containers.dataset.AnnotatedDataset.k_fold>`
        describes.

        If only one actor or block shows a category, the train part of its fold
        lacks it. This fold is drawn before the first classifier is fitted, and
        the draw raises an error if ``sampling_fn`` returns a configuration with
        the category, as
        :meth:`~vassi.containers.multi_target.MultiTargetDataset.sample_by_categories`
        does. To predict the other categories, annotate the dataset again
        without this one or without its target. You can also change the drawn
        labels and the configuration in ``sampling_fn``, in the same way in
        every fold.

        This method uses the folds that
        :meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold` returns for
        the same ``k``, ``categories``, ``group_by`` and integer
        ``random_state``. To evaluate each fold, pass its ``test.actors`` to
        :meth:`~vassi.containers.multi_target.MultiTargetDataset.with_selection` of
        the returned dataset.

        An actor is a pair ``(group_id, actor_id)``. An animal that was tracked
        in two groups is two actors. They can end up on both sides of a fold
        without an error. Pass a
        :class:`~vassi.containers.scoping.grouping_scope.Actor` that maps each actor
        id to a different block as ``group_by``. All elements with this animal
        as the actor are then in one fold. If the animal has another id in each
        group, map these ids to the same block.

        In a dataset of :term:`dyads <Dyad>`, ordered pairs of an actor and a
        recipient, the actor decides in which fold a dyad is. A held-out
        individual can therefore still be the recipient in training samples. If
        features and labels are the same in both directions, for example the
        distance and a mutual contact, the training samples of ``(1, 0)``
        are nearly copies of the held-out samples of ``(0, 1)``. This
        :term:`leakage <Leakage>` of labels between the two sides makes the
        scores too high. A
        :class:`~vassi.containers.scoping.grouping_scope.Actor` scope does not prevent
        this. Pass a :class:`~vassi.containers.scoping.grouping_scope.Group` that maps
        each group to a different block as ``group_by`` to keep whole groups in
        one fold. If groups share animals, give them the same block, which
        covers both cases. If this is not possible, draw from
        ``train.with_selection(train.actors, include_recipients=True)`` in
        ``sampling_fn``. This is needed for mutual behaviors. Directed ones,
        such as chasing, do not need it. The selection also removes the dyads
        toward individuals that are not actors in this dataset, and can remove
        all samples of a rare category from a train part. The draw of this fold
        then fails if it needs the category, possibly after classifiers of other
        folds were fitted.

        With a :class:`~vassi.containers.sampling.NeighborExtractor`, a held-out
        individual can be a neighbor in training samples, for individuals and for
        dyads. Only ``group_by`` with a
        :class:`~vassi.containers.scoping.grouping_scope.Group` keeps all neighbors in
        one fold.

        Args:
            k: Number of folds. Must be at least 2.
            model: Untrained
                :class:`~vassi.containers.protocols.MultiTargetClassifier` with
                ``random_state`` among its parameters. The model itself is not
                changed. For each fold, a copy with another seed is fitted.
                Unlabeled samples and weights need a classifier with
                ``supports_unlabeled = True``.
            extractor: The :term:`extractor <Extractor>` for the elements of
                this dataset, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`.
            sampling_fn: :term:`Sampling function <Sampling function>`, a
                callable that draws training samples from the train part of a
                fold. It is called once per fold as
                ``sampling_fn(train, extractor, random_state=seed)`` and returns
                the features, the labels of all targets and their
                configurations, as
                :meth:`~vassi.containers.multi_target.MultiTargetDataset.sample_by_categories`
                does. It can return other labels than those of the dataset.
            categories: For each target, the categories that the test part of
                every fold must have. A target that is left out is not checked.
                Defaults to ``None``, which requires every category of every
                target, including the backgrounds.
            group_by: A scope from :mod:`~vassi.containers.scoping.grouping_scope`
                that assigns every actor of the dataset to a block. A block
                always stays together. The order of the mapping does not matter.
                Defaults to ``None``, which assigns each actor separately.
            balance_sample_weights: ``True``, the default, gives the categories
                of a target the same total weight. The weights of a target sum
                to the number of its labeled samples. In a classifier with
                shared parameters, a target with more labels therefore has more
                influence. ``False`` fits without weights. A callable is called
                once per fold and target as
                ``balance_sample_weights(labels, category_config=config)``, with
                the :class:`np.uint8 <numpy.uint8>` codes of the samples that
                are labeled for the target, and returns one weight per label.
                Unlabeled samples have weight 0.
            random_state: Seed or :class:`numpy.random.Generator` for the folds,
                the draws and the classifiers. In each fold, the draw and the
                classifier get separate seeds that are derived from
                ``random_state``. Defaults to ``None``, which takes a random
                seed from the system.

        Returns:
            A new :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset`
            with the held-out probabilities of every element. It does not have
            predicted labels until you call
            :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.discretize`
            on it.

        Raises:
            ValueError: If ``k``, ``categories`` or ``group_by`` does not pass
                one of the checks that
                :meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold`
                lists.
            ValueError: If ``model`` lacks ``supports_unlabeled``, and either
                ``balance_sample_weights`` is not ``False`` or a draw has
                unlabeled samples. Draws are checked fold by fold. An error in a
                draw or a fit gives the number of the fold, counted from 1, in
                its message or in a note. An error in ``predict_proba`` does
                not.
            ValueError: If the drawn labels do not have one row per sample and
                one column per target, have a value that is not a code of the
                target, or lack a category.
            ValueError: If the drawn configurations do not name the targets in
                their order, or the configuration of a target differs between
                folds. Codes that belong to another configuration than the
                returned one cannot be detected.
            KeyError: If ``extractor`` reads a column that the trajectories do
                not have. :class:`~vassi.containers.sampling.KernelExtractor`
                describes the other errors of an extractor that does not fit an
                element. All of them are raised before the first draw.
            ValueError: If ``fit`` does not return a classifier with
                ``classes_``.
            ValueError: If the number of weights that a callable returns is not
                the number of labels that it received.
            ValueError: If the probabilities do not fit the targets, as in
                :meth:`~vassi.containers.multi_target.MultiTargetDataset.predict`.
            TypeError: If ``model`` is a class, lacks a method or the parameter
                ``random_state``, or cannot be rebuilt from its parameters.
            TypeError: If ``sampling_fn`` does not return a tuple of three with
                a 2-D :class:`np.float64 <numpy.float64>` array of features and
                a 2-D :class:`np.uint8 <numpy.uint8>` or
                :class:`np.float32 <numpy.float32>` array of labels.

        Example:
            >>> from sklearn.tree import DecisionTreeClassifier
            >>> from vassi.doc_fixtures.containers import (
            ...     keypoint_kernel_extractor,
            ...     multi_target_dataset_two_cages,
            ... )
            >>> def draw(train, extractor, *, random_state):
            ...     sizes = {
            ...         "approach": {"background": 1.0, "approach": 1.0},
            ...         "contact": {"apart": 5, "contact": 1.0},
            ...     }
            ...     return train.sample_by_categories(
            ...         sizes, extractor, random_state=random_state
            ...     )
            >>> annotated = multi_target_dataset_two_cages()
            >>> predicted = annotated.k_fold_predict(
            ...     2,
            ...     DecisionTreeClassifier(),
            ...     keypoint_kernel_extractor(),
            ...     draw,
            ...     balance_sample_weights=False,
            ...     random_state=0,
            ... )
            >>> scores = predicted.discretize().f1_score_timestamps()
            >>> [score.shape for score in scores.values()]
            [(2,), (2,)]

        Note:
            This method needs ``scikit-learn``, which is part of the extra
            ``classifiers`` of vassi. Install it with
            ``pip install "vassi[classifiers]"``. The method copies ``model`` with
            ``scikit-learn``, even if it comes from another package.
        """
        ...

    def fit(
        self,
        model: _ClassifierT,
        extractor: _ExtractorT,
        sampling_fn: MultiTargetSamplingFn[
            MultiTargetDataset, _ExtractorT, CategoryConfig
        ],
        *,
        balance_sample_weights: bool | WeightingFn[CategoryConfig] = True,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[_ClassifierT, dict[str, CategoryConfig]]:
        """Train one model for all targets, in the same way as in a fold.

        ``sampling_fn`` draws :term:`samples <Sample>`, single timestamps of
        individuals or dyads, from all elements, and a copy of ``model`` is
        fitted to them. The samples are checked and weighted as in
        :meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold_predict`.

        Use this method after the cross-validation, with the model, the
        extractor, the sampling function and the weights that you have chosen
        there. Train on the whole train side to predict the test side of a
        :meth:`~vassi.containers.multi_target.MultiTargetDataset.split`. To predict
        new data, train on all annotated data. Pass the model and the
        configurations to
        :meth:`~vassi.containers.multi_target.MultiTargetDataset.predict`, whose
        example predicts data without annotations.

        Args:
            model: Untrained
                :class:`~vassi.containers.protocols.MultiTargetClassifier` with
                ``random_state`` among its parameters. The model itself is not
                changed. A copy with another seed is fitted. Unlabeled samples
                and weights need a classifier with
                ``supports_unlabeled = True``.
            extractor: The :term:`extractor <Extractor>` that computes the
                features, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`. Pass the same one
                to :meth:`~vassi.containers.multi_target.MultiTargetDataset.predict`.
            sampling_fn: :term:`Sampling function <Sampling function>`, a
                callable that draws training samples, as in
                :meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold_predict`.
                It is called once as
                ``sampling_fn(dataset, extractor, random_state=seed)``, with
                this dataset. The drawn samples have to contain every category
                of the configurations that it returns.
            balance_sample_weights: ``True``, the default, gives the categories
                of a target the same total weight in the drawn samples.
                ``False`` fits without weights. A callable is called once per
                target as
                ``balance_sample_weights(labels, category_config=config)``, with
                the labels of the samples that are labeled for the target, and
                returns one weight per label. Unlabeled samples have weight 0.
            random_state: Seed or :class:`numpy.random.Generator`. The draw and
                the classifier get separate seeds that are derived from it. The
                same integer gives the same model again if ``sampling_fn`` draws
                with its seed. Defaults to ``None``, which takes a random seed
                from the system.

        Returns:
            A tuple ``(model, category_configs)`` with the fitted copy and the
            configuration of each target that ``sampling_fn`` returned. The copy
            has the class of the argument ``model``.

        Raises:
            ValueError: If ``model`` lacks ``supports_unlabeled``, and either
                ``balance_sample_weights`` is not ``False`` or the draw has
                unlabeled samples.
            ValueError: If the drawn labels do not have one row per sample and
                one column per target, have a value that is not a code of the
                target, or lack a category.
            ValueError: If the drawn configurations do not name the targets in
                their order.
            KeyError: If ``extractor`` reads a column that the trajectories do
                not have. :class:`~vassi.containers.sampling.KernelExtractor`
                describes the other errors of an extractor that does not fit an
                element. All of them are raised before the draw.
            ValueError: If ``fit`` of the classifier does not return a
                classifier with ``classes_``.
            ValueError: If the number of weights that a callable returns is not
                the number of labels that it received.
            TypeError: If ``model`` is a class, lacks a method or the parameter
                ``random_state``, or cannot be rebuilt from its parameters.
            TypeError: If ``sampling_fn`` does not return a tuple of three with
                a 2-D :class:`np.float64 <numpy.float64>` array of features and
                a 2-D :class:`np.uint8 <numpy.uint8>` or
                :class:`np.float32 <numpy.float32>` array of labels.

        Example:
            >>> from sklearn.tree import DecisionTreeClassifier
            >>> from vassi.doc_fixtures.containers import (
            ...     keypoint_kernel_extractor,
            ...     multi_target_dataset_two_cages,
            ... )
            >>> def draw(dataset, extractor, *, random_state):
            ...     sizes = {"contact": {"apart": 5, "contact": 1.0}}
            ...     return dataset.sample_by_categories(
            ...         sizes, extractor, random_state=random_state
            ...     )
            >>> train, test = multi_target_dataset_two_cages().split(0.5, random_state=0)
            >>> extractor = keypoint_kernel_extractor()
            >>> model, configs = train.fit(
            ...     DecisionTreeClassifier(),
            ...     extractor,
            ...     draw,
            ...     balance_sample_weights=False,
            ...     random_state=0,
            ... )
            >>> predicted = test.predict(model, extractor, category_config=configs)
            >>> predicted.target("contact").y_proba.shape
            (16, 2)

        Note:
            This method needs ``scikit-learn``, which is part of the extra
            ``classifiers`` of vassi. Install it with
            ``pip install "vassi[classifiers]"``. The method copies ``model`` with
            ``scikit-learn``, even if it comes from another package.
        """
        ...

    def with_predictions(
        self,
        y_proba: Mapping[
            str, np.ndarray[tuple[int, int], np.dtype[np.float32 | np.float64]]
        ],
        *,
        category_config: Mapping[str, CategoryConfig | tuple[CategoricalDType, str]],
    ) -> PredictedMultiTargetDataset:
        """Add predicted probabilities for each target, one row per timestamp.

        The result has probabilities and no predicted labels until you call
        :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.discretize`
        on it. If this dataset already has predictions, the new ones replace
        them.

        Args:
            y_proba: Probability matrix of each target, as in
                :meth:`Dataset.with_predictions <vassi.containers.dataset.Dataset.with_predictions>`,
                with one row per timestamp and one column per category of its
                configuration.
            category_config: For each target, the categories of the columns of
                its matrix, as a :class:`~vassi.containers.CategoryConfig` or as a
                pair ``(CategoricalDType, background_name)``. They can differ
                from the categories of the annotations.

        Returns:
            A new :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset`.

        Raises:
            TypeError: If a matrix is not a numpy array of element type
                :class:`np.float32 <numpy.float32>` or
                :class:`np.float64 <numpy.float64>`.
            ValueError: If the names in ``y_proba`` or ``category_config`` are
                not those of the targets.
            ValueError: If a matrix has the wrong shape for the dataset or for
                its configuration, or contains ``NaN``, a negative value or an
                infinite value. The message names the target.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.containers import multi_target_dataset_two_cages
            >>> annotated = multi_target_dataset_two_cages()
            >>> uniform = np.full((annotated.num_samples, 2), 0.5)
            >>> predicted = annotated.with_predictions(
            ...     {"approach": uniform, "contact": uniform},
            ...     category_config=annotated.category_configs,
            ... )
            >>> predicted.target("contact").y_proba.shape
            (32, 2)
        """
        ...

    @override
    def __repr__(self) -> str: ...

class PredictedMultiTargetDataset(MultiTargetDataset):
    """A dataset with annotations and predictions for several targets.

    :meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold_predict`,
    :meth:`~vassi.containers.multi_target.MultiTargetDataset.predict` and
    :meth:`~vassi.containers.multi_target.MultiTargetDataset.with_predictions` return
    this class. The dataset of each :term:`target <Target>`, a set of exclusive
    categories with one background, is an
    :class:`~vassi.containers.dataset.AnnotatedPredictedDataset`. Scores and confusion
    matrices are mappings from the name of a target to an array. It is the array
    that the method of the same name returns for the dataset of the target.

    Scores need predicted labels. Call
    :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.discretize`
    first.
    :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.map_targets`
    applies smoothing, cleaning or the resolution of overlaps to the targets
    that need it.

    Example:
        >>> import numpy as np
        >>> from vassi.doc_fixtures.containers import multi_target_dataset_two_cages
        >>> annotated = multi_target_dataset_two_cages()
        >>> approach = np.tile([0.7, 0.3], (annotated.num_samples, 1))
        >>> contact = np.tile([0.2, 0.8], (annotated.num_samples, 1))
        >>> predicted = annotated.with_predictions(
        ...     {"approach": approach, "contact": contact},
        ...     category_config=annotated.category_configs,
        ... ).discretize()
        >>> scores = predicted.f1_score_timestamps()
        >>> {name: score.round(2).tolist() for name, score in scores.items()}
        {'approach': [0.67, 0.0], 'contact': [0.0, 0.4]}
    """

    def map_targets(
        self,
        function: Callable[[str, AnnotatedPredictedDataset], AnnotatedPredictedDataset],
    ) -> Self:
        """Replace the dataset of each target with the result of a function.

        Args:
            function: Called with the name and the dataset of each target, in
                the order of the targets. It returns the dataset to use for that
                target, with the same elements. To leave a target as it is,
                return the dataset that the function received. An exception that
                is raised in the function is passed on, with a note that names
                the target.

        Returns:
            A new :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset`
            with the returned datasets. The labels, the predictions and both
            configurations of a target come from the dataset that was returned
            for it.

        Raises:
            ValueError: If a returned dataset has other elements than the one
                that the function received, for example after a selection.
                Select actors with
                :meth:`~vassi.containers.multi_target.MultiTargetDataset.with_selection`.
            TypeError: If the function returns something other than an
                :class:`~vassi.containers.dataset.AnnotatedPredictedDataset`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     predicted_multi_target_dataset_two_cages,
            ... )
            >>> def clean(name, dataset):
            ...     if name == "contact":
            ...         return dataset.clean_predictions(min_duration=2)
            ...     return dataset
            >>> predicted = predicted_multi_target_dataset_two_cages().discretize()
            >>> cleaned = predicted.map_targets(clean)
            >>> cleaned.target("contact").num_samples_by_predicted_category()
            {'apart': 25, 'contact': 7}
        """
        ...

    def discretize(
        self, thresholds: Mapping[str, Mapping[str, float]] | None = None
    ) -> Self:
        """Assign a category of each target to each timestamp from the probabilities.

        Works for each target like
        :meth:`PredictedDataset.discretize <vassi.containers.dataset.PredictedDataset.discretize>`,
        which describes the effect of thresholds.

        Args:
            thresholds: For each target, a mapping from category name to minimum
                probability. A target that is left out is discretized without
                thresholds. Defaults to ``None``, which does this for every
                target.

        Returns:
            A new :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset`
            with predicted labels for every target.

        Raises:
            ValueError: If ``thresholds`` contains a name that is not a target,
                or a category that is not in the prediction configuration of its
                target.
            ValueError: If a threshold value is ``nan`` or an infinity.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     predicted_multi_target_dataset_two_cages,
            ... )
            >>> predicted = predicted_multi_target_dataset_two_cages()
            >>> discretized = predicted.discretize({"contact": {"apart": 0.7}})
            >>> discretized.target("contact").num_samples_by_predicted_category()
            {'apart': 9, 'contact': 23}
        """
        ...

    def f1_score_timestamps(
        self,
        *,
        ignore: Mapping[str, Iterable[str]] | None = None,
        zero_division: float = 0.0,
    ) -> dict[str, np.ndarray[tuple[int], np.dtype[np.float64]]]:
        """Compute the F1 score per category and target from the timestamps.

        :meth:`AnnotatedPredictedDataset.f1_score_timestamps <vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_timestamps>`
        describes the score.

        Args:
            ignore: For each target, the names of annotated categories to leave
                out. Timestamps annotated with one of them are not counted. All
                categories count for a target that is left out. Defaults to
                ``None``, which counts all categories of every target.
            zero_division: Score of a category without annotated and without
                predicted timestamps. Defaults to ``0.0``, the lowest F1
                score.

        Returns:
            One 1-D :class:`np.float64 <numpy.float64>` array per target, with
            one score per category in the order of the prediction configuration
            of the target. The configurations of the annotations, in
            :attr:`~vassi.containers.multi_target.MultiTargetDataset.category_configs`,
            can have another order.

        Raises:
            ValueError: If this dataset does not have predicted labels. Call
                :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.discretize`
                first.
            ValueError: If ``ignore`` contains a name that is not a target, or a
                category that is not in the annotation configuration of its
                target.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     predicted_multi_target_dataset_two_cages,
            ... )
            >>> predicted = predicted_multi_target_dataset_two_cages().discretize()
            >>> scores = predicted.f1_score_timestamps()
            >>> {name: score.round(2).tolist() for name, score in scores.items()}
            {'approach': [0.61, 0.5], 'contact': [0.68, 0.3]}
        """
        ...

    def f1_score_annotations(
        self,
        *,
        ignore: Mapping[str, Iterable[str]] | None = None,
        zero_division: float = 0.0,
    ) -> dict[str, np.ndarray[tuple[int], np.dtype[np.float64]]]:
        """Compute the F1 score per category and target from the annotated intervals.

        :meth:`AnnotatedPredictedDataset.f1_score_annotations <vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_annotations>`
        describes the score.

        Args:
            ignore: For each target, the names of annotated categories to leave
                out. Intervals annotated with one of them are not counted. All
                categories count for a target that is left out. Defaults to
                ``None``, which counts all categories of every target.
            zero_division: Score of a category that neither belongs to an
                annotated interval nor is assigned to one. Defaults to ``0.0``,
                the lowest F1 score.

        Returns:
            One 1-D :class:`np.float64 <numpy.float64>` array per target, with
            one score per category in the order of the prediction configuration
            of the target. The configurations of the annotations, in
            :attr:`~vassi.containers.multi_target.MultiTargetDataset.category_configs`,
            can have another order.

        Raises:
            ValueError: If this dataset does not have predicted labels. Call
                :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.discretize`
                first.
            ValueError: If ``ignore`` contains a name that is not a target, or a
                category that is not in the annotation configuration of its
                target.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     predicted_multi_target_dataset_two_cages,
            ... )
            >>> predicted = predicted_multi_target_dataset_two_cages().discretize()
            >>> scores = predicted.f1_score_annotations()
            >>> {name: score.round(2).tolist() for name, score in scores.items()}
            {'approach': [0.73, 0.4], 'contact': [0.73, 0.4]}
        """
        ...

    def f1_score_predictions(
        self,
        *,
        ignore: Mapping[str, Iterable[str]] | None = None,
        zero_division: float = 0.0,
    ) -> dict[str, np.ndarray[tuple[int], np.dtype[np.float64]]]:
        """Compute the F1 score per category and target from the predicted intervals.

        :meth:`AnnotatedPredictedDataset.f1_score_predictions <vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_predictions>`
        describes the score.

        Args:
            ignore: For each target, the names of annotated categories to leave
                out. Each predicted interval is then assigned a category from
                the remaining annotated timestamps. An interval without such
                timestamps is not counted. All categories count for a target
                that is left out. Defaults to ``None``, which counts all
                categories of every target.
            zero_division: Score of a category that neither belongs to a
                predicted interval nor is assigned to one. Defaults to ``0.0``,
                the lowest F1 score.

        Returns:
            One 1-D :class:`np.float64 <numpy.float64>` array per target, with
            one score per category in the order of the prediction configuration
            of the target. The configurations of the annotations, in
            :attr:`~vassi.containers.multi_target.MultiTargetDataset.category_configs`,
            can have another order.

        Raises:
            ValueError: If this dataset does not have predicted labels. Call
                :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.discretize`
                first.
            ValueError: If ``ignore`` contains a name that is not a target, or a
                category that is not in the annotation configuration of its
                target.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     predicted_multi_target_dataset_two_cages,
            ... )
            >>> predicted = predicted_multi_target_dataset_two_cages().discretize()
            >>> scores = predicted.f1_score_predictions()
            >>> {name: score.round(2).tolist() for name, score in scores.items()}
            {'approach': [0.59, 0.53], 'contact': [0.67, 0.36]}
        """
        ...

    def confusion_timestamps(
        self,
        *,
        ignore: Mapping[str, Iterable[str]] | None = None,
    ) -> dict[str, np.ndarray[tuple[int, int], np.dtype[np.uint64]]]:
        """Compute the confusion matrix of the timestamps for each target.

        Entry ``[i, j]`` is the number of timestamps that are annotated as
        category ``i`` and predicted as category ``j``. Rows and columns are in
        the order of the categories in the prediction configuration of the
        target. The configurations of the annotations, in
        :attr:`~vassi.containers.multi_target.MultiTargetDataset.category_configs`,
        can have another order.
        :meth:`AnnotatedPredictedDataset.confusion_timestamps <vassi.containers.dataset.AnnotatedPredictedDataset.confusion_timestamps>`
        describes how to read the matrix.

        Args:
            ignore: For each target, the names of annotated categories to leave
                out. Timestamps annotated with one of them are not counted. The
                shape of the matrix stays the same. All categories count for a
                target that is left out. Defaults to ``None``, which counts all
                categories of every target.

        Returns:
            One square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)`` per target.

        Raises:
            ValueError: If this dataset does not have predicted labels. Call
                :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.discretize`
                first.
            ValueError: If ``ignore`` contains a name that is not a target, or a
                category that is not in the annotation configuration of its
                target.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     predicted_multi_target_dataset_two_cages,
            ... )
            >>> predicted = predicted_multi_target_dataset_two_cages().discretize()
            >>> matrices = predicted.confusion_timestamps()
            >>> {name: matrix.tolist() for name, matrix in matrices.items()}
            {'approach': [[11, 5], [9, 7]], 'contact': [[15, 9], [5, 3]]}
        """
        ...

    def confusion_annotations(
        self,
        *,
        ignore: Mapping[str, Iterable[str]] | None = None,
    ) -> dict[str, np.ndarray[tuple[int, int], np.dtype[np.uint64]]]:
        """Compute the confusion matrix of the annotated intervals for each target.

        Entry ``[i, j]`` is the number of intervals that are annotated as
        category ``i`` and assigned the predicted category ``j``. Rows and
        columns are in the order of the categories in the prediction
        configuration of the target. The configurations of the annotations, in
        :attr:`~vassi.containers.multi_target.MultiTargetDataset.category_configs`,
        can have another order.
        :meth:`AnnotatedPredictedDataset.confusion_annotations <vassi.containers.dataset.AnnotatedPredictedDataset.confusion_annotations>`
        describes how to read the matrix.

        Args:
            ignore: For each target, the names of annotated categories to leave
                out. Intervals annotated with one of them are not counted. The
                shape of the matrix stays the same. All categories count for a
                target that is left out. Defaults to ``None``, which counts all
                categories of every target.

        Returns:
            One square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)`` per target.

        Raises:
            ValueError: If this dataset does not have predicted labels. Call
                :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.discretize`
                first.
            ValueError: If ``ignore`` contains a name that is not a target, or a
                category that is not in the annotation configuration of its
                target.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     predicted_multi_target_dataset_two_cages,
            ... )
            >>> predicted = predicted_multi_target_dataset_two_cages().discretize()
            >>> matrices = predicted.confusion_annotations()
            >>> {name: matrix.tolist() for name, matrix in matrices.items()}
            {'approach': [[8, 0], [6, 2]], 'contact': [[4, 0], [3, 1]]}
        """
        ...

    def confusion_predictions(
        self,
        *,
        ignore: Mapping[str, Iterable[str]] | None = None,
    ) -> dict[str, np.ndarray[tuple[int, int], np.dtype[np.uint64]]]:
        """Compute the confusion matrix of the predicted intervals for each target.

        Entry ``[i, j]`` is the number of intervals that are predicted as
        category ``i`` and assigned the annotated category ``j``. Rows and
        columns are in the order of the categories in the prediction
        configuration of the target. The configurations of the annotations, in
        :attr:`~vassi.containers.multi_target.MultiTargetDataset.category_configs`,
        can have another order.
        :meth:`AnnotatedPredictedDataset.confusion_predictions <vassi.containers.dataset.AnnotatedPredictedDataset.confusion_predictions>`
        describes how to read the matrix.

        Args:
            ignore: For each target, the names of annotated categories to leave
                out. Each predicted interval is then assigned a category from
                the remaining annotated timestamps. An interval without such
                timestamps is not counted. The shape of the matrix stays the
                same. All categories count for a target that is left out.
                Defaults to ``None``, which counts all categories of every
                target.

        Returns:
            One square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)`` per target.

        Raises:
            ValueError: If this dataset does not have predicted labels. Call
                :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.discretize`
                first.
            ValueError: If ``ignore`` contains a name that is not a target, or a
                category that is not in the annotation configuration of its
                target.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     predicted_multi_target_dataset_two_cages,
            ... )
            >>> predicted = predicted_multi_target_dataset_two_cages().discretize()
            >>> matrices = predicted.confusion_predictions()
            >>> {name: matrix.tolist() for name, matrix in matrices.items()}
            {'approach': [[5, 3], [4, 4]], 'contact': [[7, 1], [6, 2]]}
        """
        ...
