"""Small example datasets and animals for the reference of :mod:`vassi.containers`.

Most functions build data of two animals, ``"resident"`` and ``"intruder"``,
that are tracked for eight timestamps:

- :func:`~vassi.doc_fixtures.containers.dataset_two_cages` builds a dataset of
  two cages with two animals each.
- :func:`~vassi.doc_fixtures.containers.group_two_dyads` builds a group with the
  two animals of one cage.
- :func:`~vassi.doc_fixtures.containers.dyad_two_actors` builds a
  :term:`dyad <Dyad>`, an ordered pair of an actor and a recipient, from these
  two animals.
- :func:`~vassi.doc_fixtures.containers.individual_one_actor` builds one animal.

For each of the four, there are functions that add annotations, predictions, or
both. Their names start with ``annotated_``, ``predicted_`` or
``annotated_predicted_``.

Further functions build data for special cases.
:func:`~vassi.doc_fixtures.containers.sparsely_annotated_dataset_two_cages`
leaves some timestamps without a category.
:func:`~vassi.doc_fixtures.containers.multi_target_dataset_two_cages` and
:func:`~vassi.doc_fixtures.containers.predicted_multi_target_dataset_two_cages`
build data with two :term:`targets <Target>`, sets of exclusive categories with
one background each.
:func:`~vassi.doc_fixtures.containers.dataset_three_actors`,
:func:`~vassi.doc_fixtures.containers.dataset_three_individuals` and
:func:`~vassi.doc_fixtures.containers.annotated_dataset_three_actors` build one
group with three animals. The elements of the second dataset are single animals.
In the annotations of the third one, each animal approaches one of the other two.

:func:`~vassi.doc_fixtures.containers.category_config_approach`,
:func:`~vassi.doc_fixtures.containers.sampler_over_annotated_dataset`,
:func:`~vassi.doc_fixtures.containers.keypoint_kernel_extractor` and
:func:`~vassi.doc_fixtures.containers.distance_matrix_two_individuals` build the
other objects that the examples need.

Every function has an example with the code that builds the same object. Copy
this code to start from the same data in a script of your own. Each call
returns a new object with the same content. The functions do not read files.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import Column, ColumnBuffer, DataStore
from vassi.containers import CategoryConfig, extract_observations
from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
    PredictedDataset,
)
from vassi.containers.dyad import (
    AnnotatedDyad,
    AnnotatedPredictedDyad,
    Dyad,
    PredictedDyad,
)
from vassi.containers.group import (
    AnnotatedGroup,
    AnnotatedPredictedGroup,
    Group,
    PredictedGroup,
)
from vassi.containers.individual import (
    AnnotatedIndividual,
    AnnotatedPredictedIndividual,
    Individual,
    PredictedIndividual,
)
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.sampling import DistanceMatrix, KernelExtractor, Sampler
from vassi.containers.scoping.interaction_scope import AnyDyad
from vassi.postural_features.expressions.temporal import Point
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory import Schema
from vassi.trajectory.trajectory import QuantizedTrajectoryView
from vassi.trajectory.view import TimestampedView

_CATEGORIES = ["background", "approach"]
_ANNOTATION_CODES = [0, 0, 1, 1, 0, 0, 1, 1]


def _actor_trajectory(offset: float) -> QuantizedTrajectoryView:
    """Build the trajectory of one animal with a keypoint and an annotation column.

    The keypoint moves from ``(0, 0)`` by 1 per timestamp, along the x axis if
    the argument is ``0.0`` and along the y axis otherwise. The column
    ``annotation`` is ``"approach"`` at the timestamps 3, 4, 7 and 8 and
    ``"background"`` at the others.
    """
    schema = (
        Schema()
        .column("t", float, None)
        .column("keypoints", float, (1, 2))
        .column("annotation", CategoricalDType(_CATEGORIES), None)
        .with_timestamp_key("t")
    )
    timestamps = np.arange(1.0, 9.0)
    moving = np.arange(8, dtype=np.float64)
    fixed = np.zeros(8)
    if offset == 0.0:
        keypoints = np.stack([moving, fixed], axis=1).reshape(8, 1, 2)
    else:
        keypoints = np.stack([fixed, moving], axis=1).reshape(8, 1, 2)
    store = (
        DataStore(schema)
        .with_column("t", timestamps)
        .with_column("keypoints", keypoints)
        .with_column("annotation", np.array(_ANNOTATION_CODES, dtype=np.uint8))
    )
    return TimestampedView(store.as_view(), schema).sort().as_trajectory().quantize()


def _two_actor_trajectories() -> dict[int | str, QuantizedTrajectoryView]:
    """Build the trajectories of the two animals of one cage, by name."""
    return {
        "resident": _actor_trajectory(0.0),
        "intruder": _actor_trajectory(1.0),
    }


def _balanced_proba(
    num_samples: int,
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Build random probabilities from a fixed seed, with a sum of 1 per row."""
    generator = np.random.default_rng(0)
    proba = generator.random((num_samples, 2))
    return proba / proba.sum(axis=1, keepdims=True)


def dataset_two_cages() -> Dataset:
    """Build a dataset of two cages with two animals each.

    The cages are the groups ``"cage_1"`` and ``"cage_2"``. Each contains the
    animals ``"resident"`` and ``"intruder"``, tracked at the timestamps 1 to 8.
    The elements of the dataset are :term:`dyads <Dyad>`, ordered pairs of an
    actor and a recipient. Every cage has two dyads, one with each animal as the
    actor. With one sample per dyad and timestamp, the dataset has 32 samples.

    Both cages contain the same data. The trajectory of an animal has three
    columns:

    - ``t`` is the timestamp.
    - ``keypoints`` is the position of one :term:`keypoint <Keypoint>`, a
      tracked point of the body, in the shape ``(1, 2)``. Both animals start at
      ``(0, 0)`` and move by 1 per timestamp, the resident along the x axis and
      the intruder along the y axis.
    - ``annotation`` is a category, ``"approach"`` at the timestamps 3, 4, 7 and
      8 and ``"background"`` at the others. It does not depend on the positions,
      and the distance between the animals also grows while they approach each
      other.

    Returns:
        A new :class:`~vassi.containers.dataset.Dataset` of dyads. It does not
        have annotations yet. :func:`~vassi.containers.extract_observations`
        converts the column ``annotation`` to a table of intervals, which
        :meth:`~vassi.containers.dataset.Dataset.with_annotations` takes.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.containers.dataset import Dataset
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> categories = ["background", "approach"]
        >>> codes = [0, 0, 1, 1, 0, 0, 1, 1]
        >>> def actor_trajectory(along_x):
        ...     schema = (
        ...         Schema()
        ...         .column("t", float, None)
        ...         .column("keypoints", float, (1, 2))
        ...         .column("annotation", CategoricalDType(categories), None)
        ...         .with_timestamp_key("t")
        ...     )
        ...     moving = np.arange(8, dtype=np.float64)
        ...     fixed = np.zeros(8)
        ...     pair = (moving, fixed) if along_x else (fixed, moving)
        ...     keypoints = np.stack(pair, axis=1).reshape(8, 1, 2)
        ...     store = (
        ...         DataStore(schema)
        ...         .with_column("t", np.arange(1.0, 9.0))
        ...         .with_column("keypoints", keypoints)
        ...         .with_column("annotation", np.array(codes, dtype=np.uint8))
        ...     )
        ...     return (
        ...         TimestampedView(store.as_view(), schema)
        ...         .sort()
        ...         .as_trajectory()
        ...         .quantize()
        ...     )
        >>> def group_trajectories():
        ...     return {
        ...         "resident": actor_trajectory(True),
        ...         "intruder": actor_trajectory(False),
        ...     }
        >>> dataset = Dataset.from_trajectories(
        ...     {"cage_1": group_trajectories(), "cage_2": group_trajectories()},
        ...     group_dtype=CategoricalDType(["cage_1", "cage_2"]),
        ...     actor_dtype=CategoricalDType(["resident", "intruder"]),
        ...     element_type="dyad",
        ... )
    """
    return Dataset.from_trajectories(
        {"cage_1": _two_actor_trajectories(), "cage_2": _two_actor_trajectories()},
        group_dtype=CategoricalDType(["cage_1", "cage_2"]),
        actor_dtype=CategoricalDType(["resident", "intruder"]),
        element_type="dyad",
    )


def annotated_dataset_two_cages() -> AnnotatedDataset:
    """Build an annotated dataset of two cages with two animals each.

    The animals and their trajectories are those of
    :func:`~vassi.doc_fixtures.containers.dataset_two_cages`. The two animals of
    a cage approach each other in two intervals, from timestamp 3 to 4 and from
    7 to 8. All other timestamps are background. Of the 32 samples, 16 are
    labeled ``"approach"`` and 16 ``"background"``.

    :func:`~vassi.containers.extract_observations` converts the column
    ``annotation`` of the trajectories to these annotations. A
    :class:`~vassi.containers.CategoryConfig` lists the two categories and names
    ``"background"`` as the background.

    Returns:
        A new :class:`~vassi.containers.dataset.AnnotatedDataset` of dyads. Its
        attribute :attr:`~vassi.containers.dataset.AnnotatedDataset.y` contains
        one category code per sample.

    Example:
        >>> from vassi.containers import CategoryConfig, extract_observations
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> dataset = dataset_two_cages()
        >>> annotations = extract_observations(dataset, column="annotation")
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> annotated = dataset.with_annotations(
        ...     annotations, category_config=config
        ... )
    """
    dataset = dataset_two_cages()
    annotations = extract_observations(dataset, column="annotation")
    config = CategoryConfig(["background", "approach"], background="background")
    return dataset.with_annotations(annotations, category_config=config)


def sparsely_annotated_dataset_two_cages() -> AnnotatedDataset:
    """Build an annotated dataset of two cages with unlabeled timestamps.

    The animals and their trajectories are those of
    :func:`~vassi.doc_fixtures.containers.dataset_two_cages`. The annotations
    are those of
    :func:`~vassi.doc_fixtures.containers.annotated_dataset_two_cages` without
    the intervals that start at timestamp 7. With ``gaps="unlabeled"``, the
    timestamps 7 and 8 of every dyad are then :term:`unlabeled <Unlabeled>`,
    without a category, as if the behavior were not known.

    Returns:
        A new :class:`~vassi.containers.dataset.AnnotatedDataset` of dyads with
        32 samples. Of these, 24 are labeled, 16 as ``"background"`` and 8 as
        ``"approach"``.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig, extract_observations
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> dataset = dataset_two_cages()
        >>> annotations = extract_observations(dataset, column="annotation")
        >>> scored = annotations.select_indices(np.flatnonzero(annotations.start < 7))
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> annotated = dataset.with_annotations(
        ...     scored, category_config=config, gaps="unlabeled"
        ... )
    """
    dataset = dataset_two_cages()
    annotations = extract_observations(dataset, column="annotation")
    scored = annotations.select_indices(np.flatnonzero(annotations.start < 7))
    config = CategoryConfig(["background", "approach"], background="background")
    return dataset.with_annotations(scored, category_config=config, gaps="unlabeled")


_THREE_ACTORS = ["rat_a", "rat_b", "rat_c"]


def _placed_actor_trajectory(x_offset: float) -> QuantizedTrajectoryView:
    """Build the trajectory of an animal that stays at ``(x_offset, 0.0)``.

    It has one keypoint and eight timestamps, but no column ``annotation``. The
    annotations of these animals name a recipient and come from the table in
    :func:`~vassi.doc_fixtures.containers.annotated_dataset_three_actors`.
    """
    schema = (
        Schema()
        .column("t", float, None)
        .column("keypoints", float, (1, 2))
        .with_timestamp_key("t")
    )
    keypoints = np.tile([x_offset, 0.0], (8, 1)).reshape(8, 1, 2)
    store = (
        DataStore(schema)
        .with_column("t", np.arange(1.0, 9.0))
        .with_column("keypoints", keypoints)
    )
    return TimestampedView(store.as_view(), schema).sort().as_trajectory().quantize()


def _categorical_column(dtype: CategoricalDType, codes: list[int]) -> Column:
    """Build a categorical column from a list of category codes."""
    buffer = ColumnBuffer(dtype, (len(codes),))
    buffer.extend(np.array(codes, dtype=np.uint8))
    return buffer.into_column()


def _colony(element_type: Literal["individual", "dyad"]) -> Dataset:
    """Build a dataset of the three animals at the x positions 0, 1 and 2."""
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        name: _placed_actor_trajectory(float(index))
        for index, name in enumerate(_THREE_ACTORS)
    }
    return Dataset.from_trajectories(
        {"colony": trajectories},
        group_dtype=CategoricalDType(["colony"]),
        actor_dtype=CategoricalDType(_THREE_ACTORS),
        element_type=element_type,
    )


def dataset_three_actors() -> Dataset:
    """Build a dataset of one group with three animals.

    The group ``"colony"`` contains the animals ``"rat_a"``, ``"rat_b"`` and
    ``"rat_c"``, tracked at the timestamps 1 to 8. The elements of the dataset
    are :term:`dyads <Dyad>`, ordered pairs of an actor and a recipient. The
    three animals form six dyads. With one sample per dyad and timestamp, the
    dataset has 48 samples.

    The trajectories have the columns ``t`` for the timestamp and ``keypoints``
    for the position of one keypoint, in the shape ``(1, 2)``. The animals do
    not move. Their x positions are 0 for ``"rat_a"``, 1 for ``"rat_b"`` and 2
    for ``"rat_c"``, and y is 0. The order of the neighbors by distance is
    therefore the same at every timestamp. ``"rat_a"`` and ``"rat_c"`` are
    equally close to ``"rat_b"``, and both have the rank 0 among its neighbors.

    Returns:
        A new :class:`~vassi.containers.dataset.Dataset` of dyads. Its
        trajectories do not have a column with annotations.
        :func:`~vassi.doc_fixtures.containers.annotated_dataset_three_actors`
        adds annotations from a table.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.containers.dataset import Dataset
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> def placed_trajectory(x_offset):
        ...     schema = (
        ...         Schema()
        ...         .column("t", float, None)
        ...         .column("keypoints", float, (1, 2))
        ...         .with_timestamp_key("t")
        ...     )
        ...     keypoints = np.tile([x_offset, 0.0], (8, 1)).reshape(8, 1, 2)
        ...     store = (
        ...         DataStore(schema)
        ...         .with_column("t", np.arange(1.0, 9.0))
        ...         .with_column("keypoints", keypoints)
        ...     )
        ...     return (
        ...         TimestampedView(store.as_view(), schema)
        ...         .sort()
        ...         .as_trajectory()
        ...         .quantize()
        ...     )
        >>> actors = ["rat_a", "rat_b", "rat_c"]
        >>> trajectories = {
        ...     name: placed_trajectory(float(index))
        ...     for index, name in enumerate(actors)
        ... }
        >>> dataset = Dataset.from_trajectories(
        ...     {"colony": trajectories},
        ...     group_dtype=CategoricalDType(["colony"]),
        ...     actor_dtype=CategoricalDType(actors),
        ...     element_type="dyad",
        ... )
    """
    return _colony("dyad")


def dataset_three_individuals() -> Dataset:
    """Build a dataset of one group with three animals, one element per animal.

    The animals and their trajectories are those of
    :func:`~vassi.doc_fixtures.containers.dataset_three_actors`. The elements of
    the dataset are :term:`individuals <Individual>`, single tracked animals.
    With one sample per animal and timestamp, the dataset has 24 samples.

    Returns:
        A new :class:`~vassi.containers.dataset.Dataset` of individuals. Its
        trajectories do not have a column with annotations.

    Example:
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.containers.dataset import Dataset
        >>> from vassi.doc_fixtures.containers import dataset_three_actors
        >>> trajectories = {
        ...     actor: dyad.trajectory
        ...     for (actor, _), dyad in dataset_three_actors().get("colony")
        ... }
        >>> dataset = Dataset.from_trajectories(
        ...     {"colony": trajectories},
        ...     group_dtype=CategoricalDType(["colony"]),
        ...     actor_dtype=CategoricalDType(["rat_a", "rat_b", "rat_c"]),
        ...     element_type="individual",
        ... )
    """
    return _colony("individual")


def annotated_dataset_three_actors() -> AnnotatedDataset:
    """Build an annotated dataset of one group with three animals.

    The animals and their trajectories are those of
    :func:`~vassi.doc_fixtures.containers.dataset_three_actors`. At the
    timestamps 3 and 4, each animal approaches one of the others: ``"rat_a"``
    approaches ``"rat_b"``, ``"rat_b"`` approaches ``"rat_c"``, and ``"rat_c"``
    approaches ``"rat_a"``. Of the 48 samples, 6 are labeled ``"approach"`` and
    42 ``"background"``.

    The table of the annotations names the recipient of each approach. While an
    animal approaches one of the others, its dyad with the third animal is
    therefore labeled background.
    :meth:`~vassi.containers.sampling.Sampler.subsample_foreground_with_other`
    draws samples of this kind. They do not exist in the datasets with two
    animals per cage, for which the method raises an error.

    Returns:
        A new :class:`~vassi.containers.dataset.AnnotatedDataset` of dyads. Its
        attribute :attr:`~vassi.containers.dataset.AnnotatedDataset.y` contains
        one category code per sample.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.columnar_store.store import ColumnBuffer
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import dataset_three_actors
        >>> from vassi.tabular_intervals import QuantizedIntervalTable
        >>> dataset = dataset_three_actors()
        >>> actors = ["rat_a", "rat_b", "rat_c"]
        >>> categories = ["background", "approach"]
        >>> actor_dtype = CategoricalDType(actors)
        >>> group_dtype = CategoricalDType(["colony"])
        >>> category_dtype = CategoricalDType(categories)
        >>> def codes(dtype, values):
        ...     buffer = ColumnBuffer(dtype, (len(values),))
        ...     buffer.extend(np.array(values, dtype=np.uint8))
        ...     return buffer.into_column()
        >>> recipients = ["rat_b", "rat_c", "rat_a"]
        >>> observations = QuantizedIntervalTable(
        ...     np.array([3, 3, 3]),
        ...     np.array([4, 4, 4]),
        ... )
        >>> observations = observations.with_column(
        ...     "category", codes(category_dtype, [1, 1, 1])
        ... )
        >>> observations = observations.with_column(
        ...     "group", codes(group_dtype, [0, 0, 0])
        ... )
        >>> observations = observations.with_column(
        ...     "actor",
        ...     codes(actor_dtype, [actor_dtype.encode(name) for name in actors]),
        ... )
        >>> observations = observations.with_column(
        ...     "recipient",
        ...     codes(
        ...         actor_dtype,
        ...         [actor_dtype.encode(name) for name in recipients],
        ...     ),
        ... )
        >>> config = CategoryConfig(categories, background="background")
        >>> annotated = dataset.with_annotations(
        ...     observations, category_config=config
        ... )
    """
    dataset = dataset_three_actors()
    actor_dtype = CategoricalDType(_THREE_ACTORS)
    group_dtype = CategoricalDType(["colony"])
    category_dtype = CategoricalDType(_CATEGORIES)
    recipients = ["rat_b", "rat_c", "rat_a"]
    observations = QuantizedIntervalTable(
        np.array([3, 3, 3]),
        np.array([4, 4, 4]),
    )
    observations = observations.with_column(
        "category", _categorical_column(category_dtype, [1, 1, 1])
    )
    observations = observations.with_column(
        "group", _categorical_column(group_dtype, [0, 0, 0])
    )
    observations = observations.with_column(
        "actor",
        _categorical_column(
            actor_dtype, [actor_dtype.encode(name) for name in _THREE_ACTORS]
        ),
    )
    observations = observations.with_column(
        "recipient",
        _categorical_column(
            actor_dtype, [actor_dtype.encode(name) for name in recipients]
        ),
    )
    config = CategoryConfig(_CATEGORIES, background="background")
    return dataset.with_annotations(observations, category_config=config)


def predicted_dataset_two_cages() -> PredictedDataset:
    """Build a dataset of two cages with predictions and without annotations.

    The animals and their trajectories are those of
    :func:`~vassi.doc_fixtures.containers.dataset_two_cages`. The predictions
    are a matrix with 32 rows, one per sample, and one column for each of the
    categories ``"background"`` and ``"approach"``. They are random numbers from
    a fixed seed, scaled so that each row sums to 1. The predicted labels are
    ``None``. :meth:`~vassi.containers.dataset.PredictedDataset.discretize`
    returns a dataset that has them.

    Returns:
        A new :class:`~vassi.containers.dataset.PredictedDataset` of dyads with
        32 samples.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> dataset = dataset_two_cages()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((dataset.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> predicted = dataset.with_predictions(y_proba, category_config=config)
    """
    dataset = dataset_two_cages()
    config = CategoryConfig(["background", "approach"], background="background")
    y_proba = _balanced_proba(dataset.num_samples)
    return dataset.with_predictions(y_proba, category_config=config)


def annotated_predicted_dataset_two_cages() -> AnnotatedPredictedDataset:
    """Build a dataset of two cages with annotations and predictions.

    The annotations are those of
    :func:`~vassi.doc_fixtures.containers.annotated_dataset_two_cages`, with 16
    samples of ``"approach"`` and 16 of ``"background"``. The predictions are
    those of :func:`~vassi.doc_fixtures.containers.predicted_dataset_two_cages`.
    They are random numbers, and the scores of this dataset do not describe a
    classifier.

    The predicted labels are ``None``. To compute scores, for example with
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_timestamps`,
    first call
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
    and use the dataset that it returns.

    Returns:
        A new :class:`~vassi.containers.dataset.AnnotatedPredictedDataset` of
        dyads with 32 samples.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
        >>> annotated = annotated_dataset_two_cages()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((annotated.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> annotated_predicted = annotated.with_predictions(
        ...     y_proba, category_config=config
        ... )
    """
    annotated = annotated_dataset_two_cages()
    config = CategoryConfig(["background", "approach"], background="background")
    y_proba = _balanced_proba(annotated.num_samples)
    return annotated.with_predictions(y_proba, category_config=config)


def multi_target_dataset_two_cages() -> MultiTargetDataset:
    """Build a dataset of two cages that is annotated for two targets.

    The animals and their trajectories are those of
    :func:`~vassi.doc_fixtures.containers.dataset_two_cages`. A
    :term:`target <Target>` is a set of exclusive categories with one
    background. The dataset has two of them:

    - ``"approach"`` has the categories ``"background"`` and ``"approach"``,
      with the labels of
      :func:`~vassi.doc_fixtures.containers.annotated_dataset_two_cages`.
    - ``"contact"`` has the categories ``"apart"`` and ``"contact"``, with
      ``"apart"`` as the background. Every dyad is in contact at the timestamps
      7 and 8, during its second approach.

    Returns:
        A new :class:`~vassi.containers.multi_target.MultiTargetDataset` of
        dyads with 32 samples. The targets are in the order above, and both are
        labeled at every timestamp.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.columnar_store.store import ColumnBuffer
        >>> from vassi.containers import CategoryConfig, extract_observations
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> dataset = dataset_two_cages()
        >>> approach = extract_observations(dataset, column="annotation")
        >>> configs = {
        ...     "approach": CategoryConfig(["background", "approach"], "background"),
        ...     "contact": CategoryConfig(["apart", "contact"], "apart"),
        ... }
        >>> codes = ColumnBuffer(CategoricalDType(["apart", "contact"]), (len(approach),))
        >>> codes.extend((approach.start == 7).astype(np.uint8))
        >>> identity = approach.select_metadata_columns(["group", "actor", "recipient"])
        >>> contact = identity.with_column("category", codes.into_column())
        >>> annotated = dataset.with_annotations(
        ...     {"approach": approach, "contact": contact}, category_config=configs
        ... )
    """
    dataset = dataset_two_cages()
    approach = extract_observations(dataset, column="annotation")
    configs = {
        "approach": CategoryConfig(["background", "approach"], "background"),
        "contact": CategoryConfig(["apart", "contact"], "apart"),
    }
    codes = ColumnBuffer(CategoricalDType(["apart", "contact"]), (len(approach),))
    codes.extend((approach.start == 7).astype(np.uint8))
    identity = approach.select_metadata_columns(["group", "actor", "recipient"])
    contact = identity.with_column("category", codes.into_column())
    return dataset.with_annotations(
        {"approach": approach, "contact": contact}, category_config=configs
    )


def predicted_multi_target_dataset_two_cages() -> PredictedMultiTargetDataset:
    """Build a dataset of two cages with annotations and predictions for two targets.

    The annotations are those of
    :func:`~vassi.doc_fixtures.containers.multi_target_dataset_two_cages`. A
    :term:`target <Target>` is a set of exclusive categories with one
    background. The predictions for the targets ``"approach"`` and ``"contact"``
    are the same matrix, that of
    :func:`~vassi.doc_fixtures.containers.predicted_dataset_two_cages`, with 32
    rows and two columns of random numbers.

    Returns:
        A new
        :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset` of
        dyads with 32 samples. The predicted labels are not set.
        :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.discretize`
        returns a dataset that has them.

    Example:
        >>> import numpy as np
        >>> from vassi.doc_fixtures.containers import multi_target_dataset_two_cages
        >>> annotated = multi_target_dataset_two_cages()
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((annotated.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> predicted = annotated.with_predictions(
        ...     {"approach": y_proba, "contact": y_proba},
        ...     category_config=annotated.category_configs,
        ... )
    """
    annotated = multi_target_dataset_two_cages()
    y_proba = _balanced_proba(annotated.num_samples)
    return annotated.with_predictions(
        {"approach": y_proba, "contact": y_proba},
        category_config=annotated.category_configs,
    )


def group_two_dyads() -> Group:
    """Build a group of two animals.

    The group contains the animals ``"resident"`` and ``"intruder"``, tracked at
    the timestamps 1 to 8. Its elements are :term:`dyads <Dyad>`, ordered pairs
    of an actor and a recipient. There are two dyads, one with each animal as
    the actor. With one sample per dyad and timestamp, the group has 16 samples.

    The trajectories are those of one cage of
    :func:`~vassi.doc_fixtures.containers.dataset_two_cages`, with the same
    columns. The column ``annotation`` is ``"approach"`` at the timestamps 3, 4,
    7 and 8 and ``"background"`` at the others.

    Returns:
        A new :class:`~vassi.containers.group.Group` of dyads. It does not have
        annotations yet. :func:`~vassi.containers.extract_observations` converts
        the column ``annotation`` to a table of intervals, which
        :meth:`~vassi.containers.group.Group.with_annotations` takes.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.containers.group import Group
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> categories = ["background", "approach"]
        >>> codes = [0, 0, 1, 1, 0, 0, 1, 1]
        >>> def actor_trajectory(along_x):
        ...     schema = (
        ...         Schema()
        ...         .column("t", float, None)
        ...         .column("keypoints", float, (1, 2))
        ...         .column("annotation", CategoricalDType(categories), None)
        ...         .with_timestamp_key("t")
        ...     )
        ...     moving = np.arange(8, dtype=np.float64)
        ...     fixed = np.zeros(8)
        ...     pair = (moving, fixed) if along_x else (fixed, moving)
        ...     keypoints = np.stack(pair, axis=1).reshape(8, 1, 2)
        ...     store = (
        ...         DataStore(schema)
        ...         .with_column("t", np.arange(1.0, 9.0))
        ...         .with_column("keypoints", keypoints)
        ...         .with_column("annotation", np.array(codes, dtype=np.uint8))
        ...     )
        ...     return (
        ...         TimestampedView(store.as_view(), schema)
        ...         .sort()
        ...         .as_trajectory()
        ...         .quantize()
        ...     )
        >>> group = Group.from_trajectories(
        ...     {
        ...         "resident": actor_trajectory(True),
        ...         "intruder": actor_trajectory(False),
        ...     },
        ...     actor_dtype=CategoricalDType(["resident", "intruder"]),
        ...     element_type="dyad",
        ... )
    """
    return Group.from_trajectories(
        _two_actor_trajectories(),
        actor_dtype=CategoricalDType(["resident", "intruder"]),
        element_type="dyad",
    )


def annotated_group_two_dyads() -> AnnotatedGroup:
    """Build an annotated group of two animals.

    The animals and their trajectories are those of
    :func:`~vassi.doc_fixtures.containers.group_two_dyads`. The two animals
    approach each other in two intervals, from timestamp 3 to 4 and from 7 to 8.
    All other timestamps are background. Of the 16 samples, 8 are labeled
    ``"approach"`` and 8 ``"background"``.

    :func:`~vassi.containers.extract_observations` converts the column
    ``annotation`` of the trajectories to these annotations. A
    :class:`~vassi.containers.CategoryConfig` lists the two categories and names
    ``"background"`` as the background.

    Returns:
        A new :class:`~vassi.containers.group.AnnotatedGroup` of dyads. Its
        attribute :attr:`~vassi.containers.group.AnnotatedGroup.y` contains one
        category code per sample.

    Example:
        >>> from vassi.containers import CategoryConfig, extract_observations
        >>> from vassi.doc_fixtures.containers import group_two_dyads
        >>> group = group_two_dyads()
        >>> annotations = extract_observations(group, column="annotation")
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> annotated = group.with_annotations(annotations, category_config=config)
    """
    group = group_two_dyads()
    annotations = extract_observations(group, column="annotation")
    config = CategoryConfig(["background", "approach"], background="background")
    return group.with_annotations(annotations, category_config=config)


def predicted_group_two_dyads() -> PredictedGroup:
    """Build a group of two animals with predictions and without annotations.

    The animals and their trajectories are those of
    :func:`~vassi.doc_fixtures.containers.group_two_dyads`. The predictions are
    a matrix with 16 rows, one per sample, and one column for each of the
    categories ``"background"`` and ``"approach"``. They are random numbers from
    a fixed seed, scaled so that each row sums to 1. The predicted labels are
    ``None``. :meth:`~vassi.containers.group.PredictedGroup.discretize`
    returns a group that has them.

    Returns:
        A new :class:`~vassi.containers.group.PredictedGroup` of dyads with 16
        samples.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import group_two_dyads
        >>> group = group_two_dyads()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((group.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> predicted = group.with_predictions(y_proba, category_config=config)
    """
    group = group_two_dyads()
    config = CategoryConfig(["background", "approach"], background="background")
    y_proba = _balanced_proba(group.num_samples)
    return group.with_predictions(y_proba, category_config=config)


def annotated_predicted_group_two_dyads() -> AnnotatedPredictedGroup:
    """Build a group of two animals with annotations and predictions.

    The annotations are those of
    :func:`~vassi.doc_fixtures.containers.annotated_group_two_dyads`, with 8
    samples of ``"approach"`` and 8 of ``"background"``. The predictions are
    those of :func:`~vassi.doc_fixtures.containers.predicted_group_two_dyads`.
    They are random numbers, and the scores of this group do not describe a
    classifier.

    The predicted labels are ``None``. To compute scores, for example with
    :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_timestamps`,
    first call
    :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize`
    and use the group that it returns.

    Returns:
        A new :class:`~vassi.containers.group.AnnotatedPredictedGroup` of dyads
        with 16 samples.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import annotated_group_two_dyads
        >>> annotated = annotated_group_two_dyads()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((annotated.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> annotated_predicted = annotated.with_predictions(
        ...     y_proba, category_config=config
        ... )
    """
    annotated = annotated_group_two_dyads()
    config = CategoryConfig(["background", "approach"], background="background")
    y_proba = _balanced_proba(annotated.num_samples)
    return annotated.with_predictions(y_proba, category_config=config)


def individual_one_actor() -> Individual:
    """Build one animal with eight timestamps.

    The animal has the trajectory of the resident in
    :func:`~vassi.doc_fixtures.containers.dataset_two_cages`, with the same
    columns. It moves along the x axis from ``(0, 0)`` to ``(7, 0)`` during the
    timestamps 1 to 8. The column ``annotation`` is ``"approach"`` at the
    timestamps 3, 4, 7 and 8 and ``"background"`` at the others.

    Returns:
        A new :class:`~vassi.containers.individual.Individual` with 8 samples,
        one per timestamp. It does not have annotations yet.
        :func:`~vassi.containers.extract_observations` converts the column
        ``annotation`` to a table of intervals, which
        :meth:`~vassi.containers.individual.Individual.with_annotations` takes.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.containers.individual import Individual
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> categories = ["background", "approach"]
        >>> codes = [0, 0, 1, 1, 0, 0, 1, 1]
        >>> schema = (
        ...     Schema()
        ...     .column("t", float, None)
        ...     .column("keypoints", float, (1, 2))
        ...     .column("annotation", CategoricalDType(categories), None)
        ...     .with_timestamp_key("t")
        ... )
        >>> moving = np.arange(8, dtype=np.float64)
        >>> fixed = np.zeros(8)
        >>> keypoints = np.stack([moving, fixed], axis=1).reshape(8, 1, 2)
        >>> store = (
        ...     DataStore(schema)
        ...     .with_column("t", np.arange(1.0, 9.0))
        ...     .with_column("keypoints", keypoints)
        ...     .with_column("annotation", np.array(codes, dtype=np.uint8))
        ... )
        >>> trajectory = (
        ...     TimestampedView(store.as_view(), schema)
        ...     .sort()
        ...     .as_trajectory()
        ...     .quantize()
        ... )
        >>> individual = Individual(trajectory)
    """
    return Individual(_actor_trajectory(0.0))


def annotated_individual_one_actor() -> AnnotatedIndividual:
    """Build one annotated animal with eight timestamps.

    The trajectory is that of
    :func:`~vassi.doc_fixtures.containers.individual_one_actor`. The animal
    shows the behavior ``"approach"`` in two intervals, from timestamp 3 to 4
    and from 7 to 8. All other timestamps are background. Of the 8 samples, 4
    are labeled ``"approach"`` and 4 ``"background"``.

    :func:`~vassi.containers.extract_observations` converts the column
    ``annotation`` of the trajectory to these annotations. A
    :class:`~vassi.containers.CategoryConfig` lists the two categories and names
    ``"background"`` as the background.

    Returns:
        A new :class:`~vassi.containers.individual.AnnotatedIndividual`. Its
        attribute :attr:`~vassi.containers.individual.AnnotatedIndividual.y`
        contains one category code per sample.

    Example:
        >>> from vassi.containers import CategoryConfig, extract_observations
        >>> from vassi.doc_fixtures.containers import individual_one_actor
        >>> individual = individual_one_actor()
        >>> annotations = extract_observations(individual, column="annotation")
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> annotated = individual.with_annotations(
        ...     annotations, category_config=config
        ... )
    """
    individual = individual_one_actor()
    annotations = extract_observations(individual, column="annotation")
    config = CategoryConfig(["background", "approach"], background="background")
    return individual.with_annotations(annotations, category_config=config)


def predicted_individual_one_actor() -> PredictedIndividual:
    """Build one animal with predictions and without annotations.

    The trajectory is that of
    :func:`~vassi.doc_fixtures.containers.individual_one_actor`. The predictions
    are a matrix with 8 rows, one per sample, and one column for each of the
    categories ``"background"`` and ``"approach"``. They are random numbers from
    a fixed seed, scaled so that each row sums to 1. The predicted labels are
    ``None``. :meth:`~vassi.containers.individual.PredictedIndividual.discretize`
    returns an individual that has them.

    Returns:
        A new :class:`~vassi.containers.individual.PredictedIndividual` with 8
        samples.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import individual_one_actor
        >>> individual = individual_one_actor()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((individual.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> predicted = individual.with_predictions(y_proba, category_config=config)
    """
    individual = individual_one_actor()
    config = CategoryConfig(["background", "approach"], background="background")
    y_proba = _balanced_proba(individual.num_samples)
    return individual.with_predictions(y_proba, category_config=config)


def annotated_predicted_individual_one_actor() -> AnnotatedPredictedIndividual:
    """Build one animal with annotations and predictions.

    The annotations are those of
    :func:`~vassi.doc_fixtures.containers.annotated_individual_one_actor`, with
    4 samples of ``"approach"`` and 4 of ``"background"``. The predictions are
    those of
    :func:`~vassi.doc_fixtures.containers.predicted_individual_one_actor`. They
    are random numbers, and the scores of this individual do not describe a
    classifier.

    The predicted labels are ``None``. To compute scores, for example with
    :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_timestamps`,
    first call
    :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize`
    and use the individual that it returns.

    Returns:
        A new :class:`~vassi.containers.individual.AnnotatedPredictedIndividual`
        with 8 samples.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import annotated_individual_one_actor
        >>> annotated = annotated_individual_one_actor()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((annotated.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> annotated_predicted = annotated.with_predictions(
        ...     y_proba, category_config=config
        ... )
    """
    annotated = annotated_individual_one_actor()
    config = CategoryConfig(["background", "approach"], background="background")
    y_proba = _balanced_proba(annotated.num_samples)
    return annotated.with_predictions(y_proba, category_config=config)


def dyad_two_actors() -> Dyad:
    """Build a dyad of two animals with eight timestamps.

    The actor is the resident and the recipient the intruder of
    :func:`~vassi.doc_fixtures.containers.dataset_two_cages`, with the same
    trajectories. During the timestamps 1 to 8, the actor moves along the x axis
    from ``(0, 0)`` to ``(7, 0)`` and the recipient along the y axis from
    ``(0, 0)`` to ``(0, 7)``.

    Both trajectories have a column ``annotation``, which is ``"approach"`` at
    the timestamps 3, 4, 7 and 8 and ``"background"`` at the others.
    :func:`~vassi.containers.extract_observations` reads only the column of the
    actor.

    Returns:
        A new :class:`~vassi.containers.dyad.Dyad` with 8 samples, one per
        timestamp. It does not have annotations yet.
        :meth:`~vassi.containers.dyad.Dyad.with_annotations` adds them from a
        table of intervals.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.containers.dyad import Dyad
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> categories = ["background", "approach"]
        >>> codes = [0, 0, 1, 1, 0, 0, 1, 1]
        >>> def actor_trajectory(along_x):
        ...     schema = (
        ...         Schema()
        ...         .column("t", float, None)
        ...         .column("keypoints", float, (1, 2))
        ...         .column("annotation", CategoricalDType(categories), None)
        ...         .with_timestamp_key("t")
        ...     )
        ...     moving = np.arange(8, dtype=np.float64)
        ...     fixed = np.zeros(8)
        ...     pair = (moving, fixed) if along_x else (fixed, moving)
        ...     keypoints = np.stack(pair, axis=1).reshape(8, 1, 2)
        ...     store = (
        ...         DataStore(schema)
        ...         .with_column("t", np.arange(1.0, 9.0))
        ...         .with_column("keypoints", keypoints)
        ...         .with_column("annotation", np.array(codes, dtype=np.uint8))
        ...     )
        ...     return (
        ...         TimestampedView(store.as_view(), schema)
        ...         .sort()
        ...         .as_trajectory()
        ...         .quantize()
        ...     )
        >>> dyad = Dyad(actor_trajectory(True), actor_trajectory(False))
    """
    return Dyad(_actor_trajectory(0.0), _actor_trajectory(1.0))


def annotated_dyad_two_actors() -> AnnotatedDyad:
    """Build an annotated dyad of two animals with eight timestamps.

    The trajectories are those of
    :func:`~vassi.doc_fixtures.containers.dyad_two_actors`. The actor approaches
    the recipient in two intervals, from timestamp 3 to 4 and from 7 to 8. All
    other timestamps are background. Of the 8 samples, 4 are labeled
    ``"approach"`` and 4 ``"background"``.

    :func:`~vassi.containers.extract_observations` converts the column
    ``annotation`` of the actor to these annotations. A
    :class:`~vassi.containers.CategoryConfig` lists the two categories and names
    ``"background"`` as the background.

    Returns:
        A new :class:`~vassi.containers.dyad.AnnotatedDyad`. Its attribute
        :attr:`~vassi.containers.dyad.AnnotatedDyad.y` contains one category
        code per sample.

    Example:
        >>> from vassi.containers import CategoryConfig, extract_observations
        >>> from vassi.doc_fixtures.containers import dyad_two_actors
        >>> dyad = dyad_two_actors()
        >>> annotations = extract_observations(dyad, column="annotation")
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> annotated = dyad.with_annotations(annotations, category_config=config)
    """
    dyad = dyad_two_actors()
    annotations = extract_observations(dyad, column="annotation")
    config = CategoryConfig(["background", "approach"], background="background")
    return dyad.with_annotations(annotations, category_config=config)


def predicted_dyad_two_actors() -> PredictedDyad:
    """Build a dyad with predictions and without annotations.

    The trajectories are those of
    :func:`~vassi.doc_fixtures.containers.dyad_two_actors`. The predictions are
    a matrix with 8 rows, one per sample, and one column for each of the
    categories ``"background"`` and ``"approach"``. They are random numbers from
    a fixed seed, scaled so that each row sums to 1. The predicted labels are
    ``None``. :meth:`~vassi.containers.dyad.PredictedDyad.discretize`
    returns a dyad that has them.

    Returns:
        A new :class:`~vassi.containers.dyad.PredictedDyad` with 8 samples.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import dyad_two_actors
        >>> dyad = dyad_two_actors()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((dyad.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> predicted = dyad.with_predictions(y_proba, category_config=config)
    """
    dyad = dyad_two_actors()
    config = CategoryConfig(["background", "approach"], background="background")
    y_proba = _balanced_proba(dyad.num_samples)
    return dyad.with_predictions(y_proba, category_config=config)


def annotated_predicted_dyad_two_actors() -> AnnotatedPredictedDyad:
    """Build a dyad with annotations and predictions.

    The annotations are those of
    :func:`~vassi.doc_fixtures.containers.annotated_dyad_two_actors`, with 4
    samples of ``"approach"`` and 4 of ``"background"``. The predictions are
    those of :func:`~vassi.doc_fixtures.containers.predicted_dyad_two_actors`.
    They are random numbers, and the scores of this dyad do not describe a
    classifier.

    The predicted labels are ``None``. To compute scores, for example with
    :meth:`~vassi.containers.dyad.AnnotatedPredictedDyad.f1_score_timestamps`,
    first call :meth:`~vassi.containers.dyad.AnnotatedPredictedDyad.discretize`
    and use the dyad that it returns.

    Returns:
        A new :class:`~vassi.containers.dyad.AnnotatedPredictedDyad` with 8
        samples.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import annotated_dyad_two_actors
        >>> annotated = annotated_dyad_two_actors()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((annotated.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> annotated_predicted = annotated.with_predictions(
        ...     y_proba, category_config=config
        ... )
    """
    annotated = annotated_dyad_two_actors()
    config = CategoryConfig(["background", "approach"], background="background")
    y_proba = _balanced_proba(annotated.num_samples)
    return annotated.with_predictions(y_proba, category_config=config)


def sampler_over_annotated_dataset() -> Sampler:
    """Build a sampler for the annotated dataset of two cages.

    The sampler draws from the 32 samples of
    :func:`~vassi.doc_fixtures.containers.annotated_dataset_two_cages`, of which
    16 are ``"approach"`` and 16 ``"background"``. Its seed is
    ``random_state=0``, and its draws are the same in every run.

    Returns:
        A new :class:`~vassi.containers.sampling.Sampler`. It does not exclude
        any samples from the draws, and its attribute
        :attr:`~vassi.containers.sampling.Sampler.excluded` is empty.

    Example:
        >>> from vassi.containers.sampling import Sampler
        >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
        >>> annotated = annotated_dataset_two_cages()
        >>> sampler = Sampler(annotated, random_state=0)
    """
    annotated = annotated_dataset_two_cages()
    return Sampler(annotated, random_state=0)


def keypoint_kernel_extractor() -> KernelExtractor:
    """Build an extractor for the position of the actor.

    The extractor computes two features, the x and y coordinates of the keypoint
    of the actor. It reads the column ``keypoints``, which all datasets, groups,
    dyads and individuals of this module have. Its :term:`kernel <Kernel>`, the
    compiled feature computation, has the source ``"actor"`` for this column.

    Pass the extractor to a method such as
    :meth:`~vassi.containers.sampling.Sampler.sample`, which returns the
    features of the drawn samples as a matrix.

    Returns:
        A new :class:`~vassi.containers.sampling.KernelExtractor`.

    Example:
        >>> from vassi.containers.sampling import KernelExtractor
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> kernel = Point("actor", 1).flatten().compile()
        >>> extractor = KernelExtractor(
        ...     kernel, actor_sources={"keypoints": "actor"}
        ... )
    """
    kernel = Point("actor", 1).flatten().compile()
    return KernelExtractor(kernel, actor_sources={"keypoints": "actor"})


def distance_matrix_two_individuals() -> DistanceMatrix:
    """Build the distance matrix of the two animals in one cage.

    The matrix contains the distances between the resident and the intruder of
    ``"cage_1"`` in
    :func:`~vassi.doc_fixtures.containers.annotated_dataset_two_cages`. Both
    start at the same point, and the distance grows by about 1.41 per timestamp.
    The shape is ``(8, 2, 2)``, for eight timestamps and all pairs of the two
    animals. The entry of an animal with itself is NaN.

    You cannot create a :class:`~vassi.containers.sampling.DistanceMatrix`
    directly. :meth:`~vassi.containers.dataset.Dataset.distance_matrix` returns
    one per group. :meth:`~vassi.containers.sampling.Sampler.where` returns them
    too if you select samples by ``neighbor_rank``, and this function returns
    the first of those.

    Returns:
        A :class:`~vassi.containers.sampling.DistanceMatrix`. Its attribute
        :attr:`~vassi.containers.sampling.DistanceMatrix.individuals` gives the
        position of each animal in the matrix, 0 for ``"resident"`` and 1 for
        ``"intruder"``.

    Example:
        >>> from vassi.containers.scoping.interaction_scope import AnyDyad
        >>> from vassi.doc_fixtures.containers import (
        ...     sampler_over_annotated_dataset,
        ... )
        >>> _, distance_matrices = sampler_over_annotated_dataset().where(
        ...     category=AnyDyad("approach"),
        ...     neighbor_rank=[0],
        ...     keypoint_key="keypoints",
        ... )
        >>> distance_matrix = next(iter(distance_matrices.values()))
    """
    _, distance_matrices = sampler_over_annotated_dataset().where(
        category=AnyDyad("approach"),
        neighbor_rank=[0],
        keypoint_key="keypoints",
    )
    if not isinstance(distance_matrices, dict):
        raise RuntimeError("where did not return a distance-matrix map")
    return next(iter(distance_matrices.values()))


def category_config_approach() -> CategoryConfig:
    """Build a configuration with the categories background and approach.

    The annotations and predictions of this module have these two categories,
    except for the target ``"contact"`` of the datasets with several targets.

    Returns:
        A new :class:`~vassi.containers.CategoryConfig`. Its
        :attr:`~vassi.containers.CategoryConfig.categories` are
        ``["background", "approach"]``, its
        :attr:`~vassi.containers.CategoryConfig.background` is ``"background"``
        and its :attr:`~vassi.containers.CategoryConfig.foreground` is
        ``["approach"]``.

    Example:
        >>> from vassi.containers import CategoryConfig
        >>> config = CategoryConfig(
        ...     ["background", "approach"], background="background"
        ... )
    """
    return CategoryConfig(["background", "approach"], background="background")
