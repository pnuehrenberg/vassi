"""Compute F1 scores and balanced sample weights from arrays of category codes.

The two functions of this module take numpy arrays of category codes, without a
container or a :class:`~vassi.containers.CategoryConfig`.
:func:`~vassi.containers.scoring.compute_balanced_weights` computes one weight
per :term:`sample <Sample>`, with which every category in the array has the same
total weight. A sample is one timestamp of an individual or a dyad. The function
also takes the labels of several targets, with one column per target.
:func:`~vassi.containers.scoring.f1_score` computes the F1 score of each
category from the true and the predicted codes. Both follow the corresponding
function of ``scikit-learn``, but take the number of categories as an argument.
Categories that do not occur in the arrays then count as well.

Use :func:`~vassi.containers.scoring.compute_balanced_weights` to train on labels in
which some categories are much rarer than others, if the ``fit`` method of the
classifier accepts ``sample_weight``.
:meth:`AnnotatedDataset.fit <vassi.containers.dataset.AnnotatedDataset.fit>` computes
these weights by default. Use :func:`~vassi.containers.scoring.f1_score` to evaluate
predictions that are not in a container. A container with
annotations and predictions has the method ``f1_score_timestamps``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import overload

import numpy as np

@overload
def compute_balanced_weights(
    y: np.ndarray[tuple[int, int], np.dtype[np.uint8 | np.float32]],
    *,
    n_categories: Sequence[int],
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]: ...
@overload
def compute_balanced_weights(
    y: np.ndarray[tuple[int], np.dtype[np.integer]],
    *,
    n_categories: int,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """Compute sample weights that give each category the same total weight.

    The weight of a :term:`sample <Sample>`, one timestamp of an individual or a
    dyad, is
    :math:`n_{\\text{samples}} / (n_{\\text{categories}} \\cdot \\text{count}[c])`,
    where :math:`c` is its category code. The weights of every category that
    occurs in ``y`` then have the same sum. Pass them to the ``fit`` method of a
    classifier as ``sample_weight``.

    ``n_categories`` is the number of all categories, for example
    ``len(category_config.categories)``. It includes categories that do not
    occur in ``y``. The function
    ``sklearn.utils.class_weight.compute_sample_weight("balanced", y)`` counts
    only those in ``y``. Its weights are the same if ``y`` contains all
    categories. Otherwise they are larger by a common factor.

    The codes can have any integer element type, such as the
    :class:`np.int64 <numpy.int64>` labels that a classifier receives in
    ``fit``.

    For a classifier of several :term:`targets <Target>`, sets of exclusive
    categories with one background each, pass the whole label matrix and a list
    with the number of categories of each target. The weights of a column are
    those of its labels alone. An unlabeled entry has weight 0, and so has every
    entry of a column without labels.
    :meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold_predict` and
    :meth:`~vassi.containers.multi_target.MultiTargetDataset.fit` use the same weights
    by default.

    Args:
        y: A :class:`np.integer <numpy.integer>` array with one category code
            per sample. It cannot be empty, and each code has to be below
            ``n_categories``. For labels with :term:`unlabeled <Unlabeled>`
            timestamps, which do not have a category, pass
            ``y[labeled].astype(np.uint8)``. For several targets, a 2-D array
            with one row per sample and one column per target, as
            :meth:`~vassi.containers.multi_target.MultiTargetDataset.sample_by_categories`
            returns it. Its element type is :class:`np.uint8 <numpy.uint8>`, or
            :class:`np.float32 <numpy.float32>` with ``NaN`` for unlabeled
            entries.
        n_categories: Number of all categories, at least 1. For several targets,
            a list with this number for each column of ``y``.

    Returns:
        A :class:`np.float64 <numpy.float64>` array with one weight per sample,
        in the order of ``y``. For several targets, it has the shape of ``y``.

    Raises:
        ValueError: If ``n_categories`` is less than 1.
        ValueError: If ``y`` is empty.
        ValueError: If a code in ``y`` is at or above ``n_categories``.
        ValueError: If a value in ``y`` is outside ``[0, 255]``, the range of
            category codes, or not a whole number.
        ValueError: If ``n_categories`` is a list of another length than the
            number of columns of ``y``. This error and those in the labels of
            several targets name the column.
        TypeError: If ``y`` has one column per target and ``n_categories`` is a
            number. Also if the element type of such a ``y`` is neither
            :class:`np.uint8 <numpy.uint8>` nor
            :class:`np.float32 <numpy.float32>`, for example
            :class:`np.int64 <numpy.int64>` or
            :class:`np.float64 <numpy.float64>`. Convert it with
            ``y.astype(np.float32)``.

    Example:
        >>> import numpy as np
        >>> from vassi.containers.scoring import compute_balanced_weights
        >>> y = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=np.uint8)
        >>> weights = compute_balanced_weights(y, n_categories=3)
        >>> float(weights[y == 0][0])
        3.3333333333333335
        >>> float(weights[y == 2][0])
        0.5555555555555556
        >>> labels = np.array([[0, np.nan], [1, 1], [1, np.nan]], dtype=np.float32)
        >>> compute_balanced_weights(labels, n_categories=[2, 2]).tolist()
        [[1.5, 0.0], [0.75, 0.5], [0.75, 0.0]]
    """
    ...

def f1_score(
    y_true: np.ndarray[tuple[int], np.dtype[np.uint8]],
    y_pred: np.ndarray[tuple[int], np.dtype[np.uint8]],
    n_categories: int,
    *,
    zero_division: float = 0.0,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """Compute the F1 score of each category from true and predicted codes.

    The F1 score of a category is the harmonic mean of its precision and its
    recall. The scores are those of ``sklearn.metrics.f1_score`` with
    ``average=None`` and all categories as ``labels``. A category that occurs in
    neither array gets the score ``zero_division``.

    The function takes category codes and does not need a
    :class:`~vassi.containers.CategoryConfig`. The macro-F1, the unweighted mean over
    all categories, is ``f1_score(...).mean()``.

    The methods ``f1_score_timestamps`` of the containers compute the same score
    (:meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_timestamps`,
    :meth:`~vassi.containers.dyad.AnnotatedPredictedDyad.f1_score_timestamps`,
    :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_timestamps`,
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_timestamps`).
    They read the labels of the container, leave out unlabeled timestamps, and
    take the names of categories.

    Args:
        y_true: A :class:`np.uint8 <numpy.uint8>` array of true category codes,
            each in ``[0, n_categories)``. For labels with
            :term:`unlabeled <Unlabeled>` timestamps, which do not have a
            category, pass ``y[labeled].astype(np.uint8)``, and
            ``y_pred[labeled]`` as ``y_pred``.
        y_pred: A :class:`np.uint8 <numpy.uint8>` array of predicted category
            codes, each in ``[0, n_categories)``. It has the length of
            ``y_true``.
        n_categories: Number of categories, at least 1. The returned array has
            this length.
        zero_division: Score of a category that occurs in neither ``y_true`` nor
            ``y_pred``. Defaults to ``0.0``.

    Returns:
        A :class:`np.float64 <numpy.float64>` array of length ``n_categories``.
        Entry ``c`` is the F1 score of the category with code ``c``.

    Raises:
        ValueError: If ``n_categories`` is less than 1.
        ValueError: If ``y_true`` and ``y_pred`` differ in length.
        ValueError: If the arrays are empty.
        ValueError: If a code in ``y_true`` or ``y_pred`` is at or above
            ``n_categories``. The message names the code, the array and the
            valid range.

    Example:
        >>> import numpy as np
        >>> from vassi.containers.scoring import f1_score
        >>> y_true = np.array([0, 0, 1, 1], dtype=np.uint8)
        >>> y_pred = np.array([0, 1, 1, 0], dtype=np.uint8)
        >>> scores = f1_score(y_true, y_pred, n_categories=3)
        >>> scores
        array([0.5, 0.5, 0. ])
        >>> float(scores.mean())
        0.3333333333333333
    """
    ...
