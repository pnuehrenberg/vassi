"""Classifiers for several targets, which accept missing labels.

A :term:`target <Target>` is a set of categories that exclude each other.
Categories of different targets can occur at the same timestamp.
:class:`~vassi.optimization.OneClassifierPerTarget` fits a separate copy of a
classifier to each target. :class:`~vassi.optimization.SharedTreesClassifier`
fits one XGBoost model with trees that all targets share. Both take labels of
shape ``(n_samples, n_targets)`` and one weight per label. A label is NaN where
its target is :term:`unlabeled <Unlabeled>`, meaning that the behavior is not
known.

Start with :class:`~vassi.optimization.OneClassifierPerTarget`. It accepts any
number of categories and every classifier for a single target that has a
``random_state`` parameter and can be fitted with a weight for each
:term:`sample <Sample>`, one timestamp of an individual or a dyad. Use
:class:`~vassi.optimization.SharedTreesClassifier` for many yes-or-no targets
that depend on the same features.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from importlib import import_module
from typing import TYPE_CHECKING, ClassVar, NamedTuple, Self, cast

import numpy as np
import numpy.typing as npt

from vassi.containers.protocols import Classifier

if TYPE_CHECKING:
    # xgboost is an optional dependency, imported here only for type checking.
    import xgboost

_MINIMUM_XGBOOST = (3, 2)


class _TrainingCells(NamedTuple):
    """Checked labels and weights, both of shape ``(n_samples, n_targets)``.

    ``weights`` is positive for the labels that are used in the fit and 0 for
    all others. At an unlabeled cell, ``codes`` is 0, which does not stand for a
    category there.
    """

    codes: npt.NDArray[np.int64]
    weights: npt.NDArray[np.float64]
    classes: list[npt.NDArray[np.int64]]


def _check_shapes(
    X: npt.NDArray[np.float64],
    y: npt.NDArray[np.uint8 | np.float32],
    sample_weight: npt.NDArray[np.float64] | None,
) -> None:
    if X.ndim != 2:
        raise ValueError(f"X must have shape (n_samples, n_features), got {X.shape}")
    if y.ndim != 2 or y.shape[1] == 0:
        raise ValueError(f"y must have shape (n_samples, n_targets), got {y.shape}")
    if X.shape[0] != y.shape[0]:
        msg = (
            "X and y must have the same number of rows, one per sample, got"
            f" {X.shape[0]} and {y.shape[0]}"
        )
        raise ValueError(msg)
    if sample_weight is not None and sample_weight.shape != y.shape:
        msg = (
            f"sample_weight must have the shape of y, {y.shape}, got"
            f" {sample_weight.shape}"
        )
        raise ValueError(msg)


def _check_target(
    target: int, labels: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]
) -> int:
    """Check the labeled samples of one target and return its number of categories."""
    whole = np.isfinite(labels) & (labels >= 0) & (labels == np.floor(labels))
    if not whole.all():
        msg = (
            f"target {target} has the label {labels[~whole][0]}; a label is a whole"
            " number from 0, or NaN where the target is unlabeled"
        )
        raise ValueError(msg)
    valid = np.isfinite(weights) & (weights >= 0)
    if not valid.all():
        msg = (
            f"target {target} has the weight {weights[~valid][0]} for a labeled sample."
            " A weight must be finite and not negative"
        )
        raise ValueError(msg)
    used = np.unique(labels[weights > 0])
    if used.size == 0:
        msg = f"target {target} does not have a labeled sample with a positive weight"
        raise ValueError(msg)
    n_categories = max(int(labels.max()) + 1, 2)
    for category in range(n_categories):
        if category >= used.size or used[category] != category:
            msg = (
                f"target {target} does not have a labeled sample of category {category}"
                " with a positive weight"
            )
            raise ValueError(msg)
    return n_categories


def _training_cells(
    X: npt.NDArray[np.float64],
    y: npt.NDArray[np.uint8 | np.float32],
    sample_weight: npt.NDArray[np.float64] | None,
) -> _TrainingCells:
    _check_shapes(X, y, sample_weight)
    labels = y.astype(np.float64)
    labeled = ~np.isnan(labels)
    weights = np.where(labeled, 1.0 if sample_weight is None else sample_weight, 0.0)
    classes = [
        np.arange(_check_target(target, labels[rows, target], weights[rows, target]))
        for target, rows in enumerate(labeled.T)
    ]
    codes = np.where(labeled, labels, 0).astype(np.int64)
    return _TrainingCells(codes, weights, classes)


class _MultiTargetEstimator:
    """Base class with the methods for parameters that scikit-learn estimators have.

    It does not require scikit-learn. A subclass stores every constructor
    argument unchanged in an attribute with the same name.
    """

    supports_unlabeled: ClassVar[bool] = True

    # Set by `fit`. A classifier without this attribute is not fitted.
    classes_: list[npt.NDArray[np.int64]]  # pyright: ignore[reportUninitializedInstanceVariable]

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the constructor arguments of this classifier by name.

        Args:
            deep: When ``True``, include the parameters of a classifier that was
                passed as an argument, with names such as
                ``classifier__max_depth``.

        Returns:
            A mapping from parameter name to value.

        Example:
            >>> from vassi.optimization import SharedTreesClassifier
            >>> SharedTreesClassifier(max_depth=4).get_params()["max_depth"]
            4
        """
        parameters: dict[str, object] = {
            name: getattr(self, name)
            for name in inspect.signature(type(self)).parameters
        }
        if deep:
            for name, value in list(parameters.items()):
                if hasattr(value, "get_params"):
                    nested: dict[str, object] = getattr(value, "get_params")()
                    parameters |= {f"{name}__{key}": nested[key] for key in nested}
        return parameters

    def set_params(self, **parameters: object) -> Self:
        """Change constructor arguments of this classifier.

        A name such as ``classifier__max_depth`` sets ``max_depth`` on the
        classifier that was passed as ``classifier``. This changes the passed
        object itself.

        Args:
            **parameters: Parameter names and values, as returned by
                :meth:`~vassi.optimization.OneClassifierPerTarget.get_params`.

        Returns:
            This classifier.

        Raises:
            ValueError: If a name is not a parameter of this classifier.

        Example:
            >>> from vassi.optimization import SharedTreesClassifier
            >>> model = SharedTreesClassifier().set_params(max_depth=4)
            >>> model.max_depth
            4
        """
        own = self.get_params(deep=False)
        direct: dict[str, object] = {}
        nested: dict[str, dict[str, object]] = {}
        for key, value in parameters.items():
            name, separator, inner = key.partition("__")
            holds_parameters = hasattr(
                parameters.get(name, own.get(name)), "set_params"
            )
            if name not in own or (separator and not holds_parameters):
                msg = (
                    f"{type(self).__name__} has no parameter {key!r}; its"
                    f" parameters are {', '.join(own)}"
                )
                raise ValueError(msg)
            if separator:
                nested.setdefault(name, {})[inner] = value
            else:
                direct[name] = value
        for name, value in direct.items():
            setattr(self, name, value)
        for name, values in nested.items():
            getattr(self, name).set_params(**values)
        return self

    def _finish_fit(self, classes: list[npt.NDArray[np.int64]]) -> Self:
        self.classes_ = classes
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "classes_"):
            raise RuntimeError(
                f"call fit on this {type(self).__name__} before predict_proba"
            )


class OneClassifierPerTarget(_MultiTargetEstimator):
    """Classifier for several targets, with one copy of a classifier for each.

    Each copy is fitted to the labeled samples of its :term:`target <Target>`, a
    set of categories that exclude each other. The copies are fitted one after
    another, and each uses the ``n_jobs`` of the given classifier.

    Use this class for targets with more than two categories, for a classifier
    other than XGBoost, or if each target should have separate trees.
    :class:`~vassi.optimization.SharedTreesClassifier` fits a single model for
    all targets instead.

    Attributes:
        classes_: The category codes of each target, one array per target.
            Available after
            :meth:`~vassi.optimization.OneClassifierPerTarget.fit`.
        supports_unlabeled: ``True``. A label can be NaN where its target is
            :term:`unlabeled <Unlabeled>`, meaning that the behavior is not
            known, and each label can have a different weight.

    Example:
        >>> import numpy as np
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> from vassi.optimization import OneClassifierPerTarget
        >>> features = np.random.default_rng(0).normal(size=(100, 3))
        >>> labels = (features[:, :2] > 0).astype(np.float32)
        >>> labels[:20, 1] = np.nan  # the second target is unlabeled here
        >>> forest = RandomForestClassifier(n_estimators=10)
        >>> model = OneClassifierPerTarget(forest, random_state=0)
        >>> _ = model.fit(features, labels)
        >>> [block.shape for block in model.predict_proba(features)]
        [(100, 2), (100, 2)]

    Note:
        This class needs ``scikit-learn``, which is part of the extra
        ``classifiers`` of vassi. Install it with
        ``pip install "vassi[classifiers]"``.
    """

    _fitted: list[Classifier]  # pyright: ignore[reportUninitializedInstanceVariable]

    def __init__(
        self, classifier: Classifier, *, random_state: int | None = None
    ) -> None:
        """Store the classifier to copy and the seed.

        Args:
            classifier: Any classifier for a single target that has a
                ``random_state`` parameter. If you fit with weights, its ``fit``
                has to accept ``sample_weight``. Each target gets a copy, and
                the given classifier itself is not fitted. Set its parameters
                through this class with a prefix, as in
                ``set_params(classifier__max_depth=4)``.
            random_state: Seed for every copy. Defaults to ``None``, which keeps
                the seed of ``classifier``.
        """
        self.classifier: Classifier = classifier
        self.random_state: int | None = random_state

    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.uint8 | np.float32],
        *,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Fit one copy of the classifier to each target.

        A copy is fitted to the samples in which its target has a label with a
        positive weight. A label with weight 0 is checked like the others, but
        does not influence the fit.

        Args:
            X: A :class:`np.float64 <numpy.float64>` array of shape
                ``(n_samples, n_features)``.
            y: Category codes from 0, of shape ``(n_samples, n_targets)``.
                Either :class:`np.uint8 <numpy.uint8>`, or
                :class:`np.float32 <numpy.float32>` with NaN where a target is
                unlabeled.
            sample_weight: A :class:`np.float64 <numpy.float64>` array with the
                same shape as ``y``. Weights of unlabeled cells are ignored.
                Defaults to ``None``, which fits the copies without weights.

        Returns:
            This classifier, fitted.

        Raises:
            ValueError: If the shapes do not match, a label is not a whole
                number from 0, or the weight of a label is negative or not
                finite.
            ValueError: If one of the categories of a target does not have a
                labeled sample with a positive weight. The categories are the
                codes from 0 to the highest label, and at least 0 and 1.
            ValueError: If the given classifier does not have a ``random_state``
                parameter.
            RuntimeError: If scikit-learn is not installed.

        Example:
            >>> import numpy as np
            >>> from sklearn.tree import DecisionTreeClassifier
            >>> from vassi.optimization import OneClassifierPerTarget
            >>> labels = np.array([[0, 0], [1, 1], [0, 2], [1, np.nan]], np.float32)
            >>> model = OneClassifierPerTarget(DecisionTreeClassifier())
            >>> model.fit(np.arange(8.0).reshape(4, 2), labels).classes_
            [array([0, 1]), array([0, 1, 2])]
        """
        _check_installed("OneClassifierPerTarget", "sklearn", "scikit-learn")
        from sklearn.base import clone

        # The stubs of scikit-learn accept only scikit-learn estimators here.
        copy_of = cast("Callable[[Classifier], Classifier]", clone)
        if "random_state" not in self.classifier.get_params():
            msg = (
                f"{type(self.classifier).__name__} has no random_state parameter;"
                " OneClassifierPerTarget needs one to seed each copy"
            )
            raise ValueError(msg)
        codes, weights, classes = _training_cells(X, y, sample_weight)
        fitted: list[Classifier] = []
        for target in range(len(classes)):
            rows = weights[:, target] > 0
            copy = copy_of(self.classifier)
            if self.random_state is not None:
                _ = copy.set_params(random_state=self.random_state)
            if sample_weight is None:
                copy = copy.fit(X[rows], codes[rows, target])
            else:
                copy = copy.fit(
                    X[rows], codes[rows, target], sample_weight=weights[rows, target]
                )
            fitted.append(copy)
        self._fitted = fitted
        return self._finish_fit(classes)

    def predict_proba(
        self, X: npt.NDArray[np.float64]
    ) -> list[npt.NDArray[np.float64]]:
        """Return the category probabilities of every target for each sample in ``X``.

        Args:
            X: A :class:`np.float64 <numpy.float64>` array of shape
                ``(n_samples, n_features)``.

        Returns:
            One :class:`np.float64 <numpy.float64>` array of shape
            ``(n_samples, n_categories)`` per target, in the order of the
            columns of ``y``.

        Raises:
            RuntimeError: If called before
                :meth:`~vassi.optimization.OneClassifierPerTarget.fit`.

        Example:
            >>> import numpy as np
            >>> from sklearn.tree import DecisionTreeClassifier
            >>> from vassi.optimization import OneClassifierPerTarget
            >>> features = np.arange(4.0).reshape(4, 1)
            >>> labels = np.array([[0], [0], [1], [1]], np.float32)
            >>> model = OneClassifierPerTarget(DecisionTreeClassifier())
            >>> model.fit(features, labels).predict_proba(features[1:3])
            [array([[1., 0.],
                   [0., 1.]])]
        """
        self._check_fitted()
        return [
            np.asarray(model.predict_proba(X), dtype=np.float64)
            for model in self._fitted
        ]


class SharedTreesClassifier(_MultiTargetEstimator):
    """One XGBoost model with trees that all yes-or-no targets share.

    Every tree is grown for all :term:`targets <Target>` (sets of categories
    that exclude each other) together, and each of its leaves has one value per
    target. A single model is fitted, however many targets there are. Use this
    class for several targets that depend on the same features. A target with
    few labels can then profit from the splits that were found for the others.

    Every target must have exactly two categories.
    :class:`~vassi.optimization.OneClassifierPerTarget` accepts more, and fits
    the targets independently of each other.

    The loss is the sum of the logistic losses of all labels, each multiplied by
    its weight. A target with a larger sum of weights has more influence on the
    splits.

    Attributes:
        classes_: The category codes of each target, one array per target.
            Available after
            :meth:`~vassi.optimization.SharedTreesClassifier.fit`.
        supports_unlabeled: ``True``. A label can be NaN where its target is
            :term:`unlabeled <Unlabeled>`, meaning that the behavior is not
            known, and each label can have a different weight.

    Example:
        >>> import numpy as np
        >>> from vassi.optimization import SharedTreesClassifier
        >>> features = np.random.default_rng(0).normal(size=(100, 3))
        >>> labels = (features[:, :2] > 0).astype(np.float32)
        >>> labels[:20, 1] = np.nan  # the second target is unlabeled here
        >>> model = SharedTreesClassifier(n_estimators=5, max_depth=3, random_state=0)
        >>> _ = model.fit(features, labels)
        >>> [block.shape for block in model.predict_proba(features)]
        [(100, 2), (100, 2)]

    Note:
        This class needs ``xgboost`` 3.2 or newer, which is part of the extra
        ``classifiers`` of vassi. Install it with
        ``pip install "vassi[classifiers]"``.

    Warning:
        The absolute size of the weights matters as well as their ratio. If the
        weights of a target add up to only a few units, every sample gets the
        same probability for this target, often 0.5, even if the model learns
        the other targets well. Scale the weights of each target to an average
        of about 1 over its labeled samples.
    """

    _booster: xgboost.Booster  # pyright: ignore[reportUninitializedInstanceVariable]

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.3,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        n_jobs: int | None = None,
        random_state: int | None = None,
    ) -> None:
        """Store the parameters of the model.

        Args:
            n_estimators: Number of trees.
            max_depth: Largest depth of a tree.
            learning_rate: Factor by which the leaf values of each new tree are
                multiplied.
            subsample: Fraction of the samples that is drawn for each tree.
            colsample_bytree: Fraction of the features that is drawn for each
                tree.
            n_jobs: Number of threads. Defaults to ``None``, which uses all
                available ones. If other processes keep the processor busy, this
                is many times slower than one or two threads.
            random_state: Seed for drawing samples and features. Defaults to
                ``None``, which uses the fixed default seed of XGBoost.
        """
        self.n_estimators: int = n_estimators
        self.max_depth: int = max_depth
        self.learning_rate: float = learning_rate
        self.subsample: float = subsample
        self.colsample_bytree: float = colsample_bytree
        self.n_jobs: int | None = n_jobs
        self.random_state: int | None = random_state

    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.uint8 | np.float32],
        *,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Fit the shared trees to all targets.

        A sample is used if at least one of its targets has a label with a
        positive weight. A label with weight 0 is checked like the others, but
        does not influence the fit.

        Args:
            X: A :class:`np.float64 <numpy.float64>` array of shape
                ``(n_samples, n_features)``.
            y: Labels 0 and 1, of shape ``(n_samples, n_targets)``. Either
                :class:`np.uint8 <numpy.uint8>`, or
                :class:`np.float32 <numpy.float32>` with NaN where a target is
                unlabeled.
            sample_weight: A :class:`np.float64 <numpy.float64>` array with the
                same shape as ``y``. Weights of unlabeled cells are ignored.
                Defaults to ``None``, which gives every label the weight 1.

        Returns:
            This classifier, fitted.

        Raises:
            ValueError: If the shapes do not match, a label is not a whole
                number from 0, or the weight of a label is negative or not
                finite.
            ValueError: If one of the categories of a target does not have a
                labeled sample with a positive weight.
            ValueError: If a target has more than two categories.
            RuntimeError: If xgboost is not installed or is older than 3.2.

        Example:
            >>> import numpy as np
            >>> from vassi.optimization import SharedTreesClassifier
            >>> labels = np.array([[0, 0], [1, 1], [0, 1], [1, np.nan]], np.float32)
            >>> weights = np.array([[1, 2], [1, 1], [1, 1], [1, 0]], np.float64)
            >>> model = SharedTreesClassifier(n_estimators=5, max_depth=3)
            >>> features = np.arange(8.0).reshape(4, 2)
            >>> model.fit(features, labels, sample_weight=weights).classes_
            [array([0, 1]), array([0, 1])]
        """
        _check_installed(
            "SharedTreesClassifier", "xgboost", "xgboost", minimum=_MINIMUM_XGBOOST
        )
        import xgboost as xgb

        codes, weights, classes = _training_cells(X, y, sample_weight)
        for target, categories in enumerate(classes):
            if categories.size > 2:
                msg = (
                    f"target {target} has {categories.size} categories and"
                    " SharedTreesClassifier takes two; use OneClassifierPerTarget"
                )
                raise ValueError(msg)
        # Rows without a positive weight are left out. XGBoost would otherwise
        # use them for the draw of rows and the choice of split candidates.
        rows = weights.any(axis=1)
        shown = codes[rows].astype(np.float64)
        used_weights = weights[rows]
        features = X if rows.all() else X[rows]

        def objective(
            margins: npt.NDArray[np.float32], data: xgb.DMatrix
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            del data
            probabilities = _logistic(margins.reshape(shown.shape))
            curvature = np.maximum(probabilities * (1 - probabilities), 1e-16)
            return (probabilities - shown) * used_weights, curvature * used_weights

        parameters: dict[str, object] = {
            "tree_method": "hist",
            "multi_strategy": "multi_output_tree",
            "num_target": len(classes),
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "disable_default_eval_metric": True,
            "base_score": 0.0,
        }
        if self.random_state is not None:
            parameters["seed"] = self.random_state
        if self.n_jobs is not None:
            parameters["nthread"] = self.n_jobs
        self._booster = xgb.train(
            parameters,
            xgb.DMatrix(features, label=shown, nthread=self.n_jobs),
            num_boost_round=self.n_estimators,
            obj=objective,
        )
        return self._finish_fit(classes)

    def predict_proba(
        self, X: npt.NDArray[np.float64]
    ) -> list[npt.NDArray[np.float64]]:
        """Return the probabilities of no and yes of every target for each sample.

        Args:
            X: A :class:`np.float64 <numpy.float64>` array of shape
                ``(n_samples, n_features)``.

        Returns:
            One :class:`np.float64 <numpy.float64>` array of shape
            ``(n_samples, 2)`` per target, in the order of the columns of ``y``.

        Raises:
            ValueError: If ``X`` does not have the same number of features as in
                :meth:`~vassi.optimization.SharedTreesClassifier.fit`.
            RuntimeError: If called before
                :meth:`~vassi.optimization.SharedTreesClassifier.fit`.

        Example:
            >>> import numpy as np
            >>> from vassi.optimization import SharedTreesClassifier
            >>> features = np.arange(20.0).reshape(20, 1)
            >>> labels = (features > 9).astype(np.float32)
            >>> model = SharedTreesClassifier(n_estimators=5, max_depth=3)
            >>> (block,) = model.fit(features, labels).predict_proba(features)
            >>> block.argmax(axis=1)[8:12]
            array([0, 0, 1, 1])
        """
        self._check_fitted()
        n_features = self._booster.num_features()
        if X.ndim != 2 or X.shape[1] != n_features:
            msg = f"X must have shape (n_samples, {n_features}), got {X.shape}"
            raise ValueError(msg)
        import xgboost as xgb

        data = xgb.DMatrix(X, nthread=self.n_jobs)
        margins = self._booster.predict(data, output_margin=True)
        yes = _logistic(margins.reshape(-1, len(self.classes_)))
        return [np.column_stack([1 - column, column]) for column in yes.T]


def _logistic(margins: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    return 1 / (1 + np.exp(-margins.astype(np.float64)))


def _check_installed(
    needed_by: str,
    module: str,
    package: str,
    *,
    minimum: tuple[int, int] | None = None,
) -> None:
    needed = f"{needed_by} needs {package}"
    if minimum is not None:
        needed += f" {minimum[0]}.{minimum[1]} or newer"
    try:
        installed: str = import_module(module).__version__
    except ImportError:
        raise RuntimeError(f"{needed}, which is not installed") from None
    if minimum is None:
        return
    major, minor = installed.split(".")[:2]
    if (int(major), int(minor)) < minimum:
        raise RuntimeError(f"{needed}, and {installed} is installed")
