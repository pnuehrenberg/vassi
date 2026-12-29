"""ensure_valid_classifier: the four methods, and the per-fold reseed."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import Self, override

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from vassi.containers.protocols import ensure_valid_classifier

type Array = npt.NDArray[np.generic]


class Untrained(BaseEstimator):
    """An estimator that does not learn, for the checks of the parameters."""

    def fit(self, X: Array, y: Array, sample_weight: Array | None = None) -> Self:
        del X, y, sample_weight
        return self

    def predict_proba(self, X: Array) -> None:
        del X


class SeededPipeline(BaseEstimator):
    """The documented remedy: a wrapper that forwards the seed to its inside."""

    def __init__(self, random_state: int | None = None) -> None:
        self.random_state: int | None = random_state
        self._fitted: Pipeline = self._inner()
        self.classes_: npt.NDArray[np.generic] | None = None

    def _inner(self) -> Pipeline:
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=5, random_state=self.random_state
                    ),
                ),
            ]
        )

    def fit(self, X: Array, y: Array, sample_weight: Array | None = None) -> Self:
        del sample_weight
        self._fitted = self._inner().fit(X, y)
        self.classes_ = self._fitted.classes_
        return self

    def predict_proba(self, X: Array) -> Array:
        return self._fitted.predict_proba(X)


class KeywordForwardingClassifier(RandomForestClassifier):
    """The shape ``xgboost.XGBClassifier`` has.

    Its own constructor names no parameters and forwards everything, so
    ``random_state`` is declared one level up and reported from the base
    class's parameter list.
    """

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # pyright: ignore[reportArgumentType]

    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep  # this estimator holds no nested estimator
        return {
            name: getattr(self, name)
            for name in inspect.signature(RandomForestClassifier).parameters
        }


class FrozenSeedForest(RandomForestClassifier):
    """Pins the seed, so its own constructor drops ``random_state``."""

    def __init__(self, n_estimators: int = 5) -> None:
        super().__init__(n_estimators=n_estimators, random_state=0)


class KeywordSwallowingEstimator(Untrained):
    """Collects every keyword and reports none of them."""

    def __init__(self, **kwargs: object) -> None:
        self._kwargs: dict[str, object] = kwargs


class ParameterTableEstimator(Untrained):
    """Reports its parameters from a table rather than from its constructor."""

    def __init__(self, **kwargs: object) -> None:
        self.random_state: object = kwargs.get("random_state")

    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep  # this estimator holds no nested estimator
        return {"random_state": self.random_state}


class ExtraParameterEstimator(Untrained):
    """Reports a parameter its own constructor does not accept back."""

    def __init__(self, random_state: int | None = None) -> None:
        self.random_state: int | None = random_state
        self.threshold: float = 0.5

    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep  # this estimator holds no nested estimator
        return {"random_state": self.random_state, "threshold": self.threshold}


class UnseededExtraParameterEstimator(Untrained):
    """Fails both the reseed requirement and the rebuild one."""

    def __init__(self) -> None:
        self.threshold: float = 0.5

    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep  # this estimator holds no nested estimator
        return {"threshold": self.threshold}


class ListCopyingEstimator(Untrained):
    """Copies a list parameter, so what it reports back is a different object."""

    def __init__(
        self, layer_sizes: Sequence[int] = (4, 4), random_state: int | None = None
    ) -> None:
        self.layer_sizes: list[int] = list(layer_sizes)
        self.random_state: int | None = random_state


class ForgetfulEstimator(Untrained):
    """Takes ``depth`` without storing it, and a copy does not report it."""

    def __init__(
        self, depth: int | None = None, random_state: int | None = None
    ) -> None:
        del depth
        self.random_state: int | None = random_state

    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep  # this estimator holds no nested estimator
        return dict(vars(self))


class PassedParametersEstimator(Untrained):
    """Reports only the parameters that were passed to its constructor."""

    def __init__(self, **kwargs: object) -> None:
        self._passed: dict[str, object] = kwargs

    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep  # this estimator holds no nested estimator
        return dict(self._passed)


class WrappingEstimator(Untrained):
    """Holds another estimator, or a container of them, as a parameter."""

    def __init__(
        self, estimator: object = None, random_state: int | None = None
    ) -> None:
        self.estimator: object = estimator
        self.random_state: int | None = random_state


class SelfCloningEstimator(Untrained):
    """Builds each fold's copy itself, so no parameter mapping rebuilds it."""

    def __init__(self, random_state: int | None = None) -> None:
        self.random_state: int | None = random_state
        self.threshold: float = 0.5

    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep  # this estimator holds no nested estimator
        return {"random_state": self.random_state, "threshold": self.threshold}

    def __sklearn_clone__(self) -> SelfCloningEstimator:
        return SelfCloningEstimator(random_state=self.random_state)


class ExplodingConstructor(Untrained):
    """Conforms, but blows up if anything constructs it."""

    def __init__(self, random_state: int | None = None) -> None:
        del random_state
        raise AssertionError("the class path must not construct the model")


def _pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=5)),
        ]
    )


# Each case pairs a class with a factory for a fresh instance of it. The
# factories exist because ``Pipeline`` cannot be constructed without steps.
_CASES: tuple[tuple[str, type, Callable[[], BaseEstimator]], ...] = (
    ("stock estimator", RandomForestClassifier, RandomForestClassifier),
    ("pipeline", Pipeline, _pipeline),
    ("forwarding wrapper", SeededPipeline, SeededPipeline),
    (
        "keyword-forwarding subclass",
        KeywordForwardingClassifier,
        KeywordForwardingClassifier,
    ),
    ("frozen-seed subclass", FrozenSeedForest, FrozenSeedForest),
    (
        "keyword-swallowing estimator",
        KeywordSwallowingEstimator,
        KeywordSwallowingEstimator,
    ),
)


def _constructor_parameters(model_cls: type) -> set[str]:
    return set(inspect.signature(model_cls.__init__).parameters)


def _accepted(model: object) -> bool:
    try:
        _ = ensure_valid_classifier(model)
    except TypeError:
        return False
    return True


def _reseeds_at_runtime(factory: Callable[[], BaseEstimator]) -> bool:
    """Whether the operation a fold performs succeeds on a fresh instance.

    This is the call the framework makes before every fold: copy the model,
    then push that fold's seed into the copy.
    """
    try:
        _ = clone(factory()).set_params(random_state=0)
    except (TypeError, ValueError):
        return False
    return True


def _rebuilds_from_its_parameters(model: BaseEstimator) -> bool:
    """Whether the model's own parameter mapping reconstructs it faithfully.

    This is the reconstruction the framework performs per fold for a model
    that does not build its own copy: call the type with what ``get_params``
    reports, then read the parameters back off the copy.
    """
    parameters = model.get_params(deep=False)
    try:
        rebuilt = type(model)(**parameters)
    except TypeError:
        return False
    reported = rebuilt.get_params(deep=False)
    return all(
        name in reported and reported[name] is value
        for name, value in parameters.items()
    )


def test_the_check_accepts_exactly_the_models_a_fold_can_reseed() -> None:
    # The ground truth is not a hand-written expectation: it is the clone plus
    # set_params the framework itself runs per fold, so the boundary check
    # cannot drift away from the failure it is standing in for.
    outcomes: dict[str, bool] = {}
    for label, model_cls, factory in _CASES:
        reseedable = _reseeds_at_runtime(factory)
        assert _accepted(factory()) is reseedable, f"{label}, as an instance"
        assert _accepted(model_cls) is reseedable, f"{label}, as a class"
        outcomes[label] = reseedable
    # A table that landed on one outcome everywhere would pass no matter what
    # the check does.
    assert set(outcomes.values()) == {True, False}, outcomes


def test_a_stock_estimator_is_accepted_as_an_instance_and_as_a_class() -> None:
    assert _accepted(RandomForestClassifier(n_estimators=5))
    assert _accepted(RandomForestClassifier)


def test_a_pipeline_is_rejected_as_an_instance_and_as_a_class() -> None:
    # sklearn.pipeline.Pipeline exposes no top-level random_state, so the fold
    # that reseeds it raises. The rejection moves that failure to the boundary.
    assert not _accepted(_pipeline())
    assert not _accepted(Pipeline)


def test_a_wrapper_forwarding_random_state_is_accepted() -> None:
    # The remedy the rejection message names has to pass the check it points
    # away from.
    assert _accepted(SeededPipeline(random_state=0))
    assert _accepted(SeededPipeline)


def test_a_class_that_forwards_keywords_to_a_base_is_accepted() -> None:
    # xgboost.XGBClassifier is written this way: **kwargs on its own
    # constructor, random_state declared on the base it forwards to. Reading
    # only the class's own constructor would reject it.
    assert "random_state" not in _constructor_parameters(KeywordForwardingClassifier)
    assert _accepted(KeywordForwardingClassifier)


def test_a_class_that_drops_random_state_from_its_base_is_rejected() -> None:
    # The base declares random_state, but this constructor names its parameters
    # in full and is not among them, so the seed cannot reach the base and
    # get_params does not report it either.
    assert "random_state" in _constructor_parameters(RandomForestClassifier)
    assert "random_state" not in _constructor_parameters(FrozenSeedForest)
    assert "random_state" not in FrozenSeedForest().get_params()
    assert not _accepted(FrozenSeedForest)


def test_the_instance_check_reads_get_params_not_the_constructor() -> None:
    # A scikit-learn-style set_params validates a keyword against get_params,
    # so that is what the boundary check has to read. This estimator reports
    # random_state from a table while its constructor only collects keywords,
    # so scanning the constructor would turn a model that reseeds fine into a
    # rejection.
    assert _reseeds_at_runtime(ParameterTableEstimator)
    assert "random_state" not in _constructor_parameters(ParameterTableEstimator)
    assert _accepted(ParameterTableEstimator())


def test_the_class_path_cannot_see_a_parameter_table() -> None:
    # The class path has nothing to read but constructors, so a class that
    # reports its parameters from somewhere else is rejected even though its
    # instances reseed. Such a model has to be passed as an instance. Reading
    # get_params off the class instead would mean constructing one.
    assert _reseeds_at_runtime(ParameterTableEstimator)
    assert not _accepted(ParameterTableEstimator)


def test_a_model_its_own_parameters_cannot_rebuild_is_rejected() -> None:
    # Every fold rebuilds the model by calling its own type with the mapping
    # get_params reports, so a name that mapping carries but the constructor
    # does not take fails at the first fold. The rejection moves that failure
    # to the boundary.
    model = ExtraParameterEstimator()
    assert "random_state" in model.get_params()
    with pytest.raises(TypeError):
        _ = clone(model)
    assert not _accepted(model)


def test_the_rebuild_rejection_names_the_class_and_the_parameter() -> None:
    with pytest.raises(TypeError) as caught:
        _ = ensure_valid_classifier(ExtraParameterEstimator())
    message = str(caught.value)
    assert "'ExtraParameterEstimator' cannot be used as a classifier" in message
    assert "cannot be created from the values of get_params" in message
    assert "unexpected keyword argument 'threshold'" in message


def test_a_model_whose_constructor_modifies_a_parameter_is_rejected() -> None:
    # Rebuilding is not enough on its own: the copy has to report back the
    # identical objects it was built from, or the fold trains a model that
    # differs from the one handed over. A constructor that copies a list
    # parameter breaks that, and the fold's rebuild is what catches it.
    model = ListCopyingEstimator()
    with pytest.raises(RuntimeError, match="layer_sizes"):
        _ = clone(model)
    assert not _accepted(model)


def test_the_modified_parameter_rejection_names_it() -> None:
    with pytest.raises(TypeError) as caught:
        _ = ensure_valid_classifier(ListCopyingEstimator())
    message = str(caught.value)
    assert (
        "a copy of ListCopyingEstimator has another object as 'layer_sizes'" in message
    )
    assert "constructor has to accept all values from get_params" in message


def test_the_forgotten_parameter_rejection_names_it() -> None:
    model = ForgetfulEstimator()
    setattr(model, "depth", 3)
    with pytest.raises(TypeError, match="copy of ForgetfulEstimator does not have 'de"):
        _ = ensure_valid_classifier(model)


def test_a_broken_inner_estimator_is_rejected() -> None:
    # A fold rebuilds every parameter value the same way it rebuilds the
    # classifier, so an estimator held as a parameter has to rebuild too. The
    # wrapper itself is fine here; only its inside is not.
    assert _accepted(WrappingEstimator())
    model = WrappingEstimator(estimator=ExtraParameterEstimator())
    with pytest.raises(TypeError):
        _ = clone(model)
    message = "because in its parameter 'estimator', ExtraParameterEstimator cannot be"
    with pytest.raises(TypeError, match=message):
        _ = ensure_valid_classifier(model)


def test_a_broken_inner_estimator_inside_a_container_is_rejected() -> None:
    # The rebuild walks containers on the way to a nested estimator, which is
    # how a named-step list reaches the estimators inside it.
    model = WrappingEstimator(estimator=[("inner", ExtraParameterEstimator())])
    with pytest.raises(TypeError):
        _ = clone(model)
    assert not _accepted(model)


def test_a_model_that_builds_its_own_copy_is_accepted() -> None:
    # A classifier may take over building the fold's copy, in which case no
    # parameter mapping ever rebuilds it and the rebuild check would reject a
    # model that copies fine.
    model = SelfCloningEstimator()
    assert isinstance(clone(model), SelfCloningEstimator)
    assert not _rebuilds_from_its_parameters(model)
    assert _accepted(model)


def test_an_inherited_copy_hook_does_not_skip_the_rebuild_check() -> None:
    # Every scikit-learn estimator inherits the hook, so its presence cannot be
    # what decides; only a class of the model's own supplying it counts.
    assert hasattr(ExtraParameterEstimator(), "__sklearn_clone__")
    assert not _accepted(ExtraParameterEstimator())


def test_the_reseed_check_runs_before_the_rebuild_check() -> None:
    # A model that fails both is reported against the requirement it is more
    # likely to be able to act on.
    model = UnseededExtraParameterEstimator()
    assert not _rebuilds_from_its_parameters(model)
    with pytest.raises(TypeError) as caught:
        _ = ensure_valid_classifier(model)
    message = str(caught.value)
    assert "its get_params does not return random_state" in message
    assert "is a copy of the classifier" not in message


def test_the_class_path_does_not_check_the_rebuild() -> None:
    # Reading the parameter mapping off a class would mean constructing one,
    # which the class path does not do, so a class whose parameters cannot
    # rebuild it is accepted here and fails at the first fold instead. Such a
    # model has to be passed as an instance.
    assert ensure_valid_classifier(ExtraParameterEstimator) is ExtraParameterEstimator


def test_the_class_path_does_not_construct_the_model() -> None:
    # Instantiating an arbitrary class to read its parameters would run
    # whatever the constructor does, which is not the boundary check's to run.
    assert ensure_valid_classifier(ExplodingConstructor) is ExplodingConstructor


def test_an_accepted_model_is_returned_unchanged() -> None:
    model = RandomForestClassifier(n_estimators=5)
    assert ensure_valid_classifier(model) is model
    assert ensure_valid_classifier(RandomForestClassifier) is RandomForestClassifier


def test_a_missing_method_is_still_reported() -> None:
    with pytest.raises(TypeError) as caught:
        _ = ensure_valid_classifier(object())
    message = str(caught.value)
    assert "'object' cannot be used as a classifier" in message
    assert "the methods fit, predict_proba, get_params, set_params" in message


def test_the_instance_rejection_names_the_requirement_and_the_remedy() -> None:
    with pytest.raises(TypeError) as caught:
        _ = ensure_valid_classifier(_pipeline())
    message = str(caught.value)
    assert "its get_params does not return random_state" in message
    assert "If its constructor takes random_state, pass a value" in message
    assert "Wrap a classifier without this parameter" in message
    # Routing the seed to a named step is not a remedy vassi can offer, because
    # it cannot know which step consumes randomness.
    assert "__random_state" not in message


def test_the_class_rejection_names_the_requirement_and_the_remedy() -> None:
    with pytest.raises(TypeError) as caught:
        _ = ensure_valid_classifier(Pipeline)
    message = str(caught.value)
    assert "random_state is not a named parameter of its constructor" in message
    assert "If its constructor takes random_state" not in message
    assert "Wrap a classifier without this parameter" in message
    assert "__random_state" not in message


@pytest.mark.parametrize(
    ("model", "advice"),
    [
        (Pipeline, "The random_state of a classifier is set before every training"),
        (_pipeline(), "The random_state of a classifier is set before every training"),
        (ListCopyingEstimator(), "Every trained model is a copy of the classifier"),
    ],
)
def test_a_rejection_also_applies_to_a_model_outside_a_fold(
    model: object, advice: str
) -> None:
    with pytest.raises(TypeError, match=advice) as caught:
        _ = ensure_valid_classifier(model)
    message = str(caught.value)
    assert "fold" not in message
    assert "cross-validation" not in message


def test_a_seed_that_is_reported_only_after_it_was_set_has_to_be_passed() -> None:
    assert not _accepted(PassedParametersEstimator())
    assert _accepted(PassedParametersEstimator(random_state=0))
