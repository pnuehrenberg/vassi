"""The per-fold ``random_state`` ``k_fold_predict`` hands a sampling function."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Never, cast, override

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from tests.containers.training_flies import ACTORS, EXTRACTOR, Case, every_case
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset
from vassi.containers.protocols import Classifier, SamplingFn, ensure_valid_classifier
from vassi.containers.sampling import KernelExtractor

_Sampler = SamplingFn[AnnotatedDataset, KernelExtractor, CategoryConfig]
type _Features = npt.NDArray[np.float64]


def _never(*args: object, **kwargs: object) -> Never:
    raise AssertionError("drew rows", args, kwargs)


def test_per_fold_random_state_is_a_32_bit_int(
    annotated: AnnotatedDataset,
    keypoint_extractor_and_sampling_fn: tuple[KernelExtractor, _Sampler],
) -> None:
    # A sampling function forwards the seed to numpy, sklearn or Optuna, each of
    # which accepts an int seed only inside [0, 2**32).
    extractor, sampling_fn = keypoint_extractor_and_sampling_fn
    received: list[int | None] = []

    def recording(
        dataset: AnnotatedDataset,
        ext: KernelExtractor,
        /,
        *,
        random_state: int | None = None,
    ) -> tuple[
        np.ndarray[tuple[int, int], np.dtype[np.float64]],
        np.ndarray[tuple[int], np.dtype[np.uint8]],
        CategoryConfig,
    ]:
        received.append(random_state)
        return sampling_fn(dataset, ext, random_state=random_state)

    _ = annotated.k_fold_predict(
        2,
        ensure_valid_classifier(DecisionTreeClassifier(random_state=0)),
        extractor,
        recording,
        random_state=7,
    )

    assert len(received) == 2
    for seed in received:
        assert isinstance(seed, int)
        assert 0 <= seed < 2**32, seed


class _ParamsRaise(DecisionTreeClassifier):
    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        raise RuntimeError("no parameters today")


class _ParamsAreAList(DecisionTreeClassifier):
    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        return cast(dict[str, object], cast(object, ["random_state"]))


class _TakesNoArguments(DecisionTreeClassifier):
    def __init__(self) -> None:
        super().__init__(random_state=0)

    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        return {"random_state": 0}


class _ChangesAnArgument(DecisionTreeClassifier):
    def __init__(self, random_state: int | None = None) -> None:
        super().__init__()
        self.random_state: list[int | None] = [random_state]


class _CannotSet(DecisionTreeClassifier):
    @override
    def set_params(self, **params: object) -> DecisionTreeClassifier:
        raise RuntimeError("fixed parameters")


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (KNeighborsClassifier, TypeError, "random_state"),
        (_ParamsRaise, RuntimeError, "no parameters today"),
        (_ParamsAreAList, (TypeError, AttributeError), None),
        (_TakesNoArguments, TypeError, None),
        (_ChangesAnArgument, (TypeError, RuntimeError), None),
        (_CannotSet, RuntimeError, "fixed parameters"),
    ],
)
def test_a_classifier_that_takes_no_seed_draws_no_sample(
    annotated: AnnotatedDataset,
    keypoint_extractor_and_sampling_fn: tuple[KernelExtractor, _Sampler],
    make: Callable[[], object],
    error: type[Exception] | tuple[type[Exception], ...],
    message: str | None,
) -> None:
    extractor, _ = keypoint_extractor_and_sampling_fn
    predicted = annotated.with_predictions(
        np.zeros((annotated.num_samples, 3)),
        category_config=annotated.category_config,
    )
    for dataset in (annotated, predicted):
        with pytest.raises(error, match=message):
            _ = dataset.k_fold_predict(2, cast(Classifier, make()), extractor, _never)


class _ReportsWhatWasSet:
    """Its ``get_params`` leaves out the parameters that were not set."""

    def __init__(self, **params: int) -> None:
        self.params: dict[str, int] = params
        self.classes_: npt.NDArray[np.int64] = np.arange(0)

    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep
        return dict(self.params)

    def set_params(self, **params: int) -> _ReportsWhatWasSet:
        self.params.update(params)
        return self

    def fit(self, X: _Features, y: npt.NDArray[np.int64]) -> _ReportsWhatWasSet:
        del X
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X: _Features) -> _Features:
        """Certain of the category at the position of the seed."""
        category = self.params["random_state"] % len(self.classes_)
        return np.tile(np.eye(len(self.classes_))[category], (len(X), 1))


def test_a_classifier_need_not_report_a_seed_that_was_not_set(
    annotated: AnnotatedDataset,
    keypoint_extractor_and_sampling_fn: tuple[KernelExtractor, _Sampler],
) -> None:
    extractor, sampling_fn = keypoint_extractor_and_sampling_fn

    def predict(model: _ReportsWhatWasSet) -> _Features:
        predicted = annotated.k_fold_predict(
            2,
            cast(Classifier, cast(object, model)),
            extractor,
            sampling_fn,
            balance_sample_weights=False,
            random_state=0,
        )
        return predicted.y_proba

    unseeded = _ReportsWhatWasSet(depth=2)
    seeded = _ReportsWhatWasSet(depth=2, random_state=0)
    np.testing.assert_array_equal(predict(unseeded), predict(seeded))
    assert unseeded.params == {"depth": 2}


@every_case
def test_a_missing_scikit_learn_is_reported_as_such(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = case.dataset(ACTORS[:5])
    fit = cast("Callable[..., object]", dataset.fit)
    k_fold_predict = cast("Callable[..., object]", dataset.k_fold_predict)
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.delitem(sys.modules, "sklearn.base")

    for model in (_ReportsWhatWasSet(depth=2), _ReportsWhatWasSet(random_state=0)):
        with pytest.raises(ModuleNotFoundError, match="sklearn"):
            _ = fit(model, EXTRACTOR, _never, balance_sample_weights=False)
        with pytest.raises(ModuleNotFoundError, match="sklearn"):
            _ = k_fold_predict(
                2, model, EXTRACTOR, _never, balance_sample_weights=False
            )
