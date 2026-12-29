"""SamplingFn: a generic, seed-respecting training-batch sampler Protocol."""

from __future__ import annotations

import inspect
import typing

import numpy as np
import numpy.typing as npt

from vassi.containers import protocols
from vassi.containers.dataset import AnnotatedDataset


def test_sampling_fn_is_exported() -> None:
    assert "SamplingFn" in protocols.__all__
    assert hasattr(protocols, "SamplingFn")


def test_sampling_fn_is_generic_over_three_type_params() -> None:
    # Narrowed at each use site: SamplingFn[Dataset, Extractor, Config].
    alias = protocols.SamplingFn[int, str, float]
    assert alias is not None


def test_sampling_fn_call_takes_keyword_only_random_state() -> None:
    # random_state can only be passed by name. The interface does not accept a
    # third argument by position.
    params = inspect.signature(protocols.SamplingFn.__call__).parameters
    assert "random_state" in params
    assert params["random_state"].kind is inspect.Parameter.KEYWORD_ONLY


def test_sampling_fn_call_takes_its_two_containers_positional_only() -> None:
    # The caller passes these by position, so their names are not part of the
    # contract and an implementation may choose its own. Declaring them
    # positional-or-keyword would silently make the names binding and reject a
    # sampler that named them for its own call site.
    params = inspect.signature(protocols.SamplingFn.__call__).parameters
    for name in ("dataset", "extractor"):
        assert params[name].kind is inspect.Parameter.POSITIONAL_ONLY, (
            f"{name} must be positional-only, or implementations are forced to "
            f"reuse the name"
        )


def test_sampling_fn_call_pins_its_array_dtypes() -> None:
    # The triple's dtypes are the whole of what the contract says about the two
    # arrays a draw hands back: features as the np.float64 a classifier's fit
    # takes, and labels as the np.uint8 category codes the container widens
    # before that call. A Protocol is checked statically, so a widened
    # annotation here reaches consumers as a type error at their own use sites
    # instead of failing here.
    type_params = {
        param.__name__: param for param in protocols.SamplingFn.__type_params__
    }
    hints = typing.get_type_hints(protocols.SamplingFn.__call__, localns=type_params)
    features, labels, category_config = typing.get_args(hints["return"])
    assert features == npt.NDArray[np.float64]
    assert labels == npt.NDArray[np.uint8]
    assert category_config is type_params["ConfigT"]


def test_k_fold_predict_types_sampling_fn_as_sampling_fn() -> None:
    # The signature names the interface, whose docstring describes random_state.
    parameters = inspect.signature(AnnotatedDataset.k_fold_predict).parameters
    annotation = parameters["sampling_fn"].annotation
    assert typing.get_origin(annotation) is protocols.SamplingFn
