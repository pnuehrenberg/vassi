"""WeightingFn: a generic per-sample training-weight Protocol."""

from __future__ import annotations

import inspect
import typing

import numpy as np
import numpy.typing as npt

from vassi.containers import protocols


def test_weighting_fn_is_exported() -> None:
    assert "WeightingFn" in protocols.__all__
    assert hasattr(protocols, "WeightingFn")


def test_weighting_fn_is_generic_over_one_type_param() -> None:
    # Narrowed at each use site: WeightingFn[CategoryConfig].
    alias = protocols.WeightingFn[float]
    assert alias is not None


def test_weighting_fn_call_takes_its_labels_positional_only() -> None:
    # The caller passes the label array by position, so its name is not part of
    # the contract and an implementation may name it to suit its own call site.
    # Declaring it positional-or-keyword would make the name binding and reject
    # a weighting function that named it for that site.
    params = inspect.signature(protocols.WeightingFn.__call__).parameters
    assert params["labels"].kind is inspect.Parameter.POSITIONAL_ONLY, (
        "labels must be positional-only, or implementations are forced to "
        "reuse the name"
    )


def test_weighting_fn_call_takes_keyword_only_category_config() -> None:
    # category_config is passed by keyword, so its name is part of the
    # contract. An implementation binds the fold's category configuration by
    # that name, and a caller forwarding positionally cannot displace it with
    # the label array.
    params = inspect.signature(protocols.WeightingFn.__call__).parameters
    assert "category_config" in params
    assert params["category_config"].kind is inspect.Parameter.KEYWORD_ONLY


def test_weighting_fn_call_pins_its_array_dtypes() -> None:
    # The dtypes are the whole of what the contract says about the two arrays:
    # labels arrive as the np.uint8 category codes a fold drew, and the weights
    # go back out to a classifier's sample_weight, which takes np.float64. A
    # Protocol is checked statically, so a widened annotation here reaches
    # consumers as a type error at their own use sites instead of failing here.
    # category_config is pinned to the type parameter itself, the one a
    # consumer narrows at WeightingFn[CategoryConfig]. An annotation of object
    # there accepts every configuration alike.
    type_params = {
        param.__name__: param for param in protocols.WeightingFn.__type_params__
    }
    hints = typing.get_type_hints(protocols.WeightingFn.__call__, localns=type_params)
    assert hints["labels"] == npt.NDArray[np.uint8]
    assert hints["category_config"] is type_params["ConfigT"]
    assert hints["return"] == npt.NDArray[np.float64]
