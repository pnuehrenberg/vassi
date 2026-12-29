"""Tests for CategoryConfig."""

from __future__ import annotations

import re
from typing import cast

import pytest

from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import CategoryConfig


class TestCategoryConfig:
    def test_new(self) -> None:
        cc = CategoryConfig(["bg", "a", "b"], "bg")
        assert cc.categories == ["bg", "a", "b"]
        assert cc.background == "bg"

    def test_foreground(self) -> None:
        cc = CategoryConfig(["bg", "a", "b"], "bg")
        assert cc.foreground == ["a", "b"]

    def test_repr(self) -> None:
        cc = CategoryConfig(["bg", "a"], "bg")
        assert "CategoryConfig" in repr(cc)

    def test_eq(self) -> None:
        a = CategoryConfig(["bg", "a", "b"], "bg")
        b = CategoryConfig(["bg", "a", "b"], "bg")
        c = CategoryConfig(["bg", "a", "b"], "a")
        assert a == b
        assert a != c

    def test_background_must_be_in_categories(self) -> None:
        with pytest.raises(ValueError):
            _ = CategoryConfig(["a", "b"], "x")


class TestCategoriesProperty:
    def test_categorical_dtype_categories_is_property(self) -> None:
        cat = CategoricalDType(["a", "b", "c"])
        assert cat.categories == ["a", "b", "c"]


@pytest.mark.parametrize("dtype", [int, ["bg", "a"]])
def test_a_configuration_is_made_from_a_categorical_dtype(dtype: object) -> None:
    expected = "^dtype must be a CategoricalDType, got "
    with pytest.raises(TypeError, match=expected + re.escape(repr(dtype))):
        _ = CategoryConfig.from_dtype(cast(CategoricalDType, dtype), "bg")
