import numpy as np
import pytest

from vassi.columnar_store.dtype import CategoricalDType, DType, FloatDType, IntDType


class TestDType:
    def test_float64_constructor(self):
        dt = FloatDType()
        assert isinstance(dt, DType)
        assert repr(dt) == "DType.Float64"

    def test_int64_constructor(self):
        dt = IntDType()
        assert isinstance(dt, DType)
        assert repr(dt) == "DType.Int64"

    def test_class_method_float64(self):
        dt = DType.float64()
        assert isinstance(dt, FloatDType)

    def test_class_method_int64(self):
        dt = DType.int64()
        assert isinstance(dt, IntDType)

    def test_class_method_categorical(self):
        dt = DType.categorical(["a", "b", "c"])
        assert isinstance(dt, CategoricalDType)

    def test_eq(self):
        assert FloatDType() == FloatDType()
        assert FloatDType() != IntDType()

    def test_isinstance(self):
        assert isinstance(FloatDType(), DType)
        assert isinstance(IntDType(), DType)
        assert isinstance(CategoricalDType(["a"]), DType)


class TestCategoricalDType:
    def test_new(self):
        cat = CategoricalDType(["a", "b", "c"])
        assert cat.categories == ["a", "b", "c"]
        assert len(cat) == 3

    def test_encode_decode(self):
        cat = CategoricalDType(["x", "y"])
        code = cat.encode("x")
        assert cat.decode(code) == "x"

    def test_discover(self):
        cat = CategoricalDType.discover(["b", "a", "b", "c"])
        assert cat.categories == ["a", "b", "c"]

    def test_too_many_categories(self):
        with pytest.raises(ValueError):
            _ = CategoricalDType([str(i) for i in range(257)])

    def test_duplicate_categories(self):
        with pytest.raises(ValueError):
            _ = CategoricalDType(["a", "a"])

    def test_encode_array(self):
        cat = CategoricalDType(["a", "b", "c"])
        strings = np.array(["a", "c", "b", "a"])
        codes = cat.encode_array(strings)
        assert codes.dtype == np.uint8
        np.testing.assert_array_equal(codes, [0, 2, 1, 0])

    def test_decode_array(self):
        cat = CategoricalDType(["a", "b", "c"])
        codes = np.array([0, 2, 1], dtype=np.uint8)
        strings = cat.decode_array(codes)
        assert strings.dtype.kind == "U"  # StringDType
        np.testing.assert_array_equal(strings, ["a", "c", "b"])

    def test_decode_array_preserves_shape(self):
        cat = CategoricalDType(["a", "b", "c"])
        codes = np.array([[0, 2], [1, 0]], dtype=np.uint8)
        strings = cat.decode_array(codes)
        assert strings.shape == (2, 2)
        np.testing.assert_array_equal(strings, [["a", "c"], ["b", "a"]])

    def test_decode_array_preserves_rank(self):
        cat = CategoricalDType(["a", "b", "c"])
        # 1-D input stays 1-D.
        one_d = cat.decode_array(np.array([0, 2, 1], dtype=np.uint8))
        assert one_d.shape == (3,)
        # 0-D scalar array stays 0-D.
        zero_d = cat.decode_array(np.array(2, dtype=np.uint8))
        assert zero_d.shape == ()
        assert str(zero_d) == "c"

    def test_decode_array_empty(self):
        labels = CategoricalDType(["a"]).decode_array(np.zeros((0, 2), dtype=np.uint8))
        assert labels.shape == (0, 2)
        assert labels.dtype.kind == "U"

    @pytest.mark.parametrize("code", [2, 256, -1])
    def test_decode_out_of_range(self, code: int):
        with pytest.raises(ValueError, match=str(code)):
            _ = CategoricalDType(["a", "b"]).decode(code)

    def test_repr(self):
        cat = CategoricalDType(["a", "b"])
        assert "CategoricalDType" in repr(cat)


class TestCategoricalDTypeKwargs:
    """The encode-direction methods use ``label`` / ``labels`` kwargs
    matching the ``code`` / ``codes`` vocabulary on the decode direction."""

    def test_discover_labels_kwarg(self):
        cat = CategoricalDType.discover(labels=["b", "a", "b", "c"])
        assert cat.categories == ["a", "b", "c"]

    def test_encode_label_kwarg(self):
        cat = CategoricalDType(["a", "b"])
        assert cat.encode(label="a") == 0

    def test_encode_array_labels_kwarg(self):
        cat = CategoricalDType(["a", "b", "c"])
        codes = cat.encode_array(labels=np.array(["a", "c", "b"]))
        np.testing.assert_array_equal(codes, [0, 2, 1])

    def test_decode_array_wrong_dtype(self):
        cat = CategoricalDType(["a", "b", "c"])
        with pytest.raises(
            TypeError,
            match=(
                r"^codes must be an array of dtype uint8, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            _ = cat.decode_array(np.array([0, 2, 1], dtype=np.int64))  # pyright: ignore[reportArgumentType]
