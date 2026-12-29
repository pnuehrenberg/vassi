"""Element types of columns: :class:`DType` and its subclasses :class:`FloatDType`, :class:`IntDType` and :class:`CategoricalDType`."""

from typing import TypeAlias, override

import numpy as np
from numpy.typing import NDArray

DTypeLike: TypeAlias = (
    DType | type[float] | type[int] | type[FloatDType] | type[IntDType]
)

class DType:
    """Element type of a column.

    This is the base class of the three element types that a column of a
    :term:`DataStore`, the immutable container for tabular data, can have. :class:`~vassi.columnar_store.dtype.FloatDType`
    stands for :class:`np.float64 <numpy.float64>` and :class:`~vassi.columnar_store.dtype.IntDType` for :class:`np.int64 <numpy.int64>`. :class:`~vassi.columnar_store.dtype.CategoricalDType` stands
    for a fixed set of string labels, which are stored as :class:`np.uint8 <numpy.uint8>` codes.

    Create an element type with :meth:`DType.float64 <vassi.columnar_store.dtype.DType.float64>`, :meth:`DType.int64 <vassi.columnar_store.dtype.DType.int64>` or
    :meth:`DType.categorical <vassi.columnar_store.dtype.DType.categorical>`, or directly with one of the subclasses. The result is
    the same, and :meth:`Schema.column <vassi.columnar_store.Schema.column>` and other methods that take an element type
    accept it.

    All instances of :class:`~vassi.columnar_store.dtype.FloatDType` are equal, and so are all instances of
    :class:`~vassi.columnar_store.dtype.IntDType`. Two instances of :class:`~vassi.columnar_store.dtype.CategoricalDType` are equal only if they have the
    same categories in the same order.

    Example:
        >>> from vassi.columnar_store.dtype import DType
        >>> float_dtype = DType.float64()
        >>> int_dtype = DType.int64()
        >>> label_dtype = DType.categorical(["a", "b", "c", "d"])
        >>> float_dtype == DType.float64()
        True
        >>> float_dtype == int_dtype
        False
    """

    @staticmethod
    def float64() -> FloatDType:
        """Build a 64-bit floating point dtype.

        Returns:
            A :class:`~vassi.columnar_store.dtype.FloatDType` instance, the same as ``FloatDType()``.
        """
        ...
    @staticmethod
    def int64() -> IntDType:
        """Build a 64-bit signed integer dtype.

        Returns:
            An :class:`~vassi.columnar_store.dtype.IntDType` instance, the same as ``IntDType()``.
        """
        ...
    @staticmethod
    def categorical(categories: list[str]) -> CategoricalDType:
        """Build a categorical dtype with the given category labels.

        Args:
            categories: Category labels, at most 256 and without duplicates.
                The position of a label is its code. The first label has code
                0, the second code 1, and so on.

        Returns:
            A :class:`~vassi.columnar_store.dtype.CategoricalDType` instance, the same as
            ``CategoricalDType(categories)``.

        Raises:
            ValueError: If ``categories`` contains more than 256 entries.
            ValueError: If ``categories`` contains duplicate labels.

        Example:
            >>> from vassi.columnar_store.dtype import DType
            >>> dtype = DType.categorical(["a", "b", "c", "d"])
            >>> dtype.categories
            ['a', 'b', 'c', 'd']
        """
        ...
    @override
    def __eq__(self, other: object) -> bool: ...

class FloatDType(DType):
    """Element type of a column of 64-bit floating point numbers.

    The values are stored as :class:`np.float64 <numpy.float64>`. Pass the class itself or an instance
    to :meth:`Schema.column <vassi.columnar_store.Schema.column>` and other methods that take an element type.
    ``repr(dtype)`` returns ``'DType.Float64'``.

    Example:
        >>> from vassi.columnar_store.dtype import DType, FloatDType
        >>> dtype = FloatDType()
        >>> dtype == DType.float64()
        True
        >>> repr(dtype)
        'DType.Float64'
    """

    def __init__(self) -> None: ...
    @override
    def __repr__(self) -> str: ...

class IntDType(DType):
    """Element type of a column of 64-bit signed integers.

    The values are stored as :class:`np.int64 <numpy.int64>`. Pass the class itself or an instance to
    :meth:`Schema.column <vassi.columnar_store.Schema.column>` and other methods that take an element type. ``repr(dtype)``
    returns ``'DType.Int64'``.

    Example:
        >>> from vassi.columnar_store.dtype import DType, IntDType
        >>> dtype = IntDType()
        >>> dtype == DType.int64()
        True
        >>> repr(dtype)
        'DType.Int64'
    """

    def __init__(self) -> None: ...
    @override
    def __repr__(self) -> str: ...

class CategoricalDType(DType):
    """Element type of a column with a fixed set of string labels.

    A column of this type stores the code of each label as :class:`np.uint8 <numpy.uint8>`. The code
    is the position of the label in :attr:`~vassi.columnar_store.dtype.CategoricalDType.categories`. The categories of an instance
    cannot be changed. Several columns can use the same instance.

    There can be at most 256 categories, the number of different :class:`np.uint8 <numpy.uint8>`
    values. Create an instance from a list of labels, or call
    :meth:`CategoricalDType.discover <vassi.columnar_store.dtype.CategoricalDType.discover>` to collect the labels from data. ``len(dtype)``
    returns the number of categories. ``repr(dtype)`` returns
    ``'CategoricalDType(["a", "b", "c", "d"])'`` for the instance in the
    example below.

    Example:
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> dtype = CategoricalDType(["a", "b", "c", "d"])
        >>> dtype.encode("c")
        2
        >>> dtype.decode(0)
        'a'
        >>> len(dtype)
        4
    """

    def __init__(self, categories: list[str]) -> None:
        """Create a categorical dtype from an ordered list of labels.

        Args:
            categories: Category labels, at most 256 and without duplicates.
                The position of a label is its code. The first label has code
                0, the second code 1, and so on.

        Raises:
            ValueError: If ``categories`` contains more than 256 entries.
            ValueError: If ``categories`` contains duplicate labels.
        """
        ...
    @staticmethod
    def discover(labels: list[str]) -> CategoricalDType:
        """Build a categorical dtype from the labels that occur in the data.

        The labels are sorted as with :func:`sorted`, uppercase letters before
        lowercase ones. The position in this order is the code of a label.

        Args:
            labels: List of label values. A label can occur several times.

        Returns:
            A new :class:`~vassi.columnar_store.dtype.CategoricalDType` with each label once in its :attr:`~vassi.columnar_store.dtype.CategoricalDType.categories`.

        Raises:
            ValueError: If ``labels`` contains more than 256 different labels.

        Example:
            >>> from vassi.columnar_store.dtype import CategoricalDType
            >>> dtype = CategoricalDType.discover(
            ...     ["c", "a", "c", "d", "b"]
            ... )
            >>> dtype.categories
            ['a', 'b', 'c', 'd']
        """
        ...
    @property
    def categories(self) -> list[str]:
        """Category labels in the order of their codes."""
        ...
    def encode(self, label: str) -> int:
        """Encode a single label to its integer code.

        Args:
            label: One of the labels in :attr:`~vassi.columnar_store.dtype.CategoricalDType.categories`.

        Returns:
            The position of ``label`` in :attr:`~vassi.columnar_store.dtype.CategoricalDType.categories`, counted from zero.

        Raises:
            ValueError: If ``label`` is not one of the categories.

        Example:
            >>> from vassi.columnar_store.dtype import CategoricalDType
            >>> dtype = CategoricalDType(["a", "b", "c", "d"])
            >>> dtype.encode("c")
            2
        """
        ...
    def decode(self, code: int) -> str:
        """Decode a single integer code to its label.

        Args:
            code: Position of the label in :attr:`~vassi.columnar_store.dtype.CategoricalDType.categories`, from 0 to
                ``len(dtype) - 1``.

        Returns:
            The label at position ``code`` in :attr:`~vassi.columnar_store.dtype.CategoricalDType.categories`.

        Raises:
            ValueError: If ``code`` is negative, or greater than or equal to
                the number of categories.

        Example:
            >>> from vassi.columnar_store.dtype import CategoricalDType
            >>> dtype = CategoricalDType(["a", "b", "c", "d"])
            >>> dtype.decode(2)
            'c'
            >>> dtype.categories[2] == dtype.decode(2)
            True
        """
        ...
    def encode_array(
        self,
        labels: NDArray[np.str_] | NDArray[np.object_],
    ) -> NDArray[np.uint8]:
        """Encode an array of labels to :class:`np.uint8 <numpy.uint8>` codes.

        Args:
            labels: 1-D numpy array of labels. It can be a string array
                (``np.str_``) or an object array of Python :class:`str`.

        Returns:
            A 1-D :class:`np.uint8 <numpy.uint8>` array with the code of each label.

        Raises:
            ValueError: If a label is not one of the categories.
            TypeError: If ``labels`` is not a 1-D array of strings, for example
                a list.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store.dtype import CategoricalDType
            >>> dtype = CategoricalDType(["a", "b", "c", "d"])
            >>> codes = dtype.encode_array(np.array(["c", "a", "d"]))
            >>> codes.tolist()
            [2, 0, 3]
        """
        ...
    def decode_array(self, codes: NDArray[np.uint8]) -> NDArray[np.str_]:
        """Decode a :class:`np.uint8 <numpy.uint8>` array of codes to labels.

        Args:
            codes: Array of :class:`np.uint8 <numpy.uint8>` codes, each from 0 to ``len(dtype) - 1``.

        Returns:
            A numpy string array with the label of each code, of the same shape
            as ``codes``.

        Raises:
            ValueError: If a code is greater than or equal to the number of
                categories.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store.dtype import CategoricalDType
            >>> dtype = CategoricalDType(["a", "b", "c", "d"])
            >>> labels = dtype.decode_array(np.array([2, 0, 3], dtype=np.uint8))
            >>> labels.tolist()
            ['c', 'a', 'd']
        """
        ...
    def __len__(self) -> int: ...
    @override
    def __repr__(self) -> str: ...
