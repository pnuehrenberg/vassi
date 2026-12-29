"""Compute :term:`features <Feature>` such as distances, speeds and angles
from tracked :term:`keypoints <Keypoint>`.

The input arrays are called sources. Each source has a name, for example
``"mouse"`` for the ``(timestamps, keypoints, x/y)`` coordinates of one animal, as
software for :term:`pose <Posture>` tracking produces them. An
:class:`~vassi.postural_features.InputData` contains all sources of a computation.

An expression describes how features, which are named values for every timestamp,
are computed from the sources. It does not contain data.
``Point("mouse", 7)`` stands for the seven points of the source ``"mouse"``.
Functions such as :func:`~vassi.postural_features.common.distance` and methods such as
:meth:`~vassi.postural_features.expressions.temporal.Vector.magnitude` take
expressions and return new ones.

The method ``.compile()`` translates an expression into native machine code. The
result is a :term:`kernel <Kernel>`, an object that computes the features from the
sources in an :class:`~vassi.postural_features.InputData`. Its method
:meth:`~vassi.postural_features.kernel.Kernel.compute` takes the
:class:`~vassi.postural_features.InputData` and returns the features as an array. A kernel
is compiled once and can then be used for the data of any number of animals.

The package has the following parts:

- :class:`~vassi.postural_features.InputData` contains the source arrays.
  :meth:`~vassi.postural_features.InputData.add` adds points or vectors, a
  ``(timestamps, features, 2)`` array. The second axis is the feature axis of
  the source. For the coordinates of an animal, it has one position for each
  keypoint. :meth:`~vassi.postural_features.InputData.add_scalar` adds scalars, single
  values such as a body length, as a ``(timestamps, features)`` array. The
  values of a static source are the same at every timestamp.
  :meth:`~vassi.postural_features.InputData.add_static` and
  :meth:`~vassi.postural_features.InputData.add_static_scalar` add such sources, and
  their arrays have the same shapes without the first axis.
- :class:`~vassi.postural_features.Layout` names the positions along the feature axis
  of a source, most often the keypoints of a tracked animal. One layout can be
  used for several sources, for example for two animals that are tracked with
  the same keypoints. It is built with chained
  :meth:`~vassi.postural_features.Layout.entry` calls, or from an ``IntEnum`` with
  :meth:`~vassi.postural_features.Layout.from_enum`.
- :func:`~vassi.postural_features.concatenate` joins several scalar expressions into
  one. Its :term:`cardinality`, the number of its features, is the sum of theirs.
  Expressions that are shifted in time can only be joined with each other.
- :func:`~vassi.postural_features.load_config` and
  :func:`~vassi.postural_features.load_config_str` read a
  :term:`config file <Config file>`, a description of features in Python syntax,
  from a file or a string. They return the compiled
  :class:`~vassi.postural_features.kernel.Kernel` or
  :class:`~vassi.postural_features.kernel.StaticKernel`.
- :func:`~vassi.postural_features.validate_config` and
  :func:`~vassi.postural_features.validate_config_str` read the same config, but stop
  before the machine code is generated. They return a
  :class:`~vassi.postural_features.ConfigInfo`, which describes the output of the
  config: the number of features and their names, whether the kernel is temporal
  or static, and which sources it needs.
- :doc:`expressions/index` describes the base classes of all expressions.
  :class:`~vassi.postural_features.expressions.temporal.Point` for positions,
  :class:`~vassi.postural_features.expressions.temporal.Vector` for displacements and
  :class:`~vassi.postural_features.expressions.temporal.Scalar` for single numbers are
  in :doc:`expressions/temporal`, and their static counterparts are in
  :doc:`expressions/static`.
- :doc:`common` has functions for features that are often needed, among them
  :func:`~vassi.postural_features.common.distance`,
  :func:`~vassi.postural_features.common.speed`,
  :func:`~vassi.postural_features.common.angle` and
  :func:`~vassi.postural_features.common.segment`. The functions for a change over
  time compute it in a centered :term:`window` of timestamps.
- :doc:`kernel` describes the classes
  :class:`~vassi.postural_features.kernel.Kernel` and
  :class:`~vassi.postural_features.kernel.StaticKernel`, which ``.compile()`` and
  :func:`~vassi.postural_features.load_config` return. An :term:`extractor` is a
  :class:`~vassi.postural_features.kernel.Kernel` together with the information about
  which columns of a dataset are its sources.
- :doc:`window` describes :class:`~vassi.postural_features.window.WindowAggregator` and
  :class:`~vassi.postural_features.window.WindowedKernel`, which summarize the output
  of a kernel over a sliding window.

To compose features, read :class:`~vassi.postural_features.Layout` first, then
:class:`~vassi.postural_features.expressions.temporal.Point` and the functions in
:doc:`common`. :class:`~vassi.postural_features.kernel.Kernel` shows how a kernel
computes the features from an :class:`~vassi.postural_features.InputData`. For
summaries over a sliding window, read
:class:`~vassi.postural_features.window.WindowedKernel`, which applies a
:class:`~vassi.postural_features.window.WindowAggregator` to the output of a kernel.
:func:`~vassi.postural_features.validate_config_str` shows the output of a config in
much less time than it takes to compile it.

A config file has the syntax of Python, but Python does not run it.
:func:`~vassi.postural_features.load_config` reads the text and builds the expressions
from it. Only these parts of the syntax are allowed:

- Comments, a docstring at the start of the file, and strings that stand alone
  after the imports.
- ``from ... import`` statements. The file needs at least one, and all of them
  come before the other statements. They can import
  :class:`~vassi.postural_features.Layout`, :func:`~vassi.postural_features.concatenate`, all
  functions of :mod:`~vassi.postural_features.common`, the classes
  :class:`~vassi.postural_features.expressions.temporal.Point`,
  :class:`~vassi.postural_features.expressions.temporal.Vector` and
  :class:`~vassi.postural_features.expressions.temporal.Scalar`, their static
  counterparts, and the ``cached_*`` functions in the modules of these classes.
  ``as`` and ``*`` are not allowed.
- Assignments of the form ``name = value``. A value is a number (positive or
  negative), a string, ``True``, ``False``, ``None``, a list, another variable, or
  the result of a call or a property.
- Calls of the imported functions and classes, and of the methods of
  expressions, segments and layouts. Exactly one of these calls is
  ``.compile()``. ``StaticScalar.constant([...])`` is allowed too. The methods
  :meth:`~vassi.postural_features.expressions.Expression.names` and
  :meth:`~vassi.postural_features.Layout.from_enum` are not available.
- Calls of the Python builtins :class:`float`, :class:`range` and
  :class:`slice`, which work as in Python. They do not have to be imported.
  :class:`float` converts a number or a string such as ``"2.5"``, and
  ``float("nan")`` is NaN. :class:`range` gives a list of integers.
  :class:`slice` selects a range of positions along the feature axis of a source,
  as in ``.select(slice(1, 4))``.

A variable cannot have a name that a config can import, or the name of one of the
three builtins. This is also the case if the file does not import the name. The
arguments ``cross`` and ``exclude_nan`` do not accept a variable. Write ``True`` or
``False`` directly in the call.

All other syntax raises :exc:`ValueError`. This includes augmented assignments
(``+=``), ``for`` and ``while`` loops, comprehensions, f-strings, ``def`` and
``class`` definitions, ``if`` blocks, arithmetic operators, tuples such as
``(3, 5)``, and indexing such as ``x[0]``. Expressions have methods such as
:meth:`~vassi.postural_features.expressions.temporal.Scalar.add` in place of the
operators. The feature functions replace the loops, because one call can compute
many features. ``cross=True`` combines all keypoints of one argument with all
keypoints of the other, ``.select([...])`` takes several keypoints, and
``windows=[...]`` several time scales.

None of the code in a config file is run when it is loaded. You can therefore
read, inspect and compile a file from a source that you do not trust. A config
file is also a valid Python module. If you trust the source, you can import the
file. Python then runs it, and the compiled kernel is an attribute of the module
if the file assigns it to a variable.
"""

import enum
from collections.abc import Sequence
from pathlib import Path
from typing import overload, override

import numpy as np
from numpy.typing import NDArray

from . import window as window
from .expressions.static import StaticScalar
from .expressions.temporal import Scalar, ShiftedScalar
from .kernel import Kernel, StaticKernel

class Layout:
    """Names of the positions along the feature axis of a source, in order.

    An expression can use the names to select entries of its source. Most often
    the entries are :term:`keypoints <Keypoint>`, the tracked body points of a
    subject. The layout then names the keypoint axis of a
    :term:`posture <Posture>` array, the ``(timestamps, keypoints, x/y)``
    coordinates of one subject. Every kind of source accepts a layout. For a
    :class:`~vassi.postural_features.expressions.temporal.Scalar` it can name, for
    example, the distances to several neighbors or the areas of several regions.

    An expression keeps its layout as long as each feature stands for one entry.
    These operations keep it:

    - :meth:`~vassi.postural_features.expressions.temporal.Point.select` without
      repeated entries
    - :meth:`~vassi.postural_features.expressions.temporal.Point.shift` by one offset,
      or by one offset per entry
    - :meth:`~vassi.postural_features.expressions.Expression.define`,
      :meth:`~vassi.postural_features.expressions.Expression.absolute`,
      :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`,
      :meth:`~vassi.postural_features.expressions.temporal.ShiftedScalar.divide_dt`,
      :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
      and ``cache``
    - arithmetic with a plain number

    The layout is lost when an operation combines features or repeats them, for
    example in :meth:`~vassi.postural_features.expressions.temporal.Point.to`, in
    arithmetic with a second expression, or in a shift over several offsets. It
    is also lost after
    :meth:`~vassi.postural_features.expressions.temporal.Vector.magnitude`, after
    :meth:`~vassi.postural_features.expressions.temporal.Point.flatten` of a point or
    a vector, and after every function of :mod:`~vassi.postural_features.common`.
    ``select()`` then accepts positions only, and a name raises
    :exc:`ValueError`.

    One layout can be used for several sources, for example for two animals that
    are tracked with the same keypoints. Build it one entry at a time with
    chained :meth:`~vassi.postural_features.Layout.entry` calls, or with
    :meth:`~vassi.postural_features.Layout.from_enum` from an ``IntEnum`` whose values
    are consecutive integers from ``0``.

    ``print(layout)`` shows ``Layout()`` for an empty layout and
    ``Layout(name1, name2, ...)`` otherwise. ``len(layout)`` equals
    :attr:`~vassi.postural_features.Layout.cardinality`.

    Example:
        >>> from vassi.postural_features import Layout
        >>> body = Layout().entry("nose").entry("left_ear").entry("right_ear")
        >>> body.cardinality
        3
        >>> body.entry_names
        ['nose', 'left_ear', 'right_ear']
        >>> body.get("nose")
        0
    """

    def __init__(self) -> None: ...
    def entry(self, name: str) -> Layout:
        """Return a new :class:`~vassi.postural_features.Layout` with one more entry at the end.

        The index of an entry is its position in this order. The first entry has
        the index ``0``, the second ``1``, and so on. The original layout does
        not change, and several layouts can start from the same one.

        Args:
            name: Name of the new entry. A layout can contain each name once.

        Returns:
            A new :class:`~vassi.postural_features.Layout` with all existing entries
            and ``name``.

        Raises:
            ValueError: If the layout already has an entry ``name``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> body = Layout().entry("nose").entry("left_ear").entry("right_ear")
            >>> body.entry_names
            ['nose', 'left_ear', 'right_ear']
        """
        ...
    def get(self, name: str) -> int:
        """Return the index of an entry.

        Args:
            name: Name of an entry, as given to
                :meth:`~vassi.postural_features.Layout.entry` or taken from the enum
                by :meth:`~vassi.postural_features.Layout.from_enum`.

        Returns:
            The index of the entry, ``0`` for the first one, ``1`` for the
            second, and so on.

        Raises:
            ValueError: If the layout does not have an entry ``name``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> body = Layout().entry("nose").entry("left_ear")
            >>> body.get("nose")
            0
            >>> body.get("left_ear")
            1
        """
        ...
    @property
    def cardinality(self) -> int:
        """Number of entries in this layout."""
        ...
    @property
    def entry_names(self) -> list[str]:
        """Names of the entries, in the order of their indices."""
        ...
    @staticmethod
    def from_enum(enum_class: type[enum.IntEnum]) -> Layout:
        """Build a :class:`~vassi.postural_features.Layout` from an ``IntEnum`` whose values are the indices of the entries.

        Each member becomes an entry with the name of the member, and its value
        is the index. The order in which the enum lists its members does not
        matter. The values must be consecutive integers from ``0``. A second name
        for a value that already has one is an alias in Python, and it does not
        become an entry.

        Args:
            enum_class: An ``IntEnum`` class whose members name the entries.

        Returns:
            A :class:`~vassi.postural_features.Layout` with one entry per enum member,
            in the order of the values.

        Raises:
            ValueError: If the enum does not have members, or if its values are
                not consecutive integers from ``0``.
            TypeError: If ``enum_class`` is not iterable, or if its members do
                not have a ``name`` and an integer ``value``.

        Example:
            >>> import enum
            >>> from vassi.postural_features import Layout
            >>> class FlyKeypoints(enum.IntEnum):
            ...     HEAD = 0
            ...     THORAX = 1
            ...     ABDOMEN = 2
            >>> layout = Layout.from_enum(FlyKeypoints)
            >>> layout.entry_names
            ['HEAD', 'THORAX', 'ABDOMEN']
        """
        ...
    @override
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...

class InputData:
    """Container for the source arrays from which a kernel computes features.

    A :term:`kernel <Kernel>`, the compiled form of an expression, comes from
    ``expression.compile()`` or from :func:`~vassi.postural_features.load_config`. It
    finds its sources in the container by their names. A temporal source has
    values for every :term:`timestamp <Timestamp>`, one time index of the series,
    and all temporal sources in a container must have the same number of
    timestamps. The values of a static source are the same at every timestamp. A
    container can have sources of both kinds, for example the posture of an
    animal and the corners of its arena.

    There is one method for each shape of a source:

    - :meth:`~vassi.postural_features.InputData.add` for temporal points or vectors,
      a ``(timestamps, features, 2)`` array
    - :meth:`~vassi.postural_features.InputData.add_scalar` for temporal scalars, a
      ``(timestamps, features)`` array
    - :meth:`~vassi.postural_features.InputData.add_static` for static points or
      vectors, a ``(features, 2)`` array
    - :meth:`~vassi.postural_features.InputData.add_static_scalar` for static scalars,
      a ``(features,)`` array

    Scalars are quantities with one value, such as a body length or a confidence
    score. A ``(timestamps, features, 1)`` array raises :exc:`ValueError` in all
    of these methods.

    The axis of length ``features`` is the feature axis of the source. A source
    of points or vectors has an x/y pair at each position along it, and a source
    of scalars has a single value. The length of this axis is the
    :term:`cardinality <Cardinality>` of the source, the number of features that
    an expression for it declares. A :class:`~vassi.postural_features.Layout` can name
    the positions. In a :term:`posture <Posture>` array they are the tracked
    :term:`keypoints <Keypoint>` of one subject.

    All of these methods return a new :class:`~vassi.postural_features.InputData` and
    do not change the original. Several containers can therefore start from the
    same one, for example for several kernels.

    The order of the lists :attr:`~vassi.postural_features.InputData.source_names` and
    :attr:`~vassi.postural_features.InputData.static_source_names` is not fixed. Sort
    them if you need a fixed order.

    ``print(inputs)`` shows ``InputData(sources={name:[shape], ...})``, which
    lists each temporal source with the shape of its array. ``len(inputs)`` is the
    number of all sources, temporal and static.

    Warning:
        The arrays are not copied, and the kernel reads them when it runs.
        Adding an array makes it read-only, and it stays read-only after the
        container is deleted. Another array on the same memory, such as an
        existing view, stays writable, and a change made through it changes the
        computed features. Pass ``data.copy()`` to keep the original independent
        of the container.

    Example:
        >>> import numpy as np
        >>> from vassi.postural_features import InputData
        >>> rng = np.random.default_rng(0)
        >>> pose = rng.standard_normal((100, 3, 2))
        >>> arena = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        >>> inputs = InputData().add("pose", pose).add_static("arena", arena)
        >>> inputs.t_len
        100
        >>> inputs.source_names
        ['pose']
    """

    def __init__(self) -> None: ...
    def add(self, name: str, data: NDArray[np.float64]) -> InputData:
        """Add a named temporal source and return a new :class:`~vassi.postural_features.InputData`.

        The array is not copied. This call makes ``data`` read-only, and the
        kernel reads it when it runs. Pass a copy to keep the original writable.
        Each name can be used once in a container, either for a temporal or for a
        static source. The expression for this source is a
        :class:`~vassi.postural_features.expressions.temporal.Point` or a
        :class:`~vassi.postural_features.expressions.temporal.Vector`.

        Args:
            name: Name by which the kernel finds this source. It must be unique
                among all temporal and static sources in this container.
            data: ``(timestamps, features, 2)`` :class:`np.float64 <numpy.float64>`
                array. The axes are the timestamps, the features of the source,
                and the x/y coordinates. All temporal sources in a container
                must have the same number of timestamps.

        Returns:
            A new :class:`~vassi.postural_features.InputData` with the added source.
            The original does not change.

        Raises:
            ValueError: If the container already has a temporal or static source
                with this name.
            ValueError: If ``data`` is not a ``(timestamps, features, 2)`` array. The
                message contains the expected and the actual shape.
            ValueError: If the number of timestamps differs from that of the
                temporal sources already in this container.
            ValueError: If ``data`` has a negative stride, as ``data[::-1]``
                does.
            ValueError: If the elements of ``data`` are not aligned in memory,
                as in a field of a record array. Pass a copy.
            TypeError: If ``data`` is not a :class:`np.float64 <numpy.float64>`
                array.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> pose = np.zeros((10, 3, 2))
            >>> inputs = InputData().add("pose", pose)
            >>> inputs.source_names
            ['pose']
        """
        ...
    def add_scalar(self, name: str, data: NDArray[np.float64]) -> InputData:
        """Add a named temporal scalar source and return a new :class:`~vassi.postural_features.InputData`.

        The source has one value per feature and timestamp, for a quantity that
        is not a pair of coordinates. The array is not copied and becomes
        read-only. Its name must differ from those of all other sources, as
        :meth:`~vassi.postural_features.InputData.add` describes. The expression for
        this source is a :class:`~vassi.postural_features.expressions.temporal.Scalar`.

        Args:
            name: Name by which the kernel finds this source. It must be unique
                among all temporal and static sources in this container.
            data: ``(timestamps, features)`` :class:`np.float64 <numpy.float64>`
                array. All temporal sources in a container must have the same
                number of timestamps.

        Returns:
            A new :class:`~vassi.postural_features.InputData` with the added source.
            The original does not change.

        Raises:
            ValueError: If the container already has a temporal or static source
                with this name.
            ValueError: If ``data`` is not a ``(timestamps, features)`` array. The
                message contains the expected and the actual shape.
            ValueError: If the number of timestamps differs from that of the
                temporal sources already in this container.
            ValueError: If ``data`` has a negative stride, as ``data[::-1]``
                does.
            ValueError: If the elements of ``data`` are not aligned in memory,
                as in a field of a record array. Pass a copy.
            TypeError: If ``data`` is not a :class:`np.float64 <numpy.float64>`
                array.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> body_length = np.zeros((10, 3))
            >>> inputs = InputData().add_scalar("body_length", body_length)
            >>> inputs.source_shape("body_length")
            (10, 3)
        """
        ...
    def add_static(self, name: str, data: NDArray[np.float64]) -> InputData:
        """Add a named static source and return a new :class:`~vassi.postural_features.InputData`.

        A static source contains points or vectors that are the same at every
        timestamp, for example landmarks of the arena or calibration points of
        one individual. The array is not copied and becomes read-only. Its name
        must differ from those of all other sources, as
        :meth:`~vassi.postural_features.InputData.add` describes. The expression for
        this source is a
        :class:`~vassi.postural_features.expressions.static.StaticPoint` or a
        :class:`~vassi.postural_features.expressions.static.StaticVector`.

        Args:
            name: Name by which the kernel finds this source. It must be unique
                among all temporal and static sources in this container.
            data: ``(features, 2)`` :class:`np.float64 <numpy.float64>` array. The
                axes are the features of the source and the x/y coordinates.

        Returns:
            A new :class:`~vassi.postural_features.InputData` with the added source.
            The original does not change.

        Raises:
            ValueError: If the container already has a temporal or static source
                with this name.
            ValueError: If ``data`` is not a ``(features, 2)`` array. The
                message contains the expected and the actual shape.
            ValueError: If ``data`` has a negative stride, as ``data[::-1]``
                does.
            ValueError: If the elements of ``data`` are not aligned in memory,
                as in a field of a record array. Pass a copy.
            TypeError: If ``data`` is not a :class:`np.float64 <numpy.float64>`
                array.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> arena = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
            >>> inputs = InputData().add_static("arena", arena)
            >>> inputs.static_source_names
            ['arena']
        """
        ...
    def add_static_scalar(self, name: str, data: NDArray[np.float64]) -> InputData:
        """Add a named static scalar source and return a new :class:`~vassi.postural_features.InputData`.

        The source has one value per feature. The value is the same at every
        timestamp, for example an assumed body size. The array is not copied and
        becomes read-only. Its name must differ from those of all other sources,
        as :meth:`~vassi.postural_features.InputData.add` describes. The expression for
        this source is a
        :class:`~vassi.postural_features.expressions.static.StaticScalar`.

        Args:
            name: Name by which the kernel finds this source. It must be unique
                among all temporal and static sources in this container.
            data: ``(features,)`` :class:`np.float64 <numpy.float64>` array.

        Returns:
            A new :class:`~vassi.postural_features.InputData` with the added source.
            The original does not change.

        Raises:
            ValueError: If the container already has a temporal or static source
                with this name.
            ValueError: If ``data`` is not a ``(features,)`` array. The
                message contains the expected and the actual shape.
            ValueError: If ``data`` has a negative stride, as ``data[::-1]``
                does.
            ValueError: If the elements of ``data`` are not aligned in memory,
                as in a field of a record array. Pass a copy.
            TypeError: If ``data`` is not a :class:`np.float64 <numpy.float64>`
                array.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> inputs = InputData().add_static_scalar("size_prior", np.zeros(3))
            >>> inputs.static_source_shape("size_prior")
            (3,)
        """
        ...
    @property
    def t_len(self) -> int:
        """Number of timestamps of the temporal sources, or ``0`` if there are none."""
        ...
    @property
    def source_names(self) -> list[str]:
        """Names of the temporal sources, in no fixed order."""
        ...
    @property
    def static_source_names(self) -> list[str]:
        """Names of the static sources, in no fixed order."""
        ...
    def has_source(self, name: str) -> bool:
        """Return ``True`` if there is a temporal source with this name.

        Static sources are not included. Use
        :meth:`~vassi.postural_features.InputData.has_static_source` for them.

        Args:
            name: Name of the source.

        Returns:
            Whether the container has a temporal source ``name``.
        """
        ...
    def has_static_source(self, name: str) -> bool:
        """Return ``True`` if there is a static source with this name.

        Temporal sources are not included. Use
        :meth:`~vassi.postural_features.InputData.has_source` for them.

        Args:
            name: Name of the source.

        Returns:
            Whether the container has a static source ``name``.
        """
        ...
    def source_shape(self, name: str) -> tuple[int, int] | tuple[int, int, int] | None:
        """Return the shape of a temporal source, or ``None``.

        This is the shape of the array that was added.

        Args:
            name: Name of the source.

        Returns:
            ``(timestamps, features, 2)`` for a source of points or vectors,
            ``(timestamps, features)`` for a source of scalars, or ``None`` if
            the container does not have a temporal source ``name``.
        """
        ...
    def static_source_shape(self, name: str) -> tuple[int] | tuple[int, int] | None:
        """Return the shape of a static source, or ``None``.

        This is the shape of the array that was added.

        Args:
            name: Name of the source.

        Returns:
            ``(features, 2)`` for a source of points or vectors, ``(features,)``
            for a source of scalars, or ``None`` if the container does not have
            a static source ``name``.
        """
        ...
    def __len__(self) -> int: ...

# A type checker uses the first overload that matches, and the most specific one
# comes first. Overloads 2 and 3 overlap, because Python cannot express the type
# "a sequence with at least one Scalar".
@overload
def concatenate(items: Sequence[ShiftedScalar]) -> ShiftedScalar: ...
@overload
def concatenate(  # pyright: ignore[reportOverlappingOverload]
    items: Sequence[StaticScalar | float],
) -> StaticScalar: ...
@overload
def concatenate(items: Sequence[Scalar | StaticScalar | float]) -> Scalar:
    """Join several scalar expressions into one.

    The result has the :term:`features <Feature>`, the named output values, of all
    items in the given order. Its :term:`cardinality`, the number of features, is
    the sum of the cardinalities of the items. A plain :class:`float` counts as a
    static constant with one feature.

    The type of the result depends on the items:

    - a :class:`~vassi.postural_features.expressions.static.StaticScalar` if all items
      are static scalars or numbers
    - a :class:`~vassi.postural_features.expressions.temporal.Scalar` if at least one
      item is a temporal scalar
    - a :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` if all
      items are shifted scalars

    A shifted scalar can only be joined with other shifted scalars. Call
    :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift` on it
    to join it with the rest.

    Args:
        items: Non-empty sequence of
            :class:`~vassi.postural_features.expressions.temporal.Scalar`,
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`,
            :class:`~vassi.postural_features.expressions.static.StaticScalar`, or
            plain :class:`float` values.

    Returns:
        One scalar expression with the features of all items. Its type depends on
        the items, as described above.

    Raises:
        ValueError: If ``items`` is empty.
        TypeError: If an item is not a scalar or a number, or if a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` is
            mixed with an item that is not shifted.

    Example:
        >>> from vassi.postural_features import Layout, concatenate
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> mouse = Layout().entry("nose").entry("neck").entry("tail_base")
        >>> pose = Point("pose", mouse)
        >>> # cross=False pairs each selected point with the one at the matching index,
        >>> # so each magnitude is a single distance (cardinality 1).
        >>> a = pose.select(["nose"]).to(pose.select(["neck"]), cross=False).magnitude()
        >>> b = pose.select(["neck"]).to(pose.select(["tail_base"]), cross=False).magnitude()
        >>> concatenate([a, b]).cardinality
        2
    """
    ...

class ConfigInfo:
    """Description of the kernel of a config file, made without compiling it.

    :func:`~vassi.postural_features.validate_config` and
    :func:`~vassi.postural_features.validate_config_str` return this description. It
    contains the same information as the :term:`kernel <Kernel>`, the compiled
    form of the config:
    :attr:`~vassi.postural_features.ConfigInfo.num_features`,
    :attr:`~vassi.postural_features.ConfigInfo.dimensionality`,
    :attr:`~vassi.postural_features.ConfigInfo.names`,
    :attr:`~vassi.postural_features.ConfigInfo.required_sources` and
    :attr:`~vassi.postural_features.ConfigInfo.required_static_sources`.
    :attr:`~vassi.postural_features.ConfigInfo.is_static` is ``True`` for a
    :term:`static kernel <Static kernel>`, a kernel for input without a time
    axis. Use the description to check a config where the kernel is not needed,
    for example in an automated test or in an editor.

    The counts :attr:`~vassi.postural_features.ConfigInfo.num_instructions`,
    :attr:`~vassi.postural_features.ConfigInfo.num_loads`,
    :attr:`~vassi.postural_features.ConfigInfo.num_cache_loads` and
    :attr:`~vassi.postural_features.ConfigInfo.num_selects` show how much work it is to
    compile the config. Look at them before you compile a large config.

    ``print(info)`` shows ``ConfigInfo(num_features=N, dimensionality=D,
    is_static=B, required_sources=[...], required_static_sources=[...],
    num_instructions=N, num_loads=N, num_cache_loads=N, num_selects=N)``.

    Example:
        >>> from vassi.postural_features import validate_config_str
        >>> source = '''
        ... from vassi.postural_features.expressions.static import StaticPoint
        ... from vassi.postural_features.common import distance
        ... pts = StaticPoint("pts", 3)
        ... distance(pts.select([0]), pts.select([1]), cross=False).compile()
        ... '''
        >>> info = validate_config_str(source)
        >>> info.is_static
        True
        >>> info.required_static_sources
        ['pts']
    """

    @property
    def num_features(self) -> int:
        """Number of output features."""
        ...
    @property
    def dimensionality(self) -> int:
        """Number of values per feature, ``1`` for scalars and ``2`` for points and vectors."""
        ...
    @property
    def required_sources(self) -> list[str]:
        """Names of the temporal sources that the kernel reads, in sorted order."""
        ...
    @property
    def required_static_sources(self) -> list[str]:
        """Names of the static sources that the kernel reads, in sorted order."""
        ...
    @property
    def is_static(self) -> bool:
        """``True`` if the config compiles to a :class:`~vassi.postural_features.kernel.StaticKernel`."""
        ...
    @property
    def names(self) -> list[str]:
        """Names of the output features, in the order of the output."""
        ...
    @property
    def num_instructions(self) -> int:
        """Number of instructions in the compiled config.

        Compiling takes longer the more instructions there are. A part that is
        assigned to a variable and used several times is usually counted once. An
        expression that is written out twice is counted twice.
        """
        ...
    @property
    def num_loads(self) -> int:
        """Number of times the compiled config reads a temporal or static source.

        Every read counts, also several reads of one source. Two different
        selections from the same source are two reads. As in
        :attr:`~vassi.postural_features.ConfigInfo.num_instructions`, the reads in a
        part that is used several times are usually counted once.
        """
        ...
    @property
    def num_cache_loads(self) -> int:
        """Number of times the compiled config reads a cached intermediate result.

        Some caches are declared in the config with ``.cache()``. Compiling adds
        others for parts that are used several times. The count includes both, and
        it can be above zero for a config without ``.cache()``.
        """
        ...
    @property
    def num_selects(self) -> int:
        """Number of selections between values in the compiled config.

        Concatenating expressions, flattening points or vectors, and taking the
        absolute value of some of the features add such selections.
        """
        ...

def load_config(path: Path | str) -> Kernel | StaticKernel:
    """Read a config file and compile it to a kernel.

    A :term:`config file <Config file>` describes in Python syntax how
    :term:`features <Feature>` (named values, usually one for every timestamp)
    are computed from the input arrays. It must contain exactly one
    ``.compile()`` call. The resulting :term:`kernel <Kernel>`, which computes the
    features from the arrays, is returned.

    Args:
        path: Path of the config file.

    Returns:
        A :class:`~vassi.postural_features.kernel.StaticKernel` if the config contains
        only static expressions, otherwise a
        :class:`~vassi.postural_features.kernel.Kernel`.

    Raises:
        ValueError: If the file cannot be read, has a syntax error, uses an
            unknown function or method, or cannot be compiled.
        ValueError: If the config does not contain exactly one ``.compile()``
            call.

    Example:
        >>> from pathlib import Path
        >>> from vassi.postural_features import load_config
        >>> source = '''
        ... from vassi.postural_features import Layout
        ... from vassi.postural_features.expressions.temporal import Point
        ... pose = Point("pose", Layout().entry("nose").entry("neck"))
        ... pose.select(["nose"]).to(pose.select(["neck"]), cross=False).magnitude().compile()
        ... '''
        >>> path = Path("features.py")
        >>> _ = path.write_text(source)
        >>> load_config(path).num_features
        1

    Warning:
        A config file is not run as Python, and only a part of the Python syntax
        is allowed. The overview of :mod:`~vassi.postural_features` lists this part. It
        also describes how one call computes features for several keypoints and
        time scales, in place of a loop.
    """
    ...

def load_config_str(source: str, *, name: str = "<config>") -> Kernel | StaticKernel:
    """Compile the text of a config file to a kernel.

    This function works like :func:`~vassi.postural_features.load_config`, but takes the
    text of the :term:`config file <Config file>`, a description of features in
    Python syntax, in place of its path. Use it in tests, for a short config in a
    notebook, or for a config that your code puts together.

    Args:
        source: Text of the config, with exactly one ``.compile()`` call.
        name: Name of the config in error messages. Defaults to
            ``"<config>"``.

    Returns:
        A :class:`~vassi.postural_features.kernel.StaticKernel` if the config contains
        only static expressions, otherwise a
        :class:`~vassi.postural_features.kernel.Kernel`.

    Raises:
        ValueError: If the text has a syntax error, uses an unknown function or
            method, or cannot be compiled.
        ValueError: If the config does not contain exactly one ``.compile()``
            call.

    Example:
        >>> from vassi.postural_features import load_config_str
        >>> source = '''
        ... from vassi.postural_features import Layout
        ... from vassi.postural_features.expressions.temporal import Point
        ... mouse = Layout().entry("nose").entry("neck")
        ... pose = Point("pose", mouse)
        ... pose.select(["nose"]).to(pose.select(["neck"]), cross=False).magnitude().compile()
        ... '''
        >>> kernel = load_config_str(source)
        >>> kernel.num_features
        1

    Warning:
        A config file is not run as Python, and only a part of the Python syntax
        is allowed. The overview of :mod:`~vassi.postural_features` lists this part. It
        also describes how one call computes features for several keypoints and
        time scales, in place of a loop.
    """
    ...

def validate_config(path: Path | str) -> ConfigInfo:
    """Read a config file and describe its kernel without compiling it.

    A :term:`config file <Config file>` is a description of features in Python
    syntax. This function reads it in the same way as
    :func:`~vassi.postural_features.load_config` and stops before the machine code is
    generated. The returned :class:`~vassi.postural_features.ConfigInfo` describes the
    :term:`kernel <Kernel>`, the compiled form of the config: the number of output
    features and their names, the names of the sources, whether the kernel is
    temporal or static, and how much work it is to compile. Use it where the
    kernel is not needed, for example in an automated test or in an editor.

    The instructions are built and counted, and
    :attr:`~vassi.postural_features.ConfigInfo.num_instructions` and the other counts
    are exact. This takes time for a config with very many instructions, but far
    less than compiling it.

    This function does not find every error. For example, it accepts a source that
    is declared twice with different cardinalities (numbers of features) or
    different dimensionalities (once as a scalar and once as a point), or once as
    temporal and once as static. Such a config raises :exc:`ValueError` in
    :func:`~vassi.postural_features.load_config`.

    Args:
        path: Path of the config file.

    Returns:
        A :class:`~vassi.postural_features.ConfigInfo` that describes the kernel.

    Raises:
        ValueError: If the file cannot be read, has a syntax error, uses an
            unknown function or method, or describes an expression that cannot be
            compiled, for example because two caches have the same name, a cache
            is used but not defined, or caches depend on each other in a circle.
        ValueError: If the config does not contain exactly one ``.compile()``
            call.

    Example:
        >>> from pathlib import Path
        >>> from vassi.postural_features import validate_config
        >>> source = '''
        ... from vassi.postural_features import Layout
        ... from vassi.postural_features.expressions.temporal import Point
        ... pose = Point("pose", Layout().entry("nose").entry("neck"))
        ... pose.select(["nose"]).to(pose.select(["neck"]), cross=False).magnitude().compile()
        ... '''
        >>> path = Path("features.py")
        >>> _ = path.write_text(source)
        >>> info = validate_config(path)
        >>> info.num_features, info.required_sources
        (1, ['pose'])

    Warning:
        A config file is not run as Python, and only a part of the Python syntax
        is allowed. The overview of :mod:`~vassi.postural_features` lists this part. It
        also describes how one call computes features for several keypoints and
        time scales, in place of a loop.
    """
    ...

def validate_config_str(source: str, *, name: str = "<config>") -> ConfigInfo:
    """Read the text of a config file and describe its kernel without compiling it.

    This function works like :func:`~vassi.postural_features.validate_config`, but takes
    the text of the :term:`config file <Config file>`, a description of features
    in Python syntax, in place of its path. The returned
    :class:`~vassi.postural_features.ConfigInfo` also shows how much work it is to
    compile the config. Use it where the :term:`kernel <Kernel>`, the compiled
    form of the config, is not needed, for example in an automated test or in an
    editor.

    Args:
        source: Text of the config, with exactly one ``.compile()`` call.
        name: Name of the config in error messages. Defaults to
            ``"<config>"``.

    Returns:
        A :class:`~vassi.postural_features.ConfigInfo` that describes the kernel.

    Raises:
        ValueError: If the text has a syntax error, uses an unknown function or
            method, or describes an expression that cannot be compiled, for
            example because two caches have the same name, a cache is used but not
            defined, or caches depend on each other in a circle.
        ValueError: If the config does not contain exactly one ``.compile()``
            call.

    Example:
        >>> from vassi.postural_features import validate_config_str
        >>> source = '''
        ... from vassi.postural_features import Layout
        ... from vassi.postural_features.expressions.temporal import Point
        ... mouse = Layout().entry("nose").entry("neck")
        ... pose = Point("pose", mouse)
        ... features = pose.select(["nose"]).to(
        ...     pose.select(["neck"]), cross=False
        ... ).magnitude().compile()
        ... '''
        >>> info = validate_config_str(source, name="<docs>")
        >>> info.is_static
        False
        >>> info.required_sources
        ['pose']

    Warning:
        A config file is not run as Python, and only a part of the Python syntax
        is allowed. The overview of :mod:`~vassi.postural_features` lists this part. It
        also describes how one call computes features for several keypoints and
        time scales, in place of a loop.
    """
    ...
