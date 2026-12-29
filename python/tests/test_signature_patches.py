"""Test how the signatures and docstrings of the stubs are applied."""

import functools
import gc
import inspect
import math
import traceback
import types
import typing
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import TracebackType
from typing import Self, override

import pytest

from vassi import _signature_patches
from vassi._signature_patches import (
    NAMESPACE,
    apply_docstrings,
    sig,
    wrap,
    wrap_function,
)


def _register_symbols(**classes: type) -> None:
    """Publish classes under the names sig() resolves annotations against.

    Stands in for apply_patches(), which sets the same global from the native
    extension module.
    """
    _signature_patches.symbols = dict(classes)


def _setup_mock_symbols() -> dict[str, type]:
    """Set up mock symbols for testing and initialize symbols global."""

    class Foo:
        pass

    class Bar:
        pass

    class Baz:
        pass

    _register_symbols(
        Foo=Foo,
        DerivedFoo=Foo,
        Bar=Bar,
        DerivedBar=Bar,
        Baz=Baz,
    )

    return {"Foo": Foo, "Bar": Bar, "Baz": Baz}


def test_sig_called_before_init() -> None:
    """Test sig() raises an error without the compiled classes."""
    _signature_patches.symbols = None

    with pytest.raises(RuntimeError, match="outside of apply_patches"):
        _ = sig(ret="None")


def test_sig_function_basic() -> None:
    """Test sig helper can be imported and called with basic parameters."""
    _ = _setup_mock_symbols()

    # Test signature creation with one parameter - no class arguments needed!
    result = sig(("param", "int", "positional"), ret="str")

    assert result is not None
    assert isinstance(result, inspect.Signature)
    assert len(result.parameters) == 1
    assert "param" in result.parameters
    # annotation and return_annotation are typed as Any in stdlib
    assert result.parameters["param"].annotation is int
    assert result.return_annotation is str


def test_sig_function_with_defaults() -> None:
    """Test sig with default values."""
    _ = _setup_mock_symbols()

    result = sig(
        ("x", "int", "positional"),
        ("y", "int", 42, "positional"),
        ret="None",
    )

    assert len(result.parameters) == 2
    # default is typed as Any in stdlib
    assert result.parameters["x"].default is inspect.Parameter.empty
    assert result.parameters["y"].default == 42


def test_sig_function_keyword_only() -> None:
    """Test sig with keyword-only parameters."""
    _ = _setup_mock_symbols()

    result = sig(
        ("x", "int", "positional"),
        ("mode", "str", "'test'", "keyword_only"),
        ret="None",
    )

    assert len(result.parameters) == 2
    assert result.parameters["x"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert result.parameters["mode"].kind == inspect.Parameter.KEYWORD_ONLY
    # default is typed as Any in stdlib
    assert result.parameters["mode"].default == "'test'"


def test_sig_dict_annotation() -> None:
    """Test sig resolves dict[str, str] annotation."""
    _ = _setup_mock_symbols()

    result = sig(("metadata", "dict[str, str]", "positional"), ret="None")

    assert result is not None
    assert len(result.parameters) == 1
    assert result.parameters["metadata"].annotation == dict[str, str]


def test_sig_dict_mixed_types() -> None:
    """Test sig resolves dict with different key/value types."""
    _ = _setup_mock_symbols()

    result = sig(("mapping", "dict[str, int]", "positional"), ret="dict[int, str]")

    assert result is not None
    assert result.parameters["mapping"].annotation == dict[str, int]
    assert result.return_annotation == dict[int, str]


def test_sig_list_annotation() -> None:
    """Test sig resolves list[int] annotation."""
    _ = _setup_mock_symbols()

    result = sig(("items", "list[int]", "positional"), ret="list[str]")

    assert result is not None
    assert result.parameters["items"].annotation == list[int]
    assert result.return_annotation == list[str]


def test_wrap_instance_method() -> None:
    """Test wrap patches instance methods correctly."""
    _ = _setup_mock_symbols()

    class TestClass:
        def test_method(self, x: int) -> int:
            return x * 2

    # Create a signature - clean API!
    result = sig(("x", "int", "positional"), ret="int")

    # Wrap the method
    wrap(TestClass, "test_method", result)

    # Verify the method still works
    obj = TestClass()
    assert obj.test_method(5) == 10

    # A call binds ``self``, so the signature starts with it.
    assert hasattr(TestClass.test_method, "__signature__")
    attached_sig = inspect.signature(TestClass.test_method)
    params = list(attached_sig.parameters.keys())
    assert params == ["self", "x"], f"Expected ['self', 'x'], got {params}"

    # Verify bound method signature has self stripped (the whole point of prepending it)
    bound_sig = inspect.signature(obj.test_method)
    bound_params = list(bound_sig.parameters.keys())
    assert bound_params == ["x"], (
        f"Bound method should not have 'self', got {bound_params}"
    )


class _NativeGetter:
    """A descriptor of the shape PyO3 installs for a ``#[getter]``.

    ``__get__`` returns ``label``, so a test can tell which class's
    descriptor a read went through.
    """

    def __init__(self, label: object) -> None:
        self.label: object = label

    def __get__(self, obj: object, objtype: type | None = None) -> object:
        if obj is None:
            return self
        return self.label


def _property_return(cls: type, name: str) -> object:
    """The return annotation ``cls`` reports for the property ``name``."""
    installed = cls.__dict__[name]
    assert isinstance(installed, property)
    fget = installed.fget
    assert fget is not None
    return inspect.signature(fget).return_annotation


def _pyo3_shaped_property_hierarchy() -> tuple[type, type]:
    """Build Base/Sub where both own a native descriptor for ``origin``.

    Mirrors the PyO3 shape: a ``#[getter]`` on a ``#[pyclass(extends = Base)]``
    subclass installs a getset_descriptor in that subclass's ``__dict__``,
    whether or not the stub redeclares the property there. Each descriptor
    returns its own label, so a test can tell which one a read went through.
    """

    class Base:
        origin: _NativeGetter = _NativeGetter("base")

    class Sub(Base):
        origin: _NativeGetter = _NativeGetter("sub")

    _register_symbols(Base=Base, Sub=Sub)
    return Base, Sub


def test_wrap_property_descriptor() -> None:
    """Test wrap with prop=True on a descriptor (simulates PyO3 getset_descriptor)."""
    _ = _setup_mock_symbols()

    class TestClass:
        value: _NativeGetter = _NativeGetter(99)

    result = sig(ret="int")

    wrap(TestClass, "value", result, prop=True)

    obj = TestClass()
    assert obj.value == 99
    assert isinstance(TestClass.__dict__["value"], property)


def test_wrap_property_inherited_descriptor_narrowing() -> None:
    """A child class with no own descriptor entry must still receive its
    own narrowed property when wrap() is called on it directly.

    This mirrors the PyO3 shape: #[getter] on a #[pyclass(subclass)]
    installs a getset_descriptor on the parent only. Subclasses inherit
    it through MRO; their __dict__ is empty for that name.
    """
    _ = _setup_mock_symbols()

    class Parent:
        origin: _NativeGetter = _NativeGetter("underlying")

    class Child(Parent):
        pass

    # Source-order wraps: parent first with the broad signature, child
    # second with the narrowed signature.
    wrap(Parent, "origin", sig(ret="str"), prop=True)
    wrap(Child, "origin", sig(ret="int"), prop=True)

    assert Parent.__dict__["origin"] is not Child.__dict__["origin"]
    assert _property_return(Parent, "origin") is str
    assert _property_return(Child, "origin") is int

    # Wrappers still forward to the underlying descriptor.
    assert Parent().origin == "underlying"
    assert Child().origin == "underlying"


def test_wrap_property_inherited_descriptor_reverse_order() -> None:
    """A child class wrapped before its parent keeps its own property."""
    _ = _setup_mock_symbols()

    class Parent:
        origin: _NativeGetter = _NativeGetter("underlying")

    class Child(Parent):
        pass

    # Reverse order: child first, parent second.
    wrap(Child, "origin", sig(ret="int"), prop=True)
    wrap(Parent, "origin", sig(ret="str"), prop=True)

    assert _property_return(Parent, "origin") is str
    assert _property_return(Child, "origin") is int


def test_wrap_property_subclass_with_own_descriptor() -> None:
    """When the subclass has its own descriptor in __dict__, wrap() uses
    that descriptor, not the inherited one. The MRO walk must not
    interfere with classes that have their own override.
    """
    base, sub = _pyo3_shaped_property_hierarchy()

    wrap(base, "origin", sig(ret="str"), prop=True)
    wrap(sub, "origin", sig(ret="int"), prop=True)

    assert _property_return(base, "origin") is str
    assert _property_return(sub, "origin") is int

    # Each class still reads through its own descriptor's label.
    assert base().origin == "base"
    assert sub().origin == "sub"


def test_wrap_property_inherited_through_grandparent() -> None:
    """The MRO walk must reach a descriptor that lives two levels up.

    Only wrap(Child, ...) is called. It hands the declaration to the
    subclasses of Child alone, and Parent stays untouched. This isolates the
    MRO-walk path.
    """
    _ = _setup_mock_symbols()

    class Grandparent:
        value: _NativeGetter = _NativeGetter(0)

    class Parent(Grandparent):
        pass

    class Child(Parent):
        pass

    wrap(Child, "value", sig(ret="bool"), prop=True)

    assert _property_return(Child, "value") is bool

    # No wrap call for Grandparent or Parent, so neither should have its
    # __dict__ mutated. Grandparent retains the original raw descriptor.
    assert "value" not in Parent.__dict__
    assert isinstance(Grandparent.__dict__["value"], _NativeGetter)


def test_wrap_property_missing_everywhere_is_noop() -> None:
    """When the property name does not exist anywhere in the MRO,
    wrap does nothing, as for a method that does not exist.
    """
    _ = _setup_mock_symbols()

    class Parent:
        pass

    class Child(Parent):
        pass

    wrap(Child, "does_not_exist", sig(ret="int"), prop=True)

    assert "does_not_exist" not in Child.__dict__
    assert "does_not_exist" not in Parent.__dict__


def test_wrap_property_subclass_inherits_parent_wrap() -> None:
    """wrap(Parent, ...) alone must not install a redundant property on
    a subclass that has no own descriptor entry. The subclass inherits
    the wrapped property through MRO; installing a per-subclass copy
    would stack closures with no benefit.
    """
    _ = _setup_mock_symbols()

    class Parent:
        origin: _NativeGetter = _NativeGetter("underlying")

    class Child(Parent):
        pass

    wrap(Parent, "origin", sig(ret="str"), prop=True)

    assert _property_return(Parent, "origin") is str

    # Child has no own __dict__ entry, and access flows through the MRO.
    assert "origin" not in Child.__dict__
    assert Child().origin == "underlying"


def test_wrap_static_method() -> None:
    """Test wrap with static=True patches static methods correctly."""
    _ = _setup_mock_symbols()

    class TestClass:
        @staticmethod
        def static_method(x: int) -> int:
            return x * 3

    # Create a signature
    result = sig(("x", "int", "positional"), ret="int")

    # Wrap the static method
    wrap(TestClass, "static_method", result, static=True)

    # Verify the method still works
    assert TestClass.static_method(5) == 15

    # Verify the signature was attached
    assert hasattr(TestClass.static_method, "__signature__")


@pytest.mark.parametrize(
    "member",
    [dict.__dict__["get"], dict.__dict__["fromkeys"], property(lambda self: 1), 5],
    ids=["method", "class method", "property of Python", "attribute"],
)
def test_a_property_in_the_stub_needs_a_native_getter(member: object) -> None:
    table = type("Table", (dict,), {"width": member})
    with pytest.raises(TypeError, match="declares Table.width as a property"):
        wrap(table, "width", sig(ret="int"), prop=True)


def test_a_static_method_in_the_stub_can_be_a_class_method() -> None:
    table = _native_class_method()
    signature = sig(("keys", "list[str]", "positional"), ret="Table")
    wrap(table, "fromkeys", signature, static=True)
    assert table.fromkeys(["a"]) == {"a": None}
    assert list(inspect.signature(table.fromkeys).parameters) == ["keys"]


def _native_class_method() -> type[dict[str, object]]:
    """A class with a native class method, as PyO3 creates for ``#[classmethod]``."""

    class Table(dict[str, object]):
        pass

    _register_symbols(Table=Table)
    return Table


def test_a_class_method_binds_to_the_class_it_is_called_on() -> None:
    """The call works on the class, on an instance and on a subclass."""
    table = _native_class_method()

    class Sub(table):
        pass

    wrap(table, "fromkeys", sig(("keys", "list[str]", "positional"), ret="Table"))

    assert type(table.fromkeys(["a"])) is table
    assert type(table().fromkeys(["a"])) is table
    assert type(Sub.fromkeys(["a"])) is Sub


def test_the_signature_of_a_class_method_starts_with_its_first_argument() -> None:
    """Neither the class nor an instance shows the parameter the class is bound to."""
    table = _native_class_method()

    wrap(table, "fromkeys", sig(("keys", "list[str]", "positional"), ret="Table"))

    for method in (table.fromkeys, table().fromkeys):
        assert list(inspect.signature(method).parameters) == ["keys"]


def test_a_class_method_of_a_subclass_wraps_the_native_method() -> None:
    """It does not wrap the wrapper of the base class, and inherits its prose."""
    table = _native_class_method()

    class Sub(table):
        pass

    for cls in (table, Sub):
        wrap(cls, "fromkeys", sig(("keys", "list[str]", "positional"), ret="Table"))
    apply_docstrings({"Table": table}, {"Table.fromkeys": "Build a table."})

    for cls in (table, Sub):
        wrapper = cls.__dict__["fromkeys"].__func__
        assert getattr(wrapper, "__wrapped__") is dict.__dict__["fromkeys"]
        assert inspect.getdoc(cls.fromkeys) == "Build a table."


def test_wrap_nonexistent_method() -> None:
    """Test wrap gracefully handles nonexistent methods."""
    _ = _setup_mock_symbols()

    class TestClass:
        pass

    result = sig(("x", "int", "positional"), ret="int")

    # Should not raise an exception
    wrap(TestClass, "nonexistent", result)
    wrap(TestClass, "nonexistent", result, static=True)


# ---------------------------------------------------------------------------
# The traceback a wrapped call raises through
# ---------------------------------------------------------------------------


def _explode() -> object:
    """Raise from a frame below whatever wrapper calls it."""
    raise ValueError("boom")


def _wrapped_method() -> Callable[[], object]:
    """A patched instance method."""

    class Subject:
        def read(self) -> object:
            return _explode()

    _register_symbols(Subject=Subject)
    wrap(Subject, "read", sig(ret="int"))
    return Subject().read


def _wrapped_native_getter() -> Callable[[], object]:
    """A patched descriptor of the shape PyO3 installs for a ``#[getter]``."""

    class Raising:
        def __get__(self, obj: object, objtype: type | None = None) -> object:
            if obj is None:
                return self
            return _explode()

    class Subject:
        read: Raising = Raising()

    _register_symbols(Subject=Subject)
    wrap(Subject, "read", sig(ret="int"), prop=True)
    subject = Subject()
    return lambda: subject.read


def _wrapped_function() -> Callable[[], object]:
    """A patched module-level function."""

    def read() -> object:
        return _explode()

    _register_symbols()
    return wrap_function(read, sig(ret="int"))


def _frame_names(error: BaseException) -> list[str]:
    """The functions a traceback names, outermost first."""
    return [frame.name for frame in traceback.extract_tb(error.__traceback__)]


@pytest.mark.parametrize(
    ("make_subject", "member_frames"),
    [
        (_wrapped_method, ["read"]),
        (_wrapped_native_getter, ["<lambda>", "__get__"]),
        (_wrapped_function, ["read"]),
    ],
    ids=["method", "native_getter", "function"],
)
def test_a_wrapper_leaves_only_its_own_frames_out_of_the_traceback(
    make_subject: Callable[[], Callable[[], object]], member_frames: list[str]
) -> None:
    """Every wrapper kind shows the call and all frames below the wrapper."""
    read = make_subject()

    with pytest.raises(ValueError) as caught:
        _ = read()

    assert _frame_names(caught.value) == [
        "test_a_wrapper_leaves_only_its_own_frames_out_of_the_traceback",
        *member_frames,
        "_explode",
    ]


def _wrapped_native_function(func: Callable[..., object]) -> Callable[..., object]:
    """A function implemented in C, patched like one implemented in Rust."""
    _register_symbols()
    return wrap_function(func, sig(ret="object"))


def test_an_error_raised_in_native_code_shows_only_the_call() -> None:
    """Native code has no frames, which leaves the frame of the caller."""
    square_root = _wrapped_native_function(math.sqrt)

    with pytest.raises(ValueError) as caught:
        _ = square_root(-1.0)

    assert _frame_names(caught.value) == [
        "test_an_error_raised_in_native_code_shows_only_the_call"
    ]


def test_an_error_in_a_callback_shows_the_frames_of_the_callback() -> None:
    """A callback that itself calls a wrapped function adds no wrapper frame."""
    fold = _wrapped_native_function(functools.reduce)

    def inner(_left: int, _right: int) -> object:
        return _explode()

    def outer(_left: int, _right: int) -> object:
        return fold(inner, [1, 2])

    with pytest.raises(ValueError) as caught:
        _ = fold(outer, [1, 2])

    assert _frame_names(caught.value) == [
        "test_an_error_in_a_callback_shows_the_frames_of_the_callback",
        "outer",
        "inner",
        "_explode",
    ]


def test_a_chained_error_keeps_its_cause_its_context_and_its_notes() -> None:
    """The errors linked to the raised one keep tracebacks of their own."""

    def convert() -> object:
        try:
            return _explode()
        except ValueError as error:
            converted = KeyError("k")
            converted.add_note("while converting")
            raise converted from error

    with pytest.raises(KeyError) as caught:
        _ = wrap_function(convert, sig(ret="object"))()

    cause = caught.value.__cause__
    assert cause is not None
    assert cause is caught.value.__context__
    assert _frame_names(cause) == ["convert", "_explode"]
    assert caught.value.__notes__ == ["while converting"]


def test_an_error_raised_twice_shows_what_python_shows() -> None:
    """Python extends the traceback of an error object that is raised again."""

    def frames_of_the_second_raise(
        decorate: Callable[[Callable[[], object]], Callable[[], object]],
    ) -> list[str]:
        shared = ValueError("shared")

        def fail() -> object:
            raise shared

        call = decorate(fail)
        for _ in range(2):
            with pytest.raises(ValueError):
                _ = call()
        return _frame_names(shared)

    plain = frames_of_the_second_raise(lambda func: func)
    wrapped = frames_of_the_second_raise(
        lambda func: wrap_function(func, sig(ret="object"))
    )

    assert wrapped == plain


def test_an_error_at_the_recursion_limit_shows_no_wrapper() -> None:
    """The wrapper trims the traceback with no stack left for a Python call."""

    def recurse() -> object:
        return wrapped()

    wrapped = wrap_function(recurse, sig(ret="object"))

    with pytest.raises(RecursionError) as caught:
        _ = wrapped()

    assert caught.value.__context__ is None
    assert set(_frame_names(caught.value)) == {
        "test_an_error_at_the_recursion_limit_shows_no_wrapper",
        "recurse",
    }


def test_an_error_that_rejects_assignment_passes_through() -> None:
    """A frozen dataclass refuses to have its attributes set."""

    @dataclass(frozen=True)
    class FrozenError(Exception):
        code: int

    def fail() -> object:
        raise FrozenError(3)

    with pytest.raises(FrozenError):
        _ = wrap_function(fail, sig(ret="object"))()


def test_an_error_with_its_own_with_traceback_passes_through() -> None:
    """The wrapper does not call an override of ``with_traceback``."""

    class OwnTracebackError(Exception):
        @override
        def with_traceback(self, tb: TracebackType | None, /) -> Self:
            raise RuntimeError("replaced the error")

    def fail() -> object:
        raise OwnTracebackError

    _register_symbols()
    with pytest.raises(OwnTracebackError) as caught:
        _ = wrap_function(fail, sig(ret="object"))()

    assert _frame_names(caught.value) == [
        "test_an_error_with_its_own_with_traceback_passes_through",
        "fail",
    ]


def test_a_handled_error_releases_the_arguments_without_the_collector() -> None:
    """No reference cycle holds on to the arguments of a failed call."""

    class Payload:
        pass

    def fail(_payload: Payload) -> object:
        return _explode()

    call = wrap_function(fail, sig(("payload", "object", "positional"), ret="object"))
    payload = Payload()
    released = weakref.ref(payload)

    gc.disable()
    try:
        try:
            _ = call(payload)
        except ValueError:
            pass
        del payload
        assert released() is None
    finally:
        gc.enable()


# ---------------------------------------------------------------------------
# Inherited declarations across a class hierarchy
# ---------------------------------------------------------------------------


def _pyo3_shaped_hierarchy() -> tuple[type, type, type]:
    """Build Base/Middle/Leaf where every level owns ``fold`` natively.

    Mirrors the PyO3 shape: each ``#[pymethods]`` block installs the method
    in its own class ``__dict__``, whether or not the stub redeclares it
    there. None of the native methods carries a docstring, so any ``__doc__``
    a test observes came from the patcher.
    """

    class Base:
        def fold(self, k: int) -> str:
            return f"base:{k}"

    class Middle(Base):
        @override
        def fold(self, k: int) -> str:
            return f"middle:{k}"

    class Leaf(Middle):
        @override
        def fold(self, k: int) -> str:
            return f"leaf:{k}"

    return Base, Middle, Leaf


def _pyo3_shaped_constructor_hierarchy() -> tuple[type, type]:
    """Build Base/Sub that take their constructor argument in ``__new__``.

    Mirrors the PyO3 shape: ``#[new]`` builds the instance, so the class
    leaves ``__init__`` inherited from ``object`` and the patcher installs
    a wrapper that swallows the constructor arguments instead of passing
    them on.
    """

    class Base:
        size: int = 0

        def __new__(cls, size: int) -> Self:
            instance = super().__new__(cls)
            instance.size = size
            return instance

    class Sub(Base):
        pass

    _register_symbols(Base=Base, Sub=Sub)
    return Base, Sub


def _constructor_signature() -> inspect.Signature:
    """The ``__init__`` both classes declare in the stub."""
    return sig(("size", "int", "positional"), ret="None")


def test_constructor_takes_its_argument_with_the_base_wrapped_first() -> None:
    """Wrapping __init__ again must not start forwarding to object.__init__.

    A class with a wrapper does not read as having object.__init__. On the
    ordinary method path, a second declaration would forward every argument to
    a constructor that accepts none.
    """
    base, sub = _pyo3_shaped_constructor_hierarchy()

    wrap(base, "__init__", _constructor_signature())
    wrap(sub, "__init__", _constructor_signature())

    assert base(3).size == 3
    assert sub(4).size == 4


def test_constructor_takes_its_argument_with_the_subclass_wrapped_first() -> None:
    """The same holds with the declarations emitted in reverse."""
    base, sub = _pyo3_shaped_constructor_hierarchy()

    wrap(sub, "__init__", _constructor_signature())
    wrap(base, "__init__", _constructor_signature())

    assert base(3).size == 3
    assert sub(4).size == 4


def test_constructor_signature_reaches_both_classes() -> None:
    """Both classes report the declared constructor, not a bare object one."""
    base, sub = _pyo3_shaped_constructor_hierarchy()

    wrap(base, "__init__", _constructor_signature())
    wrap(sub, "__init__", _constructor_signature())

    assert list(inspect.signature(base).parameters) == ["size"]
    assert list(inspect.signature(sub).parameters) == ["size"]


def _narrow_fold_signature() -> inspect.Signature:
    """The signature ``Base`` declares: no ``categories`` parameter."""
    return sig(("k", "int", "positional"), ret="str")


def _wide_fold_signature() -> inspect.Signature:
    """The signature ``Middle`` widens to: adds ``categories``."""
    return sig(
        ("k", "int", "positional"),
        ("categories", "list[str] | None", None, "keyword_only"),
        ret="str",
    )


def test_widened_override_reaches_leaf_when_base_is_wrapped_first() -> None:
    """A leaf must end up with the nearest ancestor's declaration.

    The generator emits wrap calls in stub source order, so the narrow
    ``Base`` declaration is installed before the wide ``Middle`` one. The
    leaf must still report the wide signature.
    """
    _ = _setup_mock_symbols()
    base, middle, leaf = _pyo3_shaped_hierarchy()

    wrap(base, "fold", _narrow_fold_signature())
    wrap(middle, "fold", _wide_fold_signature())

    assert list(inspect.signature(base.fold).parameters) == ["self", "k"]
    assert list(inspect.signature(middle.fold).parameters) == [
        "self",
        "k",
        "categories",
    ]
    assert list(inspect.signature(leaf.fold).parameters) == ["self", "k", "categories"]


def test_widened_override_reaches_leaf_when_subclass_is_wrapped_first() -> None:
    """The same outcome must hold with the wrap calls emitted in reverse."""
    _ = _setup_mock_symbols()
    base, middle, leaf = _pyo3_shaped_hierarchy()

    wrap(middle, "fold", _wide_fold_signature())
    wrap(base, "fold", _narrow_fold_signature())

    assert list(inspect.signature(base.fold).parameters) == ["self", "k"]
    assert list(inspect.signature(middle.fold).parameters) == [
        "self",
        "k",
        "categories",
    ]
    assert list(inspect.signature(leaf.fold).parameters) == ["self", "k", "categories"]


def test_inherited_declaration_keeps_the_leaf_implementation() -> None:
    """Inheriting a declaration must not redirect calls to the ancestor."""
    _ = _setup_mock_symbols()
    base, middle, leaf = _pyo3_shaped_hierarchy()

    wrap(base, "fold", _narrow_fold_signature())
    wrap(middle, "fold", _wide_fold_signature())

    assert base().fold(1) == "base:1"
    assert middle().fold(2) == "middle:2"
    assert leaf().fold(3) == "leaf:3"


def test_a_second_declaration_does_not_nest_wrappers() -> None:
    """A nearer declaration replaces the wrapper that an ancestor's installed."""
    _ = _setup_mock_symbols()
    base, middle, leaf = _pyo3_shaped_hierarchy()
    middle_native = middle.__dict__["fold"]
    leaf_native = leaf.__dict__["fold"]

    wrap(base, "fold", _narrow_fold_signature())
    wrap(middle, "fold", _wide_fold_signature())

    assert middle.__dict__["fold"].__wrapped__ is middle_native
    assert leaf.__dict__["fold"].__wrapped__ is leaf_native
    assert leaf().fold(3) == "leaf:3"


def test_ancestor_declaration_is_inherited_rather_than_copied() -> None:
    """A subclass with no entry of its own is left to inherit the wrapper.

    Installing a copy on every subclass would stack a closure for no gain
    and would freeze that subclass at whichever signature was current when
    the copy was taken.
    """
    _ = _setup_mock_symbols()

    class Base:
        def fold(self, k: int) -> str:
            return f"base:{k}"

    class Sub(Base):
        pass

    wrap(Base, "fold", _narrow_fold_signature())

    assert "fold" in Base.__dict__
    assert "fold" not in Sub.__dict__
    assert list(inspect.signature(Sub.fold).parameters) == ["self", "k"]


def test_inherited_declaration_carries_its_docstring_to_the_leaf() -> None:
    """A leaf that inherits a declaration also inherits its prose.

    The stub documents ``fold`` once, on ``Middle``, so ``_docstrings.py``
    names only ``Middle.fold``. The leaf shadows it with an undocumented
    native method, and ``help()`` on the leaf must not come up empty.
    """
    _ = _setup_mock_symbols()
    base, middle, leaf = _pyo3_shaped_hierarchy()

    wrap(base, "fold", _narrow_fold_signature())
    wrap(middle, "fold", _wide_fold_signature())
    apply_docstrings(
        {"Middle": middle},
        {"Middle.fold": "Fold the samples into k parts."},
    )

    assert middle.fold.__doc__ == "Fold the samples into k parts."
    assert leaf.fold.__doc__ == "Fold the samples into k parts."


def test_undocumented_own_declaration_still_inherits_the_prose() -> None:
    """A subclass declaration that carries no prose inherits the ancestor's.

    This is the common shape: a ``-> Self`` expansion, or an ``@override``
    that only narrows the return type, gives the subclass a declaration of
    its own with nothing written under it. The stub documents the method
    once, on the ancestor, so that is where the subclass's prose has to
    come from.
    """
    _ = _setup_mock_symbols()
    base, _middle, leaf = _pyo3_shaped_hierarchy()

    wrap(base, "fold", _narrow_fold_signature())
    wrap(leaf, "fold", _narrow_fold_signature())
    apply_docstrings(
        {"Base": base},
        {"Base.fold": "Fold the samples into k parts."},
    )

    assert leaf.fold.__doc__ == "Fold the samples into k parts."


def test_mirroring_leaves_members_this_module_did_not_wrap() -> None:
    """Prose is set only on wrappers this module installed.

    A subclass written in Python has an ordinary method, which keeps its
    docstring.
    """
    _ = _setup_mock_symbols()

    class Base:
        def fold(self, k: int) -> str:
            return f"base:{k}"

    wrap(Base, "fold", _narrow_fold_signature())

    class Late(Base):
        @override
        def fold(self, k: int) -> str:
            """Prose that belongs to Late."""
            return f"late:{k}"

    apply_docstrings({"Base": Base}, {"Base.fold": "Fold the samples into k parts."})

    assert Base.fold.__doc__ == "Fold the samples into k parts."
    assert Late.fold.__doc__ == "Prose that belongs to Late."


def test_own_declaration_keeps_its_own_docstring() -> None:
    """A class with its own declaration is not overwritten by its ancestor."""
    _ = _setup_mock_symbols()
    base, middle, leaf = _pyo3_shaped_hierarchy()

    wrap(base, "fold", _narrow_fold_signature())
    wrap(middle, "fold", _wide_fold_signature())
    wrap(leaf, "fold", _wide_fold_signature())
    apply_docstrings(
        {"Middle": middle, "Leaf": leaf},
        {
            "Middle.fold": "Fold the samples into k parts.",
            "Leaf.fold": "Fold the leaf's samples into k parts.",
        },
    )

    assert middle.fold.__doc__ == "Fold the samples into k parts."
    assert leaf.fold.__doc__ == "Fold the leaf's samples into k parts."


def test_a_documented_subclass_keeps_its_own_prose() -> None:
    """A subclass the stub documents never takes its ancestor's prose.

    The generated map is written in sorted key order, so a subclass's entry
    can be applied before its ancestor's. Passing the ancestor's prose down
    afterwards would overwrite what the subclass declares for itself.
    """
    _ = _setup_mock_symbols()
    base, _middle, leaf = _pyo3_shaped_hierarchy()

    wrap(base, "fold", _narrow_fold_signature())
    apply_docstrings(
        {"Base": base, "Leaf": leaf},
        {
            "Leaf.fold": "Fold the leaf's samples into k parts.",
            "Base.fold": "Fold the samples into k parts.",
        },
    )

    assert base.fold.__doc__ == "Fold the samples into k parts."
    assert leaf.fold.__doc__ == "Fold the leaf's samples into k parts."


def test_documenting_a_class_that_only_inherits_the_member() -> None:
    """Documenting such a class must not mislabel the wrapper it resolves to.

    The prose lands on the ancestor's wrapper, because that is what the
    class resolves to. Recording the documented class there as well would
    stamp a subclass onto a member held by one of its ancestors, and the
    next comparison would go looking for that subclass in an MRO it is not
    part of.
    """
    _ = _setup_mock_symbols()

    class Grandparent:
        def fold(self, k: int) -> str:
            return f"grandparent:{k}"

    class Parent(Grandparent):
        @override
        def fold(self, k: int) -> str:
            return f"parent:{k}"

    class Child(Parent):
        pass

    wrap(Grandparent, "fold", _narrow_fold_signature())
    assert "fold" not in Child.__dict__

    apply_docstrings(
        {"Child": Child, "Grandparent": Grandparent},
        {
            "Child.fold": "Fold the child's samples into k parts.",
            "Grandparent.fold": "Fold the samples into k parts.",
        },
    )

    assert Grandparent.fold.__doc__ == "Fold the samples into k parts."
    assert Parent.fold.__doc__ == "Fold the samples into k parts."


def _self_returning_hierarchy() -> tuple[type, type]:
    """Build Base/Sub where only ``Base`` implements ``clone``.

    Mirrors a ``-> Self`` return in the stub: the generator expands it into
    one wrap call per class in the hierarchy, each naming that class as its
    return type, even though the subclass has no method entry of its own.
    """

    class Base:
        def clone(self) -> object:
            return self

    class Sub(Base):
        pass

    _register_symbols(Base=Base, Sub=Sub)
    return Base, Sub


def test_self_expanded_return_reaches_a_subclass_that_only_inherits() -> None:
    """The subclass reports its own return type, not the ancestor's."""
    base, sub = _self_returning_hierarchy()

    wrap(base, "clone", sig(ret="Base"))
    wrap(sub, "clone", sig(ret="Sub"))

    assert inspect.signature(base.clone).return_annotation is base
    assert inspect.signature(sub.clone).return_annotation is sub


def test_self_expanded_return_survives_reverse_emission_order() -> None:
    """Wrapping the ancestor second must not reclaim the subclass."""
    base, sub = _self_returning_hierarchy()

    wrap(sub, "clone", sig(ret="Sub"))
    wrap(base, "clone", sig(ret="Base"))

    assert inspect.signature(base.clone).return_annotation is base
    assert inspect.signature(sub.clone).return_annotation is sub


# ---------------------------------------------------------------------------
# Inherited property declarations
# ---------------------------------------------------------------------------


def test_property_declaration_reaches_a_subclass_that_declares_none() -> None:
    """A subclass that reimplements a property natively reports the declaration.

    The stub declares ``origin`` once, on the base, so the generator emits a
    single wrap call. The subclass's native descriptor answers reads and
    supplies no annotations of its own.
    """
    base, sub = _pyo3_shaped_property_hierarchy()

    wrap(base, "origin", sig(ret="str"), prop=True)

    assert _property_return(sub, "origin") is str
    assert sub().origin == "sub"


def test_a_property_declaration_of_its_own_survives_the_hand_down() -> None:
    """An ancestor's declaration never displaces a subclass's own.

    The subclass keeps its narrowed signature if the ancestor is wrapped
    second.
    """
    base, sub = _pyo3_shaped_property_hierarchy()

    wrap(sub, "origin", sig(ret="int"), prop=True)
    wrap(base, "origin", sig(ret="str"), prop=True)

    assert _property_return(base, "origin") is str
    assert _property_return(sub, "origin") is int


def test_a_second_property_declaration_does_not_nest_wrappers() -> None:
    """A nearer declaration replaces the property that an ancestor's installed."""
    base, sub = _pyo3_shaped_property_hierarchy()
    sub_native = sub.__dict__["origin"]

    wrap(base, "origin", sig(ret="str"), prop=True)
    wrap(sub, "origin", sig(ret="int"), prop=True)

    assert sub.__dict__["origin"].__wrapped__ is sub_native
    assert sub().origin == "sub"


def test_inherited_property_declaration_carries_its_docstring_down() -> None:
    """A subclass that inherits a property declaration inherits its prose too.

    The stub documents ``origin`` once, on the base, so ``_docstrings.py``
    names only ``Base.origin``. The subclass shadows it with a native
    descriptor the stub says nothing about, and ``help()`` on the subclass
    must not come up empty.
    """
    base, sub = _pyo3_shaped_property_hierarchy()

    wrap(base, "origin", sig(ret="str"), prop=True)
    apply_docstrings({"Base": base}, {"Base.origin": "Where the segment starts."})

    assert base.__dict__["origin"].__doc__ == "Where the segment starts."
    assert sub.__dict__["origin"].__doc__ == "Where the segment starts."


# ---------------------------------------------------------------------------
# Callable annotation resolution
# ---------------------------------------------------------------------------


def test_sig_callable_with_parameter_list() -> None:
    """Test sig resolves Callable[[X, Y], Z] annotations."""
    _ = _setup_mock_symbols()

    # Callable with explicit parameter types (not Ellipsis)
    result = sig(("callback", "Callable[[int, str], bool]", "positional"), ret="None")

    assert result is not None
    assert result.parameters["callback"].annotation == Callable[[int, str], bool]


def test_sig_callable_with_single_param() -> None:
    """Test sig resolves Callable[[X], Y], a parameter list with one element."""
    _ = _setup_mock_symbols()

    result = sig(("fn", "Callable[[int], str]", "positional"), ret="None")

    assert result.parameters["fn"].annotation == Callable[[int], str]


def test_sig_callable_with_empty_params() -> None:
    """Test sig resolves Callable[[], Y], a callable without parameters."""
    _ = _setup_mock_symbols()

    result = sig(("fn", "Callable[[], bool]", "positional"), ret="None")

    assert result.parameters["fn"].annotation == Callable[[], bool]


def test_sig_callable_nested() -> None:
    """Test sig resolves nested Callable types (recursive ast.List resolution)."""
    _ = _setup_mock_symbols()

    result = sig(
        ("fn", "Callable[[Callable[[int], str]], bool]", "positional"), ret="None"
    )

    assert result.parameters["fn"].annotation == Callable[[Callable[[int], str]], bool]


def test_sig_callable_with_ellipsis() -> None:
    """Test sig resolves Callable[..., Y], which has no parameter list."""
    _ = _setup_mock_symbols()

    result = sig(("fn", "Callable[..., int]", "positional"), ret="None")

    assert result.parameters["fn"].annotation == Callable[..., int]


# ---------------------------------------------------------------------------
# NAMESPACE coverage
# ---------------------------------------------------------------------------


def test_namespace_includes_builtins() -> None:
    """Default NAMESPACE should include all public builtins."""
    # Key builtins that stubs reference
    assert NAMESPACE["object"] is object
    assert NAMESPACE["bytes"] is bytes
    assert NAMESPACE["True"] is True
    assert NAMESPACE["False"] is False
    assert NAMESPACE["set"] is set
    assert NAMESPACE["frozenset"] is frozenset


def test_namespace_includes_collections_abc_types() -> None:
    """Default NAMESPACE should include common collections.abc types."""
    assert NAMESPACE["Callable"] is Callable
    assert NAMESPACE["Iterable"] is Iterable
    assert NAMESPACE["Iterator"] is Iterator
    assert NAMESPACE["Mapping"] is Mapping


def test_namespace_includes_typing_names() -> None:
    """Default NAMESPACE should include public typing names."""
    assert NAMESPACE["Any"] is typing.Any
    assert NAMESPACE["Optional"] is typing.Optional  # pyright: ignore[reportDeprecated]
    assert NAMESPACE["Union"] is typing.Union  # pyright: ignore[reportDeprecated]
    assert NAMESPACE["ClassVar"] is typing.ClassVar
    assert NAMESPACE["Self"] is typing.Self
    assert NAMESPACE["overload"] is typing.overload


def test_namespace_excludes_typing_modules() -> None:
    """Default NAMESPACE must NOT include module objects from typing (re, sys, etc.)."""
    modules = {k for k, v in vars(typing).items() if isinstance(v, types.ModuleType)}
    assert "sys" in modules
    assert not modules & set(NAMESPACE)


def test_namespace_excludes_typevars() -> None:
    """Default NAMESPACE must NOT include TypeVar instances from typing."""
    for key, value in NAMESPACE.items():
        assert not isinstance(value, typing.TypeVar), (
            f'NAMESPACE["{key}"] is a TypeVar, which the generator has to resolve'
        )


def test_sig_resolves_mapping_from_default_namespace() -> None:
    """sig() should resolve Mapping without manual NAMESPACE registration."""
    _ = _setup_mock_symbols()

    result = sig(("m", "Mapping[str, int]", "positional"), ret="None")

    assert result.parameters["m"].annotation == Mapping[str, int]


# ---------------------------------------------------------------------------
# Variadic and positional-only parameter kinds
# ---------------------------------------------------------------------------


def test_sig_var_positional() -> None:
    """sig() maps the var_positional kind to VAR_POSITIONAL with no default."""
    _ = _setup_mock_symbols()

    result = sig(("categories", "str", "var_positional"), ret="None")

    assert len(result.parameters) == 1
    assert result.parameters["categories"].kind == inspect.Parameter.VAR_POSITIONAL
    assert result.parameters["categories"].annotation is str
    assert result.parameters["categories"].default is inspect.Parameter.empty


def test_sig_var_keyword() -> None:
    """sig() maps the var_keyword kind to VAR_KEYWORD with no default."""
    _ = _setup_mock_symbols()

    result = sig(("options", "int", "var_keyword"), ret="None")

    assert len(result.parameters) == 1
    assert result.parameters["options"].kind == inspect.Parameter.VAR_KEYWORD
    assert result.parameters["options"].annotation is int
    assert result.parameters["options"].default is inspect.Parameter.empty


def test_sig_positional_only() -> None:
    """sig() maps the positional_only kind to POSITIONAL_ONLY."""
    _ = _setup_mock_symbols()

    result = sig(("value", "int", "positional_only"), ret="None")

    assert len(result.parameters) == 1
    assert result.parameters["value"].kind == inspect.Parameter.POSITIONAL_ONLY
    assert result.parameters["value"].annotation is int
    assert result.parameters["value"].default is inspect.Parameter.empty


def test_sig_all_kinds_ordered() -> None:
    """sig() builds a valid Signature mixing every parameter kind in order."""
    _ = _setup_mock_symbols()

    result = sig(
        ("a", "int", "positional_only"),
        ("b", "int", "positional"),
        ("args", "str", "var_positional"),
        ("c", "int", "0", "keyword_only"),
        ("kwargs", "int", "var_keyword"),
        ret="None",
    )

    kinds = [p.kind for p in result.parameters.values()]
    assert kinds == [
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.VAR_POSITIONAL,
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.VAR_KEYWORD,
    ]


def test_var_keyword_annotations_built_via_wrap_function() -> None:
    """wrap_function copies the annotation of **kwargs to __annotations__."""
    _ = _setup_mock_symbols()

    def configure(**options: object) -> None:
        del options

    wrapped = wrap_function(
        configure, sig(("options", "int", "var_keyword"), ret="None")
    )

    # _build_annotations copies the variadic's annotation through as-is.
    assert wrapped.__annotations__ == {"options": int, "return": None}
    assert str(inspect.signature(wrapped)) == "(**options: int) -> None"


def test_apply_docstrings_sets_class_method_property_and_module_doc() -> None:
    class Schema:
        @staticmethod
        def from_file() -> None: ...

        @property
        def keys(self) -> list[str]:
            return []

    ns: dict[str, object] = {"__doc__": None, "Schema": Schema}
    apply_docstrings(
        ns,
        {
            "__module__": "Module doc.",
            "Schema": "Class doc.",
            "Schema.from_file": "from_file doc.",
            "Schema.keys": "keys doc.",
        },
    )
    assert ns["__doc__"] == "Module doc."
    assert Schema.__doc__ == "Class doc."
    assert Schema.from_file.__doc__ == "from_file doc."
    assert Schema.keys.__doc__ == "keys doc."


def test_apply_docstrings_raises_loudly_on_unknown_symbol() -> None:
    with pytest.raises(RuntimeError, match="Nonexistent"):
        apply_docstrings({}, {"Nonexistent": "x"})
