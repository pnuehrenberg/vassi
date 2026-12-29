"""Give the compiled classes and functions the signatures and docstrings of the stubs.

The compiled code has neither the types of the arguments nor the long docstrings.
The sub-packages therefore call :func:`apply_patches` when they are imported. It
wraps each method and function with the signatures in ``_signatures.py`` and sets
the docstrings in ``_docstrings.py``. ``tooling/stubs_to_runtime`` generates both
files from the ``.pyi`` stub of the sub-package.
"""

import ast
import builtins
import enum
import importlib
import inspect
import types
import typing
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from functools import wraps
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "NAMESPACE",
    "apply_docstrings",
    "apply_patches",
    "sig",
    "wrap",
    "wrap_function",
]

# The public names of the compiled module that apply_patches() is working on.
symbols: dict[str, type | Callable[..., object]] | None = None

# The names that an annotation in a stub can contain, apart from the compiled
# classes. A sub-package adds the names that only its stub uses.
NAMESPACE: dict[str, object] = {
    # All public builtins (object, bytes, True, False, set, frozenset, etc.)
    **{k: getattr(builtins, k) for k in dir(builtins) if not k.startswith("_")},
    # Public typing names (Self, Any, Optional, ClassVar, overload, etc.)
    # Excludes: module objects (re, sys, collections), TypeVar instances (T, KT, VT),
    # and internal names (TYPE_CHECKING, EXCLUDED_ATTRIBUTES) to avoid polluting
    # the namespace or silently resolving TypeVars.
    **{
        k: v
        for k in dir(typing)
        if not k.startswith("_")
        and not isinstance(v := getattr(typing, k), types.ModuleType)
        and not isinstance(v, typing.TypeVar)
        and k not in {"TYPE_CHECKING", "EXCLUDED_ATTRIBUTES"}
    },
    # collections.abc types (override typing aliases with canonical versions)
    "Callable": Callable,
    "Hashable": Hashable,
    "Iterable": Iterable,
    "Iterator": Iterator,
    "Mapping": Mapping,
    "Sequence": Sequence,
    # Other names that several stubs import.
    "NDArray": NDArray,
    "Path": Path,
    "enum": enum,
    "np": np,
}


def resolve_annotation(node: ast.expr, namespace: dict[str, object]) -> object:
    """Resolve an AST node to a type object using the namespace.

    Note: Type checking is intentionally suppressed for subscript and union
    operations since we're dynamically resolving type annotations at runtime.
    """
    match node:
        case ast.Name(id=name):
            return namespace[name]
        case ast.Constant(value=value):
            return value
        case ast.Attribute(value=obj, attr=attr):
            return getattr(resolve_annotation(obj, namespace), attr)
        case ast.Subscript(value=base, slice=slice_):
            base_type = resolve_annotation(base, namespace)
            if isinstance(slice_, ast.Tuple):
                args = tuple(resolve_annotation(el, namespace) for el in slice_.elts)
                return base_type[args]  # pyright: ignore[reportIndexIssue]
            return base_type[resolve_annotation(slice_, namespace)]  # pyright: ignore[reportIndexIssue]
        case ast.BinOp(left=left, op=ast.BitOr(), right=right):
            left_type = resolve_annotation(left, namespace)
            right_type = resolve_annotation(right, namespace)
            return left_type | right_type  # pyright: ignore[reportOperatorIssue]
        case ast.Tuple(elts=elts):
            return tuple(resolve_annotation(el, namespace) for el in elts)
        case ast.List(elts=elts):
            return [resolve_annotation(el, namespace) for el in elts]
        case _:
            raise ValueError(f"Unsupported annotation: {ast.dump(node)}")


def _resolve_annotation_str(
    annotation_str: str, namespace: dict[str, object]
) -> object:
    """Parse an annotation string and resolve it to a type object.

    Uses AST parsing instead of eval() for security.
    """
    tree = ast.parse(annotation_str, mode="eval")
    return resolve_annotation(tree.body, namespace)


def sig(
    *params: tuple[str, str, str] | tuple[str, str, object, str],
    ret: str | None = None,
) -> inspect.Signature:
    """Create an inspect.Signature from parameter tuples.

    The annotations are resolved with the compiled classes that apply_patches()
    provides and with NAMESPACE.

    Args:
        *params: Each param is:
            - (name, annotation_str, kind) or
            - (name, annotation_str, default, kind)
        ret: Return annotation string (None means empty return annotation)

    Returns:
        inspect.Signature object with proper type annotations

    Raises:
        RuntimeError: If called outside of apply_patches()
    """
    if symbols is None:
        raise RuntimeError("sig() called outside of apply_patches()")

    namespace: dict[str, object] = {
        **NAMESPACE,
        **{k: v for k, v in symbols.items() if isinstance(v, type)},
    }

    parameters: list[inspect.Parameter] = []

    for param in params:
        if len(param) == 3:
            name, annotation_str, kind_str = param
            default = inspect.Parameter.empty
        elif len(param) == 4:
            name, annotation_str, default, kind_str = param
        else:
            raise ValueError(f"Invalid param tuple: {param}")

        # Parse annotation string to get the actual type
        annotation: object
        if annotation_str == "...":
            annotation = inspect.Parameter.empty
        else:
            try:
                annotation = _resolve_annotation_str(annotation_str, namespace)
            except Exception as e:
                raise ValueError(
                    f"Failed to resolve annotation '{annotation_str}': {e}"
                ) from e

        # Determine parameter kind
        if kind_str == "positional_only":
            kind = inspect.Parameter.POSITIONAL_ONLY
        elif kind_str == "keyword_only":
            kind = inspect.Parameter.KEYWORD_ONLY
        elif kind_str == "var_positional":
            kind = inspect.Parameter.VAR_POSITIONAL
        elif kind_str == "var_keyword":
            kind = inspect.Parameter.VAR_KEYWORD
        else:
            kind = inspect.Parameter.POSITIONAL_OR_KEYWORD

        parameters.append(
            inspect.Parameter(
                name,
                kind,
                default=default,
                annotation=annotation,
            )
        )

    # Parse return annotation
    return_annotation: object
    if ret is None:
        return_annotation = inspect.Signature.empty
    else:
        try:
            return_annotation = _resolve_annotation_str(ret, namespace)
        except Exception as e:
            raise ValueError(f"Failed to resolve return annotation '{ret}': {e}") from e

    return inspect.Signature(parameters, return_annotation=return_annotation)


class _SupportsGet(typing.Protocol):
    """A descriptor that answers reads through the ``__get__`` protocol."""

    def __get__(self, obj: object, objtype: type | None = None, /) -> object: ...


class _PatchedProperty(property):
    """A property this module installed.

    Instances accept the attributes that record where a declaration came
    from: ``__signature_source__``, ``__doc_owner__``, and the descriptor
    the property replaced, recorded as ``__wrapped__``. A plain ``property``
    rejects attribute assignment.
    """

    __signature_source__: type | None = None
    __doc_owner__: type | None = None
    __wrapped__: object = None


def _forwarding(func: Callable[..., object]) -> Callable[..., object]:
    """A wrapper that calls ``func`` and stays out of the traceback on an error.

    The frames of this module that lead the traceback are dropped. The caller
    sees its own call, followed by every frame ``func`` ran in Python, such as
    the frames of a callback it was given.
    """

    @wraps(func)
    def forward(*args: object, **kwargs: object) -> object:
        try:
            return func(*args, **kwargs)
        except BaseException as e:
            # Inline, because a call to a Python function fails here when the
            # error was raised at the recursion limit.
            entry = e.__traceback__
            while entry is not None and entry.tb_frame.f_globals is globals():
                entry = entry.tb_next
            # A frozen dataclass rejects assignment to __traceback__, and an
            # exception class may override with_traceback.
            _ = BaseException.with_traceback(e, entry)
            # The frames in the traceback lead back to this one. A local that
            # holds the traceback would close a reference cycle.
            del entry, _
            raise

    return forward


def _build_annotations(sig: inspect.Signature) -> dict[str, object]:
    """Build __annotations__ dict from a signature, excluding 'self'."""
    annotations: dict[str, object] = {}
    for param in sig.parameters.values():
        # Skip 'self' parameter - it's not typically in __annotations__
        if param.name == "self":
            continue
        if param.annotation is not inspect.Parameter.empty:
            annotations[param.name] = param.annotation
    if sig.return_annotation is not inspect.Signature.empty:
        annotations["return"] = sig.return_annotation
    return annotations


def _property_descriptor(cls: type, method_name: str) -> object | None:
    """The descriptor a property declaration on ``cls`` has to wrap.

    The walk starts at ``cls``, so a subclass that reimplements the property
    with a ``#[getter]`` of its own wraps that descriptor and keeps
    answering reads through it. A subclass without an entry of its own takes
    the nearest ancestor's, which is what a ``#[getter]`` declared once on a
    ``#[pyclass(subclass)]`` parent leaves it. Either way the wrapped
    property is installed on ``cls`` itself, which preserves per-subclass
    narrowing.

    A property that an earlier wrap call installed is stripped back to the
    descriptor underneath it, for the reason ``_unpatched`` gives.
    """
    for klass in cls.__mro__:
        if method_name in klass.__dict__:
            return _unpatched(klass.__dict__[method_name])
    return None


def _wrap_single(
    cls: type,
    method_name: str,
    sig: inspect.Signature,
    *,
    source: type,
    static: bool = False,
    prop: bool = False,
) -> None:
    """Wrap a single method on a single class with a signature.

    Args:
        cls: The class containing the method
        method_name: Name of the method to wrap
        sig: inspect.Signature object
        source: The class whose stub declaration supplied ``sig``. Equal to
            ``cls`` for a declaration of its own, an ancestor when ``cls``
            inherits the declaration. Recorded on the installed wrapper as
            ``__signature_source__``; see ``wrap``.
        static: If True, wrap as staticmethod
        prop: If True, wrap as property (extract getter, wrap, re-wrap)
    """
    if source is not cls:
        # Handed down from an ancestor's declaration. Whatever declaration
        # is already in effect here wins unless the one being handed down
        # sits nearer to cls in the MRO.
        incumbent = _declaring_class(inspect.getattr_static(cls, method_name, None))
        if incumbent is not None and not _outranks(cls, source, incumbent):
            return

    # Special handling for __init__ that is object.__init__ (common in PyO3 classes
    # which use __new__ for initialization). PyO3 classes inherit __init__ from
    # object rather than defining it in __dict__, so we check for this first.
    # The test reads through any wrapper that an earlier wrap call installed. A
    # class with a wrapper does not look like it has object.__init__, and the
    # ordinary method path below would forward the constructor arguments to a
    # constructor that accepts none.
    if (
        method_name == "__init__"
        and _unpatched(getattr(cls, "__init__", None)) is object.__init__
    ):
        original_init = cast(Callable[..., None], object.__init__)
        forward_init = _forwarding(original_init)
        # Prepend self parameter to signature so inspect.signature(ClassName) works
        # (Python strips the first param assuming it's self)
        self_param = inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)
        sig = sig.replace(parameters=[self_param, *sig.parameters.values()])

        @wraps(original_init)
        def init_wrapper(*args: object, **_kwargs: object) -> None:
            # object.__init__ only takes self - don't forward other args
            if args:
                _ = forward_init(args[0])

        setattr(init_wrapper, "__signature__", sig)
        setattr(init_wrapper, "__annotations__", _build_annotations(sig))
        setattr(init_wrapper, "__signature_source__", source)
        setattr(cls, method_name, init_wrapper)
        return

    # The method has to exist somewhere in the MRO for there to be
    # anything to wrap. A handed-down declaration that an ancestor already
    # covers was turned away above, so what remains either belongs to cls
    # or says something the inherited wrapper does not.
    if not hasattr(cls, method_name):
        return

    if prop:
        raw_descriptor = _property_descriptor(cls, method_name)
        if (
            isinstance(raw_descriptor, property)
            or callable(raw_descriptor)
            or not hasattr(raw_descriptor, "__get__")
        ):
            message = (
                f"The stub declares {cls.__name__}.{method_name} as a property, but "
                f"the class has a {type(raw_descriptor).__name__} instead of a native "
                "getter."
            )
            raise TypeError(message)
        descriptor = cast(_SupportsGet, raw_descriptor)

        def read_through(self: object) -> object:
            return descriptor.__get__(self, type(self))

        getter = _forwarding(read_through)
        setattr(getter, "__signature__", sig)
        setattr(getter, "__annotations__", _build_annotations(sig))
        # Getter-only, also if the Rust class has a setter: a getset_descriptor
        # has __set__ on its type even when it is read-only.
        installed = _PatchedProperty(getter)
        installed.__signature_source__ = source
        installed.__wrapped__ = raw_descriptor
        setattr(cls, method_name, installed)
        return

    native = _unpatched(inspect.getattr_static(cls, method_name, None))
    is_class_method = not static and isinstance(native, types.ClassMethodDescriptorType)
    # The descriptor of a class method takes the class as its first argument.
    # getattr would bind it to cls, also for a call on a subclass.
    original = cast(
        Callable[..., object] | Callable[..., None],
        native if is_class_method else _unpatched(getattr(cls, method_name)),
    )

    # Prepend the parameter that a call binds. inspect.signature() strips the
    # first parameter of a bound method.
    if not static:
        bound_param = inspect.Parameter(
            "cls" if is_class_method else "self", inspect.Parameter.POSITIONAL_ONLY
        )
        sig = sig.replace(parameters=[bound_param, *sig.parameters.values()])

    wrapper = _forwarding(original)
    setattr(wrapper, "__signature__", sig)
    setattr(wrapper, "__annotations__", _build_annotations(sig))
    setattr(wrapper, "__signature_source__", source)

    if static:
        setattr(cls, method_name, staticmethod(wrapper))
    elif is_class_method:
        setattr(cls, method_name, classmethod(wrapper))
    else:
        setattr(cls, method_name, wrapper)


def _get_all_subclasses(cls: type) -> list[type]:
    """Recursively get all subclasses of a class."""
    result: list[type] = []
    for subclass in cls.__subclasses__():
        result.append(subclass)
        result.extend(_get_all_subclasses(subclass))
    return result


def _patched_function(member: object | None) -> object | None:
    """The function underneath a static method, a class method or a bound method."""
    if isinstance(member, (staticmethod, classmethod, types.MethodType)):
        return member.__func__
    return member


def _declaring_class(member: object | None) -> type | None:
    """The class whose stub declaration supplied a patched member.

    None when the member is absent or is the untouched original.
    """
    source = getattr(_patched_function(member), "__signature_source__", None)
    return source if isinstance(source, type) else None


def _documenting_class(member: object | None) -> type | None:
    """The class whose documented declaration supplied a member's prose.

    None when nothing has documented the member yet.
    """
    owner = getattr(_patched_function(member), "__doc_owner__", None)
    return owner if isinstance(owner, type) else None


def _record_documenting_class(member: object | None, owner: type) -> None:
    """Note which documented declaration a member's prose came from.

    Only wrappers this module installed are marked; a property object or a
    class carries no such record and would reject the attribute anyway.
    """
    target = _patched_function(member)
    if _declaring_class(target) is None:
        return
    setattr(target, "__doc_owner__", owner)


def _unpatched(member: object) -> object:
    """Strip the wrappers this module installed, back to the real member.

    A method or a property is patched once for every declaration that
    reaches it, for example an ancestor's handed down first and then its own.
    Wrapping whatever is installed would nest one closure inside the last.
    """
    while _declaring_class(member) is not None:
        wrapped = getattr(member, "__wrapped__", None)
        if wrapped is None:
            break
        member = wrapped
    return member


def _outranks(cls: type, contender: type, incumbent: type) -> bool:
    """Whether ``contender`` is nearer than ``incumbent`` in ``cls``'s MRO.

    Both are always ancestors of ``cls``: a declaration only ever reaches
    ``cls`` from a class ``cls`` inherits from, and the incumbent recorded
    on a member was put there by one of those. A class outside the MRO
    raises rather than silently losing the comparison.
    """
    mro = cls.__mro__
    return mro.index(contender) < mro.index(incumbent)


def _mirror_doc_to_heirs(owner: type, member: str, doc: str) -> None:
    """Pass a declaration's prose to the wrappers that inherit it.

    Prose follows the same nearest-declaration rule as the signature. The
    generated map documents a method once, on the class the stub writes it
    under. A subclass has a separate wrapper if it reimplements the method
    natively, or if it has a declaration without a docstring, such as a
    ``-> Self`` expansion or a narrowing ``@override``. The ``__doc__`` set on
    the documenting class does not reach this wrapper.

    Each wrapper records which documented declaration its prose came from,
    so the nearest one wins however the maps are ordered. That matters
    twice over: the generated map is written in sorted key order, and an
    ancestor and its subclass are often documented in different modules,
    applied in import order.
    """
    for subclass in _get_all_subclasses(owner):
        installed = subclass.__dict__.get(member)
        if _declaring_class(installed) is None:
            continue  # not a wrapper this module installed
        incumbent = _documenting_class(installed)
        if incumbent is not None and not _outranks(subclass, owner, incumbent):
            continue  # a nearer declaration already documented it
        heir = _patched_function(installed)
        if heir is not None:
            heir.__doc__ = doc
            _record_documenting_class(heir, owner)


def wrap(
    cls: type,
    method_name: str,
    sig: inspect.Signature,
    *,
    static: bool = False,
    prop: bool = False,
) -> None:
    """Wrap a method with a signature.

    Patches the method on ``cls``, then hands the same signature down to
    every subclass that inherits the declaration.

    A subclass keeps whichever declaration is nearest to it in its own MRO,
    independent of the order the generator emits the wrap calls in. Each
    installed wrapper records the declaring class as
    ``__signature_source__``, so a wrap call for a nearer ancestor replaces
    a signature handed down from a more distant one, and a subclass with a
    declaration of its own is never overwritten by an ancestor's.

    Reading the subclass's ``__dict__`` alone cannot make that decision: a
    PyO3 ``#[pymethods]`` block installs the method in every class that
    reimplements it, whether or not the stub redeclares it there, so an
    entry is no evidence that a wrap call for that subclass is coming. The
    same holds for a ``#[getter]`` on a ``#[pyclass(extends = ...)]``
    subclass, which installs a getset_descriptor there.

    A subclass that inherits the member instead of reimplementing it is left
    to resolve it through the MRO. The declaration in effect there is the
    one this call installed on the ancestor, and the precedence check does
    not displace it.

    Args:
        cls: The class containing the method
        method_name: Name of the method to wrap
        sig: inspect.Signature object
        static: If True, wrap as staticmethod
        prop: If True, wrap as property (extract getter, wrap, re-wrap)
    """
    # Try to patch on this class first
    _wrap_single(cls, method_name, sig, source=cls, static=static, prop=prop)

    # Hand the declaration down to every subclass that inherits it
    for subclass in _get_all_subclasses(cls):
        _wrap_single(subclass, method_name, sig, source=cls, static=static, prop=prop)


def wrap_function(
    func: Callable[..., object], sig: inspect.Signature
) -> Callable[..., object]:
    """Wrap a standalone function with a signature.

    Unlike wrap() which patches in-place, this returns a new wrapped function
    that should replace the original in the module.

    Args:
        func: The function to wrap
        sig: inspect.Signature object

    Returns:
        Wrapped function with the signature attached
    """
    wrapper = _forwarding(func)
    setattr(wrapper, "__signature__", sig)
    setattr(wrapper, "__annotations__", _build_annotations(sig))
    return wrapper


def apply_docstrings(
    caller_globals: dict[str, object],
    docstrings: dict[str, str],
) -> None:
    """Set __doc__ on the symbols named in a generated _docstrings.py map.

    Runs after patch_signatures(), so method wrappers and module-level
    function wrappers are already installed. Resolves each dotted name
    against the caller's globals and assigns __doc__.

    Raises:
        RuntimeError: If a name does not exist or does not accept a docstring.
            The generated file then does not fit the compiled module.
    """
    for dotted, doc in docstrings.items():
        if dotted == "__module__":
            caller_globals["__doc__"] = doc
            continue
        parts = dotted.split(".")
        obj: object | None = caller_globals.get(parts[0])
        if obj is None:
            raise RuntimeError(
                f"_docstrings.py names unknown top-level symbol {parts[0]!r}"
            )
        owner: object | None = None
        for attr in parts[1:]:
            # Class-level getattr returns the function of a method or a static
            # method, the bound method of a class method, and the property
            # object itself. A member with the value None counts as missing.
            owner = obj
            obj = getattr(obj, attr, None)
            if obj is None:
                raise RuntimeError(f"_docstrings.py names unknown symbol {dotted!r}")
        try:
            setattr(_patched_function(obj), "__doc__", doc)
        except (AttributeError, TypeError) as e:
            raise RuntimeError(f"cannot set __doc__ on {dotted!r}: {e}") from e
        if isinstance(owner, type):
            # Record against the entry the class holds itself, never the one
            # it resolves to through an ancestor: stamping a documented class
            # onto an ancestor's member would put it outside the MRO of every
            # holder that later compares against it.
            _record_documenting_class(owner.__dict__.get(parts[-1]), owner)
            _mirror_doc_to_heirs(owner, parts[-1], doc)


def apply_patches(
    caller_globals: dict[str, object], *compiled: types.ModuleType
) -> None:
    """Give the symbols of a sub-package their signatures and docstrings.

    Calls patch_signatures() of the generated ``_signatures.py`` beside the caller
    and sets the docstrings in ``_docstrings.py``.

    Args:
        caller_globals: The globals() of the calling ``__init__.py``.
        *compiled: The compiled modules with the classes and functions that the
            stub of the caller declares or names in an annotation. If two have
            the same name, the one in the later module counts.
    """
    global symbols

    package = str(caller_globals["__name__"])
    symbols = {
        name: symbol
        for module in compiled
        for name, symbol in vars(module).items()
        if not name.startswith("_")
    }
    signatures = importlib.import_module("._signatures", package=package)
    try:
        caller_globals.update(signatures.patch_signatures(symbols))
    except Exception as e:
        e.add_note(
            f"The generated signatures of {package} do not fit the compiled module. "
            + "After a change of a stub, run `just signatures`."
        )
        raise

    # After the signatures, because a wrapper hides the docstring of the original.
    docstrings = importlib.import_module("._docstrings", package=package)
    apply_docstrings(caller_globals, docstrings.DOCSTRINGS)
