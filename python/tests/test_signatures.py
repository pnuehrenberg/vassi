"""Compare the stubs with the compiled code and with the signatures at run time."""

from __future__ import annotations

import ast
import inspect
from collections.abc import Iterator
from contextlib import suppress
from importlib import import_module
from inspect import Parameter, Signature
from pathlib import Path
from types import BuiltinFunctionType, ModuleType

import vassi
from stubs_to_runtime import generate
from stubs_to_runtime.generate import FunctionInfo, MethodInfo, parse_stub_file
from vassi._signature_patches import NAMESPACE

PACKAGE_DIR = Path(vassi.__file__).parent

type Item = MethodInfo | FunctionInfo

KINDS = {
    "positional_only": Parameter.POSITIONAL_ONLY,
    "positional": Parameter.POSITIONAL_OR_KEYWORD,
    "var_positional": Parameter.VAR_POSITIONAL,
    "keyword_only": Parameter.KEYWORD_ONLY,
    "var_keyword": Parameter.VAR_KEYWORD,
}


def _stubs() -> Iterator[tuple[Path, ModuleType, list[Item]]]:
    """Each stub with its module and the methods and functions in it."""
    for stub in sorted(PACKAGE_DIR.rglob("*.pyi")):
        parts = stub.parent.relative_to(PACKAGE_DIR.parent).parts
        methods, functions = parse_stub_file(stub)
        yield stub, import_module(".".join(parts)), [*methods, *functions]


def _without_bound(signature: Signature, item: Item) -> Signature:
    """The signature without the ``self`` or ``cls`` of a method."""
    bound = 0 if isinstance(item, FunctionInfo) or item.is_static else 1
    return signature.replace(parameters=[*signature.parameters.values()][bound:])


def _native(owner: object, name: str) -> object:
    """The compiled member under the wrapper with the signature of the stub."""
    member = inspect.getattr_static(owner, name, None)
    member = getattr(member, "__func__", member)
    return getattr(member, "__wrapped__", None)


def _compiled(module: ModuleType, item: Item) -> Signature | None:
    """The compiled signature without ``self``, or ``None`` without such a member.

    A static method in the stub needs a static method in the extension.
    """
    if isinstance(item, FunctionInfo):
        native = _native(module, item.function_name)
        return inspect.signature(native) if callable(native) else None
    cls: type = getattr(module, item.class_name)
    if item.method_name == "__init__":
        # PyO3 describes the constructor on the class.
        text = cls.__text_signature__
        if text is None:
            return None
        return inspect.signature(eval(f"lambda {text[1:-1]}: None"))
    native = _native(cls, item.method_name)
    if item.is_property:
        return Signature() if inspect.isgetsetdescriptor(native) else None
    if not callable(native):
        return None
    if isinstance(native, BuiltinFunctionType) != item.is_static:
        return None
    return _without_bound(inspect.signature(native), item)


def _declared(item: Item, compiled: Signature) -> Signature:
    """The signature in the stub, without the defaults that PyO3 cannot print."""
    parameters: list[Parameter] = []
    for name, _, default, kind in item.params:
        value: object = Parameter.empty
        if default != "...":
            other = compiled.parameters.get(name)
            unprintable = other is None or other.default is ...
            value = ... if unprintable else ast.literal_eval(default)
        parameters.append(Parameter(name, KINDS[kind], default=value))
    return Signature(parameters)


def _difference(module: ModuleType, item: Item) -> str | None:
    name = f"{module.__name__}.{item.key}"
    compiled = _compiled(module, item)
    if compiled is None:
        return f"{name}: not in the compiled code, or of another kind there"
    declared = _declared(item, compiled)
    if str(declared) == str(compiled):
        return None
    return f"{name}: {declared} in the stub, {compiled} in the compiled code"


def test_stubs_match_the_compiled_signatures() -> None:
    differences = [
        difference
        for _, module, items in _stubs()
        for item in items
        if (difference := _difference(module, item)) is not None
    ]
    assert not differences, "\n".join(differences)


def test_the_generated_files_match_the_stubs() -> None:
    assert generate.main(PACKAGE_DIR, check=True) == 0


def _namespace(stub: Path, module: ModuleType) -> dict[str, object]:
    """The names that an annotation in a stub can contain, read from its imports."""
    namespace: dict[str, object] = {"__package__": module.__name__}
    for node in ast.walk(ast.parse(stub.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # An alias such as DTypeLike exists only in the stubs.
            with suppress(ImportError):
                exec(ast.unparse(node), namespace)
    # At run time, an alias stands for this class, whose name is "ellipsis".
    return namespace | vars(module) | {"EllipsisType": NAMESPACE["EllipsisType"]}


def _with_types(item: Item, namespace: dict[str, object]) -> Signature:
    """The signature in the stub, with the types and defaults as objects."""
    parameters = [
        Parameter(
            name,
            KINDS[kind],
            default=Parameter.empty if default == "..." else eval(default, namespace),
            annotation=eval(annotation, namespace),
        )
        for name, annotation, default, kind in item.params
    ]
    returned: object = eval(item.return_annotation, namespace)
    return Signature(parameters, return_annotation=returned)


def _at_run_time(module: ModuleType, item: Item) -> Signature:
    """The signature that a user sees, without ``self``."""
    if isinstance(item, FunctionInfo):
        return inspect.signature(getattr(module, item.function_name))
    member = inspect.getattr_static(getattr(module, item.class_name), item.method_name)
    if isinstance(member, property):
        assert member.fget is not None
        member = member.fget
    function = getattr(member, "__func__", member)
    return _without_bound(inspect.signature(function), item)


def test_the_signatures_at_run_time_have_the_types_of_the_stubs() -> None:
    differences: list[str] = []
    for stub, module, items in _stubs():
        namespace = _namespace(stub, module)
        for item in items:
            expected, shown = _with_types(item, namespace), _at_run_time(module, item)
            if shown != expected:
                name = f"{module.__name__}.{item.key}"
                differences.append(
                    f"{name}: {expected} in the stub, {shown} at run time"
                )
    assert not differences, "\n".join(differences)
