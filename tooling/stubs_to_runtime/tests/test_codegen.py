"""Test signature code generation."""

import ast
from pathlib import Path

import pytest

from stubs_to_runtime.code_generation import (
    SignatureFileGenerator,
    format_generated_code,
)
from stubs_to_runtime.generate import (
    FunctionInfo,
    MethodInfo,
    find_imported_module_names,
    find_type_resolutions,
    parse_stub_file,
    resolve_for_runtime,
    strip_nested_stub_generics,
)


def _parsed(tmp_path: Path, stub: str) -> tuple[list[MethodInfo], list[FunctionInfo]]:
    """The methods and functions in the text of a stub."""
    path = tmp_path / "stub.pyi"
    _ = path.write_text(stub, encoding="utf-8")
    return parse_stub_file(path)


def test_generator_header() -> None:
    """Test generator produces valid header."""
    gen = SignatureFileGenerator()
    gen.add_header()
    content = gen.generate()

    assert "AUTO-GENERATED" in content
    assert "from vassi._signature_patches import sig, wrap" in content


def test_generator_patch_function() -> None:
    """Test generator creates patch_signatures function."""
    gen = SignatureFileGenerator()
    gen.add_header()
    gen.start_patch_function()
    content = gen.generate()

    assert "def patch_signatures(" in content
    assert "symbols: dict[str, type | Callable[..., object]]" in content


def test_generator_incremental_build() -> None:
    """Test incremental method addition."""
    gen = SignatureFileGenerator()

    # Should build up content piece by piece
    assert len(gen.lines) == 0

    gen.add_header()
    assert len(gen.lines) > 0

    lines_after_header = len(gen.lines)

    gen.start_patch_function()
    assert len(gen.lines) > lines_after_header

    gen.add_method_patch('    wrap(classes["Foo"], "test", sig(ret="None"))')
    assert 'wrap(classes["Foo"]' in gen.generate()


def test_generator_full_workflow() -> None:
    """Test complete workflow from empty to full file."""
    gen = SignatureFileGenerator()
    gen.add_header()
    gen.start_patch_function()
    gen.add_method_patch('    wrap(classes["Foo"], "process", sig(ret="Foo"))')
    gen.add_method_patch('    wrap(classes["Foo"], "derive", sig(ret="DerivedFoo"))')

    content = gen.generate()

    # Verify structure
    assert content.startswith('"""Runtime signature patches')
    assert "from vassi._signature_patches import sig, wrap" in content
    assert "def patch_signatures(" in content
    assert 'wrap(classes["Foo"], "process"' in content
    assert 'wrap(classes["Foo"], "derive"' in content
    assert content.endswith("\n")


# ---------------------------------------------------------------------------
# Self expansion and TypeVar resolution in code generation
# ---------------------------------------------------------------------------


def test_self_return_expands_to_declaring_class(tmp_path: Path) -> None:
    """Self return type is replaced with the declaring class name."""
    stub = """\
from typing import Self

class Base:
    def clone(self) -> Self: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    names = [(m.class_name, m.method_name, m.return_annotation) for m in methods]
    assert ("Base", "clone", "Base") in names


def test_self_return_expands_to_subclasses(tmp_path: Path) -> None:
    """Self return type is expanded to subclasses that don't override."""
    stub = """\
from typing import Self

class Base:
    def clone(self) -> Self: ...

class Child(Base):
    pass

class GrandChild(Child):
    pass
"""
    methods, _ = _parsed(tmp_path, stub)

    names = {(m.class_name, m.return_annotation) for m in methods}
    # All three should get clone with their own name as return type
    assert ("Base", "Base") in names
    assert ("Child", "Child") in names
    assert ("GrandChild", "GrandChild") in names


def test_self_return_skips_overriding_subclass(tmp_path: Path) -> None:
    """Self expansion skips subclasses that override the method."""
    stub = """\
from typing import Self

class Base:
    def clone(self) -> Self: ...

class Child(Base):
    def clone(self) -> Self: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    clone_methods = [
        (m.class_name, m.return_annotation) for m in methods if m.method_name == "clone"
    ]
    # Both should have clone, each with their own class as return
    assert ("Base", "Base") in clone_methods
    assert ("Child", "Child") in clone_methods


def test_typevar_with_default_resolves(tmp_path: Path) -> None:
    """TypeVar with default= resolves to the default type."""
    stub = """\
from typing import TypeVar, Generic

T = TypeVar("T", int, float, default=float)

class View(Generic[T]):
    def slice_at(self, start: T, stop: T) -> int: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    m = methods[0]
    # T should be resolved to float (the default)
    assert m.params[0][1] == "float"  # start
    assert m.params[1][1] == "float"  # stop


def test_typevar_with_bound_resolves(tmp_path: Path) -> None:
    """TypeVar with bound= resolves to the bound type."""
    stub = """\
from typing import TypeVar

T = TypeVar("T", bound=float)

class View:
    def get(self, index: T) -> T: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    m = methods[0]
    assert m.params[0][1] == "float"
    assert m.return_annotation == "float"


def test_typevar_with_constraints_resolves_to_union(tmp_path: Path) -> None:
    """TypeVar with positional constraints resolves to union."""
    stub = """\
from typing import TypeVar

T = TypeVar("T", int, str)

class View:
    def get(self, key: T) -> T: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    m = methods[0]
    assert m.params[0][1] == "int | str"
    assert m.return_annotation == "int | str"


def test_unresolvable_typevar_return_skipped(tmp_path: Path) -> None:
    """Methods returning an unbound TypeVar are skipped."""
    stub = """\
from typing import TypeVar

T = TypeVar("T")

class View:
    def get(self) -> T: ...
    def size(self) -> int: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    names = [m.method_name for m in methods]
    assert "get" not in names  # unresolvable
    assert "size" in names  # kept


def test_typevar_nested_in_compound_type_resolves(tmp_path: Path) -> None:
    """TypeVar appearing inside a compound type (e.g. Mapping[K, T]) is resolved.

    The name of a TypeVar does not exist at run time, where sig() would fail to
    resolve the annotation.
    """
    stub = """\
from __future__ import annotations

from collections.abc import Mapping
from typing import Generic, TypeVar

_VT = TypeVar("_VT", bound=int | float)

class Store(Generic[_VT]):
    def update(self, mapping: Mapping[str, _VT]) -> None: ...
    def batch(self, items: tuple[str, _VT]) -> int: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    update = next(m for m in methods if m.method_name == "update")
    batch = next(m for m in methods if m.method_name == "batch")

    # _VT (bound=int | float) must be substituted inside the compound types
    assert update.params[0][1] == "Mapping[str, (int | float)]"
    assert batch.params[0][1] == "tuple[str, (int | float)]"


def test_generated_code_is_formatted_without_ruff_on_the_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", "")
    assert format_generated_code("x = 'a'\n") == 'x = "a"\n'


def test_private_type_alias_resolved_in_annotations(tmp_path: Path) -> None:
    """Private type aliases (``_Name = SomeType``) are resolved in method annotations.

    Stubs often define ``_Array3 = np.ndarray[...]`` as a shorthand alias
    and then use ``_Array3`` in method signatures.  Because these aliases
    are not available at runtime, the generator must substitute the concrete
    type string before writing ``_signatures.py``.
    """
    stub = """\
from __future__ import annotations

import numpy as np
from collections.abc import Mapping

_Array3 = np.ndarray[tuple[int, int, int], np.dtype[np.float64]]

class Actor:
    def __init__(self, mapping: Mapping[int | str, _Array3]) -> None: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    init = next(m for m in methods if m.method_name == "__init__")
    # _Array3 must be substituted with the full concrete type
    assert init.params[0][1] == (
        "Mapping[int | str, np.ndarray[tuple[int, int, int], np.dtype[np.float64]]]"
    )


def test_module_qualified_stub_class_subscripts_stripped(tmp_path: Path) -> None:
    """Subscripts of module-qualified stub classes are stripped.

    When a stub in package A imports a sub-module B and uses
    ``B.SomeClass[_T]`` in an annotation, the subscript must be stripped
    at runtime because the class is a PyO3 type in a sibling module and
    therefore not subscriptable.  ``find_imported_module_names`` collects
    the module name ``B`` and ``strip_nested_stub_generics`` uses it to
    strip any ``B.AnyClass[...]`` occurrence.
    """
    stub = """\
from __future__ import annotations

from .. import source_scope

_Array3 = int  # simplified for the test

class KernelExtractor:
    def __init__(
        self,
        additional_sources: dict[
            str, source_scope.Global[_Array3] | source_scope.Actor[_Array3]
        ] | None = None,
    ) -> None: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    init = next(m for m in methods if m.method_name == "__init__")
    # source_scope.Global[...] and source_scope.Actor[...] must have subscripts stripped
    assert init.params[0][1] == (
        "dict[str, source_scope.Global | source_scope.Actor] | None"
    )


def test_stub_class_generic_subscripts_stripped_after_typevar_expansion(
    tmp_path: Path,
) -> None:
    """Generic subscripts on stub classes are stripped after TypeVar expansion.

    When a TypeVar is expanded to a type that appears as a subscript argument
    of another stub class (e.g. ``Group[_ArrayT]`` where ``_ArrayT`` is
    expanded to a concrete type), the resulting ``Group[(concrete_type)]``
    subscript must be stripped because PyO3 classes are not subscriptable
    at runtime.

    The annotation ``Mapping[str, Group[_VT] | Leaf[_VT]]`` after TypeVar
    expansion becomes ``Mapping[str, Group[(int | float)] | Leaf[(int | float)]]``
    which must then have the stub class subscripts stripped to produce
    ``Mapping[str, Group | Leaf]``.
    """
    stub = """\
from __future__ import annotations

from collections.abc import Mapping
from typing import Generic, TypeVar

_VT = TypeVar("_VT", bound=int | float)

class Leaf(Generic[_VT]):
    def value(self) -> _VT: ...

class Group(Generic[_VT]):
    def items(self, mapping: Mapping[str, Group[_VT] | Leaf[_VT]]) -> int: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    items = next(m for m in methods if m.method_name == "items")
    # Group[_VT] and Leaf[_VT] must have their subscripts stripped
    assert items.params[0][1] == "Mapping[str, Group | Leaf]"


def test_find_type_resolutions_ignores_non_type_private_assignments() -> None:
    """Private module-level constants must not be captured as type aliases.

    A captured name is substituted into annotation strings as a whole word.
    Only plausible type expressions (bare names, dotted names, subscripts,
    ``X | Y`` unions) are captured.
    """
    stub = """\
from __future__ import annotations

import numpy as np

_DEFAULT_SIZE = 5
_ENABLED = True
_PAIR = (1, 2)
_SENTINEL = object()

_AliasName = SomeClass
_AliasDotted = np.float64
_AliasSubscript = np.ndarray[tuple[int, int]]
_AliasUnion = int | str
"""
    resolutions = find_type_resolutions(ast.parse(stub))

    # Non-type private assignments must be excluded.
    assert "_DEFAULT_SIZE" not in resolutions
    assert "_ENABLED" not in resolutions
    assert "_PAIR" not in resolutions
    assert "_SENTINEL" not in resolutions

    # Genuine type-expression aliases must still be captured.
    assert resolutions["_AliasName"] == "SomeClass"
    assert resolutions["_AliasDotted"] == "np.float64"
    assert resolutions["_AliasSubscript"] == "np.ndarray[tuple[int, int]]"
    assert resolutions["_AliasUnion"] == "int | str"


def test_find_type_resolutions_resolves_chained_aliases() -> None:
    """Chained aliases resolve to a fixpoint regardless of declaration order.

    A single substitution pass over the raw map is order-dependent: with
    ``_A = _B`` and ``_B = int`` the result depended on dict insertion
    order. find_type_resolutions must fully expand every value so no value still
    references another key.
    """

    # Forward references: _A defined before the things it depends on.
    stub_forward = """\
from __future__ import annotations

_A = _B
_B = _C
_C = int
"""
    resolutions = find_type_resolutions(ast.parse(stub_forward))
    assert resolutions["_A"] == "int"
    assert resolutions["_B"] == "int"
    assert resolutions["_C"] == "int"

    # A TypeVar bound that names a private alias must also be expanded.
    stub_bound = """\
from __future__ import annotations

from typing import TypeVar

_Array = np.ndarray[tuple[int, int]]
_T = TypeVar("_T", bound=_Array)
"""
    resolutions = find_type_resolutions(ast.parse(stub_bound))
    assert resolutions["_T"] == "np.ndarray[tuple[int, int]]"


def test_find_type_resolutions_handles_cyclic_aliases_without_hanging() -> None:
    """A circular alias chain must not cause an infinite loop.

    The fixpoint iteration is capped; a genuinely circular definition is
    left unresolved (it will fail loudly at runtime, which is correct).
    """
    stub = """\
from __future__ import annotations

_A = _B
_B = _A
"""
    # Must terminate; we only assert it does not hang or raise.
    resolutions = find_type_resolutions(ast.parse(stub))
    assert "_A" in resolutions
    assert "_B" in resolutions


def test_find_type_resolutions_collapses_alias_to_unresolvable_typevar() -> None:
    """An alias that resolves to an unresolvable TypeVar becomes a self-map.

    ``_T = TypeVar("_T")`` is unresolvable and self-maps. A private alias
    ``_A = _T`` is then unresolvable too, and must self-map. The filter of the
    return types treats it the same as a bare unresolvable TypeVar.
    """
    stub = """\
from __future__ import annotations

from typing import TypeVar

_T = TypeVar("_T")
_A = _T
"""
    resolutions = find_type_resolutions(ast.parse(stub))
    assert resolutions["_T"] == "_T"
    assert resolutions["_A"] == "_A"


def test_chained_alias_resolved_end_to_end_in_annotations(tmp_path: Path) -> None:
    """A chained alias used in a method annotation resolves to the concrete type."""
    stub = """\
from __future__ import annotations

from collections.abc import Mapping

_Inner = int
_Outer = _Inner

class Store:
    def put(self, mapping: Mapping[str, _Outer]) -> None: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    put = next(m for m in methods if m.method_name == "put")
    assert put.params[0][1] == "Mapping[str, int]"


def test_union_bound_parenthesised_when_nested_not_when_bare() -> None:
    """Union bounds are parenthesised inside compound types, bare when standalone.

    A TypeVar nested in a compound type must have its union bound wrapped in
    parens so the surrounding type is not widened. A TypeVar that is the
    whole annotation is expanded by the top-level pass and stays unwrapped
    for readability.
    """

    bounds = {"_VT": "int | float"}

    # Bare TypeVar as the whole annotation: handled by the top-level pass,
    # no parentheses.
    assert resolve_for_runtime("_VT", bounds, set()) == "int | float"

    # TypeVar nested inside a compound type: must be parenthesised.
    assert (
        resolve_for_runtime("Mapping[str, _VT]", bounds, set())
        == "Mapping[str, (int | float)]"
    )


def test_module_qualifier_strip_respects_word_boundary() -> None:
    """A module qualifier must not match when it is a suffix of a longer name.

    With module qualifier ``scope``, the annotation ``actor_scope.Global[int]``
    must be left intact. Only a genuine ``scope.Name[...]`` occurrence is
    stripped.
    """

    # A different module that merely ends in "scope" must be untouched.
    assert (
        strip_nested_stub_generics("actor_scope.Global[int]", set(), {"scope"})
        == "actor_scope.Global[int]"
    )

    # A genuine occurrence of the qualifier is still stripped.
    assert (
        strip_nested_stub_generics("scope.Global[int]", set(), {"scope"})
        == "scope.Global"
    )


def test_var_positional_extracted_from_stub(tmp_path: Path) -> None:
    """A *args constructor parameter survives stub extraction."""
    stub = """\
class ThisDyad:
    def __init__(self, *categories: str) -> None: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    init = next(m for m in methods if m.method_name == "__init__")
    assert init.params == [("categories", "str", "...", "var_positional")]


def test_var_keyword_extracted_from_stub(tmp_path: Path) -> None:
    """A **kwargs function parameter survives stub extraction."""
    stub = """\
def configure(**options: int) -> None: ...
"""
    _, functions = _parsed(tmp_path, stub)

    configure = next(fn for fn in functions if fn.function_name == "configure")
    assert configure.params == [("options", "int", "...", "var_keyword")]


def test_positional_only_extracted_from_stub(tmp_path: Path) -> None:
    """A '/' positional-only marker is preserved as the positional_only kind."""
    stub = """\
def distance(point_a: int, /, point_b: int) -> int: ...
"""
    _, functions = _parsed(tmp_path, stub)

    distance = next(fn for fn in functions if fn.function_name == "distance")
    assert distance.params == [
        ("point_a", "int", "...", "positional_only"),
        ("point_b", "int", "...", "positional"),
    ]


def test_variadic_ordering_with_all_kinds(tmp_path: Path) -> None:
    """Extraction emits every parameter kind in inspect.Signature order."""
    stub = """\
def mixed(a: int, /, b: int, *rest: str, c: int = 0, **extra: int) -> None: ...
"""
    _, functions = _parsed(tmp_path, stub)

    mixed = next(fn for fn in functions if fn.function_name == "mixed")
    kinds = [kind for _, _, _, kind in mixed.params]
    assert kinds == [
        "positional_only",
        "positional",
        "var_positional",
        "keyword_only",
        "var_keyword",
    ]


def test_self_dropped_when_first_arg_is_positional_only(tmp_path: Path) -> None:
    """start_idx still drops self when self lands in posonlyargs via a '/' marker."""
    stub = """\
class Widget:
    def __init__(self, width: int, /, height: int) -> None: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    init = next(m for m in methods if m.method_name == "__init__")
    assert init.params == [
        ("width", "int", "...", "positional_only"),
        ("height", "int", "...", "positional"),
    ]


def test_overloaded_variadic_not_given_a_default(tmp_path: Path) -> None:
    """A *args param present in only some overloads keeps no default after merge."""
    stub = """\
from typing import overload

class Box:
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(self, *items: int) -> None: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    init = next(m for m in methods if m.method_name == "__init__")
    # `items` appears in only one of the two overloads, but a variadic must
    # not be turned "optional" with a "None" default.
    assert init.params == [("items", "int", "...", "var_positional")]


def _merged_params(tmp_path: Path, stub: str) -> list[tuple[str, str, str, str]]:
    """The parameters of the only function or method in a stub."""
    methods, functions = _parsed(tmp_path, stub)
    (merged,) = [*methods, *functions]
    return merged.params


def test_overloads_keep_the_default_of_a_parameter_that_one_leaves_out(
    tmp_path: Path,
) -> None:
    """``order`` and ``out`` exclude each other, and only ``order`` has a default."""
    stub = """\
class WindowAggregator:
    @overload
    def aggregate(
        self,
        data: NDArray[np.float64],
        *,
        at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
        order: Literal["C", "F"] = "F",
    ) -> NDArray[np.float64]: ...
    @overload
    def aggregate(
        self,
        data: NDArray[np.float64],
        *,
        at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
        out: NDArray[np.float64],
    ) -> NDArray[np.float64]: ...
"""
    at = "NDArray[np.int64] | NDArray[np.uint64] | None"
    assert _merged_params(tmp_path, stub) == [
        ("data", "NDArray[np.float64]", "...", "positional"),
        ("at", at, "None", "keyword_only"),
        ("order", "Literal['C', 'F']", "'F'", "keyword_only"),
        ("out", "NDArray[np.float64] | None", "None", "keyword_only"),
    ]


@pytest.mark.parametrize(
    ("overloads", "annotation", "default"),
    [
        (["mode: int = 1", "mode: str"], "int | str", "1"),
        (["mode: int", "mode: str = 'a'"], "int | str", "'a'"),
        (["mode: int = 1", "mode: str = 'a'"], "int | str", "1"),
        (["mode: int = 1", ""], "int", "1"),
        (["", "mode: int = 1"], "int", "1"),
        (["mode: int", "", "mode: str = 'a'"], "int | str", "'a'"),
        (["mode: int | None = None", ""], "int | None", "None"),
        (["mode: int", ""], "int | None", "None"),
        (["mode: int", "mode: str"], "int | str", "..."),
    ],
    ids=[
        "default_in_the_first",
        "default_in_the_second",
        "different_defaults",
        "left_out_of_the_second",
        "left_out_of_the_first",
        "required_left_out_and_default",
        "none_as_the_default",
        "left_out_without_a_default",
        "no_default",
    ],
)
def test_the_default_of_an_overloaded_parameter(
    tmp_path: Path, overloads: list[str], annotation: str, default: str
) -> None:
    """The first default in the stub counts. ``None`` stands in only if none exists."""
    stub = "".join(
        f"@overload\ndef read({parameter}) -> int: ...\n" for parameter in overloads
    )
    assert _merged_params(tmp_path, stub) == [
        ("mode", annotation, default, "positional")
    ]


def test_var_positional_in_the_generated_call(tmp_path: Path) -> None:
    """A *args stub keeps the kind of its parameter in the generated sig() call."""
    stub = """\
class ThisDyad:
    def __init__(self, *categories: str) -> None: ...
"""
    methods, _ = _parsed(tmp_path, stub)

    init = next(m for m in methods if m.method_name == "__init__")

    assert init.generate_sig_call() == (
        'sig(("categories", "str", "var_positional"), ret="None")'
    )


def test_var_keyword_in_the_generated_call(tmp_path: Path) -> None:
    """A **kwargs stub keeps the kind of its parameter in the generated sig() call."""
    stub = """\
def configure(**options: int) -> None: ...
"""
    _, functions = _parsed(tmp_path, stub)

    configure = next(fn for fn in functions if fn.function_name == "configure")

    assert configure.generate_sig_call() == (
        'sig(("options", "int", "var_keyword"), ret="None")'
    )


def test_positional_only_in_the_generated_call(tmp_path: Path) -> None:
    """A '/' stub keeps the kind of its parameter in the generated sig() call."""
    stub = """\
def distance(point_a: int, /, point_b: int) -> int: ...
"""
    _, functions = _parsed(tmp_path, stub)

    distance = next(fn for fn in functions if fn.function_name == "distance")

    assert distance.generate_sig_call() == (
        'sig(("point_a", "int", "positional_only"), '
        '("point_b", "int", "positional"), ret="int")'
    )


def test_find_imported_module_names_uses_dotted_use_not_naming() -> None:
    """Module qualifiers are detected by actual ``name.attr`` use, not casing.

    A name counts as a sub-module qualifier only when it is imported via
    ``from X import Y`` and used somewhere as the base of an attribute
    access. Lowercase-aliased non-module imports, imported functions, and
    imported TypeVars are used bare or subscripted, never as ``name.attr``.
    They must not be collected.
    """
    stub = """\
from __future__ import annotations

from ..scoping import source_scope
from typing import Mapping as mapping
from .helpers import compute
from typing import Generic

class Actor(Generic[int]):
    def a(self, x: source_scope.Global[int]) -> None: ...
    def b(self, y: mapping[str, int]) -> None: ...
    def c(self) -> int: ...
"""
    names = find_imported_module_names(ast.parse(stub))

    # source_scope is used as ``source_scope.Global``, a real qualifier.
    assert names == {"source_scope"}

    # mapping (lowercase alias) is used as a subscript, not ``mapping.attr``.
    assert "mapping" not in names
    # compute (a function) is never used as an attribute base.
    assert "compute" not in names
    # Generic is a class used as a subscript base, not an attribute base.
    assert "Generic" not in names


def test_strip_nested_stub_generics_handles_nested_and_repeated() -> None:
    """Nested and repeated stub-class subscripts are all stripped in one call."""

    # Nested same-class subscript.
    assert (
        strip_nested_stub_generics("Global[Global[int]]", {"Global"}, None) == "Global"
    )
    # Repeated occurrences across a union.
    assert (
        strip_nested_stub_generics("Global[int] | Global[str]", {"Global"}, None)
        == "Global | Global"
    )
    # Mixed: stub class wrapping a stdlib generic, stdlib generic preserved.
    assert (
        strip_nested_stub_generics("Mapping[str, Global[list[int]]]", {"Global"}, None)
        == "Mapping[str, Global]"
    )
    # Unbalanced brackets are left untouched.
    assert strip_nested_stub_generics("Global[int", {"Global"}, None) == "Global[int"
