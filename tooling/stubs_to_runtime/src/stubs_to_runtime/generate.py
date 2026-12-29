"""Generate the runtime signatures and docstrings from stub files.

This module parses per-submodule .pyi stub files and generates
Python code to patch runtime signatures for Jupyter/IPython introspection.
It writes the docstrings of each stub with the functions in ``docstrings.py``.

Each submodule's .pyi stub is the source of truth for its signatures
and docstrings.
"""

from __future__ import annotations

import argparse
import ast
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self, TypeVar, override

from .code_generation import SignatureFileGenerator, format_generated_code
from .docstrings import check_docstrings_file, write_docstrings_file

# Make dunder whitelist explicit
ALLOWED_DUNDER_METHODS = frozenset({"__init__", "__len__"})


def extract_annotation_string(node: ast.expr | None) -> str:
    """Convert an AST annotation node to a string representation."""
    if node is None:
        return "..."
    return ast.unparse(node)


def extract_default_value(node: ast.expr | None) -> str:
    """Convert an AST default value node to a string representation."""
    if node is None:
        return "..."
    return ast.unparse(node)


def _split_top_level_union(type_str: str) -> list[str]:
    """Split a type string on ' | ' only at the top level (not inside brackets)."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    i = 0
    while i < len(type_str):
        c = type_str[i]
        if c == "[":
            depth += 1
            current.append(c)
        elif c == "]":
            depth -= 1
            current.append(c)
        elif type_str[i : i + 3] == " | " and depth == 0:
            parts.append("".join(current))
            current = []
            i += 2  # Skip past ' | ' (loop will add 1 more)
        else:
            current.append(c)
        i += 1
    if current:
        parts.append("".join(current))
    return parts


def merge_union_types(types: list[str]) -> str:
    """Merge types into a union, flattening nested unions and deduplicating."""
    unique_types: list[str] = []
    for t in types:
        # Split on top-level ' | ' only, preserving brackets
        for part in _split_top_level_union(t):
            part = part.strip()
            if part and part not in unique_types:
                unique_types.append(part)
    return " | ".join(unique_types) if len(unique_types) > 1 else unique_types[0]


# Type variable for generic merge function
T = TypeVar("T", bound="SignatureInfo")


def _merge_overloads(items: list[T]) -> list[T]:
    """Merge multiple overloads into single signatures with union types.

    A parameter has the first default that an overload declares. If no overload
    declares one, the parameter is required if all overloads have it. Otherwise
    it is optional with the default None. ``= ...`` in a stub counts as no default.

    Args:
        items: List of signature info objects to merge
    """
    # Group by key
    groups: dict[str, list[T]] = {}
    for item in items:
        groups.setdefault(item.key, []).append(item)

    merged: list[T] = []
    for _, overloads in groups.items():
        if len(overloads) == 1:
            merged.append(overloads[0])
            continue

        # Create new instance for merged result
        result = overloads[0].create_merged()

        # Collect all parameter names and their info across all overloads
        all_param_names: list[str] = []
        param_annotations: dict[str, list[str]] = {}
        param_defaults: dict[str, list[str]] = {}
        param_kinds: dict[str, list[str]] = {}
        param_count: dict[str, int] = {}

        for overload in overloads:
            for name, annotation, default, kind in overload.params:
                if name not in param_annotations:
                    all_param_names.append(name)
                    param_annotations[name] = []
                    param_defaults[name] = []
                    param_kinds[name] = []
                    param_count[name] = 0
                param_annotations[name].append(annotation)
                param_defaults[name].append(default)
                param_kinds[name].append(kind)
                param_count[name] += 1

        # Build merged parameters
        for name in all_param_names:
            annotations_list = param_annotations[name]
            defaults_list = param_defaults[name]
            kinds_list = param_kinds[name]
            count = param_count[name]

            annotation = merge_union_types(annotations_list)
            kind = kinds_list[0]  # Assume consistent kind

            default = next((d for d in defaults_list if d != "..."), "...")

            # Variadic parameters (*args / **kwargs) are inherently
            # zero-or-more and cannot carry a default, so they are exempt.
            is_variadic = kind in ("var_positional", "var_keyword")
            if default == "..." and count < len(overloads) and not is_variadic:
                annotation = merge_union_types(annotations_list + ["None"])
                default = "None"

            result.add_param(name, annotation, default, kind)

        return_types = [item.return_annotation for item in overloads]
        result.set_return_annotation(merge_union_types(return_types))

        merged.append(result)

    return merged


def _extract_params(
    args: ast.arguments,
    start_idx: int = 0,
) -> list[tuple[str, str, str, str]]:
    """Extract parameters from AST arguments as tuples.

    Walks every parameter category in ``inspect.Signature`` order:
    positional-only, positional-or-keyword, ``*args``, keyword-only,
    ``**kwargs``. ``start_idx`` skips leading positional parameters (used to
    drop ``self`` from instance methods) and is applied across the combined
    positional-only + positional sequence, so ``self`` is dropped whether the
    stub places it before or after a ``/`` marker.

    Returns:
        List of (name, annotation, default, kind) tuples. ``kind`` is one of
        "positional_only", "positional", "var_positional", "keyword_only", or
        "var_keyword". Variadic parameters (``*args`` / ``**kwargs``) never
        carry a default.
    """
    params: list[tuple[str, str, str, str]] = []

    # Positional-only and positional-or-keyword args share one default list,
    # which applies to the tail of the combined sequence (per the ast spec).
    positional = list(args.posonlyargs) + list(args.args)
    defaults_start = len(positional) - len(args.defaults)
    for i, arg in enumerate(positional):
        if i < start_idx:
            continue
        annotation = extract_annotation_string(arg.annotation)
        default = "..."
        if i >= defaults_start:
            default = extract_default_value(args.defaults[i - defaults_start])
        kind = "positional_only" if i < len(args.posonlyargs) else "positional"
        params.append((arg.arg, annotation, default, kind))

    # *args
    if args.vararg is not None:
        annotation = extract_annotation_string(args.vararg.annotation)
        params.append((args.vararg.arg, annotation, "...", "var_positional"))

    # Process keyword-only args
    for i, arg in enumerate(args.kwonlyargs):
        annotation = extract_annotation_string(arg.annotation)
        default = extract_default_value(args.kw_defaults[i])
        params.append((arg.arg, annotation, default, "keyword_only"))

    # **kwargs
    if args.kwarg is not None:
        annotation = extract_annotation_string(args.kwarg.annotation)
        params.append((args.kwarg.arg, annotation, "...", "var_keyword"))

    return params


class SignatureInfo(ABC):
    """Base class for method and function signature information."""

    params: list[tuple[str, str, str, str]]  # (name, annotation, default, kind)
    return_annotation: str

    def __init__(self) -> None:
        self.params = []
        self.return_annotation = "..."

    @property
    @abstractmethod
    def key(self) -> str:
        """Unique key for grouping overloads."""
        ...

    @abstractmethod
    def create_merged(self) -> Self:
        """Create a new instance for merged overloads (preserving identity info)."""
        ...

    def add_param(
        self, name: str, annotation: str, default: str = "...", kind: str = "positional"
    ) -> None:
        """Add a parameter to the signature."""
        self.params.append((name, annotation, default, kind))

    def set_return_annotation(self, annotation: str) -> None:
        """Set the return type annotation."""
        self.return_annotation = annotation

    @staticmethod
    def _format_default(default: str) -> str:
        """Format a default value, normalizing quotes to double quotes."""
        if default == "...":
            return default
        # Normalize single-quoted string literals to double quotes
        if len(default) >= 2 and default[0] == "'" and default[-1] == "'":
            inner = default[1:-1]
            return f'"{inner}"'
        return default

    def _param_tuple(self, name: str, annotation: str, default: str, kind: str) -> str:
        """Generate a single parameter tuple string."""
        fmt_default = self._format_default(default)
        if default == "...":
            return f'("{name}", "{annotation}", "{kind}")'
        return f'("{name}", "{annotation}", {fmt_default}, "{kind}")'

    def generate_sig_call(self) -> str:
        """Generate the sig() function call."""
        arguments = [self._param_tuple(*param) for param in self.params]
        arguments.append(f'ret="{self.return_annotation}"')
        return f"sig({', '.join(arguments)})"

    @abstractmethod
    def generate_wrap_call(self) -> str:
        """Generate the wrap() or wrap_function() call."""
        ...


class MethodInfo(SignatureInfo):
    """Information about a method signature."""

    class_name: str
    method_name: str
    is_static: bool
    is_property: bool

    def __init__(
        self,
        class_name: str,
        method_name: str,
        is_static: bool = False,
        is_property: bool = False,
    ) -> None:
        super().__init__()
        self.class_name = class_name
        self.method_name = method_name
        self.is_static = is_static
        self.is_property = is_property

    @property
    @override
    def key(self) -> str:
        return f"{self.class_name}.{self.method_name}"

    @override
    def create_merged(self) -> MethodInfo:
        return MethodInfo(
            self.class_name, self.method_name, self.is_static, self.is_property
        )

    @override
    def generate_wrap_call(self) -> str:
        """Generate the wrap() function call."""
        arguments = [
            f'classes["{self.class_name}"]',
            f'"{self.method_name}"',
            self.generate_sig_call(),
        ]
        if self.is_static:
            arguments.append("static=True")
        if self.is_property:
            arguments.append("prop=True")
        return f"    wrap({', '.join(arguments)})"


class FunctionInfo(SignatureInfo):
    """Information about a standalone function signature."""

    function_name: str

    def __init__(self, function_name: str) -> None:
        super().__init__()
        self.function_name = function_name

    @property
    @override
    def key(self) -> str:
        return self.function_name

    @override
    def create_merged(self) -> FunctionInfo:
        return FunctionInfo(self.function_name)

    @override
    def generate_wrap_call(self) -> str:
        """Generate the wrap_function() function call."""
        target = f'_wrapped_functions["{self.function_name}"]'
        source = f'symbols["{self.function_name}"]'
        return f"    {target} = wrap_function({source}, {self.generate_sig_call()})"


def parse_method_def(
    func_def: ast.FunctionDef | ast.AsyncFunctionDef,
    class_name: str,
) -> MethodInfo | None:
    """Parse a method definition and extract method information."""
    # Skip private methods (except allowed dunders)
    if func_def.name.startswith("_") and func_def.name not in ALLOWED_DUNDER_METHODS:
        return None

    # Check if it's a static method
    is_static = any(
        isinstance(dec, ast.Name) and dec.id == "staticmethod"
        for dec in func_def.decorator_list
    )

    # Check if it's a property
    is_property = any(
        isinstance(dec, ast.Name) and dec.id == "property"
        for dec in func_def.decorator_list
    )

    method_info = MethodInfo(class_name, func_def.name, is_static, is_property)

    # Extract parameters (skip 'self' for instance methods)
    start_idx = 0 if is_static else 1
    method_info.params = _extract_params(func_def.args, start_idx)

    # Extract return annotation
    method_info.set_return_annotation(extract_annotation_string(func_def.returns))

    return method_info


def parse_module_function_def(
    func_def: ast.FunctionDef | ast.AsyncFunctionDef,
) -> FunctionInfo | None:
    """Parse a module-level function definition and extract function information."""
    # Skip private functions
    if func_def.name.startswith("_"):
        return None

    func_info = FunctionInfo(func_def.name)

    # Extract parameters (no 'self' to skip)
    func_info.params = _extract_params(func_def.args)

    # Extract return annotation
    func_info.set_return_annotation(extract_annotation_string(func_def.returns))

    return func_info


def _is_type_expression(node: ast.expr) -> bool:
    """Return True if an AST node looks like a type annotation expression.

    Recognises bare names (``Foo``), dotted names (``mod.Foo``), subscripts
    (``list[int]``), and ``X | Y`` unions. Used to distinguish private type
    aliases from private module-level constants in stub files.
    """
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return True
    return False


def _resolve_resolution_map(raw_map: dict[str, str]) -> dict[str, str]:
    """Expand a name->type map so no value still references another name.

    The raw map from stub parsing can contain chained references, for example
    ``{"_A": "_B", "_B": "int"}``, or a TypeVar bound that names a private
    alias. A single substitution pass over such a map is order-dependent:
    whether ``_A`` ends up as ``int`` depends on dict iteration order. This
    function iterates whole-word substitution to a fixpoint so every value
    is fully expanded regardless of declaration order.

    Self-mapping entries (unresolvable TypeVars, where ``name == value``)
    are left untouched and are never used as substitution sources. A cyclic
    alias chain cannot reach a fixpoint; the iteration is capped at
    ``len(raw_map) + 1`` passes, after which any still-unresolved value is
    returned as-is. The import of vassi then raises an error.

    Finally, an entry whose resolved value is exactly the name of an
    unresolvable (self-mapping) entry is itself unresolvable. It becomes a
    self-map, which ``parse_stub_file`` treats the same as a bare unresolvable
    TypeVar.
    """
    resolved = dict(raw_map)
    patterns = {
        name: re.compile(r"\b" + re.escape(name) + r"\b")
        for name, value in raw_map.items()
        if name != value
    }
    for _ in range(len(raw_map) + 1):
        changed = False
        for name in resolved:
            if name == resolved[name]:
                continue  # unresolvable self-map
            new_value = resolved[name]
            for src_name, pattern in patterns.items():
                if src_name == name:
                    continue  # do not substitute a name into its own value
                new_value = pattern.sub(resolved[src_name], new_value)
            if new_value != resolved[name]:
                resolved[name] = new_value
                changed = True
        if not changed:
            break
    # An alias that resolves to an unresolvable (self-mapping) name is itself
    # unresolvable, and becomes a self-map too.
    for name in resolved:
        target = resolved[name]
        if target != name and target in resolved and resolved[target] == target:
            resolved[name] = name
    return resolved


def find_type_resolutions(tree: ast.Module) -> dict[str, str]:
    """Build the type-resolution map for a stub: TypeVars and private aliases.

    Returns a single map from name -> resolved runtime type string, covering
    both TypeVars and private type aliases. The two share a representation
    because both must be substituted out of annotation strings before
    ``_signatures.py`` is written. An unresolvable TypeVar maps to its own
    name (a self-map). ``parse_stub_file`` leaves out the methods that return
    it. Private aliases never self-map except in the degenerate case of a
    circular alias chain.

    Handles three TypeVar forms:
    - ``T = TypeVar("T", bound=X)`` → resolves to X
    - ``T = TypeVar("T", A, B, ...)`` → resolves to ``A | B | ...``
    - ``T = TypeVar("T", ..., default=X)`` → resolves to X (default takes priority)

    Also captures private type alias assignments (names starting with ``_``)
    of the form ``_Alias = SomeType`` whose right-hand side is a type
    expression: a bare or dotted name, a subscript, or an ``X | Y`` union.
    These aliases often appear in stubs to give short names to complex types
    (e.g. ``_Array3 = np.ndarray[tuple[int, int, int], np.dtype[np.float64]]``)
    and are used in method annotations.  Like TypeVars, they must be resolved
    to their concrete types before the annotation strings are written to
    ``_signatures.py``, because the alias names are not available at runtime.

    Returns:
        Dict mapping TypeVar/alias name to resolved type string.
        TypeVars that can't be resolved map to themselves (used for filtering).
    """
    resolutions: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    continue
                if isinstance(node.value, ast.Call):
                    if (
                        isinstance(node.value.func, ast.Name)
                        and node.value.func.id == "TypeVar"
                    ):
                        bound: str | None = None
                        default: str | None = None
                        for kw in node.value.keywords:
                            if kw.arg == "bound":
                                bound = ast.unparse(kw.value)
                            elif kw.arg == "default":
                                default = ast.unparse(kw.value)

                        # Positional constraints: TypeVar("T", int, float)
                        # Skip the first arg (the name string)
                        constraints = [ast.unparse(arg) for arg in node.value.args[1:]]

                        if default is not None:
                            resolutions[target.id] = default
                        elif bound is not None:
                            resolutions[target.id] = bound
                        elif constraints:
                            resolutions[target.id] = " | ".join(constraints)
                        else:
                            resolutions[target.id] = target.id
                elif target.id.startswith("_") and _is_type_expression(node.value):
                    # Private type alias: ``_Alias = SomeType``.
                    # Only assignments whose right-hand side is a plausible
                    # type expression are captured: a bare name, a dotted
                    # name, a subscript, or an ``X | Y`` union. This excludes
                    # private module-level constants (``_DEFAULT = 5``),
                    # sentinels, and other non-type assignments, which must
                    # not be substituted into annotation strings.
                    resolutions[target.id] = ast.unparse(node.value)
    return _resolve_resolution_map(resolutions)


def _collect_class_hierarchy(
    tree: ast.Module,
) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    """Collect class bases and method names from the AST.

    Returns:
        (class_bases, class_method_names) where:
        - class_bases maps class name -> list of direct base class names
        - class_method_names maps class name -> set of method names defined on it
    """
    class_bases: dict[str, list[str]] = {}
    class_method_names: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases: list[str] = []
            for base in node.bases:
                if isinstance(base, ast.Name):
                    bases.append(base.id)
                elif isinstance(base, ast.Subscript) and isinstance(
                    base.value, ast.Name
                ):
                    # e.g. ShiftedExpression[Point] -> ShiftedExpression
                    bases.append(base.value.id)
            class_bases[node.name] = bases
            class_method_names[node.name] = {
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    return class_bases, class_method_names


def _get_all_subclasses(cls_name: str, class_bases: dict[str, list[str]]) -> list[str]:
    """Recursively collect all subclass names of cls_name from the stub hierarchy."""
    result: list[str] = []
    for name, bases in class_bases.items():
        if cls_name in bases:
            result.append(name)
            result.extend(_get_all_subclasses(name, class_bases))
    return result


def _strip_stub_generics(type_str: str, stub_class_names: set[str]) -> str:
    """Strip generic type parameters from stub (PyO3) class names.

    PyO3 classes are not subscriptable at runtime, so ``Segment[Point, Point]``
    must become just ``Segment`` in the generated runtime signatures.
    Standard-library generics like ``list[str]`` are preserved.
    """
    bracket_idx = type_str.find("[")
    if bracket_idx == -1:
        return type_str
    base_name = type_str[:bracket_idx].strip()
    if base_name in stub_class_names:
        return base_name
    return type_str


def strip_nested_stub_generics(
    annotation: str,
    stub_class_names: set[str],
    module_qualifiers: set[str] | None = None,
) -> str:
    """Strip generic subscripts from stub (PyO3) class names anywhere in an annotation.

    ``_strip_stub_generics`` only operates on the outermost class name of a
    string.  This function handles the case where stub-class subscripts survive
    nested inside compound types after TypeVar expansion. For example,
    ``Mapping[str, Global[(np.ndarray[...])]]`` needs the ``Global[(...)]``
    reduced to ``Global``.

    Also handles module-qualified names such as ``source_scope.Global[...]``
    via ``module_qualifiers``.  When a module qualifier like ``source_scope``
    is supplied, any ``source_scope.AnyName[...]`` subscript is stripped,
    because the referenced classes are PyO3 types (not subscriptable at
    runtime) in a sibling stub package.  The module qualifier name itself
    (e.g. ``source_scope``) is preserved; only the trailing ``[...]`` is
    removed from the qualified reference.

    Works by finding each ``ClassName[...]`` / ``module.Name[...]`` pattern
    and stripping its balanced ``[...]`` slice, in a single right-to-left
    pass per pattern.
    """
    if not stub_class_names and not module_qualifiers:
        return annotation

    # Collect all patterns that locate a `Name[` or `module.Name[` prefix.
    # Each entry is a compiled pattern; the matched text up to (but not
    # including) the opening `[` is the replacement text.
    all_patterns: list[re.Pattern[str]] = []
    for cls_name in stub_class_names:
        all_patterns.append(re.compile(r"\b" + re.escape(cls_name) + r"\["))
    for mod_name in module_qualifiers or set():
        # Match module.AnyIdentifier[, to keep the qualified name and drop [...].
        # The leading \b prevents matching when mod_name is the suffix of a
        # longer identifier (e.g. qualifier "scope" inside "actor_scope").
        all_patterns.append(re.compile(r"\b" + re.escape(mod_name) + r"\.\w+\["))

    for pattern in all_patterns:
        # Process this pattern's matches right-to-left in a single pass.
        # Each strip only deletes a ``[...]`` slice (never inserts text), and
        # deletes it at or after the current match. The start indices of the
        # matches still pending (all further left) therefore stay valid. The
        # balanced-bracket scan below re-reads the current string, so a strip
        # nested inside a still-pending outer match is handled correctly when
        # that outer match is processed.
        for m in reversed(list(pattern.finditer(annotation))):
            bracket_open = m.end() - 1  # index of '['
            depth = 0
            end = -1
            for i in range(bracket_open, len(annotation)):
                if annotation[i] == "[":
                    depth += 1
                elif annotation[i] == "]":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
            if end == -1:
                continue  # unbalanced
            # Strip the [...] portion (keep the class name before it)
            annotation = annotation[:bracket_open] + annotation[end + 1 :]

    return annotation


def _substitute_nested_typevars(
    annotation: str, type_resolutions: dict[str, str]
) -> str:
    """Replace TypeVar names appearing anywhere in an annotation string.

    Handles TypeVars that appear nested inside compound types such as
    ``Mapping[int | str, _ArrayT]``, where top-level union splitting does not
    reach the TypeVar.  Each TypeVar name is replaced with its bound as a
    whole-word substitution (word-boundary anchored so that a TypeVar name
    that is a prefix of a longer identifier is not accidentally replaced).

    When the bound itself is a union (e.g. ``A | B``), the replacement is
    always parenthesised. This function only runs after ``resolve_for_runtime``
    has expanded top-level union members, so every TypeVar reaching here is
    nested inside a compound type.
    """
    for tv_name, tv_bound in type_resolutions.items():
        if tv_name == tv_bound:
            # Unresolvable TypeVar
            continue
        pattern = re.compile(r"\b" + re.escape(tv_name) + r"\b")
        # A union bound is always parenthesised here: this function only runs
        # on annotations whose top-level union members have already been
        # expanded, so every match is nested inside a compound type and an
        # unparenthesised union would widen the surrounding type.
        replacement = f"({tv_bound})" if " | " in tv_bound else tv_bound
        annotation = pattern.sub(replacement, annotation)
    return annotation


def resolve_for_runtime(
    annotation: str,
    type_resolutions: dict[str, str],
    stub_class_names: set[str],
    module_qualifiers: set[str] | None = None,
) -> str:
    """Resolve an annotation string for runtime compatibility.

    1. Replaces TypeVar names with their bound types (top-level and nested).
    2. Strips generic parameters from stub (PyO3) classes.
    3. Deduplicates union members while preserving order.
    """
    # Two TypeVar passes run here, and both are intentional:
    #   1. The top-level union split below expands TypeVars that are whole
    #      union members. This produces the readable, unparenthesised form
    #      (e.g. a bare ``_VT`` annotation becomes ``int | float``) and lets
    #      union members be flattened and deduplicated.
    #   2. _substitute_nested_typevars (called further down) catches TypeVars
    #      nested inside compound types, which the top-level split cannot
    #      reach; those are always parenthesised.
    parts = _split_top_level_union(annotation)

    # Expand top-level TypeVars to their bounds (which may themselves be unions)
    expanded: list[str] = []
    for part in parts:
        part = part.strip()
        if part in type_resolutions:
            for bound_part in _split_top_level_union(type_resolutions[part]):
                expanded.append(bound_part.strip())
        else:
            expanded.append(part)

    # Re-join before handling nested substitutions so compound types are intact
    rejoined = " | ".join(expanded)

    # Substitute TypeVars that appear nested inside compound types (e.g. inside
    # Mapping[...] or tuple[...]) and were not reached by top-level splitting
    rejoined = _substitute_nested_typevars(rejoined, type_resolutions)

    # After TypeVar/alias expansion, stub class names may appear with subscripts
    # (e.g. ``Global[(np.ndarray[...])]``) inside compound types.  PyO3 classes
    # are not subscriptable at runtime, so strip those subscripts everywhere.
    # Module-qualified references (e.g. ``source_scope.Global[...]``) are handled
    # via module_qualifiers.
    rejoined = strip_nested_stub_generics(rejoined, stub_class_names, module_qualifiers)

    # Strip generic params from stub classes and split again for deduplication
    final_parts = _split_top_level_union(rejoined)
    stripped = [_strip_stub_generics(p.strip(), stub_class_names) for p in final_parts]

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for part in stripped:
        if part not in seen:
            seen.add(part)
            unique.append(part)

    return " | ".join(unique) if len(unique) > 1 else unique[0]


def _resolve_annotations_for_runtime(
    items: list[T],
    type_resolutions: dict[str, str],
    stub_class_names: set[str],
    module_qualifiers: set[str] | None = None,
) -> None:
    """Post-process all annotations in signature items for runtime compatibility."""
    for item in items:
        new_params: list[tuple[str, str, str, str]] = []
        for name, annotation, default, kind in item.params:
            resolved = resolve_for_runtime(
                annotation, type_resolutions, stub_class_names, module_qualifiers
            )
            new_params.append((name, resolved, default, kind))
        item.params = new_params
        item.return_annotation = resolve_for_runtime(
            item.return_annotation,
            type_resolutions,
            stub_class_names,
            module_qualifiers,
        )


def find_imported_module_names(tree: ast.Module) -> set[str]:
    """Collect ``from X import Y`` names that are used as module qualifiers.

    A name is treated as a sub-module qualifier only when it is both:

    1. imported through a ``from X import Y`` (``ast.ImportFrom``) statement, and
    2. used somewhere in the file as the base of an attribute access, as in
       ``name.something``.

    This is the dotted-prefix form that shows up in qualified annotations
    such as ``source_scope.Global[...]``, where the subscript must be
    stripped because the referenced class is a PyO3 type that is not
    subscriptable at runtime.

    Lowercase-aliased non-module imports (``from typing import Mapping as
    mapping``), imported functions and constants, and imported TypeVars are
    therefore not misclassified, because they are used bare or subscripted.
    Plain ``import X`` / ``import X as Y`` statements are
    excluded because the name is not introduced by an ``ImportFrom``; this
    keeps library aliases such as ``np`` from being treated as sub-module
    qualifiers and prevents library generics like ``np.ndarray[...]`` from
    being stripped.
    """
    imported_from_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_name = alias.asname if alias.asname else alias.name
                if imported_name:
                    imported_from_names.add(imported_name)

    # Walk the whole tree, not just module-level statements: a qualifier such
    # as ``source_scope.Global[...]`` appears inside class and method bodies.
    used_as_attribute_base: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            used_as_attribute_base.add(node.value.id)

    return imported_from_names & used_as_attribute_base


def _expand_self_return(
    method: MethodInfo,
    class_bases: dict[str, list[str]],
    class_method_names: dict[str, set[str]],
) -> list[MethodInfo]:
    """Replace a ``Self`` return type with the class it stands for.

    Every subclass that inherits the method gets a signature with its name.
    """
    if method.return_annotation != "Self":
        return [method]

    inheriting = [
        subclass
        for subclass in _get_all_subclasses(method.class_name, class_bases)
        if method.method_name not in class_method_names[subclass]
    ]
    expanded: list[MethodInfo] = []
    for class_name in [method.class_name, *inheriting]:
        info = MethodInfo(
            class_name, method.method_name, method.is_static, method.is_property
        )
        info.params = list(method.params)
        info.set_return_annotation(class_name)
        expanded.append(info)
    return expanded


def parse_stub_file(stub_path: Path) -> tuple[list[MethodInfo], list[FunctionInfo]]:
    """Parse the stub file and extract all method and function signatures.

    Merges overloads, expands Self, resolves TypeVars/aliases, and strips
    stub generics for runtime compatibility.
    """
    tree = ast.parse(stub_path.read_text(encoding="utf-8"), filename=str(stub_path))

    type_resolutions = find_type_resolutions(tree)
    class_bases, class_method_names = _collect_class_hierarchy(tree)
    imported_module_names = find_imported_module_names(tree)

    def returns_unresolvable_typevar(item: SignatureInfo) -> bool:
        ret = item.return_annotation
        return type_resolutions.get(ret) == ret

    methods: list[MethodInfo] = []
    functions: list[FunctionInfo] = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                method = parse_method_def(item, node.name)
                if method is not None and not returns_unresolvable_typevar(method):
                    methods.extend(
                        _expand_self_return(method, class_bases, class_method_names)
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func = parse_module_function_def(node)
            if func is not None and not returns_unresolvable_typevar(func):
                functions.append(func)

    # Merge overloads and resolve for runtime
    merged_methods = _merge_overloads(methods)
    merged_functions = _merge_overloads(functions)

    stub_class_names = set(class_bases)
    if type_resolutions or stub_class_names or imported_module_names:
        _resolve_annotations_for_runtime(
            merged_methods, type_resolutions, stub_class_names, imported_module_names
        )
        _resolve_annotations_for_runtime(
            merged_functions, type_resolutions, stub_class_names, imported_module_names
        )

    return merged_methods, merged_functions


def generate_signatures_file(
    methods: list[MethodInfo], functions: list[FunctionInfo]
) -> str:
    """Generate the complete _signatures.py file content."""
    has_methods = len(methods) > 0
    has_functions = len(functions) > 0

    gen = SignatureFileGenerator()
    gen.add_header(has_methods=has_methods, has_functions=has_functions)
    gen.start_patch_function(has_methods=has_methods)

    for method in methods:
        gen.add_method_patch(method.generate_wrap_call())
    for func in functions:
        gen.add_method_patch(func.generate_wrap_call())

    return gen.generate()


def _generate_and_write(
    output: Path,
    methods: list[MethodInfo],
    functions: list[FunctionInfo],
    check: bool,
) -> int:
    """Generate a _signatures.py file and either write or check it.

    Returns 0 on success, 1 on failure.
    """
    content = generate_signatures_file(methods, functions)

    # Validate generated code has valid syntax
    try:
        _ = compile(content, "<generated>", "exec")
    except SyntaxError as e:
        print(f"Generated code has syntax error: {e}")
        return 1

    content = format_generated_code(content)

    if check:
        if output.exists():
            current_content = output.read_text(encoding="utf-8")
            if current_content == content:
                print(f"  OK {output} is up to date")
                return 0
            else:
                print(f"  FAIL {output} is out of sync")
                return 1
        else:
            print(f"  FAIL {output} does not exist")
            return 1
    else:
        _ = output.parent.mkdir(parents=True, exist_ok=True)
        _ = output.write_text(content, encoding="utf-8")
        print(f"  Generated {output} ({len(content)} bytes)")
        return 0


def main(package_dir: Path, check: bool = False) -> int:
    """Generate or check the runtime signatures and docstrings of all submodules.

    Args:
        package_dir: Root of the Python package containing .pyi stubs.
        check: If True, check if outputs match what would be generated.

    Returns:
        0 on success, 1 on failure
    """
    stubs = sorted(package_dir.rglob("*.pyi"))
    if not stubs:
        print("ERROR: No stubs found")
        return 1

    print(f"Found {len(stubs)} stub files")

    failures = 0

    for pyi_path in stubs:
        output = pyi_path.parent / "_signatures.py"
        rel_path = pyi_path.relative_to(package_dir)

        methods, functions = parse_stub_file(pyi_path)

        docstrings_out = pyi_path.parent / "_docstrings.py"
        if check:
            if not check_docstrings_file(pyi_path, docstrings_out):
                print(f"  FAIL {docstrings_out} out of sync")
                failures += 1
        else:
            write_docstrings_file(pyi_path, docstrings_out)

        if not methods and not functions:
            print(f"\n{rel_path}: no methods or functions found, skipping")
            continue

        class_names = sorted({m.class_name for m in methods})
        func_names = sorted({f.function_name for f in functions})
        print(
            f"\n{rel_path}: {len(methods)} methods ({', '.join(class_names)}), "
            + f"{len(functions)} functions ({', '.join(func_names)})"
        )

        failures += _generate_and_write(output, methods, functions, check)

    if check and failures > 0:
        print(f"\n{failures} file(s) out of sync")
        return 1

    if failures > 0:
        return 1

    print("\nDone!")
    return 0


def cli() -> int:
    """Command-line interface entry point."""
    parser = argparse.ArgumentParser(
        description="Generate the runtime signatures and docstrings from stub files"
    )
    _ = parser.add_argument(
        "package_dir",
        type=Path,
        help="Root of the Python package containing .pyi stubs",
    )
    _ = parser.add_argument(
        "--check",
        action="store_true",
        help="Check if generated files match current stubs (exit 1 if different)",
    )
    args = parser.parse_args()
    return main(package_dir=args.package_dir, check=args.check)
