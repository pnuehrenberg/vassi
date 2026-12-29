"""Enforce parity between Python stubs (source of truth) and the config DSL registry.

Every method exposed on an expression/segment/layout type in the .pyi stubs
must also be callable from the config DSL, unless explicitly allowlisted.
Drift in either direction (missing in config, or config-only) fails the test.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable

from vassi.postural_features import Layout
from vassi.postural_features.common import (
    BaseSegment,
    Segment,
    ShiftedSegment,
    StaticSegment,
)
from vassi.postural_features.expressions.static import (
    StaticPoint,
    StaticScalar,
    StaticVector,
)
from vassi.postural_features.expressions.temporal import (
    Point,
    Scalar,
    ShiftedPoint,
    ShiftedScalar,
    ShiftedVector,
    Vector,
)
from vassi.postural_features.testing import (
    registered_config_function_keywords,
    registered_config_function_params,
    registered_config_functions,
    registered_config_method_keywords,
    registered_config_method_params,
    registered_config_methods,
    registered_config_properties,
)

# ---------------------------------------------------------------------------
# Receiver type → ReceiverKind bucket
# ---------------------------------------------------------------------------

# Every expression variant dispatches to ReceiverKind::Expr in the registry.
EXPR_TYPES: tuple[type, ...] = (
    Point,
    ShiftedPoint,
    StaticPoint,
    Vector,
    ShiftedVector,
    StaticVector,
    Scalar,
    ShiftedScalar,
    StaticScalar,
)

# BaseSegment only declares `cardinality`; direction/origin/target/magnitude
# live on the three concrete subclasses. Enumerate all four to collect the
# full stub surface.
SEGMENT_TYPES: tuple[type, ...] = (BaseSegment, StaticSegment, Segment, ShiftedSegment)
LAYOUT_TYPES: tuple[type, ...] = (Layout,)

# ---------------------------------------------------------------------------
# Methods exposed in Python but intentionally NOT in config
# ---------------------------------------------------------------------------
#
# Rationale for each entry MUST be documented here so future drift does not
# silently hide behind an opaque allowlist.

EXPR_METHOD_ALLOWLIST: frozenset[str] = frozenset(
    {
        # `names` takes kwargs (depth, max_args, max_reduce_args) on the
        # Python side, but the DSL has no kwargs-on-method dispatch. A DSL
        # variant without kwargs would diverge from the Python signature.
        "names",
        # StaticScalar.constant is a special case in
        # crates/postural_features/src/config/interpreter.rs and not in the
        # registry.
        "constant",
    }
)

# Methods/properties in Python stubs → not in config registry.
SEGMENT_METHOD_ALLOWLIST: frozenset[str] = frozenset()

# Methods in config registry → not in Python stubs (reverse drift).
# Both are intentional config-only affordances:
#   - `compile`: error sentinel giving a better message than
#     AttributeError when a user calls .compile() on a segment.
#   - `define`:  attaches a name to the segment's direction node for
#     auto-generated feature aliases. Python users name the segment's
#     derived expressions directly (.magnitude().define(name)), so a
#     BaseSegment.define() binding is not strictly necessary.
SEGMENT_CONFIG_ONLY_ALLOWLIST: frozenset[str] = frozenset(
    {
        "compile",
        "define",
    }
)

LAYOUT_METHOD_ALLOWLIST: frozenset[str] = frozenset(
    {
        # Requires Python IntEnum import; config validator rejects the
        # surrounding Python syntax, so exposing this in the DSL is not possible.
        "from_enum",
    }
)

# ---------------------------------------------------------------------------
# Top-level functions in Python but intentionally NOT in config
# ---------------------------------------------------------------------------

FUNCTION_ALLOWLIST: frozenset[str] = frozenset(
    {
        # Kernel/runtime entry points. They cannot appear inside a config script.
        # Both the string and file-path variants are runtime entry points.
        "load_config_str",
        "validate_config_str",
        "load_config",
        "validate_config",
        # Python exposes these as classes with concrete constructors; config
        # models them as top-level constructor functions with matching names.
        # The test's `inspect.isclass` filter skips them on the Python side,
        # so they appear config-only. This is intentional modelling, not drift.
        # The six source constructors mirror the six cached_* cache referencers
        # one for one.
        "Layout",
        "Point",
        "Vector",
        "Scalar",
        "StaticPoint",
        "StaticVector",
        "StaticScalar",
        # Introspection accessors used by this very test (postural_features.testing).
        "registered_config_functions",
        "registered_config_methods",
        "registered_config_properties",
        "registered_config_function_params",
        "registered_config_method_params",
    }
)


def _public_methods(cls: type) -> set[str]:
    """Return stub-declared public methods and properties on `cls`.

    Excludes dunders and underscore-prefixed members. Properties are
    included because the parity check tracks the user-facing API
    surface, and the config registry must mirror both.
    """
    methods: set[str] = set()
    for name, obj in inspect.getmembers(cls):
        if name.startswith("_"):
            continue
        if callable(obj) or isinstance(obj, property):
            methods.add(name)
    return methods


def _methods_for_bucket(types: Iterable[type]) -> set[str]:
    out: set[str] = set()
    for ty in types:
        out.update(_public_methods(ty))
    return out


def _registry_methods_by_kind() -> dict[str, set[str]]:
    """Names exposed in the config DSL for each receiver kind.

    Unions methods and properties: from the parity check's perspective they
    are equal participants in the user-facing API surface. A name's
    presence matters, not its call shape. Mirrors the union in
    `_public_methods`, which counts both `callable` attributes and
    `property` descriptors.
    """
    by_kind: dict[str, set[str]] = {}
    for kind, name in registered_config_methods():
        by_kind.setdefault(kind, set()).add(name)
    for kind, name in registered_config_properties():
        by_kind.setdefault(kind, set()).add(name)
    return by_kind


# ---------------------------------------------------------------------------
# Forward drift: stub method missing from config registry
# ---------------------------------------------------------------------------


def test_expr_methods_have_config_coverage() -> None:
    stub_methods = _methods_for_bucket(EXPR_TYPES) - EXPR_METHOD_ALLOWLIST
    config_methods = _registry_methods_by_kind().get("Expr", set())
    missing = stub_methods - config_methods
    assert not missing, (
        f"Expr methods exposed in Python stubs but missing from config "
        f"registry: {sorted(missing)}. Either add them to "
        f"crates/postural_features/src/config/methods/ or to the allowlist of "
        f"this test with a documented reason."
    )


def test_segment_methods_have_config_coverage() -> None:
    stub_methods = _methods_for_bucket(SEGMENT_TYPES) - SEGMENT_METHOD_ALLOWLIST
    config_methods = _registry_methods_by_kind().get("Segment", set())
    missing = stub_methods - config_methods
    assert not missing, (
        f"Segment methods exposed in Python stubs but missing from "
        f"config registry: {sorted(missing)}."
    )


def test_layout_methods_have_config_coverage() -> None:
    stub_methods = _methods_for_bucket(LAYOUT_TYPES) - LAYOUT_METHOD_ALLOWLIST
    config_methods = _registry_methods_by_kind().get("Layout", set())
    missing = stub_methods - config_methods
    assert not missing, (
        f"Layout methods exposed in Python stubs but missing from "
        f"config registry: {sorted(missing)}."
    )


# ---------------------------------------------------------------------------
# Reverse drift: config registers something that does not exist in Python
# ---------------------------------------------------------------------------


def test_no_config_only_expr_methods() -> None:
    stub_methods = _methods_for_bucket(EXPR_TYPES)
    config_methods = _registry_methods_by_kind().get("Expr", set())
    extra = config_methods - stub_methods
    assert not extra, (
        f"Expr methods in config registry but not exposed in Python "
        f"stubs: {sorted(extra)}. Either add to PyO3 bindings or remove "
        f"from config."
    )


def test_no_config_only_segment_methods() -> None:
    stub_methods = _methods_for_bucket(SEGMENT_TYPES)
    config_methods = _registry_methods_by_kind().get("Segment", set())
    extra = config_methods - stub_methods - SEGMENT_CONFIG_ONLY_ALLOWLIST
    assert not extra, (
        f"Segment methods in config registry but not exposed in Python "
        f"stubs: {sorted(extra)}. If intentional, add to "
        f"SEGMENT_CONFIG_ONLY_ALLOWLIST with justification."
    )


def test_no_config_only_layout_methods() -> None:
    stub_methods = _methods_for_bucket(LAYOUT_TYPES)
    config_methods = _registry_methods_by_kind().get("Layout", set())
    extra = config_methods - stub_methods
    assert not extra, (
        f"Layout methods in config registry but not exposed in Python "
        f"stubs: {sorted(extra)}."
    )


def test_config_and_python_agree_on_what_is_a_property() -> None:
    """A name read without parentheses in Python is read without them in a
    config, and a method is called in both."""
    drifted: list[str] = []
    for registered, expect_property in (
        (registered_config_methods(), False),
        (registered_config_properties(), True),
    ):
        for kind, name in registered:
            members = [
                inspect.getattr_static(ty, name)
                for ty in _RECEIVER_KIND_TYPES[kind]
                if hasattr(ty, name)
            ]
            if any(isinstance(m, property) != expect_property for m in members):
                drifted.append(f"{kind}.{name}")
    assert not drifted, f"property on one side, method on the other: {drifted}"


def test_no_method_property_overlap() -> None:
    """A `(receiver_kind, name)` registered as both method and property
    would silently shadow: the property dispatch in `eval_attribute`
    wins for bare access, the method dispatch in `eval_call` wins for
    calls, and no build-time error fires. Lock the invariant on the
    Python side too. Mirrors the Rust unit test
    `methods_and_properties_have_no_key_overlap`."""
    methods = set(registered_config_methods())
    properties = set(registered_config_properties())
    overlap = methods & properties
    assert not overlap, (
        f"(receiver_kind, name) registered as both method and property: "
        f"{sorted(overlap)}"
    )


# ---------------------------------------------------------------------------
# Top-level functions
# ---------------------------------------------------------------------------


def test_top_level_functions_parity() -> None:
    """Report-only: scan all likely Python modules for top-level
    functions and diff against the config registry. Missing entries
    flag drift; extras (config-only) likewise. Designed to be loose
    about coverage (allowlist-driven) since the Python surface spans
    multiple submodules."""
    from vassi import postural_features
    from vassi.postural_features import common
    from vassi.postural_features.expressions import static as expr_static
    from vassi.postural_features.expressions import temporal as expr_temporal

    py_fns: set[str] = set()
    for mod in (
        postural_features,
        common,
        expr_static,
        expr_temporal,
    ):
        for name, obj in inspect.getmembers(mod):
            if name.startswith("_"):
                continue
            # Classes are type markers (Point, Vector, Layout, ...), not
            # callable functions.
            if inspect.isclass(obj):
                continue
            if inspect.isfunction(obj) or inspect.isbuiltin(obj):
                py_fns.add(name)

    cfg_fns: set[str] = {name for name, _ in registered_config_functions()}

    missing = py_fns - cfg_fns - FUNCTION_ALLOWLIST
    extra = cfg_fns - py_fns - FUNCTION_ALLOWLIST
    assert not missing, (
        f"Top-level Python functions missing from config registry: "
        f"{sorted(missing)}. Either add to "
        f"crates/postural_features/src/config/functions/ or to "
        f"FUNCTION_ALLOWLIST with a documented reason."
    )
    assert not extra, (
        f"Top-level config functions missing from Python API: {sorted(extra)}"
    )


# ---------------------------------------------------------------------------
# Positional-or-keyword parameter parity
#
# The runtime PyO3 API and the .pyi stubs accept every pre-`*` parameter as
# positional-or-keyword (there are no positional-only `/` markers). The config
# DSL binder mirrors that: each registered symbol declares the ordered
# positional-or-keyword parameter names it binds. These tests assert those
# declared names match the documented Python signature, so a future
# rename/reorder/add in the .pyi is caught.
# ---------------------------------------------------------------------------


def _params_of_kind(obj: object, kind: object) -> list[str] | None:
    """Ordered parameter names of `obj` with the given parameter kind,
    excluding the implicit receiver. Returns None if no signature can be
    read."""
    if not callable(obj):
        return None
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    return [
        name for name, p in sig.parameters.items() if p.kind is kind and name != "self"
    ]


def _pos_or_kw_params(obj: object) -> list[str] | None:
    """Ordered POSITIONAL_OR_KEYWORD parameter names of `obj`, excluding the
    implicit receiver. Returns None if no signature can be read."""
    return _params_of_kind(obj, inspect.Parameter.POSITIONAL_OR_KEYWORD)


def _keyword_only_params(obj: object) -> list[str] | None:
    """Ordered KEYWORD_ONLY parameter names of `obj`, the ones written after
    ``*``. Returns None if no signature can be read."""
    return _params_of_kind(obj, inspect.Parameter.KEYWORD_ONLY)


# Config functions that model Python *classes* (type-marker constructors). For
# these the documented signature is the class constructor.
_FUNCTION_CLASS_RESOLVERS: dict[str, type] = {
    "Point": Point,
    "Vector": Vector,
    "Scalar": Scalar,
    "StaticPoint": StaticPoint,
    "StaticVector": StaticVector,
    "StaticScalar": StaticScalar,
    "Layout": Layout,
}


def _resolve_function(name: str, module: str) -> object | None:
    """Resolve a registered config function name to its Python callable."""
    if name in _FUNCTION_CLASS_RESOLVERS:
        return _FUNCTION_CLASS_RESOLVERS[name]
    import importlib

    try:
        mod = importlib.import_module(module)
    except ImportError:
        return None
    return getattr(mod, name, None)


def test_function_positional_params_match_signatures() -> None:
    """Each config function's declared positional-or-keyword parameters equal
    the documented Python signature."""
    mismatches: list[str] = []
    for name, module, declared in registered_config_function_params():
        obj = _resolve_function(name, module)
        if obj is None:
            mismatches.append(f"{name}: could not resolve Python callable in {module}")
            continue
        expected = _pos_or_kw_params(obj)
        if expected is None:
            mismatches.append(f"{name}: no readable signature on {module}.{name}")
            continue
        if declared != expected:
            mismatches.append(
                f"{name} ({module}): config declares {declared}, "
                + f"Python signature is {expected}"
            )
    assert not mismatches, (
        "Config function positional-or-keyword parameters drifted from the "
        + ".pyi signatures:\n  "
        + "\n  ".join(mismatches)
    )


_RECEIVER_KIND_TYPES: dict[str, tuple[type, ...]] = {
    "Expr": EXPR_TYPES,
    "Segment": SEGMENT_TYPES,
    "Layout": LAYOUT_TYPES,
}

# Methods registered in config but not exposed on any Python class (config-only
# affordances; see SEGMENT_CONFIG_ONLY_ALLOWLIST). Skipped here because there
# is no documented Python signature to compare against.
_PARAM_PARITY_CONFIG_ONLY: frozenset[tuple[str, str]] = frozenset(
    {
        ("Segment", "compile"),
        ("Segment", "define"),
    }
)

# Methods whose one parameter has another name on another class of the receiver:
# ``Vector.multiply(scalar=...)`` and ``Scalar.multiply(other=...)``. The registry
# declares each name, and the handler accepts the one of its receiver.
_RENAMED_PARAMETER_METHODS: frozenset[tuple[str, str]] = frozenset(
    {("Expr", "multiply"), ("Expr", "divide")}
)


def test_method_positional_params_match_signatures() -> None:
    """Each config method's declared positional-or-keyword parameters match the
    documented Python signature on at least one receiver class of its kind.

    A method of ``_RENAMED_PARAMETER_METHODS`` declares the names of all classes.
    """
    mismatches: list[str] = []
    for kind, name, declared in registered_config_method_params():
        if (kind, name) in _PARAM_PARITY_CONFIG_ONLY:
            continue
        types = _RECEIVER_KIND_TYPES.get(kind)
        if types is None:
            mismatches.append(f"{kind}.{name}: unknown receiver kind")
            continue
        candidates: list[list[str]] = []
        for ty in types:
            member = inspect.getattr_static(ty, name, None)
            if member is None:
                continue
            # Resolve property/descriptor down to the underlying callable.
            target: object = member
            if isinstance(member, property):
                if member.fget is None:
                    continue
                target = member.fget
            params = _pos_or_kw_params(target)
            if params is not None:
                candidates.append(params)
        if not candidates:
            mismatches.append(f"{kind}.{name}: not found on any {kind} receiver class")
            continue
        if (kind, name) in _RENAMED_PARAMETER_METHODS:
            candidates = [sorted({param for params in candidates for param in params})]
        if declared not in candidates:
            mismatches.append(
                f"{kind}.{name}: config declares {declared}, no receiver "
                + f"class signature matches (saw {candidates})"
            )
    assert not mismatches, (
        "Config method positional-or-keyword parameters drifted from the "
        + ".pyi signatures:\n  "
        + "\n  ".join(mismatches)
    )


# ---------------------------------------------------------------------------
# Keyword-only parameter parity
# ---------------------------------------------------------------------------
#
# `params` covers only the pre-`*` names. The registry declares the keyword-only
# parameters (`cross`, `dim`, `windows`, `fill`, `exclude_nan`) separately, and
# `check_declared_keywords` enforces the declaration. These two tests compare it
# with the documented signature.


def test_function_keyword_only_params_match_signatures() -> None:
    """Each config function's declared keyword-only parameters equal the
    documented Python signature."""
    mismatches: list[str] = []
    for name, module, declared in registered_config_function_keywords():
        obj = _resolve_function(name, module)
        if obj is None:
            mismatches.append(f"{name}: could not resolve Python callable in {module}")
            continue
        expected = _keyword_only_params(obj)
        if expected is None:
            mismatches.append(f"{name}: no readable signature on {module}.{name}")
            continue
        if sorted(declared) != sorted(expected):
            mismatches.append(
                f"{name} ({module}): config declares {declared}, "
                + f"Python signature is {expected}"
            )
    assert not mismatches, (
        "Config function keyword-only parameters drifted from the .pyi "
        + "signatures:\n  "
        + "\n  ".join(mismatches)
    )


def test_method_keyword_only_params_match_signatures() -> None:
    """Each config method's declared keyword-only parameters match the
    documented signature on at least one receiver class of its kind.

    Resolved against any matching class for the same reason as the
    positional check: one shared handler serves overloads whose signatures
    differ by receiver type.
    """
    mismatches: list[str] = []
    for kind, name, declared in registered_config_method_keywords():
        if (kind, name) in _PARAM_PARITY_CONFIG_ONLY:
            continue
        types = _RECEIVER_KIND_TYPES.get(kind)
        if types is None:
            mismatches.append(f"{kind}.{name}: unknown receiver kind")
            continue
        candidates: list[list[str]] = []
        for ty in types:
            member = inspect.getattr_static(ty, name, None)
            if member is None:
                continue
            target: object = member
            if isinstance(member, property):
                if member.fget is None:
                    continue
                target = member.fget
            params = _keyword_only_params(target)
            if params is not None:
                candidates.append(params)
        if not candidates:
            mismatches.append(f"{kind}.{name}: not found on any {kind} receiver class")
            continue
        if sorted(declared) not in [sorted(c) for c in candidates]:
            mismatches.append(
                f"{kind}.{name}: config declares {declared}, no receiver "
                + f"class signature matches (saw {candidates})"
            )
    assert not mismatches, (
        "Config method keyword-only parameters drifted from the .pyi "
        + "signatures:\n  "
        + "\n  ".join(mismatches)
    )
