"""Locate and parse the shipped .pyi stubs (the source of truth).

The runtime signature patches collapse overloads into a single unioned
signature; the .pyi keeps the full overload list and the authoritative
docstring prose, so the bundler reads from the .pyi via ``ast`` rather than
from live-object introspection.
"""

from __future__ import annotations

import ast
import copy
import inspect
from dataclasses import dataclass, field
from functools import lru_cache, reduce
from itertools import chain
from pathlib import Path
from typing import override


@dataclass
class Entry:
    """One rendered symbol: its dotted path, signatures, docstring, and kind."""

    dotted_path: str
    # "module" | "class" | "function" | "method" | "property" | "staticmethod"
    # | "classmethod" | "constant"
    kind: str
    signatures: list[str] = field(default_factory=list)
    # The return type the stub declares, from the first declaration alone;
    # `signatures` accumulates every overload. A property renders it in place
    # of a signature.
    returns: str | None = None
    docstring: str | None = None
    members: list["Entry"] = field(default_factory=list)
    # Dotted paths of the documented classes a class page inherits from.
    bases: list[str] = field(default_factory=list)


def package_root() -> Path:
    """Filesystem root of the installed ``vassi`` package."""
    return Path(__file__).resolve().parents[1]


def _source_under(root: Path, rel: tuple[str, ...]) -> Path | None:
    """The file backing a module path relative to a package root."""
    # Prefer the .pyi stub (the real signatures for the binding packages); fall
    # back to the .py source for pure-Python packages such as optimization.
    candidates = [
        root.joinpath(*rel, "__init__.pyi"),
        root.joinpath(*rel, "__init__.py"),
    ]
    if rel:
        candidates += [
            root.joinpath(*rel[:-1], rel[-1] + ".pyi"),
            root.joinpath(*rel[:-1], rel[-1] + ".py"),
        ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def locate_pyi(module_dotted: str) -> Path | None:
    """Return the source path for a dotted module, or None if there is none.

    Resolves purely on the filesystem from the package root, importing no
    submodules. A dotted path may name a package or a module; the .pyi stub is
    preferred, falling back to the .py source for pure-Python packages.
    """
    parts = module_dotted.split(".")
    if not parts or parts[0] != "vassi":
        return None
    return _source_under(package_root(), tuple(parts[1:]))


def _parse(pyi: Path) -> ast.Module:
    """Parse a stub, reusing the last parse of it while the file is unchanged.

    Following base classes reads the same stubs repeatedly, once per subclass in
    a hierarchy, so the cache is worth having. It is keyed on the modification
    time as well as the path because the bundle is read live: from a session
    that outlives a rebuild of the stubs, a cache keyed on the path alone would
    keep serving reference text for a package that no longer exists.
    """
    return _parse_at(pyi, pyi.stat().st_mtime_ns)


@lru_cache(maxsize=None)
def _parse_at(pyi: Path, _modified_ns: int) -> ast.Module:
    return ast.parse(pyi.read_text(encoding="utf-8"), filename=str(pyi))


def _package_base(module_dotted: str, pyi: Path) -> str:
    """The package a module's relative imports are resolved against."""
    if pyi.stem == "__init__":
        return module_dotted
    return module_dotted.rsplit(".", 1)[0]


def _relative_prefix(stmt: ast.ImportFrom, package_base: str) -> str | None:
    """The dotted package a ``from ... import`` statement reads from."""
    if not stmt.level:
        return stmt.module
    parts = package_base.split(".")
    climbed = parts[: len(parts) - stmt.level + 1]
    if not climbed:
        return None
    return ".".join([*climbed, stmt.module] if stmt.module else climbed)


def _import_map(tree: ast.Module, package_base: str) -> dict[str, str]:
    """Every name a stub imports, mapped to the dotted path it names.

    Base classes are written as the importing module spells them, so resolving
    ``class Schema(columnar_store.Schema)`` to its declaring module needs the
    imports that gave ``columnar_store`` its meaning in that file. An import can be in
    a ``try`` that explains a missing package.
    """
    out: dict[str, str] = {}
    statements = chain.from_iterable(
        [*stmt.body, *stmt.orelse] if isinstance(stmt, ast.Try) else [stmt]
        for stmt in tree.body
    )
    for stmt in statements:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                out[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(stmt, ast.ImportFrom):
            prefix = _relative_prefix(stmt, package_base)
            if prefix is None:
                continue
            for alias in stmt.names:
                out[alias.asname or alias.name] = f"{prefix}.{alias.name}"
    return out


def _reexported(tree: ast.Module) -> frozenset[str]:
    """Every imported name a module publishes as its own.

    Two forms count, and only these two. A name listed in ``__all__`` is
    published by any module; the redundant alias ``from m import X as X`` is the
    stub spelling of the same intent, and is what the binding packages use. A
    plain import is the module reaching for a name to use, not offering it, so a
    module that imports ``Path`` for an annotation does not thereby document it.
    """
    published = _dunder_all(tree) or set()
    out = set(published)
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            out.update(alias.name for alias in stmt.names if alias.asname == alias.name)
    declared = {
        stmt.name
        for stmt in tree.body
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    return frozenset(out - declared)


def _reroot(entry: Entry, dotted: str) -> Entry:
    """Move an entry and the members it declares onto a different path.

    Only the members carrying the old path move. A member reached by
    inheritance keeps the path of the class that declares it, which is still
    where its documentation lives.
    """
    old = entry.dotted_path
    entry.dotted_path = dotted
    for member in entry.members:
        if member.dotted_path.startswith(f"{old}."):
            _ = _reroot(member, f"{dotted}.{member.dotted_path[len(old) + 1 :]}")
    return entry


def _reexport_entry(
    tree: ast.Module,
    module_dotted: str,
    name: str,
    imports: dict[str, str],
    followed: frozenset[str],
) -> Entry | None:
    """The page for a name a module re-exports rather than declares."""
    target = imports.get(name)
    if target is None or name not in _reexported(tree):
        return None
    return _entry_for_reexport(target, f"{module_dotted}.{name}", followed)


def _entry_for_reexport(
    target: str, requested: str, followed: frozenset[str]
) -> Entry | None:
    """The page a re-exported name points at, or None when it has no page.

    The entry keeps the path of the module that declares the symbol, the same
    rule an inherited member follows. Nobody should import from a private module.
    A symbol declared there keeps the public path it was asked for instead.
    """
    if target in followed:
        return None
    parts = target.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        module_dotted = ".".join(parts[:cut])
        source = locate_pyi(module_dotted)
        if source is None:
            continue
        tree = _parse(source)
        try:
            entry = _resolve_in_tree(
                tree,
                module_dotted,
                parts[cut:],
                _import_map(tree, _package_base(module_dotted, source)),
                followed | {target},
            )
        except ValueError:
            return None
        is_private = any(part.startswith("_") for part in parts[:cut])
        return _reroot(entry, requested) if is_private else entry
    return None


def _base_dotted(
    node: ast.expr, module_dotted: str, imports: dict[str, str]
) -> str | None:
    """The dotted path a base-class expression names, if it names one.

    A bare name is either imported or declared alongside the subclass. Anything
    else (a computed base, a subscript over something other than a name) is not
    a documented class and yields None; so does a name that resolves outside
    the package, which is how ``Protocol``, ``Generic`` and ``ABC`` drop out.
    """
    while isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Name):
        return imports.get(node.id, f"{module_dotted}.{node.id}")
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        prefix = imports.get(node.value.id)
        return None if prefix is None else f"{prefix}.{node.attr}"
    return None


def _type_resolutions(tree: ast.Module) -> dict[str, ast.expr]:
    """Every private type name a module binds, to the type it means.

    A module binds one with a ``TypeVar`` call, a private assignment or a ``type``
    statement. A public type variable is left out: it is a documented name, and
    the signature keeps it.
    """
    meanings: dict[str, ast.expr] = {}
    for stmt in tree.body:
        if not isinstance(stmt, (ast.Assign, ast.TypeAlias)):
            continue
        name = _bound_name(stmt)
        if name is None or not name.startswith("_"):
            continue
        meaning: ast.expr | None = stmt.value
        if isinstance(meaning, ast.Call):
            is_variable = _called_name(meaning) == "TypeVar"
            meaning = _type_variable_meaning(meaning) if is_variable else None
        if isinstance(meaning, (ast.Name, ast.Attribute, ast.Subscript, ast.BinOp)):
            meanings[name] = meaning
    return meanings


def _type_variable_meaning(call: ast.Call) -> ast.expr | None:
    """The default of a type variable, else its bound, else its constraints.

    The signatures at run time follow the same rule. It is defined by
    ``find_type_resolutions`` in ``tooling/stubs_to_runtime``, and a change
    there has to be repeated here.
    """
    named = {keyword.arg: keyword.value for keyword in call.keywords}
    meaning = named.get("default") or named.get("bound")
    if meaning is None:
        constraints = call.args[1:]
        return _union(constraints) if constraints else None
    if isinstance(meaning, ast.Constant) and isinstance(meaning.value, str):
        return ast.parse(meaning.value, mode="eval").body
    return meaning


def _union(members: list[ast.expr]) -> ast.expr:
    """The members joined with ``|``, each one once."""
    distinct = {ast.unparse(member): member for member in members}.values()
    return reduce(lambda a, b: ast.BinOp(a, ast.BitOr(), b), distinct)


def _union_members(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return [*_union_members(node.left), *_union_members(node.right)]
    return [node]


class _PrivateTypes(ast.NodeTransformer):
    """Replaces each private type name in an annotation by the type it means."""

    def __init__(self, meanings: dict[str, ast.expr]) -> None:
        self._meanings: dict[str, ast.expr] = meanings

    @override
    def visit_Name(self, node: ast.Name) -> ast.expr:
        meaning = self._meanings.get(node.id)
        if meaning is None:
            return node
        # Without the name itself, a type that refers to itself ends here.
        others = {k: v for k, v in self._meanings.items() if k != node.id}
        return _resolved(meaning, others)

    @override
    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        members = [*_union_members(node.left), *_union_members(node.right)]
        resolved = [part for m in members for part in _union_members(self.visit(m))]
        return _union(resolved)


def _resolved(node: ast.expr, resolutions: dict[str, ast.expr]) -> ast.expr:
    """An annotation with each private type name replaced by the type it means.

    A stub names a private type for its own use, and a reader handed one has no page to
    look it up on. The copy keeps the parse cache intact.
    """
    return _PrivateTypes(resolutions).visit(copy.deepcopy(node))


def _return_annotation(
    node: ast.FunctionDef | ast.AsyncFunctionDef, resolutions: dict[str, ast.expr]
) -> str | None:
    """The return type the stub declares, or None when it omits the annotation."""
    return (
        None
        if node.returns is None
        else ast.unparse(_resolved(node.returns, resolutions))
    )


def _signature(
    node: ast.FunctionDef | ast.AsyncFunctionDef, resolutions: dict[str, ast.expr]
) -> str:
    args = ast.unparse(_resolved_args(node.args, resolutions))
    declared = _return_annotation(node, resolutions)
    return f"{node.name}({args}) -> {'None' if declared is None else declared}"


def _resolved_args(
    args: ast.arguments, resolutions: dict[str, ast.expr]
) -> ast.arguments:
    """The argument list with every declared annotation resolved.

    The copy keeps the parse cache intact: the tree is shared by every page
    read from that module, and the annotations are rewritten in place.
    """
    resolved = copy.deepcopy(args)
    for arg in ast.walk(resolved):
        if isinstance(arg, ast.arg) and arg.annotation is not None:
            arg.annotation = _resolved(arg.annotation, resolutions)
    return resolved


def _decorator_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names: set[str] = set()
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name):
            names.add(dec.id)
        elif isinstance(dec, ast.Attribute):
            names.add(dec.attr)
    return names


# Decorators that name the kind of the member they make. Without one of them a
# member is the plain method or function its position already says it is.
_KIND_DECORATORS = ("property", "staticmethod", "classmethod")


def _kind_for(node: ast.FunctionDef | ast.AsyncFunctionDef, *, in_class: bool) -> str:
    decs = _decorator_names(node)
    for kind in _KIND_DECORATORS:
        if kind in decs:
            return kind
    return "method" if in_class else "function"


def _collect_callables(
    body: list[ast.stmt],
    *,
    in_class: bool,
    prefix: str,
    resolutions: dict[str, ast.expr],
) -> list[Entry]:
    """Group consecutive same-name defs (overloads) into one Entry each."""
    entries: list[Entry] = []
    by_name: dict[str, Entry] = {}
    for stmt in body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if stmt.name.startswith("_") and not stmt.name.startswith("__"):
            continue
        entry = by_name.get(stmt.name)
        if entry is None:
            entry = Entry(
                dotted_path=f"{prefix}.{stmt.name}",
                kind=_kind_for(stmt, in_class=in_class),
                returns=_return_annotation(stmt, resolutions),
                docstring=ast.get_docstring(stmt),
            )
            by_name[stmt.name] = entry
            entries.append(entry)
        entry.signatures.append(_signature(stmt, resolutions))
        if entry.docstring is None:
            entry.docstring = ast.get_docstring(stmt)
    return entries


# Statements that bind one module-level name to a value or a type.
_Binding = ast.Assign | ast.AnnAssign | ast.TypeAlias

# Longest declared value rendered inline. This is not a line-width rule: the
# bundle already prints signatures several times longer. It is the point past
# which a value has stopped being a catalog a reader scans and become a
# structure whose docstring says more than its source would, set so that a
# catalog can grow severalfold before it is reached. Crossing it is not
# silent, which matters more than where it sits: an over-long value renders as
# ``...``, the elision a stub writes, so the reader sees that a value exists
# and was withheld.
_MAX_VALUE_CHARS = 400

# An elided value, spelled the way a stub spells one.
_ELIDED_VALUE = "..."

# A type parameter is typing machinery, not part of the documented surface.
_TYPE_PARAMETER_FACTORIES = frozenset({"TypeVar", "ParamSpec", "TypeVarTuple"})


def _bound_name(stmt: _Binding) -> str | None:
    """The name a binding statement assigns, if it assigns exactly one."""
    if isinstance(stmt, ast.TypeAlias):
        return stmt.name.id
    if isinstance(stmt, ast.AnnAssign):
        return stmt.target.id if isinstance(stmt.target, ast.Name) else None
    if len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    return target.id if isinstance(target, ast.Name) else None


def _called_name(node: ast.expr | None) -> str | None:
    """The callee name of a call expression, unqualified."""
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Name):
        return node.func.id
    return node.func.attr if isinstance(node.func, ast.Attribute) else None


# The rendered documentation gates a constant's value on
# ``ast.literal_eval(repr(value))`` succeeding. That test is unavailable here:
# this module reads source text and imports nothing, so there is no live value
# to repr, and importing every module to obtain one would let a single bad
# import take down the whole map. The test below and the length cap above are
# the source-text equivalent, and they deliberately admit a different set. A
# value computed by a call renders here as its annotation alone, where the
# rendered page shows the computed tuple. In the other direction, each built-in
# scorer publishes the full source of the call that builds it, where the
# rendered page suppresses the value outright. Neither criterion should be
# rewritten to match the other.
def _public_source(node: ast.expr) -> str | None:
    """Source text for an expression, or None if it names a private symbol.

    Keeps private implementation types out of the bundle: a value or annotation
    built from them is dropped, leaving the docstring to carry the meaning.
    """
    for child in ast.walk(node):
        # Identifiers, string constants (which also cover a quoted forward
        # reference in an annotation), keyword-argument names, and parameter
        # names. What source text cannot show is a name assembled at runtime,
        # by concatenation or through an alias bound elsewhere; nothing in the
        # walk can see those.
        if isinstance(child, ast.Name) and child.id.startswith("_"):
            return None
        if isinstance(child, ast.Attribute) and child.attr.startswith("_"):
            return None
        if isinstance(child, ast.Constant) and _is_private_text(child.value):
            return None
        if isinstance(child, ast.keyword) and _is_private_text(child.arg):
            return None
        if isinstance(child, ast.arg) and child.arg.startswith("_"):
            return None
    return ast.unparse(node)


def _is_private_text(value: object) -> bool:
    return isinstance(value, str) and value.startswith("_")


def _declared_value(node: ast.expr | None) -> str | None:
    """Source text for a declared value: dropped when private, elided when long."""
    source = None if node is None else _public_source(node)
    if source is None:
        return None
    return source if len(source) <= _MAX_VALUE_CHARS else _ELIDED_VALUE


def _declaration(stmt: _Binding, name: str) -> str | None:
    """The declaration line for a constant: its name, annotation, and value.

    None when nothing but the name survives, which the header already gives.
    """
    if isinstance(stmt, ast.TypeAlias):
        value = _declared_value(stmt.value)
        return f"type {name} = {value}" if value else f"type {name}"
    annotation = (
        _public_source(stmt.annotation) if isinstance(stmt, ast.AnnAssign) else None
    )
    value = _declared_value(stmt.value)
    if annotation is None and value is None:
        return None
    declared = f"{name}: {annotation}" if annotation else name
    return f"{declared} = {value}" if value else declared


def _attribute_docstring(body: list[ast.stmt], index: int) -> str | None:
    """The string literal following a binding, if one was authored for it."""
    following = body[index + 1] if index + 1 < len(body) else None
    if not isinstance(following, ast.Expr):
        return None
    literal = following.value
    if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
        return inspect.cleandoc(literal.value)
    return None


def _is_alias(stmt: _Binding) -> bool:
    """Whether a binding only renames a symbol that is documented elsewhere.

    A re-export such as ``Schema = _trajectory.Schema`` binds a class, which
    already has its own page; listing it again as a constant would add a line
    that says nothing.
    """
    return isinstance(stmt, ast.Assign) and isinstance(
        stmt.value, (ast.Name, ast.Attribute)
    )


def _collect_constants(body: list[ast.stmt], *, prefix: str) -> list[Entry]:
    """One Entry per public constant or type alias the body binds."""
    entries: list[Entry] = []
    for index, stmt in enumerate(body):
        if not isinstance(stmt, _Binding):
            continue
        name = _bound_name(stmt)
        if name is None or name.startswith("_"):
            continue
        if _called_name(stmt.value) in _TYPE_PARAMETER_FACTORIES:
            continue
        if _is_alias(stmt):
            continue
        declaration = _declaration(stmt, name)
        entries.append(
            Entry(
                dotted_path=f"{prefix}.{name}",
                kind="constant",
                signatures=[] if declaration is None else [declaration],
                docstring=_attribute_docstring(body, index),
            )
        )
    return entries


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef | None:
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name == name:
            return stmt
    return None


def entry_for(dotted: str, *, recurse: bool = False) -> Entry:
    """Build the Entry for a fully-dotted symbol path.

    Accepts a module, a top-level class/function, or a class member
    (``vassi.pkg.mod.Class.method``). When ``recurse`` is set and the path
    names a package, every public submodule is appended (recursively), so the
    one entry covers the whole subpackage. The default is flat, which the map
    index relies on.
    """
    # Find the longest dotted prefix that is a locatable module.
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        module_dotted = ".".join(parts[:cut])
        pyi = locate_pyi(module_dotted)
        if pyi is None:
            continue
        tail = parts[cut:]
        tree = _parse(pyi)
        imports = _import_map(tree, _package_base(module_dotted, pyi))
        entry = _resolve_in_tree(tree, module_dotted, tail, imports, frozenset())
        if recurse and not tail and pyi.stem == "__init__":
            entry.members.extend(_package_children(module_dotted, pyi.parent))
        return entry
    raise ValueError(f"{dotted!r} is neither the name of a guide nor a documented path")


def paths_ending_in(name: str, root: str) -> list[str]:
    """Collect the dotted paths under the ``root`` package that end in ``name``.

    A signature prints a type by its leaf name, so a reader who guesses the
    module wrong needs the qualified path. ``name`` is a leaf name or a longer
    dotted tail, matched whole at each dot. This walks the whole package index
    recursively.
    """
    found: set[str] = set()
    tail = f".{name}"

    def visit(entry: Entry) -> None:
        if entry.dotted_path.endswith(tail):
            found.add(entry.dotted_path)
        for member in entry.members:
            visit(member)

    visit(entry_for(root, recurse=True))
    return sorted(found)


def completions_for(target: str) -> list[str]:
    """The documented paths a target that did not resolve could have named.

    Walking the index needs the root package to be locatable; where it is not,
    the target that failed is the only thing left to report.
    """
    try:
        return paths_ending_in(target, "vassi")
    except ValueError:
        return []


def _is_package_dir(path: Path) -> bool:
    return (path / "__init__.pyi").is_file() or (path / "__init__.py").is_file()


def _package_children(package_dotted: str, package_dir: Path) -> list[Entry]:
    """Recursive entries for every public submodule under a package."""
    children: list[Entry] = []
    seen_stems: set[str] = set()
    for child in sorted(package_dir.iterdir()):
        if child.is_dir():
            if child.name.startswith("_") or not _is_package_dir(child):
                continue
            children.append(entry_for(f"{package_dotted}.{child.name}", recurse=True))
        elif child.suffix in (".pyi", ".py") and child.stem != "__init__":
            # A module may ship both a .pyi stub and a .py shim; render it once.
            if child.stem.startswith("_") or child.stem in seen_stems:
                continue
            seen_stems.add(child.stem)
            children.append(entry_for(f"{package_dotted}.{child.stem}", recurse=True))
    return children


def _resolve_in_tree(
    tree: ast.Module,
    module_dotted: str,
    tail: list[str],
    imports: dict[str, str],
    followed: frozenset[str],
) -> Entry:
    if not tail:  # the module itself
        return _module_entry(tree, module_dotted, imports, followed)
    if len(tail) == 1:
        name = tail[0]
        cls = _find_class(tree, name)
        if cls is not None:
            return _class_entry(
                cls,
                f"{module_dotted}.{name}",
                module_dotted=module_dotted,
                imports=imports,
                resolutions=_type_resolutions(tree),
            )
        candidates = _collect_callables(
            tree.body,
            in_class=False,
            prefix=module_dotted,
            resolutions=_type_resolutions(tree),
        ) + _collect_constants(tree.body, prefix=module_dotted)
        for entry in candidates:
            if entry.dotted_path.rsplit(".", 1)[-1] == name:
                return entry
        reexported = _reexport_entry(tree, module_dotted, name, imports, followed)
        if reexported is not None:
            return reexported
        raise ValueError(f"{name!r} not found in {module_dotted}")
    # tail = [Class, member]. Search the class page rather than the class body,
    # so a member reached by inheritance or by re-export resolves the way a
    # declared one does.
    member = tail[1]
    cls = _find_class(tree, tail[0])
    if cls is not None:
        page = _class_entry(
            cls,
            f"{module_dotted}.{tail[0]}",
            module_dotted=module_dotted,
            imports=imports,
            resolutions=_type_resolutions(tree),
        )
    else:
        page = _reexport_entry(tree, module_dotted, tail[0], imports, followed)
    if page is None:
        raise ValueError(f"class {tail[0]!r} not found in {module_dotted}")
    for entry in page.members:
        if entry.dotted_path.rsplit(".", 1)[-1] == member:
            return entry
    raise ValueError(f"member {member!r} not found in {module_dotted}.{tail[0]}")


def _class_entry(
    cls: ast.ClassDef,
    dotted: str,
    *,
    module_dotted: str,
    imports: dict[str, str],
    resolutions: dict[str, ast.expr],
    followed: set[str] | None = None,
) -> Entry:
    """The page for a class: its own members, then the ones it inherits.

    An inherited member keeps the path of the class that declares it, which is
    both the truth about where it lives and the path that pulls its page. A
    member the subclass declares shadows the one it overrides.
    """
    followed = set() if followed is None else followed
    followed.add(dotted)
    members = _collect_callables(
        cls.body, in_class=True, prefix=dotted, resolutions=resolutions
    )
    names = {member.dotted_path.rsplit(".", 1)[-1] for member in members}
    if "__init__" not in names:
        synthesized = _dataclass_init(cls, dotted)
        if synthesized is not None:
            members.insert(0, synthesized)
            names.add("__init__")
    bases: list[str] = []
    for base in cls.bases:
        base_dotted = _base_dotted(base, module_dotted, imports)
        if base_dotted is None or base_dotted in followed:
            continue
        followed.add(base_dotted)
        page = _base_page(base_dotted, followed)
        if page is None:
            continue
        bases.append(base_dotted)
        for inherited in page.members:
            name = inherited.dotted_path.rsplit(".", 1)[-1]
            if name in names:
                continue
            names.add(name)
            members.append(inherited)
    return Entry(
        dotted_path=dotted,
        kind="class",
        docstring=ast.get_docstring(cls),
        members=members,
        bases=bases,
    )


def _dataclass_decorator(cls: ast.ClassDef) -> ast.expr | None:
    """The ``dataclass`` decorator on ``cls``, if any, call form included."""
    for dec in cls.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = target.id if isinstance(target, ast.Name) else None
        if isinstance(target, ast.Attribute):
            name = target.attr
        if name == "dataclass":
            return dec
    return None


def _field_default(value: ast.expr | None) -> str | None:
    """The rendered default of one dataclass field, or ``None`` for none."""
    if value is None:
        return None
    is_field_call = isinstance(value, ast.Call) and (
        (isinstance(value.func, ast.Name) and value.func.id == "field")
        or (isinstance(value.func, ast.Attribute) and value.func.attr == "field")
    )
    if not is_field_call:
        return ast.unparse(value)
    assert isinstance(value, ast.Call)
    for keyword in value.keywords:
        if keyword.arg == "default":
            return ast.unparse(keyword.value)
        if keyword.arg == "default_factory":
            return f"{ast.unparse(keyword.value)}()"
    return None


def _dataclass_init(cls: ast.ClassDef, dotted: str) -> Entry | None:
    """The constructor a dataclass's fields define, as an ``__init__`` entry.

    A dataclass declares no ``__init__`` in source, so a page built from the
    AST would show no constructor and no defaults. The annotated assignments
    of the class body are the constructor's parameters, in order, each with
    the default the assignment or its ``field(...)`` call gives it.
    """
    decorator = _dataclass_decorator(cls)
    if decorator is None:
        return None
    keyword_only = isinstance(decorator, ast.Call) and any(
        keyword.arg == "kw_only"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for keyword in decorator.keywords
    )
    parameters = ["self"] + (["*"] if keyword_only else [])
    for stmt in cls.body:
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
            continue
        annotation = ast.unparse(stmt.annotation)
        if annotation.startswith("ClassVar"):
            continue
        default = _field_default(stmt.value)
        parameter = f"{stmt.target.id}: {annotation}"
        parameters.append(parameter if default is None else f"{parameter} = {default}")
    return Entry(
        dotted_path=f"{dotted}.__init__",
        kind="method",
        signatures=[f"__init__({', '.join(parameters)}) -> None"],
        returns="None",
    )


def _base_page(dotted: str, followed: set[str]) -> Entry | None:
    """The page for a base class, or None when it is not a documented one.

    A base that resolves outside the package has no page to send a reader to,
    which is how ``Protocol``, ``Generic`` and ``ABC`` drop out of both the
    inherited members and the header.
    """
    module_dotted, _, name = dotted.rpartition(".")
    pyi = locate_pyi(module_dotted)
    if pyi is None:
        return None
    tree = _parse(pyi)
    cls = _find_class(tree, name)
    if cls is None:
        return None
    return _class_entry(
        cls,
        dotted,
        module_dotted=module_dotted,
        imports=_import_map(tree, _package_base(module_dotted, pyi)),
        resolutions=_type_resolutions(tree),
        followed=followed,
    )


def first_sentence(doc: str | None) -> str:
    """First sentence of a docstring (text up to the first period).

    Every brief is one sentence with one period, which makes this exact.
    """
    if not doc:
        return ""
    text = " ".join(doc.strip().split())
    dot = text.find(". ")
    if dot != -1:
        return text[: dot + 1]
    return text if text.endswith(".") else text + "."


def _dunder_all(tree: ast.Module) -> set[str] | None:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(stmt.value, (ast.List, ast.Tuple)):
                        return {
                            el.value
                            for el in stmt.value.elts
                            if isinstance(el, ast.Constant)
                            and isinstance(el.value, str)
                        }
    return None


def _module_entry(
    tree: ast.Module,
    module_dotted: str,
    imports: dict[str, str],
    followed: frozenset[str],
) -> Entry:
    public = _dunder_all(tree)

    def is_public(name: str) -> bool:
        if public is not None:
            return name in public
        return not name.startswith("_")

    members: list[Entry] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and is_public(stmt.name):
            members.append(
                _class_entry(
                    stmt,
                    f"{module_dotted}.{stmt.name}",
                    module_dotted=module_dotted,
                    imports=imports,
                    resolutions=_type_resolutions(tree),
                )
            )
    for entry in _collect_callables(
        tree.body,
        in_class=False,
        prefix=module_dotted,
        resolutions=_type_resolutions(tree),
    ) + _collect_constants(tree.body, prefix=module_dotted):
        if is_public(entry.dotted_path.rsplit(".", 1)[-1]):
            members.append(entry)
    members.extend(_reexported_members(tree, module_dotted, imports, followed))
    return Entry(
        dotted_path=module_dotted,
        kind="module",
        docstring=ast.get_docstring(tree),
        members=members,
    )


def _reexported_members(
    tree: ast.Module,
    module_dotted: str,
    imports: dict[str, str],
    followed: frozenset[str],
) -> list[Entry]:
    """Pages for the symbols a module re-exports, in name order.

    A re-exported submodule is skipped: expanding a package into the modules
    beneath it is what ``recurse`` is for, and doing it from the re-export list
    would expand every package whether or not the caller asked.
    """
    members: list[Entry] = []
    for name in sorted(_reexported(tree)):
        target = imports.get(name)
        if target is None or locate_pyi(target) is not None:
            continue  # unresolvable, or a submodule that `recurse` covers
        entry = _entry_for_reexport(target, f"{module_dotted}.{name}", followed)
        if entry is not None:
            members.append(entry)
    return members
