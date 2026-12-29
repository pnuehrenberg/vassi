"""Extract docstrings from .pyi stubs and render the runtime _docstrings.py.

The .pyi stub is the source of truth for both typing and docstrings. This
module pulls each symbol's docstring out of the stub AST and renders the
generated _docstrings.py that vassi reads at import.
"""

from __future__ import annotations

import ast
from pathlib import Path

from .code_generation import PROVENANCE, format_generated_code

#: Key used for a stub's module-level docstring.
MODULE_KEY = "__module__"


def extract_docstrings(stub_path: Path) -> dict[str, str]:
    """Return a {dotted-symbol -> docstring} map for one .pyi stub.

    Keys: ``__module__`` for the module docstring; ``ClassName`` for a class;
    ``ClassName.member`` for a method / staticmethod / property; ``func`` for a
    module-level function. Symbols without a docstring are omitted. When a name
    has several defs (overloads), the last def that carries a docstring wins.
    """
    tree = ast.parse(stub_path.read_text(encoding="utf-8"), filename=str(stub_path))
    docs: dict[str, str] = {}

    module_doc = ast.get_docstring(tree)
    if module_doc is not None:
        docs[MODULE_KEY] = module_doc

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            class_doc = ast.get_docstring(node)
            if class_doc is not None:
                docs[node.name] = class_doc
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    member_doc = ast.get_docstring(item)
                    if member_doc is not None:
                        docs[f"{node.name}.{item.name}"] = member_doc
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_doc = ast.get_docstring(node)
            if func_doc is not None:
                docs[node.name] = func_doc

    return docs


def render_docstrings_file(docstrings: dict[str, str]) -> str:
    """Render the generated _docstrings.py content for one submodule.

    Emits a ``DOCSTRINGS: dict[str, str]`` literal. Each value is written via
    ``repr()`` so multi-line docstrings are unambiguous string literals.
    """
    lines = [
        '"""Runtime docstrings extracted from the .pyi stubs.',
        "",
        *PROVENANCE,
        '"""',
        "",
        "DOCSTRINGS: dict[str, str] = {",
    ]
    for key in sorted(docstrings):
        lines.append(f"    {key!r}: {docstrings[key]!r},")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _docstrings_content(stub_path: Path) -> str:
    return format_generated_code(render_docstrings_file(extract_docstrings(stub_path)))


def write_docstrings_file(stub_path: Path, out_path: Path) -> None:
    """Generate and write _docstrings.py for one submodule's .pyi stub."""
    _ = out_path.write_text(_docstrings_content(stub_path), encoding="utf-8")


def check_docstrings_file(stub_path: Path, out_path: Path) -> bool:
    """Return True iff out_path matches what the current .pyi would generate."""
    if not out_path.exists():
        return False
    return out_path.read_text(encoding="utf-8") == _docstrings_content(stub_path)
