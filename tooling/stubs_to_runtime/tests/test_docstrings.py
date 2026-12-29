from __future__ import annotations

import ast
from pathlib import Path

from stubs_to_runtime.docstrings import (
    check_docstrings_file,
    extract_docstrings,
    render_docstrings_file,
    write_docstrings_file,
)
from stubs_to_runtime.generate import main


def _docstrings_of(content: str) -> dict[str, str]:
    """Parse the DOCSTRINGS dict out of a rendered _docstrings.py.

    Walks the ast.Dict node, without running the code.
    """
    tree = ast.parse(content)
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "DOCSTRINGS"
            and isinstance(node.value, ast.Dict)
        ):
            result: dict[str, str] = {}
            for key_node, val_node in zip(
                node.value.keys, node.value.values, strict=True
            ):
                assert isinstance(key_node, ast.Constant)
                assert isinstance(val_node, ast.Constant)
                key = key_node.value
                value = val_node.value
                assert isinstance(key, str)
                assert isinstance(value, str)
                result[key] = value
            return result
    raise AssertionError("no DOCSTRINGS assignment found")


def test_extract_docstrings_covers_module_class_method_property_function(
    tmp_path: Path,
) -> None:
    stub = tmp_path / "__init__.pyi"
    _ = stub.write_text(
        '''\
"""Module summary."""

class Schema:
    """Class summary."""
    @staticmethod
    def from_file(path: str) -> Schema:
        """from_file summary."""
    @property
    def keys(self) -> list[str]:
        """keys summary."""

def helper(x: int) -> int:
    """helper summary."""
''',
        encoding="utf-8",
    )
    docs = extract_docstrings(stub)
    assert docs["__module__"] == "Module summary."
    assert docs["Schema"] == "Class summary."
    assert docs["Schema.from_file"] == "from_file summary."
    assert docs["Schema.keys"] == "keys summary."
    assert docs["helper"] == "helper summary."


def test_extract_docstrings_omits_symbols_without_a_docstring(tmp_path: Path) -> None:
    stub = tmp_path / "__init__.pyi"
    _ = stub.write_text("class Bare:\n    def m(self) -> None: ...\n", encoding="utf-8")
    assert extract_docstrings(stub) == {}


def test_render_docstrings_file_emits_a_parsable_docstrings_dict() -> None:
    content = render_docstrings_file(
        {"Schema": "Line one.\nLine two.", "Schema.from_file": "Reads a schema."},
    )
    assert "AUTO-GENERATED" in content
    assert "DO NOT EDIT" in content
    assert _docstrings_of(content) == {
        "Schema": "Line one.\nLine two.",
        "Schema.from_file": "Reads a schema.",
    }


def test_write_docstrings_file_produces_a_parsable_file(tmp_path: Path) -> None:
    pkg = tmp_path / "demo"
    pkg.mkdir()
    _ = (pkg / "__init__.pyi").write_text(
        'class A:\n    """A doc."""\n    def m(self) -> None: ...\n',
        encoding="utf-8",
    )
    out = pkg / "_docstrings.py"
    write_docstrings_file(pkg / "__init__.pyi", out)
    assert out.exists()
    assert _docstrings_of(out.read_text(encoding="utf-8")) == {"A": "A doc."}


def test_check_docstrings_file_detects_staleness(tmp_path: Path) -> None:
    stub = tmp_path / "__init__.pyi"
    _ = stub.write_text('class A:\n    """A doc."""\n', encoding="utf-8")
    out = tmp_path / "_docstrings.py"
    write_docstrings_file(stub, out)
    assert check_docstrings_file(stub, out) is True
    _ = stub.write_text('class A:\n    """A doc CHANGED."""\n', encoding="utf-8")
    assert check_docstrings_file(stub, out) is False


def test_generate_main_produces_docstrings_for_module_only_submodule(
    tmp_path: Path,
) -> None:
    """A submodule without a public class or function gets its module docstring."""
    pkg = tmp_path / "mypkg"
    pkg.mkdir()
    # Module-only stub: has a module docstring, no public class or function.
    _ = (pkg / "__init__.pyi").write_text(
        '"""Top-level package description."""\n\nfrom . import submod\n',
        encoding="utf-8",
    )
    submod = pkg / "submod"
    submod.mkdir()
    _ = (submod / "__init__.pyi").write_text(
        '"""Submodule with only a module docstring."""\n',
        encoding="utf-8",
    )

    result = main(pkg, check=False)
    assert result == 0

    docstrings_out = submod / "_docstrings.py"
    assert docstrings_out.exists(), (
        "_docstrings.py was not generated for module-only submodule"
    )
    content = docstrings_out.read_text(encoding="utf-8")
    docs = _docstrings_of(content)
    assert "__module__" in docs, "__module__ key missing from _docstrings.py"
    assert docs["__module__"] == "Submodule with only a module docstring."
