"""Compare the ``@pyi-doc`` comments in the Rust code with the stubs.

A comment beside a binding names the symbol and the stub with its docstring::

    // @pyi-doc:<symbol>:<path of the stub>
"""

from __future__ import annotations

import re
from importlib import import_module
from pathlib import Path

from stubs_to_runtime.docstrings import MODULE_KEY, extract_docstrings
from tests._paths import PYTHON, REPO

_COMMENT = re.compile(r"^\s*//\s*@pyi-doc:([^:\n]+):(\S+)\s*$", re.MULTILINE)

COMMENTS = {
    (path, symbol)
    for source in (REPO / "crates").glob("*/src/**/*.rs")
    for symbol, path in _COMMENT.findall(source.read_text(encoding="utf-8"))
}
DOCSTRINGS = {
    (stub.relative_to(REPO).as_posix(), symbol): docstring
    for stub in (PYTHON / "vassi").rglob("*.pyi")
    for symbol, docstring in extract_docstrings(stub).items()
}


def test_every_comment_names_a_docstring() -> None:
    assert COMMENTS
    assert not sorted(COMMENTS - DOCSTRINGS.keys())


def test_every_docstring_has_a_comment() -> None:
    assert not sorted(DOCSTRINGS.keys() - COMMENTS)


def test_the_docstrings_at_run_time_are_those_of_the_stubs() -> None:
    different: list[str] = []
    for (path, symbol), docstring in DOCSTRINGS.items():
        module = ".".join(Path(path).parent.relative_to("python").parts)
        documented: object = import_module(module)
        for name in [] if symbol == MODULE_KEY else symbol.split("."):
            documented = getattr(documented, name)
        if documented.__doc__ != docstring:
            different.append(f"{module}.{symbol}")
    assert not different
