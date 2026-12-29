"""Run the examples in the docstrings of all stubs and modules.

Many examples take their inputs from ``vassi.doc_fixtures``, and a changed
fixture changes the output they show.
"""

from __future__ import annotations

import ast
import doctest
import re
from pathlib import Path

import pytest

from vassi._document.introspect import package_root

_GENERATED = {"_docstrings.py", "_signatures.py"}
_SOURCES = sorted(
    path
    for path in package_root().rglob("*.py*")
    if path.suffix in {".py", ".pyi"} and path.name not in _GENERATED
)
# doctest makes no example of a prompt that holds only a comment
_PROMPT = re.compile(r"^ *>>> (?!#)", re.MULTILINE)


def _examples(path: Path) -> list[doctest.DocTest]:
    parser = doctest.DocTestParser()
    tests: list[doctest.DocTest] = []

    def collect(node: ast.AST, scope: str) -> None:
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if not isinstance(node, ast.Module):
                scope = f"{scope}.{node.name}"
            if docstring := ast.get_docstring(node):
                line = node.body[0].lineno - 1
                test = parser.get_doctest(docstring, {}, scope, str(path), line)
                if test.examples:
                    tests.append(test)
        for child in ast.iter_child_nodes(node):
            collect(child, scope)

    module = path.relative_to(package_root()).with_suffix("")
    scope = ".".join(part for part in module.parts if part != "__init__")
    collect(ast.parse(path.read_text(encoding="utf-8")), scope or "vassi")
    return tests


_EXAMPLES = {path: _examples(path) for path in _SOURCES}


def test_every_prompt_is_collected() -> None:
    written = {
        path: len(_PROMPT.findall(path.read_text(encoding="utf-8")))
        for path in _SOURCES
    }
    collected = {
        path: sum(len(test.examples) for test in tests)
        for path, tests in _EXAMPLES.items()
    }
    assert collected == written


def test_no_example_is_skipped() -> None:
    skipped = {
        test.name
        for tests in _EXAMPLES.values()
        for test in tests
        if any(example.options.get(doctest.SKIP) for example in test.examples)
    }
    assert not skipped


@pytest.mark.parametrize(
    "example",
    [example for examples in _EXAMPLES.values() for example in examples],
    ids=lambda example: example.name,
)
def test_example_runs(
    example: doctest.DocTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    report: list[str] = []
    result = doctest.DocTestRunner(verbose=False).run(example, out=report.append)
    assert result.failed == 0, "".join(report)
