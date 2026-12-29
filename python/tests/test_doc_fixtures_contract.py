"""Lock the doc_fixtures naming and purity contract.

The ``vassi.doc_fixtures`` sub-package's overview docstring spells
out the contract:

* One module per source sub-package whose docstring examples need
  fixtures, named to match the sub-package.
* Fixture functions named ``<concept>_<purpose>()``, lowercase
  snake_case.
* Pure functions: no I/O, no global state, no wall-clock-driven
  randomness. Each call returns a fresh object.

These tests run whatever fixture modules exist at test time, so a
violation surfaces here instead of leaking into a rendered docstring
example.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re
from collections.abc import Iterator
from types import ModuleType

import vassi.doc_fixtures

ALLOWED_SUBMODULES: frozenset[str] = frozenset(
    {
        "columnar_store",
        "trajectory",
        "tabular_intervals",
        "containers",
        "postural_features",
        "optimization",
    }
)

FIXTURE_NAME_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")


def _iter_fixture_modules() -> Iterator[tuple[str, ModuleType]]:
    """Yield (qualified_name, module) for every fixture submodule that exists."""
    for info in pkgutil.iter_modules(vassi.doc_fixtures.__path__):
        if info.ispkg:
            continue
        qualified = f"vassi.doc_fixtures.{info.name}"
        yield qualified, importlib.import_module(qualified)


def test_doc_fixtures_imports_cleanly() -> None:
    assert vassi.doc_fixtures.__doc__, (
        "vassi.doc_fixtures package overview docstring is empty"
    )


def test_doc_fixtures_submodule_names_match_source_subpackages() -> None:
    """Every fixture submodule's left-of-dot name names a real source sub-package."""
    for qualified, _ in _iter_fixture_modules():
        leaf = qualified.rsplit(".", 1)[-1]
        assert leaf in ALLOWED_SUBMODULES, (
            f"{qualified} is not a recognised source sub-package. "
            f"Allowed: {sorted(ALLOWED_SUBMODULES)}"
        )


def test_doc_fixtures_function_names_follow_concept_purpose_pattern() -> None:
    """Every public callable in a fixture submodule matches `<concept>_<purpose>()`."""
    for qualified, module in _iter_fixture_modules():
        for name, obj in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("_"):
                continue
            if getattr(obj, "__module__", None) != module.__name__:
                continue
            assert FIXTURE_NAME_RE.match(name), (
                f"{qualified}.{name} does not match the "
                f"`<concept>_<purpose>()` naming contract (lowercase "
                f"snake_case, at least one underscore)"
            )


def test_doc_fixtures_functions_carry_docstrings() -> None:
    """Every public fixture function carries a Google-style docstring."""
    for qualified, module in _iter_fixture_modules():
        for name, obj in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("_"):
                continue
            if getattr(obj, "__module__", None) != module.__name__:
                continue
            doc = obj.__doc__
            assert doc and doc.strip(), (
                f"{qualified}.{name} has no docstring; the contract "
                f"requires Google-style Args:/Returns: where applicable"
            )


def test_doc_fixtures_functions_return_fresh_objects() -> None:
    """Each call returns a new object (fixture purity / doctest isolation)."""
    for qualified, module in _iter_fixture_modules():
        for name, obj in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("_"):
                continue
            if getattr(obj, "__module__", None) != module.__name__:
                continue
            try:
                signature = inspect.signature(obj)
            except (TypeError, ValueError):
                continue
            if signature.parameters:
                continue
            first = obj()
            second = obj()
            assert first is not second, (
                f"{qualified}.{name}() returned the same object instance "
                f"on two consecutive calls; fixture functions must "
                f"produce a fresh object each call"
            )
