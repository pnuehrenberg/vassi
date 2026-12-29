"""Check that the dependencies in ``pyproject.toml`` cover all imports."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from importlib.metadata import packages_distributions
from itertools import chain
from pathlib import Path

import vassi
from tests._paths import REPO

PACKAGE_DIR = Path(vassi.__file__).parent

#: vassi.optimization runs without mpi4py.
UNDECLARED = {"mpi4py"}


def _imported_modules() -> set[str]:
    """The top-level names of all absolute imports in the package."""
    modules: set[str] = set()
    for path in PACKAGE_DIR.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules |= {alias.name.partition(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module is not None
                modules.add(node.module.partition(".")[0])
    return modules


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def test_every_imported_package_is_declared() -> None:
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    requirements: list[str] = [
        *project["dependencies"],
        *chain(*project["optional-dependencies"].values()),
    ]
    declared = {
        _normalized(re.split(r"[^\w.-]", requirement, maxsplit=1)[0])
        for requirement in requirements
    }
    third_party = _imported_modules() - sys.stdlib_module_names - {"vassi"}
    distributions = packages_distributions()
    needed = {
        _normalized(name)
        for module in third_party - UNDECLARED
        for name in distributions.get(module, [module])
    }
    assert needed - declared == set()


def test_optimization_loads_without_optional_packages() -> None:
    blocked = ("mpi4py", "sklearn", "xgboost")
    code = (
        f"import sys; sys.modules.update(dict.fromkeys({blocked})); "
        "import vassi.optimization"
    )
    _ = subprocess.run([sys.executable, "-c", code], check=True)
