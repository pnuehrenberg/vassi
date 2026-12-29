"""Start the runners of this package with ``mpiexec``."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Final

import pytest

from tests._paths import PYTHON

needs_mpi: Final = pytest.mark.skipif(
    os.environ.get("VASSI_RUN_MPI_TESTS") != "1",
    reason="MPI tests opt-in via VASSI_RUN_MPI_TESTS=1",
)


def launch(
    runner: str, *arguments: object, ranks: int, timeout_seconds: float = 120.0
) -> int:
    """Run a module of this package on several ranks and return the exit code.

    The test is skipped if mpi4py or ``mpiexec`` is missing.
    """
    _ = pytest.importorskip("mpi4py")
    if shutil.which("mpiexec") is None:
        pytest.skip("mpiexec not on PATH")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PYTHON) + os.pathsep + env.get("PYTHONPATH", "")
    module = f"tests._mpi.{runner}"
    command = ["mpiexec", "-n", ranks, sys.executable, "-m", module, *arguments]
    completed = subprocess.run(
        [str(part) for part in command], env=env, timeout=timeout_seconds, check=False
    )
    return completed.returncode
