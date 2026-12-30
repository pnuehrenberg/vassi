"""Copy the source code of a search space next to the journal of a study.

The journal of a study contains the settings of each trial and the bounds of its
parameters. It does not contain the conditions between parameters or the code that
computed the bounds.
:func:`~vassi.optimization.snapshot_search_space` therefore copies the module
that defines the search space, and records the version of vassi and the git
commit. You can then find the code that belongs to a study on disk.

Only this one module is copied. For the modules that it imports, use the
recorded version and commit.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from vassi.optimization.pipeline import ParamsPipeline

SOURCE_NAME = "search_space_source.py"
METADATA_NAME = "search_space_metadata.json"

_GitCommitSource = Literal[
    "repository", "git_unavailable", "git_failed", "empty_output", "no_source_file"
]
"""How the ``git_commit`` of a snapshot was obtained, or why it is missing."""


def _resolve_version() -> str | None:
    """Return the installed version of vassi, or ``None`` if it is unknown.

    A source checkout without installed metadata does not have a version. This
    must not stop a run and does not raise an error.
    """
    try:
        return importlib.metadata.version("vassi")
    except importlib.metadata.PackageNotFoundError:
        return None


def _resolve_git_commit(source_path: Path) -> tuple[str | None, _GitCommitSource]:
    """Return the git commit of a source file, and how it was obtained.

    A missing commit must not stop a run and does not raise an error. ``git`` can
    be missing from ``PATH`` in a SLURM job, or the file can be outside a
    repository. The commit is then ``None``, and the second element of the pair
    gives the reason.
    """
    try:
        completed = subprocess.run(
            ["git", "-C", source_path.parent, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None, "git_unavailable"
    if completed.returncode != 0:
        return None, "git_failed"
    commit = completed.stdout.strip()
    if not commit:
        return None, "empty_output"
    return commit, "repository"


def _read_source(params_cls: type[ParamsPipeline]) -> tuple[Path, bytes] | None:
    """Return the path and the content of the file that defines ``params_cls``.

    The result is ``None`` without a readable file, as for a class from a notebook.
    """
    try:
        located = inspect.getsourcefile(params_cls)
        return None if located is None else (Path(located), Path(located).read_bytes())
    except (OSError, TypeError):
        # getsourcefile raises TypeError for a module without a file.
        return None


def snapshot_search_space(
    params_cls: type[ParamsPipeline], directory: Path | str
) -> dict[str, object]:
    """Save the source code of a search space, with its version and git commit.

    The function writes two files to ``directory`` and replaces earlier ones.
    ``search_space_source.py`` is an exact copy of the module that defines
    ``params_cls``. ``search_space_metadata.json`` contains the name of the class, the
    path of the source file and its SHA-256 digest (a checksum of the content), the
    installed version of vassi, the git commit of the repository with the source, and
    the time of the snapshot. The version and the commit are ``None`` if they cannot
    be determined.

    A class that was defined in a notebook or an interactive session does not have a
    source file. Only the metadata are then written, with ``None`` for the path, the
    digest and the commit. An earlier ``search_space_source.py`` is deleted.

    ``git_commit_source`` in the metadata is the source of the commit, or the reason
    why it is ``None``:

    - ``"repository"``: ``git`` returned a commit.
    - ``"git_unavailable"``: ``git`` is not on ``PATH``, or did not finish within
      ten seconds.
    - ``"git_failed"``: ``git`` returned an error, usually because the source is
      not in a repository.
    - ``"empty_output"``: ``git`` returned neither an error nor a commit.
    - ``"no_source_file"``: the class does not have a source file.

    Args:
        params_cls: The :class:`~vassi.optimization.ParamsPipeline` subclass
            that defines the search space.
        directory: Directory for the two files. It is created if it does not exist.

    Returns:
        The metadata, as in the JSON file.

    Raises:
        OSError: If ``directory`` cannot be created or written to.

    Example:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from vassi.optimization import ParamsPipeline, snapshot_search_space
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     metadata = snapshot_search_space(ParamsPipeline, Path(directory))
        ...     sorted(path.name for path in Path(directory).iterdir())
        ['search_space_metadata.json', 'search_space_source.py']
        >>> sorted(metadata)[:3]
        ['captured_at', 'git_commit', 'git_commit_source']
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source_copy = directory / SOURCE_NAME
    source_path = digest = commit = None
    commit_source: _GitCommitSource = "no_source_file"
    source = _read_source(params_cls)
    if source is None:
        source_copy.unlink(missing_ok=True)
    else:
        source_path, content = source
        digest = hashlib.sha256(content).hexdigest()
        commit, commit_source = _resolve_git_commit(source_path)
        _ = source_copy.write_bytes(content)
    metadata: dict[str, object] = {
        "params_class": f"{params_cls.__module__}.{params_cls.__qualname__}",
        "source_path": source_path and str(source_path),
        "source_sha256": digest,
        "vassi_version": _resolve_version(),
        "git_commit": commit,
        "git_commit_source": commit_source,
        "captured_at": datetime.now(UTC).isoformat(),
    }
    text = json.dumps(metadata, indent=2, sort_keys=True)
    _ = (directory / METADATA_NAME).write_text(text, encoding="utf-8")
    return metadata
