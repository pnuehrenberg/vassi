"""Keep the results of finished runs in a folder, with one JSON file for each run."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from vassi._files import write_file
from vassi.optimization._descriptions import Json, described


def run_file(folder: Path, arguments: Mapping[str, object]) -> Path:
    """Return the path for the result of a run with these arguments.

    The name of the file is a digest of the arguments. It is the same when a script
    is started again.

    Raises:
        TypeError: If an argument contains a value that does not have the same
            description after a new start, such as a lambda.
    """
    descriptions: dict[str, str] = {}
    for name, value in arguments.items():
        try:
            description = described(value, other=_refused)
            descriptions[name] = json.dumps(description, sort_keys=True)
        except TypeError as error:
            msg = (
                f"{name} cannot be recorded in the folder at storage_path: {error}. "
                "Use numbers and strings of Python, True, False, None, lists, sets, "
                "dicts, enums, dataclasses, classifiers with get_params, and "
                "functions and classes that are defined at the top level of a module."
            )
            raise TypeError(msg) from error
    digest = hashlib.sha256(json.dumps(descriptions).encode()).hexdigest()
    return folder / f"{digest}.json"


def _refused(value: object) -> Json:
    msg = f"got {value!r} of type {type(value).__name__}"
    raise TypeError(msg)


def write_result(path: Path, result: object) -> None:
    """Write a result. A call that is stopped does not leave half of it."""
    write_file(path, json.dumps(result))
