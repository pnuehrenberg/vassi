"""Check that a worker process can receive the arguments of a call."""

from __future__ import annotations

from collections.abc import Mapping
from multiprocessing.reduction import ForkingPickler


def require_sendable(arguments: Mapping[str, object]) -> None:
    """Raise an error for the first argument that cannot be sent to a worker.

    Call this before the pool opens. If the pool itself fails to pickle a task,
    its error does not name the argument, and the interpreter may not exit
    afterwards.

    Args:
        arguments: The values by the name of their argument.

    Raises:
        TypeError: If a value cannot be pickled. The message names it.
    """
    for argument, value in arguments.items():
        try:
            _ = ForkingPickler.dumps(value)
        except Exception as exc:
            name, hint = argument, "Define it at the top level of a module"
            if argument == "param_defaults":
                name, hint = "PARAM_DEFAULTS", "Assign numbers, strings and lists to it"
            elif argument == "group_by":
                hint = "Name its blocks with numbers, strings or tuples"
            msg = f"{name} cannot be sent to a worker process: {exc}. {hint}."
            raise TypeError(msg) from exc
