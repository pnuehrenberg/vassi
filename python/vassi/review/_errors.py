"""Errors as texts for the user."""

import csv

from av import FFmpegError

EXPLAINED_ERRORS = (
    ArithmeticError,
    LookupError,
    OSError,
    TypeError,
    ValueError,
    FFmpegError,
    csv.Error,
)


def explain(error: Exception) -> str:
    """Text without the type or the number of an error."""
    if isinstance(error, KeyError):
        return str(error.args[0])
    if isinstance(error, OSError | FFmpegError) and error.strerror:
        return (
            f"{error.strerror}: {error.filename}" if error.filename else error.strerror
        )
    return str(error)
