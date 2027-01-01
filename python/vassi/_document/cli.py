"""The command ``vassi document``, which calls :func:`~vassi.document`.

Every target is a string, the name of a guide or the path of a symbol.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

from . import document
from .introspect import completions_for, paths_ending_in
from .taskmap import prompt_ids


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Add the arguments of the subcommand and the function that runs it."""
    parser.description = (
        "Print guides and pages of the reference as text, for an AI agent "
        "or to read them yourself. Without a target, print an overview of "
        "the guides and modules, with instructions for an AI agent."
    )
    _ = parser.add_argument(
        "targets",
        nargs="*",
        help=(
            "Names of guides, such as sampling, and paths of modules, classes, "
            "functions or methods, such as vassi.containers.dataset. The end of "
            "a path is enough if only one documented path ends in it and no "
            "guide has this name."
        ),
    )
    _ = parser.add_argument(
        "--index",
        action="store_true",
        help=(
            "Shorten every page to the signatures and the first sentence, about "
            "a sixth of the text. The description of a class that is itself a "
            "target is not shortened. List a module or class this way first, and "
            "then print the functions and methods that you need without this "
            "option."
        ),
    )
    _ = parser.add_argument(
        "-r",
        "--recurse",
        action="store_true",
        help=(
            "Include all submodules of a package. The text can be very long. "
            "Combine this option with --index."
        ),
    )
    _ = parser.add_argument(
        "--clipboard",
        action="store_true",
        help=(
            "Copy the text to the clipboard and do not print it, for example "
            "for a chat that cannot run commands. Without a clipboard, the text "
            "is printed."
        ),
    )
    _ = parser.add_argument(
        "--output",
        metavar="FILE",
        default=None,
        help="Write the text to FILE and do not print it.",
    )
    parser.set_defaults(func=_run_document)


def _stdout_fallback(text: str, reason: str) -> None:
    print(
        f"clipboard unavailable ({reason}); writing the bundle to stdout instead:",
        file=sys.stderr,
    )
    print(text)


def _serve_clipboard_in_background(text: str) -> None:
    """Fork a detached helper that serves the clipboard until it is replaced.

    On Wayland and X11, the process that copied a text has to keep running to serve
    it. The command ends at once and leaves this to a grandchild in a session of its
    own, which blocks in ``clipboard_serve`` until the clipboard changes.
    """
    from ..core import clipboard_serve

    if os.fork() > 0:
        return  # the foreground returns immediately
    _ = os.setsid()
    if os.fork() > 0:
        os._exit(0)  # detach: the grandchild is reparented to init
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        _ = os.dup2(devnull, fd)
    try:
        clipboard_serve(text)
    except RuntimeError:
        pass
    os._exit(0)


def _to_clipboard(text: str) -> None:
    from ..core import clipboard_available, clipboard_set

    if not clipboard_available():
        _stdout_fallback(text, "no backend")
        return
    if not sys.platform.startswith("linux"):
        # On macOS and Windows, the system keeps the copy after this process ends.
        try:
            clipboard_set(text)
        except RuntimeError as err:
            _stdout_fallback(text, str(err))
        return
    _serve_clipboard_in_background(text)


_MISS = re.compile(r"'([^']+)' not found in ([A-Za-z_][\w.]*)")
_UNKNOWN = re.compile(r"'([^']+)' is neither the name of a guide")


def _suggestions(message: str) -> list[str]:
    """Collect the qualified paths a failed target could have named."""
    miss = _MISS.search(message)
    if miss is not None:
        name, module = miss.groups()
        return paths_ending_in(name, module.split(".", 1)[0])
    unknown = _UNKNOWN.search(message)
    if unknown is None:
        return []
    return completions_for(unknown.group(1))


def _run_document(args: argparse.Namespace) -> int:
    output: bool | str = False if args.output is None else args.output
    try:
        text = document(
            *args.targets, index=args.index, recurse=args.recurse, output=output
        )
    except ValueError as err:
        print(f"vassi document: {err}", file=sys.stderr)
        suggestions = _suggestions(str(err))
        for path in suggestions:
            print(f"  did you mean: {path}", file=sys.stderr)
        if not suggestions and _UNKNOWN.search(str(err)):
            print(
                f"  The guides are {', '.join(prompt_ids())}.\n"
                + "  Run `vassi document` without a name for an overview.",
                file=sys.stderr,
            )
        return 2
    try:
        if args.clipboard:
            _to_clipboard(text)
        elif args.output is None:
            print(text)
    except UnicodeEncodeError:
        print(
            "vassi document: the encoding of the output lacks characters of this text. "
            + "Write the text to a file with --output FILE, or set the environment "
            + "variable PYTHONUTF8=1.",
            file=sys.stderr,
        )
        return 2
    return 0
