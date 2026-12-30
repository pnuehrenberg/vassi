"""The command ``vassi`` with its subcommands.

``vassi review`` needs the packages of the extra ``review``. Its modules are imported
only when it runs.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from io import TextIOWrapper
from pathlib import Path

from ._document import cli as document


def _configure_review(parser: argparse.ArgumentParser) -> None:
    parser.description = (
        "Browse, check and edit observations in the browser, and play back their "
        "videos. Without a file, choose the files in the interface."
    )
    _ = parser.add_argument(
        "project",
        nargs="?",
        type=Path,
        help="Project file that was saved in the interface.",
    )
    _ = parser.add_argument("--tracks", type=Path, help="Arrow file with tracks.")
    _ = parser.add_argument(
        "--observations",
        type=Path,
        nargs="+",
        default=[],
        metavar="FILE",
        help="CSV or Arrow files with one row for each observation.",
    )
    _ = parser.add_argument(
        "--videos",
        type=Path,
        help=(
            "Folder with the videos. The name of a video contains that of its group."
        ),
    )
    _ = parser.add_argument(
        "--table", metavar="NAME", help="Table that opens. Default: the first one."
    )
    _ = parser.add_argument(
        "--filter",
        action="append",
        default=[],
        dest="filters",
        metavar="COLUMN=VALUE",
        help=(
            "Show only some rows of this table, for example category=attack. Repeat "
            "the option for more columns, or for more values of a column. Columns of "
            "numbers have a range such as start=100..500, start=100.. or start=..500, "
            "with both limits included."
        ),
    )
    _ = parser.add_argument(
        "--sort",
        action="append",
        default=[],
        metavar="COLUMN[:desc]",
        help=(
            "Sort this table by a column. Repeat the option to sort the rows that are "
            "equal in the columns before it."
        ),
    )
    _ = parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Port of the server. Default: any free port.",
    )
    _ = parser.add_argument(
        "--no-browser",
        dest="browser",
        action="store_false",
        help="Print the address and do not open the browser.",
    )
    parser.set_defaults(func=_run_review)


def _run_review(args: argparse.Namespace) -> int:
    try:
        from .review._app import run
    except ImportError as error:
        print(f"vassi review: {error}", file=sys.stderr)
        return 2
    return run(
        args.project,
        tracks=args.tracks,
        observations=args.observations,
        videos=args.videos,
        table=args.table,
        filters=args.filters,
        sort=args.sort,
        port=args.port,
        browser=args.browser,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vassi")
    subparsers = parser.add_subparsers(dest="command", required=True)
    document.configure_parser(
        subparsers.add_parser(
            "document", help="Print guides and the reference for an AI agent."
        )
    )
    _configure_review(
        subparsers.add_parser(
            "review", help="Check and edit observations with their videos."
        )
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if sys.platform == "win32" and isinstance(sys.stdout, TextIOWrapper):
        # The default encoding of a pipe or a file lacks the lines of the tables.
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return int(args.func(args))
