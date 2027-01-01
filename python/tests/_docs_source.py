"""Build the documentation from a copy of its source, once for all tests of a run.

Module name starts with ``_`` so pytest does not auto-collect it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import cache
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import override

from tests._links import require_links
from tests._paths import REPO

DOCS_SOURCE = REPO / "docs"

# References that lead nowhere, on a page that only the tests build. `select`, `array`
# and `copy` are modules of the standard library, `print` is a function.
WRONG_NAMES = {
    "class": ["select", "array", "print", "vassi.optimization.wrong.module.Stage"],
    "func": ["copy", "numpy.no_such_function"],
}
WRONG_NAMES_PAGE = "wrong_names.rst"


class Page(HTMLParser):
    """The links, the anchors and the text of an HTML page."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.links: set[str] = set()
        self.anchors: set[str] = {""}
        self._text: list[str] = []
        self.feed(path.read_text(encoding="utf-8"))

    @property
    def text(self) -> str:
        """The text on one line, with straight quotes."""
        text = " ".join("".join(self._text).split())
        return text.translate(str.maketrans("“”‘’", "\"\"''"))

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if value and name in {"href", "src"}:
                self.links.add(value)
            elif value and name == "id":
                self.anchors.add(value)

    @override
    def handle_data(self, data: str) -> None:
        self._text.append(data)


@dataclass(frozen=True)
class Site:
    """The built site: ``messages`` is what ``sphinx-build`` wrote to stderr."""

    folder: TemporaryDirectory[str]  # removed together with this object
    messages: str

    @property
    def source(self) -> Path:
        return Path(self.folder.name) / "docs"

    @property
    def root(self) -> Path:
        return Path(self.folder.name) / "out"


@cache
def build_site() -> Site:
    """Build the HTML pages without the markdown output, and report broken references.

    ``conf.py`` writes ``api/`` beside itself and finds the package relative to its
    own location. A copy of both keeps a build out of the tracked pages.
    """
    folder = TemporaryDirectory(prefix="vassi_docs_")
    require_links(Path(folder.name))
    site = Site(folder, "")
    _ = shutil.copytree(
        DOCS_SOURCE,
        site.source,
        ignore=shutil.ignore_patterns("_build"),
    )
    for name in ("python", "scripts"):
        (Path(folder.name) / name).symlink_to(REPO / name)
    wrong = [f":{role}:`{name}`" for role in WRONG_NAMES for name in WRONG_NAMES[role]]
    _ = (site.source / WRONG_NAMES_PAGE).write_text(
        "\n\n".join([":orphan:", "Wrong names\n===========", *wrong, ""])
    )
    result = subprocess.run(
        [sys.executable, "-m", "sphinx", "-q", "-E", "-n", "-j", "4"]
        + ["-D", "llms_txt_enabled=0", "-b", "html", site.source, site.root],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    return Site(folder, result.stderr)
