"""The pages of the built documentation are complete and lead somewhere.

``sphinx-build`` exits 0 with a broken link in a template, which it does not check,
and with a reference that it cannot resolve.
"""

from __future__ import annotations

import re
import runpy
from os.path import splitdrive
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urldefrag, urljoin, urlsplit
from zipfile import ZipFile

import pytest
from docutils.core import publish_doctree
from example_rats import write_files

from tests._docs_source import (
    DOCS_SOURCE,
    WRONG_NAMES,
    WRONG_NAMES_PAGE,
    Page,
    Site,
    build_site,
)
from tests._paths import REPO, SCRIPTS
from vassi._document import document
from vassi._document.taskmap import prompt_ids, prompts_dir
from vassi._document.views import agent_view, site_view


def _not_found(role: str, *names: str) -> set[str]:
    return {f"py:{role} reference target not found: {n} [ref.{role}]" for n in names}


# Warnings whose cause is outside of `docs`. Remove an entry when its cause is
# gone.
_KNOWN_WARNINGS = {
    # compiled classes that report `builtins` as their module
    "more than one target found for cross-reference 'Dyad'",
    "more than one target found for cross-reference 'Group'",
    "more than one target found for cross-reference 'Schema'",
    *_not_found("class", "BaseKernel", "Row", "SortedTimestampedView"),
    *_not_found("class", "StaticExpression", "UnshiftedExpression"),
    *_not_found("class", "ShiftedExpression"),
    # private names in the signatures of `vassi.optimization`
    *_not_found("class", "_Source", "vassi.optimization.params._Source"),
    *_not_found("class", "vassi.optimization.classifiers._MultiTargetEstimator"),
}

# Names that two pages describe. Sphinx reports them only when the same process
# reads both pages.
_DESCRIBED_TWICE = {
    f"duplicate object description of {name}"
    for name in ("builtins.Schema", "vassi.containers.protocols.Classifier")
}


@pytest.fixture(scope="module")
def site() -> Site:
    return build_site()


def test_every_link_leads_to_a_page(site: Site) -> None:
    pages = {
        f"/{path.relative_to(site.root).as_posix()}": Page(path)
        for path in site.root.rglob("*.html")
    }
    broken: set[tuple[str, str]] = set()
    for name, page in pages.items():
        for link in page.links:
            if urlsplit(link).scheme or link.startswith("//"):
                continue
            target, anchor = urldefrag(unquote(urljoin(name, link)))
            target = urlsplit(target).path
            if not (site.root / target[1:]).is_file() or (
                target in pages and anchor not in pages[target].anchors
            ):
                broken.add((name, link))
    assert not broken


def test_the_example_files_of_the_guides_can_be_downloaded(
    site: Site, tmp_path: Path
) -> None:
    archive = site.root / "_static" / "example_rats.zip"
    assert archive.stat().st_size < 1_000_000
    write_files(tmp_path)
    with ZipFile(archive) as files:
        assert {name: files.read(name) for name in files.namelist()} == {
            path.name: path.read_bytes() for path in tmp_path.iterdir()
        }
    # `vassi document` prints the guides, and their links need the whole address
    for name in ("import_external_tracks", "import_annotations"):
        text = (prompts_dir() / f"{name}.md").read_text(encoding="utf-8")
        links = re.findall(r"\]\(https://vassi\.readthedocs\.io/en/latest/(.*)\)", text)
        assert links == [archive.relative_to(site.root).as_posix()]


@pytest.mark.parametrize("name", SCRIPTS)
def test_a_guide_leads_to_its_script(name: str, site: Site) -> None:
    code = SCRIPTS[name].read_text(encoding="utf-8")
    assert f"https://vassi.readthedocs.io/en/latest/guides/{name}.html" in code
    page = Page(site.root / "guides" / f"{name}.html")
    # a reader needs the script, and each script that it imports
    paths = [SCRIPTS[name].with_stem(stem) for stem in _imported_scripts(code)]
    for path in (SCRIPTS[name], *paths):
        # the page shows the code, and `vassi document` prints the address
        assert " ".join(path.read_text(encoding="utf-8").split()) in page.text
        address = f"{_RAW}/{path.relative_to(REPO).as_posix()}"
        assert address in page.links
        assert address in document(name)
    assert "literalinclude" not in document(name)


_RAW = "https://raw.githubusercontent.com/pnuehrenberg/vassi/main"


def _imported_scripts(code: str) -> list[str]:
    modules = re.findall(r"^from (\w+) import", code, re.MULTILINE)
    return [name for name in modules if (REPO / "scripts" / f"{name}.py").is_file()]


def test_the_guides_page_lists_every_prompt() -> None:
    page = (DOCS_SOURCE / "guides.rst").read_text(encoding="utf-8")
    described = re.findall(r"^:doc:`guides/(\w+)`$", page, re.MULTILINE)
    assert sorted(described) == prompt_ids()
    assert described == re.findall(r"^ +guides/(\w+)$", page, re.MULTILINE)


def _lines(text: str) -> set[str]:
    """The lines of a guide as its page shows them, without the short ones."""
    lines = (re.sub(r"[`*]|^[#>\- ]+", "", line).strip() for line in text.splitlines())
    return {line for line in lines if len(line.split()) > 3}


@pytest.mark.parametrize(
    "path", sorted(prompts_dir().glob("*.md")), ids=lambda p: p.stem
)
def test_a_guide_shows_nothing_that_is_for_an_agent_only(
    path: Path, site: Site
) -> None:
    text = path.read_text(encoding="utf-8")
    page = Page(site.root / "guides" / f"{path.stem}.html").text
    shared = _lines(site_view(text))
    shown = {line for line in shared if line in page}
    # the others have a link, a typographic sign or columns
    assert len(shown) > 0.7 * len(shared)
    assert {line for line in _lines(agent_view(text)) - shared if line in page} == set()


def test_no_file_of_the_site_has_the_marked_source_of_a_guide(site: Site) -> None:
    marked = [
        path.relative_to(site.root).as_posix()
        for path in site.root.rglob("*")
        if path.is_file() and b"agent-only" in path.read_bytes()
    ]
    assert marked == []


def test_the_tracked_api_pages_are_current(site: Site) -> None:
    def pages(source: Path) -> dict[str, str]:
        api = source / "api"
        return {
            path.relative_to(api).as_posix(): path.read_text(encoding="utf-8")
            for path in api.rglob("*.rst")
        }

    stale = sorted(
        {name for name, _ in pages(site.source).items() ^ pages(DOCS_SOURCE).items()}
    )
    assert not stale, (
        "docs/api does not match the docstrings. Run"
        f" `uv run python docs/conf.py` and commit {', '.join(stale)}"
    )


def test_the_readme_has_the_install_line() -> None:
    template = (DOCS_SOURCE / "_templates" / "landing.html").read_text(encoding="utf-8")
    line = re.findall(r'set install = "(.*)"', template)
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert len(line) == 1
    assert line[0] in readme.splitlines()


def test_the_installation_page_has_the_published_anchors(site: Site) -> None:
    # The page of version 0.1.0 on PyPI and the installed package link to them.
    published = {
        "installation-with-conda",
        "install-from-source-on-a-cluster",
        "problems-of-the-build",
        "build-of-the-review-interface",
    }
    assert published <= Page(site.root / "installation.html").anchors


def test_the_readme_and_the_start_page_have_the_same_citation() -> None:
    def words(page: Path) -> list[str]:
        text = page.read_text(encoding="utf-8")
        (citation,) = re.findall(r"^If you use vassi in .*?^ *\}$", text, re.M | re.S)
        return re.sub(r"```bibtex|\.\. code-block:: bibtex", "", citation).split()

    assert words(REPO / "README.md") == words(DOCS_SOURCE / "index.rst")


def test_the_start_page_shows_the_code_of_every_card(site: Site) -> None:
    page = Page(site.root / "index.html").text
    snippets = sorted((DOCS_SOURCE / "_static" / "snippets").glob("*.py"))
    code = [" ".join(path.read_text(encoding="utf-8").split()) for path in snippets]
    assert [part for part in code if part not in page] == []
    # the page for AI agents, which this test does not build
    source = (DOCS_SOURCE / "index.rst").read_text(encoding="utf-8")
    assert re.findall(r"literalinclude:: .*/(.*)", source) == [p.name for p in snippets]


@pytest.mark.parametrize(
    ("builder", "files", "shown"),
    [("html", True, True), ("html", False, False), ("markdown", True, False)],
)
def test_the_live_example_needs_its_files_and_a_browser(
    site: Site, tmp_path: Path, builder: str, files: bool, shown: bool
) -> None:
    if files:
        script = tmp_path / "_static" / "review" / "review.js"
        script.parent.mkdir(parents=True)
        _ = script.write_text("")
    app = SimpleNamespace(
        srcdir=tmp_path,
        builder=SimpleNamespace(name=builder),
        env=SimpleNamespace(docname="guides/reviewing_observations"),
    )
    guide = publish_doctree(
        "Guide\n=====\n\nText.\n\nPart\n----\n\nText.\n",
        settings_overrides={"doctitle_xform": False},
    )
    # The copy of the configuration, because it writes pages beside itself.
    conf = runpy.run_path(str(site.source / "conf.py"))
    conf["_show_live_example"](app, guide)
    assert ("<vassi-review" in guide.pformat()) == shown
    assert ("live-example" in guide.pformat()) == shown


def _warnings(site: Site) -> dict[str, set[str]]:
    """The distinct warnings by the name of the file they are about.

    Two things depend on how Sphinx spreads the pages over its processes and are left
    out: the order of the candidates for an ambiguous name, and the warnings in
    ``_DESCRIBED_TWICE``.
    """
    if "failed to reach any of the inventories" in site.messages:
        pytest.skip("the inventories of the other projects are out of reach")
    found: dict[str, set[str]] = {}
    for place, text in re.findall(
        r"^(.*?)(?:WARNING|ERROR): (.*)$", site.messages, re.MULTILINE
    ):
        cause = re.sub(
            r"(cross-reference '[^']+'|duplicate object description of [^,]+)[:,] .*",
            r"\1",
            text,
        )
        if cause not in _DESCRIBED_TWICE:
            # The path can start with the letter of a drive and a colon.
            path = splitdrive(place)[1].split(":")[0]
            found.setdefault(Path(path).name, set()).add(cause)
    return found


def test_every_warning_is_a_known_one(site: Site) -> None:
    by_file = _warnings(site)
    _ = by_file.pop(WRONG_NAMES_PAGE)
    assert set[str]().union(*by_file.values()) == _KNOWN_WARNINGS


def test_a_wrong_name_does_not_resolve(site: Site) -> None:
    expected = [_not_found(role, *names) for role, names in WRONG_NAMES.items()]
    assert _warnings(site)[WRONG_NAMES_PAGE] == set[str]().union(*expected)
