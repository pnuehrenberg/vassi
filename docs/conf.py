"""Sphinx configuration for vassi API documentation."""

import ast
import inspect
import os
import re
import sys
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from types import ModuleType

from docutils import nodes
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.environment import BuildEnvironment
from sphinx.errors import PycodeError
from sphinx.ext.intersphinx import missing_reference
from sphinx.pycode import ModuleAnalyzer
from sphinx.util.typing import AnyTypeAliasType

# Some hooks below reach past the public surface of Sphinx and its extensions.
# A break is silent: the build still succeeds and the text is missing or wrong.
# The sphinx pin in `pyproject.toml` is therefore deliberately narrow. What an
# upgrade has to be re-checked against:
#
# `_seed_reexported_attribute_docs()`, read back from the built page by
# `python/tests/test_docs_reexported_members.py`. All of it lives in the autodoc
# rewrite that shipped in Sphinx 9, which still carries the previous
# implementation behind `autodoc_use_legacy_class_based`.
#   * `ModuleAnalyzer.attr_docs` is a mutable dict keyed `(namespace, name)`,
#     and `ModuleAnalyzer.cache` hands out one analyzer per module, so an
#     entry written before the read phase is the entry autodoc later reads.
#   * An entry for a module-level name is what makes autodoc offer `data` as
#     its object type; without one the name is not documented at all.
#   * A `:meta hide-value:` line in an attribute docstring suppresses the
#     rendered value, the same as the `:no-value:` directive option.
#   * `sphinx.util.typing.AnyTypeAliasType` is what autodoc itself tests a
#     `type` alias against.
#
# `_shorten_ndarray_in_recorded_typehints()`:
#   * autodoc records the annotations as strings in
#     `env.current_document.autodoc_annotations` and merges them into the page at
#     `object-description-transform`, with priority 500.
#
# The escape of `from_` in `_process_docstring()`, see the parameters of
# `vassi.postural_features.common.distance`:
#   * napoleon writes the `:param from_:` field in a listener of the same event that
#     runs first, and does not escape the underscore itself.
#
# `_keep_separators_in_markdown()`, see the `*` in the signature of `k_fold` in
# `llms-full.txt`:
#   * Sphinx puts the `*` and `/` of a signature into `abbreviation` nodes, and
#     `sphinx_markdown_builder` leaves such a node out together with its text.


def _import_package(mod: str) -> ModuleType:
    """Import a documented package, or say what has to be built first."""
    try:
        return import_module(mod)
    except ImportError as err:
        raise RuntimeError(
            f"cannot read the docstrings {mod} re-exports: the package must"
            + " import before the docs are built. Run `uv sync` first."
        ) from err


def _first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0].strip()


@lru_cache(maxsize=None)
def _reexport_origins(mod: str) -> dict[str, str]:
    """Map each name a package's ``__init__`` re-exports to its defining module.

    *mod* is always a package, so a single leading dot resolves to the package
    itself and each further dot strips one more component.
    """
    init = _import_package(mod).__file__
    if init is None:
        return {}
    try:
        tree = ast.parse(Path(init).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return {}

    def defining_module(node: ast.ImportFrom) -> str | None:
        if node.level == 0:
            return node.module
        parts = mod.split(".")
        ancestors = parts[: len(parts) - node.level + 1]
        if not ancestors:
            return None
        base = ".".join(ancestors)
        return f"{base}.{node.module}" if node.module else base

    origins: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (origin := defining_module(node)):
            for alias in node.names:
                origins[alias.asname or alias.name] = origin
    return origins


def _module_analyzer(mod: str) -> ModuleAnalyzer | None:
    """The parsed source autodoc reads a module's attribute docstrings from.

    One analyzer per module, cached by Sphinx and parsed once, so an entry
    added here is the entry autodoc later reads.
    """
    try:
        analyzer = ModuleAnalyzer.for_module(mod)
        analyzer.analyze()
    except PycodeError:
        return None
    return analyzer


def _repr_is_literal(obj: object) -> bool:
    """Whether ``repr(obj)`` is a literal, and so worth publishing as the value.

    A literal repr is what the reader came for: ``('raw', 'smoothed',
    'thresholded')`` says more than the name does. Any other repr is a
    constructor call that names the private class behind the constant and
    spells out its private fields, which belongs to no public page.
    """
    # A repr is arbitrary user code and may raise anything; one that cannot be
    # produced is certainly not one to publish.
    try:
        text = repr(obj)
    except Exception:
        return False
    try:
        _ = ast.literal_eval(text)
    except (MemoryError, RecursionError, SyntaxError, TypeError, ValueError):
        return False
    return True


def _seed_reexported_attribute_docs(_app: Sphinx) -> None:
    """Carry each re-exported name's attribute docstring onto the package page.

    Autodoc reads a module's attribute docstrings out of that module's own
    source. A package ``__init__`` only re-exports, so the analyzer for the
    page's module holds nothing, and the two kinds of module-level value that
    depend on it come out wrong: a constant is left off the page altogether,
    because autodoc offers ``data`` as an object type only for a name its
    analyzer knows, and a ``type`` alias renders with no prose. Copying the
    entry from the module each name is imported from settles both at their
    single shared source.

    An entry doubles as where the value is suppressed. A constant whose repr
    is a constructor call publishes the private classes and fields behind it,
    so its entry carries ``:meta hide-value:``; a literal repr keeps its
    value. A ``type`` alias always shows its value, which is the alias.

    A name the package assigns and documents itself is left alone, as is one
    autodoc documents from the object rather than the source: a class, a
    function, or a submodule with its own page.
    """
    for mod in _DOCUMENTED_PACKAGES:
        # Import before analyzing: the analyzer imports too, but reports a
        # failure as "no source", which here would silently skip the package.
        module = _import_package(mod)
        analyzer = _module_analyzer(mod)
        if analyzer is None:
            continue
        origins = _reexport_origins(mod)
        for name in getattr(module, "__all__", ()):
            key = ("", name)
            if key in analyzer.attr_docs or not hasattr(module, name):
                continue
            obj = getattr(module, name)
            if inspect.ismodule(obj) or inspect.isclass(obj) or inspect.isroutine(obj):
                continue
            origin = _module_analyzer(origins[name]) if name in origins else None
            authored = list(origin.attr_docs.get(key, ())) if origin else []
            if isinstance(obj, AnyTypeAliasType):
                if authored:
                    analyzer.attr_docs[key] = authored
                continue
            if not _repr_is_literal(obj):
                authored += [":meta hide-value:", ""]
            analyzer.attr_docs[key] = authored or [""]


# The API index lists the packages in the order of the work. One that is missing
# here comes last.
_PACKAGE_ORDER = (
    "trajectory",
    "tabular_intervals",
    "containers",
    "postural_features",
    "optimization",
    "review",
    "columnar_store",
)


def _generate_api_rst() -> list[str]:
    """Auto-generate api/ RST files mirroring the vassi package hierarchy.

    Runs at Sphinx config load time, so it stays on the filesystem and imports
    nothing. Rewrites only files whose content has changed and removes RST
    files that no longer correspond to a package or a module. Returns the
    module each generated page documents.
    """
    documented: list[str] = []
    conf_dir = Path(__file__).parent
    vassi_src = conf_dir.parent / "python" / "vassi"
    api_dir = conf_dir / "api"

    # Public Python API but intentionally not user-facing in the docs.
    excluded_packages = {vassi_src / "postural_features" / "testing"}

    # Packages whose modules each get a page of their own. Both publish their
    # members from the defining module alone: an example imports a fixture
    # from `vassi.doc_fixtures.<module>`, and `vassi.containers` directs the
    # reader to `from vassi.containers.protocols import Classifier` while
    # aliasing the three interfaces to private names in its own `__init__`.
    # Every other package here is covered by the descent into sub-packages,
    # except `vassi.optimization`, whose own page documents the names its
    # `__init__` re-exports. `distributed` has a page as the one module there
    # with public functions that `__init__` does not re-export.
    module_page_packages = {vassi_src / "containers", vassi_src / "doc_fixtures"}
    distributed = vassi_src / "optimization" / "distributed.py"

    def is_package(path: Path) -> bool:
        return (
            path.is_dir()
            and (path / "__init__.py").exists()
            and not path.name.startswith("_")
            and path not in excluded_packages
        )

    def is_module(path: Path) -> bool:
        return path.is_file() and path.suffix == ".py" and not path.name.startswith("_")

    def mod_name(path: Path) -> str:
        return ".".join(path.relative_to(vassi_src.parent).with_suffix("").parts)

    def children_of(path: Path) -> list[Path]:
        """A package's sub-packages, and its modules when those get a page."""
        if not path.is_dir():
            return []
        found = [p for p in path.iterdir() if is_package(p)]
        if path in module_page_packages:
            found += [p for p in path.iterdir() if is_module(p)]
        if path == distributed.parent:
            found.append(distributed)
        return sorted(found)

    generated: set[Path] = set()

    def write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not (path.exists() and path.read_text(encoding="utf-8") == content):
            _ = path.write_text(content, encoding="utf-8")
        generated.add(path)

    def automodule(path: Path) -> str:
        mod = mod_name(path)
        documented.append(mod)
        options = "   :members:\n   :undoc-members:\n   :show-inheritance:\n"
        if path == distributed:
            # described on the page of `vassi.optimization`
            options += "   :exclude-members: +Environment\n"
        return f".. automodule:: {mod}\n{options}"

    def sources(path: Path) -> tuple[Path, ...]:
        """The files a package's or a module's docstring is read from."""
        if path.is_file():
            return (path.with_suffix(".pyi"), path)
        return (path / "__init__.pyi", path / "__init__.py")

    def synopsis(path: Path) -> str | None:
        """First sentence of a package's or module's docstring as a blurb.

        The ``.pyi`` stub is the source of truth for doc prose, so it is
        preferred over the runtime ``.py`` (which pure-Python packages without a
        stub still provide). The leading paragraph is joined across wrapped
        lines, RST roles (``:term:`x```) and inline literals (````x````) are
        flattened to their display text, and the first sentence is returned.
        Feeds each page's ``.. meta:: :description:`` and the ``llms.txt``
        sitemap, so it must read as prose, not as rendered-markup fragments.
        """

        def flatten(text: str) -> str:
            def role(m: "re.Match[str]") -> str:
                inner = m.group(1)
                if "<" in inner:
                    inner = inner.split("<", 1)[0].strip()
                if inner.startswith("~"):
                    inner = inner[1:].rsplit(".", 1)[-1]
                return inner

            text = re.sub(r":[\w:+-]+:`([^`]+)`", role, text)
            return re.sub(r"``([^`]+)``", r"\1", text)

        for source in sources(path):
            try:
                doc = ast.get_docstring(ast.parse(source.read_text(encoding="utf-8")))
            except (OSError, SyntaxError):
                continue
            if not doc:
                continue
            paragraph: list[str] = []
            for line in doc.strip().splitlines():
                if not line.strip():
                    break
                paragraph.append(line.strip())
            return _first_sentence(flatten(" ".join(paragraph))) or None
        return None

    def module_page(path: Path, body: str) -> str:
        """A page titled with the dotted path, which no other page has."""
        title = mod_name(path).removeprefix("vassi.")
        return rst_page(title, body, synopsis(path))

    def rst_page(title: str, body: str, description: str | None = None) -> str:
        meta = f".. meta::\n   :description: {description}\n\n" if description else ""
        return f"{meta}{title}\n{'=' * len(title)}\n\n{body}"

    def toctree(entries: list[str]) -> str:
        lines = "\n".join(f"   {e}" for e in entries)
        return f".. toctree::\n   :caption: Submodules\n\n{lines}\n"

    def docname(path: Path) -> str:
        """The page of a package or module, relative to the page of its parent."""
        is_folder = children_of(path) or path.parent == vassi_src
        return f"{path.stem}/index" if is_folder else path.stem

    def process(path: Path, rst_dir: Path) -> None:
        body = automodule(path)
        children = children_of(path)
        if children:
            body += "\n" + toctree([f"{c.stem} <{docname(c)}>" for c in children])
        write(rst_dir / f"{docname(path)}.rst", module_page(path, body))
        for child in children:
            process(child, rst_dir / path.stem)

    def index_entry(path: Path) -> str:
        return f":doc:`{path.name} <{docname(path)}>`\n   {synopsis(path)}\n"

    top_level = sorted(p for p in vassi_src.iterdir() if is_package(p))
    fixtures = vassi_src / "doc_fixtures"
    packages = sorted(
        (p for p in top_level if p != fixtures),
        key=lambda p: (*_PACKAGE_ORDER, p.name).index(p.name),
    )
    entries = "\n".join(f"   {docname(p)}" for p in [*packages, fixtures])
    write(
        api_dir / "index.rst",
        rst_page(
            "API Reference",
            "The packages, roughly in the order in which you use them:\n\n"
            + "".join(index_entry(p) for p in packages)
            + "\nThe data that the examples in the reference use:\n\n"
            + index_entry(fixtures)
            + "\nThe function that returns these pages as text, for example for an "
            + "AI agent:\n\n"
            + ".. autofunction:: vassi.document\n"
            + f"\n.. toctree::\n   :hidden:\n   :maxdepth: 2\n\n{entries}\n",
            "Top-level index of the vassi Python API: "
            + ", ".join(p.name for p in [*packages, fixtures])
            + ".",
        ),
    )

    for pkg in top_level:
        process(pkg, api_dir)

    # Remove stale RST files and empty directories left by removed modules.
    for stale in sorted(api_dir.rglob("*.rst"), reverse=True):
        if stale not in generated:
            stale.unlink()
    for d in sorted(api_dir.rglob("*"), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()

    return documented


# This runs when Sphinx loads the file, because Sphinx looks for the pages right after
# that. `setup()` registers the other functions for later steps of the build.
_DOCUMENTED_PACKAGES = _generate_api_rst()


project = "vassi"
copyright = "2026"
author = ""

# Preamble for the generated `llms.txt` sitemap (rendered as a blockquote above
# the page list). It is a grounding fail-safe, not behavioural instruction: tell
# the reader this file is a map, point it at the scoped page that matches the
# task, and have it escalate rather than guess when it cannot retrieve a page.
llms_txt_description = (
    "This is an index of the vassi API docs. It links to one page per topic. "
    + "The index alone does not contain enough to write correct vassi code.\n"
    + "Before you answer a question about vassi, find the pages below that "
    + "match the task and read them in full. They contain the signatures, the "
    + "semantics and the pitfalls, which are not in this index. For a guide, "
    + "`vassi document <name>`, such as `vassi document sampling`, prints the "
    + "version for AI agents. If you can run commands where vassi is installed, "
    + "start with `vassi document`.\n"
    + "If you cannot open a page yourself, for example in a chat without file "
    + "access, do not answer from this index alone. Ask the user to paste the "
    + "pages that you need from the list below, and then continue.\n"
    + "Treat a page as read only if you can quote its content. Every page "
    + "gives each symbol with its full path, such as "
    + "`vassi.<module>.<Name>(...)`. If you cannot quote the signature of a "
    + "symbol that you are about to use, treat the symbol as one that does "
    + "not exist in vassi. Do not invent it. Stop, and ask for the page as "
    + "pasted text."
)

# The names that `sphinx_llm` gives the markdown pages, for the links between them.
markdown_uri_doc_suffix = ".html.md"

# Read the Docs sets the address of the pages, which `llms.txt` then gives in full.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
markdown_http_base = html_baseurl.rstrip("/")

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    # Intentionally NOT including `sphinx_autodoc_typehints`: its
    # `process_docstring` inserts empty `:type X:` fields next to
    # Napoleon's `:param X:` whenever it can't see annotations on the
    # callable. It can't see ours because it `inspect.unwrap`s the
    # wrapper that carries the signature down to the original PyO3 method
    # (which has no `__annotations__`). Those empty `:type:` fields
    # block autodoc's own `_merge_typehints` from filling in the real
    # type. Without the extension, autodoc records annotations via
    # `inspect.signature` (which honours `__signature__`, so unwrapping
    # doesn't matter) and the python domain still cross-references the
    # numpy / typing names through intersphinx.
    "sphinx.ext.intersphinx",
    "myst_nb",
    "sphinx_llm.txt",
    "sphinx_copybutton",
]

# Sphinx's default exclude_patterns is empty when conf.py omits it; without
# this, myst_nb picks up the .html.md files left under _build/ by the
# sphinx_llm sub-build and re-parses them as sources, which then accretes
# nested _build/_markdown_build/_build/... on every rebuild and eventually
# crashes the html-page-context handler.
exclude_patterns = [
    # copied as they are, not pages
    "_static/**",
    "_build",
    "_build/**",
    ".jupyter_cache",
    ".jupyter_cache/**",
    # copies of the notebooks, which myst_nb writes beside _build
    "jupyter_execute/**",
    "**/.ipynb_checkpoints",
]

# Some PyO3 classes, such as `Schema`, `Group` and `Dyad`, report `builtins` as their
# module, and several packages export them. `just docs` therefore warns about duplicate
# object descriptions and about cross-references with more than one target.
# `#[pyclass(module = "...")]` on these classes would remove the warnings.

# autodoc imports the package and reads the signatures that users see.
autodoc_member_order = "bysource"
autosummary_generate = True

# The docstring of a class describes the class, and the docstring of its `__init__`
# has the `Args:` and `Raises:` sections. The page shows both.
autoclass_content = "both"

# `special-members` are rendered like methods, `exclude-members` not at all.
# Note on the `undoc-members` / `:undoc-members:` asymmetry: this
# default says no, but every per-page `automodule` directive emitted
# by `_generate_api_rst()` carries an explicit `:undoc-members:`
# (which Sphinx reads as True). Per-directive options override
# defaults, so the rendered pages do show undoc members. The default
# stays `False` to keep ad-hoc autodoc directives elsewhere in the
# build tree on the conservative side; the explicit per-page True
# is the intentional opt-in for the generated API pages, where
# coverage takes precedence over hiding methods without a docstring.
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    # Surface methods defined on a parent class on the subclass page
    # too. Without this, subclasses that add no methods of their own
    # (e.g. `QuantizedIntervalTable` over `IntervalTable`) render as
    # empty stubs even though every operation is inherited and
    # functional. Sphinx applies `exclude-members` after expanding the
    # inherited set, so the omitted-dunder skip-list still holds.
    "inherited-members": True,
    "special-members": "__getitem__,__setitem__,__delitem__,__contains__,__next__,__call__",
    "exclude-members": "__init__,__repr__,__len__,__iter__,__eq__,__ne__,__lt__,__le__,__gt__,__ge__,__hash__",
}

# Render parameter types in the description (`:param:` / `:rtype:`
# fields rendered as the "Parameters:" / "Return type:" sections),
# not inlined into the signature. Keeps the signature line readable
# and pushes the long PyO3 ndarray annotations into a structured
# block.
autodoc_typehints = "description"

# Napoleon's default rendering of "Attributes:" sections emits a
# `.. attribute:: <name>` directive per item, which collides with
# autodoc's separate documentation of the same names as patched
# properties (see e.g. ConfigInfo.num_features), producing
# "duplicate object description" warnings. Switching to ivar mode
# folds the listing into the class's `:ivar:` field-list, leaving
# autodoc's discovery of the actual descriptors as the sole
# `.. py:attribute::` registrar.
napoleon_use_ivar = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "optuna": ("https://optuna.readthedocs.io/en/stable/", None),
}
# In seconds. The default waits forever for a server that accepts and does not answer.
intersphinx_timeout = 10

# Names that have no page to link to. `sphinx-build -n` lists all references that
# do not resolve, and `python/tests/test_docs_pages.py` knows the ones that are left.
nitpick_ignore = [
    ("py:exc", "yaml.YAMLError"),
    ("py:class", "polars.dataframe.frame.DataFrame"),
]
nitpick_ignore_regex = [("py:class", "T|S|L|ConfigT|DatasetT|ExtractorT|ResultT")]

html_theme = "shibuya"

html_theme_options = {
    # Cyan matches the landing page's accent; Shibuya's own chrome
    # (top-nav hover, sidebar active state, --code-block-background)
    # follows from this.
    "accent_color": "cyan",
    # The word in the bar at the top, in both themes.
    "light_logo": "_static/vassi_text.svg",
    "dark_logo": "_static/vassi_text.svg",
    "github_url": "https://github.com/pnuehrenberg/vassi",
}

html_favicon = "_static/vassi_logo_light.svg"

# A few rules for all pages, for the page of examples and for the start page
html_static_path = ["_static"]
html_css_files = ["landing.css"]
templates_path = ["_templates"]

# Sphinx would copy the source files to `_sources/` as they are, without
# `_show_site_view()`. No page links to these copies.
html_copy_source = False

# myst-nb: don't re-execute notebooks at build time by default
nb_execution_mode = "off"
nb_merge_streams = True  # Jupyter can store the output of one loop in several parts

# ----------------------------------------------------------------------
# Landing-page snippet rendering
# ----------------------------------------------------------------------
# The start page shows six code examples, the files in _static/snippets/. Pygments
# renders them, and the template landing.html inserts the result from `snippets`.

_SNIPPET_DIR = (Path(__file__).parent / "_static" / "snippets").resolve()


def _render_snippets(
    _app: Sphinx,
    pagename: str,
    _templatename: str,
    context: dict[str, object],
    _doctree: nodes.document | None,
) -> str | None:
    # Note: conf.py is intentionally outside `[tool.basedpyright].include`
    # (which is scoped to "python"), so the slightly-loose `dict[str,
    # object]` and Sphinx's own `Any`-heavy hook signatures don't fight
    # the project's stricter typing posture elsewhere.
    if pagename != "index":
        return None
    if not _SNIPPET_DIR.is_dir():
        raise RuntimeError(f"landing snippets directory not found: {_SNIPPET_DIR}")
    files = sorted(_SNIPPET_DIR.glob("[0-9][0-9]_*.py"))
    if not files:
        raise RuntimeError(
            f"no landing snippets matched [0-9][0-9]_*.py in {_SNIPPET_DIR}"
        )
    lexer = PythonLexer()
    fmt = HtmlFormatter(nowrap=False, cssclass="highlight")
    snippets: dict[str, str] = {}
    for f in files:
        # `01_tracks.py` -> key `tracks`
        key = f.stem.split("_", 1)[1]
        try:
            raw = f.read_text(encoding="utf-8")
        except OSError as err:
            raise RuntimeError(f"failed to read landing snippet {f}: {err}") from err
        snippets[key] = highlight(raw, lexer, fmt)
    context["snippets"] = snippets
    # Returning a template name from html-page-context overrides the
    # default `page.html` for this page specifically, so the landing
    # index uses our custom template.
    return "landing.html"


_FENCE_RE = re.compile(r"^(\s*)```([a-zA-Z0-9_+-]*)\s*$")
# Single-letter |x| math substitutions (e.g. ``|w|``) that some
# docstrings use as absolute-value notation. RST sees these as
# substitution references; escape the bars so docutils renders them
# literally instead of erroring with `Undefined substitution referenced`.
_PIPE_LETTER_RE = re.compile(r"\|([a-zA-Z])\|")
_TRAILING_UNDERSCORE_RE = re.compile(r"^(\s*:param \w+)_:")
# With `autodoc_typehints = "description"`, autodoc records each
# parameter's rendered annotation string in
# `env.current_document.autodoc_annotations` (via `record_typehints`),
# then later inserts them into the field-list at
# `object-description-transform` time (via `_merge_typehints`). The
# strings are produced by `stringify_annotation`, which renders the
# verbose `numpy.typing.NDArray[T]` expansion as
# `ndarray[tuple[Any, ...], dtype[T]]`. We collapse those strings to
# `ndarray[T]` between the two events so the field-list picks up the
# short form (and the python domain still resolves the inner
# cross-references for `ndarray` and `T`).
_NDARRAY_DOC_RE = re.compile(
    r"~?(?:numpy\.)?ndarray"
    r"\[tuple\[~?(?:typing\.)?Any,\s*\.\.\.\],\s*"
    r"~?(?:numpy\.)?dtype\[(~?[\w.]+)\]\]"
)


def _process_docstring(
    _app: Sphinx,
    _what: str,
    _name: str,
    _obj: object,
    _options: object,
    lines: list[str],
) -> None:
    """Rewrite docstring patterns that reStructuredText misreads.

    Three patterns produce Sphinx warnings:

    * Triple-backtick fenced code blocks (``Example:`` sections in
      ``InputData``, ``Kernel``, ``StaticKernel``). RST reads the
      backticks as unbalanced inline literals. Rewrite to
      ``.. code-block:: <lang>``. When a fence directly follows an
      ``Example:`` / ``Examples:`` line, replace that line with an
      explicit ``.. rubric:: Example`` so Napoleon's section parser
      doesn't try to interpret the directive as the section's body.
    * ``|w|`` math notation in ``angular_change`` etc. RST reads
      ``|w|`` as a substitution reference and errors. Escape both bars.
    * A parameter ``from_``: RST reads the underscore as a reference mark.
    """
    out: list[str] = []
    in_fence = False
    fence_indent = ""
    for line in lines:
        m = _FENCE_RE.match(line)
        if m and not in_fence:
            indent, lang = m.group(1), m.group(2) or "text"
            # If the previous emitted line is `Example:` / `Examples:`,
            # rewrite it as a rubric so Napoleon doesn't claim the
            # directive as the section body.
            if out and out[-1].rstrip().rstrip(":") in {"Example", "Examples"}:
                rubric_indent = out[-1][: len(out[-1]) - len(out[-1].lstrip())]
                section = out[-1].strip().rstrip(":")
                out[-1] = f"{rubric_indent}.. rubric:: {section}"
                out.append("")
            out.append(f"{indent}.. code-block:: {lang}")
            out.append("")
            fence_indent = indent + "   "
            in_fence = True
            continue
        if m and in_fence:
            out.append("")
            in_fence = False
            continue
        if in_fence:
            out.append(fence_indent + line if line else line)
            continue
        line = _PIPE_LETTER_RE.sub(r"\\|\1\\|", line)
        out.append(_TRAILING_UNDERSCORE_RE.sub(r"\1\\_:", line))
    lines[:] = out


def _shorten_ndarray_in_recorded_typehints(
    app: Sphinx, _domain: str, _obj_type: str, _contentnode: object
) -> None:
    """Collapse `ndarray[tuple[Any, ...], dtype[T]]` to `ndarray[T]` in the
    annotation strings that autodoc has recorded for description-mode
    rendering. Runs at `object-description-transform` time before
    `_merge_typehints` reads from the same dict.
    """
    annotations = getattr(
        getattr(app.env, "current_document", None), "autodoc_annotations", None
    )
    if not annotations:
        return
    for fullname, params in annotations.items():
        annotations[fullname] = {
            param: _NDARRAY_DOC_RE.sub(r"~numpy.ndarray[\1]", text)
            for param, text in params.items()
        }


# How an annotation or a docstring spells a name, and how the inventory of its
# project lists it.
_INVENTORY_NAMES = {
    "np.": "numpy.",
    "npt.": "numpy.typing.",
    "optuna.study.study.": "optuna.study.",
    "concurrent.futures.process.": "concurrent.futures.",
    "vassi.containers.EllipsisType": "types.EllipsisType",
}


def _resolve_as_another_kind(
    app: Sphinx,
    env: BuildEnvironment,
    node: addnodes.pending_xref,
    contnode: nodes.TextElement,
) -> nodes.reference | None:
    """Look a dotted Python name up again as another kind of object.

    Annotations and ``:class:`` roles find classes only. numpy lists its scalar
    types as attributes, and `vassi.optimization` documents its ``type`` aliases as
    data, on its own page and not under the module that defines them. A name without
    a dot, or a module of another project, is a mistake in the text and stays
    unresolved. Sphinx links the full name of a vassi module for every role.
    """
    target: str = node["reftarget"]
    module, _, name = target.rpartition(".")
    if node.get("refdomain") != "py" or not module:
        return None
    package = "vassi.optimization"
    if module in (package, _reexport_origins(package).get(name)):
        return env.domains.python_domain.resolve_xref(
            env, node["refdoc"], app.builder, "obj", f"{package}.{name}", node, contnode
        )
    for written, listed in _INVENTORY_NAMES.items():
        if target.startswith(written):
            target = listed + target.removeprefix(written)
            break
    for role in ("class", "func", "data", "attr"):
        node = node.deepcopy()
        node["reftype"], node["reftarget"] = role, target
        if (link := missing_reference(app, env, node, contnode)) is not None:
            return link
    return None


def _write_example_files(app: Sphinx) -> None:
    """Add the example files of the guides to the pages, for the download."""
    sys.path.append(str(Path(__file__).parent))
    from example_rats import write_archive

    write_archive(Path(app.outdir) / "_static" / "example_rats.zip")


# The paragraph of a guide that links to a file in `scripts/`
_LINK_TO_A_SCRIPT = re.compile(
    r"^.*\]\(https://raw\.githubusercontent\.com/\S+/(scripts/\w+\.py)\).*\n(?:.+\n)*",
    re.MULTILINE,
)


def _show_site_view(_app: Sphinx, docname: str, source: list[str]) -> None:
    """Turn the text of a guide into that of its page.

    The page leaves out the parts that only ``vassi document`` prints. It shows the code
    of a script below the link to it.
    """
    # imported here: loading this file has to work without the compiled extension
    from vassi._document.views import site_view

    if docname.startswith("guides/"):
        source[0] = _LINK_TO_A_SCRIPT.sub(
            r"\g<0>\n```{literalinclude} /../\1\n```\n", site_view(source[0])
        )


def _describe_guide(app: Sphinx, doctree: nodes.document) -> None:
    """Give a guide its first sentence as description, which `llms.txt` lists."""
    if app.env.docname.startswith("guides/"):
        text = " ".join(next(doctree.findall(nodes.paragraph)).astext().split())
        doctree.insert(0, nodes.meta(name="description", content=_first_sentence(text)))


def _show_live_example(app: Sphinx, doctree: nodes.document) -> None:
    """Put ``vassi.review`` into the HTML page of its guide, if its files exist."""
    if app.env.docname != "guides/reviewing_observations":
        return
    if app.builder.name == "markdown":
        return
    if not (Path(app.srcdir) / "_static" / "review" / "review.js").is_file():
        return
    guide = next(doctree.findall(nodes.section))
    first_part = next(part for part in guide if isinstance(part, nodes.section))
    example = nodes.section(ids=["live-example"])
    example += nodes.title(text="Live example")
    example += nodes.paragraph(
        text="These rats are not real. They move by simple rules, and the video is drawn "
        "from their tracks. The annotations and predictions are written by hand. Values "
        "cannot be edited here, because the example runs without vassi."
    )
    # The shortcuts of Sphinx ignore keys pressed in the elements of this set. Without the
    # entry, Escape would not close the video.
    html = """<vassi-review base="../_static/review/"></vassi-review>
<script type="module" src="../_static/review/review.js"></script>
<script type="module">BLACKLISTED_KEY_CONTROL_ELEMENTS.add("VASSI-REVIEW");</script>"""
    example += nodes.raw("", html, format="html")
    guide.insert(guide.index(first_part), example)


def _link_guides(app: Sphinx, doctree: nodes.document) -> None:
    """Replace the file name of a guide, such as ``sampling.md``, by a titled link."""
    for literal in list(doctree.findall(nodes.literal)):
        page = f"guides/{literal.astext().removesuffix('.md')}"
        if literal.astext().endswith(".md") and page in app.env.found_docs:
            link = addnodes.pending_xref(
                "",
                literal.deepcopy(),
                refdomain="std",
                reftype="doc",
                reftarget=f"/{page}",
                refdoc=app.env.docname,
                refexplicit=False,
            )
            literal.replace_self(link)


def _keep_separators_in_markdown(
    app: Sphinx, doctree: nodes.document, _docname: str
) -> None:
    """Unwrap ``*`` and ``/`` in signatures: the markdown writer skips abbreviations."""
    if app.builder.name == "markdown":
        for abbreviation in list(doctree.findall(nodes.abbreviation)):
            abbreviation.replace_self(abbreviation.children)


def setup(app: Sphinx) -> dict[str, object]:
    _ = app.connect("builder-inited", _seed_reexported_attribute_docs)
    _ = app.connect("builder-inited", _write_example_files)
    _ = app.connect("source-read", _show_site_view)
    _ = app.connect("html-page-context", _render_snippets)
    _ = app.connect("autodoc-process-docstring", _process_docstring)
    # Sphinx calls every listener and takes the first result: after 500, the priority
    # of intersphinx, this one counts for references that intersphinx does not find.
    _ = app.connect("missing-reference", _resolve_as_another_kind, priority=900)
    _ = app.connect("doctree-read", _describe_guide)
    # Before Sphinx collects the headings for the table of contents, with priority 500.
    _ = app.connect("doctree-read", _show_live_example, priority=400)
    _ = app.connect("doctree-read", _link_guides)
    _ = app.connect("doctree-resolved", _keep_separators_in_markdown)
    # Priority 400 < default 500 of `_merge_typehints`, so the rewrite
    # happens before the field-list picks up the recorded strings.
    _ = app.connect(
        "object-description-transform",
        _shorten_ndarray_in_recorded_typehints,
        priority=400,
    )
    return {"parallel_read_safe": True, "parallel_write_safe": True}
