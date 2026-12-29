"""The API page carries what a package re-exports but does not define.

Autodoc reads a module's attribute docstrings out of that module's own
source, so a package ``__init__`` that only re-exports leaves its constants
off the page and its ``type`` aliases without prose. ``docs/conf.py``
works around that by copying each entry from the module the name is imported
from, which leans on autodoc internals rather than on public API.

``sphinx-build`` runs without ``-W`` and exits 0 without the constants and the
prose. This test therefore builds the pages and reads the result back.
"""

from __future__ import annotations

import re

from sphinx.pycode import ModuleAnalyzer

from tests._docs_source import Page, build_site

# Every ``vassi.optimization.__all__`` name that its ``__init__`` re-exports
# as a value rather than a class, a function or a submodule. Spelled out
# rather than derived, so a change to how they are selected fails here.
CONSTANTS = (
    "AGGREGATOR_PRESETS",
    "LEVELS",
    "PARAM_DEFAULTS",
    "STAGES",
    "macro_f1_all_levels",
    "macro_f1_annotations",
    "macro_f1_foreground_all_levels",
    "macro_f1_foreground_annotations",
    "macro_f1_foreground_predictions",
    "macro_f1_foreground_timestamp",
    "macro_f1_predictions",
    "macro_f1_timestamp",
)

# Re-exported names carrying an attribute docstring in the module that
# defines them: the ``type`` aliases, plus the two constants that have one.
# Paired with that module, so the expected prose is read from the source
# rather than duplicated here and left to drift.
DOCUMENTED = (
    ("LEVELS", "vassi.optimization.metrics"),
    ("Level", "vassi.optimization.metrics"),
    ("MetricsTree", "vassi.optimization.metrics"),
    ("RawMetricsTree", "vassi.optimization.metrics"),
    ("STAGES", "vassi.optimization.metrics"),
    ("SamplingFn", "vassi.optimization.experiment"),
    ("Stage", "vassi.optimization.metrics"),
)


# A role or an inline literal, of which the page shows the target.
_ROLE_OR_LITERAL = re.compile(r"(?::[\w:+-]+:)?``?([^`]+)``?")


def _authored_docstring(module: str, name: str) -> str:
    """Opening line of the attribute docstring written next to *name*, as text."""
    analyzer = ModuleAnalyzer.for_module(module)
    analyzer.analyze()
    lines = analyzer.attr_docs.get(("", name))
    assert lines, f"{module}.{name} has no attribute docstring to carry over"
    return _ROLE_OR_LITERAL.sub(r"\1", lines[0])


def test_reexported_members_reach_the_built_page() -> None:
    page = Page(build_site().root / "api" / "optimization" / "index.html")

    missing = [n for n in CONSTANTS if f"vassi.optimization.{n}" not in page.anchors]
    assert not missing, f"re-exported constants absent from the page: {missing}"

    for name, module in DOCUMENTED:
        expected = _authored_docstring(module, name)
        assert expected in page.text, (
            f"{name} renders without the docstring authored in {module}: "
            f"expected {expected!r}"
        )
