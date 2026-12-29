"""Tests for the two views of a worked prompt.

The prompts themselves are held to the same rules: `vassi document` prints all of a
prompt, and the documentation shows it to people without what addresses an AI agent.
"""

from __future__ import annotations

import re

import pytest

from vassi._document import document
from vassi._document.taskmap import prompts_dir
from vassi._document.views import agent_view, site_view

_PROMPTS = {
    path.stem: path.read_text(encoding="utf-8") for path in prompts_dir().glob("*.md")
}
_PYTHON_BLOCK = re.compile(r"```python\n.*?```", re.DOTALL)
_BLOCK = re.compile(r"```\w+\n.*?```", re.DOTALL)
_BASH_BLOCK = re.compile(r"```bash\n.*?```", re.DOTALL)

# Words that talk to an AI agent, or about the one who asks it.
_ADDRESSES_AN_AGENT = re.compile(
    r"\b(agents?|ask|asks|asked|assistant|block honestly|chat|llm|paste|pasted|prompts?"
    + r"|request(ed|s)?|users?|you pulled)\b",
    re.IGNORECASE,
)

_TEXT = """\
# Title

Shared.

<!-- agent-only -->

Ask the user.

<!-- /agent-only -->

```python
a = 1


b = 2
```

- one
<!-- agent-only -->
  Ask for it.
<!-- /agent-only -->
- two
"""


def test_the_agent_view_drops_the_marker_lines_only() -> None:
    assert agent_view(_TEXT) == (
        "# Title\n\nShared.\n\nAsk the user.\n\n"
        "```python\na = 1\n\n\nb = 2\n```\n\n- one\n  Ask for it.\n- two\n"
    )


def test_the_site_view_drops_the_parts_between_the_markers() -> None:
    assert site_view(_TEXT) == (
        "# Title\n\nShared.\n\n```python\na = 1\n\n\nb = 2\n```\n\n- one\n- two\n"
    )


def test_a_text_without_markers_is_the_same_in_both_views() -> None:
    text = "# Title\n\n\nShared.\n\n```text\na\n\n\nb\n```\n"
    assert agent_view(text) == site_view(text) == text


@pytest.mark.parametrize(
    "text,message",
    [
        ("a\n<!-- agent-only -->\nb\n", "line 2: .* is never closed"),
        ("a\n<!-- /agent-only -->\n", "line 2: .* closes nothing"),
        (
            "<!-- agent-only -->\n<!-- agent-only -->\n<!-- /agent-only -->\n",
            "line 2: .* inside the part that starts on line 1",
        ),
        (
            "```python\n<!-- agent-only -->\n```\n<!-- /agent-only -->\n",
            "line 2: .* in a code block",
        ),
        (
            "<!-- agent-only -->\n~~~text\n<!-- /agent-only -->\n~~~\n",
            "line 3: .* in a code block",
        ),
        ("a <!-- agent-only -->\nb\n<!-- /agent-only -->\n", "line 1: .* own line"),
        ("  <!-- agent-only -->\nb\n<!-- /agent-only -->\n", "line 1: .* own line"),
        ("<!--agent-only-->\nb\n<!-- /agent-only -->\n", "line 1: .* own line"),
        ("<!-- agent-only -->\nb\n<!-- end agent-only -->\n", "line 3: .* own line"),
        ("<!-- agent only -->\nb\n<!-- /agent only -->\n", "line 1: .* own line"),
    ],
)
def test_a_malformed_marker_is_an_error_in_both_views(text: str, message: str) -> None:
    for view in (agent_view, site_view):
        with pytest.raises(ValueError, match=message):
            _ = view(text)


@pytest.mark.parametrize("prompt_id", sorted(_PROMPTS))
def test_both_views_of_a_prompt_show_the_same_program(prompt_id: str) -> None:
    text = _PROMPTS[prompt_id]
    program = _PYTHON_BLOCK.findall(text)
    assert program
    assert _PYTHON_BLOCK.findall(agent_view(text)) == program
    assert _PYTHON_BLOCK.findall(site_view(text)) == program


@pytest.mark.parametrize("prompt_id", sorted(_PROMPTS))
def test_the_site_view_speaks_to_a_reader_and_not_to_an_agent(
    prompt_id: str,
) -> None:
    text = site_view(_PROMPTS[prompt_id])
    assert [block for block in _BASH_BLOCK.findall(text) if "document" in block] == []
    addressed = [line for line in text.splitlines() if _ADDRESSES_AN_AGENT.search(line)]
    assert addressed == []


@pytest.mark.parametrize("prompt_id", sorted(_PROMPTS))
def test_vassi_document_prints_the_agent_view(prompt_id: str) -> None:
    text = document(prompt_id)
    assert "agent-only" not in text
    assert agent_view(_PROMPTS[prompt_id]) in text
    assert _BASH_BLOCK.findall(text) == _BASH_BLOCK.findall(_PROMPTS[prompt_id]) != []


@pytest.mark.parametrize("prompt_id", sorted(_PROMPTS))
def test_neither_view_of_a_prompt_has_doubled_blank_lines(prompt_id: str) -> None:
    for view in (agent_view, site_view):
        prose = _PYTHON_BLOCK.sub("a program", view(_PROMPTS[prompt_id]))
        assert "\n\n\n" not in prose


@pytest.mark.parametrize("prompt_id", sorted(_PROMPTS))
def test_the_choices_are_for_both_and_the_order_to_ask_for_an_agent(
    prompt_id: str,
) -> None:
    order = "Confirm with the user whatever the request leaves open"
    for view, is_told_to_ask in ((agent_view, True), (site_view, False)):
        _, choices = view(_PROMPTS[prompt_id]).split("\n## Decide first\n")
        choices, _ = choices.split("\n## ", 1)
        assert "\n- **" in choices
        assert choices.strip().startswith(order) == is_told_to_ask


def _sections(text: str) -> list[str]:
    """The headings and the list items, whose bold start is a name too."""
    return re.findall(r"^(?:#+|-) \**(.*)$", text, re.MULTILINE)


@pytest.mark.parametrize("prompt_id", sorted(_PROMPTS))
def test_a_reference_names_a_section_of_the_same_view(prompt_id: str) -> None:
    for view in (agent_view, site_view):
        prose = " ".join(_BLOCK.sub("", view(_PROMPTS[prompt_id])).split())
        # A quote inside of code does not start the name of a section.
        prose = re.sub(r"`[^`]*`", lambda code: code[0].replace('"', ""), prose)
        for name, other in re.findall(r'"([A-Z`][^"]+)"(?: in `(\w+)\.md`)?', prose):
            sections = _sections(view(_PROMPTS[other or prompt_id]))
            assert any(section.startswith(name) for section in sections), name
