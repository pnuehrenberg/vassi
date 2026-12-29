"""Tests for the `vassi document` commands the worked prompts hand an agent.

A prompt tells an agent to run specific commands, so those commands are part of
the shipped surface: a target that no longer resolves teaches a broken call, and
a command whose output overruns the reader's limit teaches the over-pull the
prompts exist to prevent.

Two command shapes reach an agent, and each has its own ceiling:

* **Symbol pulls**, the commands written inside a prompt's ```bash blocks, are
  capped at ``MAX_COMMAND_CHARACTERS``. A caller chooses how many targets to
  name, so an over-long one is split.
* **Prompt pulls**, ``vassi document <prompt_id>``, which the map's own
  instructions tell an agent to run (``taskmap.PROMPTS_HEADER``), are capped at
  ``MAX_PROMPT_CHARACTERS`` instead. A prompt is one page by construction and
  ships whole, so there is nothing to split and the ceiling is set where a
  whole prompt fits.

The split is deliberate. Nothing about the parser below implies it: the bash
blocks are simply where symbol pulls are written, and a prompt id never appears
in one.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from vassi._cli import build_parser
from vassi._document import document
from vassi._document.taskmap import prompts_dir

# Longest output of a command in a prompt. The tools in which an AI agent runs cut
# the output of a command at a limit that this package does not know. This is the
# smallest limit that the prompts are planned for.
# When a longer docstring makes this fail, the fix is to split the named command in
# two, which costs a line. An `--index` pull of a single module splits by naming the
# classes instead. The page of `run_optuna_hyperparameter_search`, around 19,400
# characters, is a single symbol and cannot be split. Shorten its docstring.
MAX_COMMAND_CHARACTERS = 20_000

# The limit for pulling a worked prompt by its id. It is higher because a prompt is
# one page that is read as a whole and cannot be split. Seven prompts are longer than
# the limit for a command. `searching_for_settings` and `import_annotations` are the
# longest, around 80 characters below this limit. To add prose, cut elsewhere in the
# same prompt and leave the number. It keeps a prompt within the size of one message
# that an agent accepts.
MAX_PROMPT_CHARACTERS = 26_000

_BASH_BLOCK = re.compile(r"```bash\n(.*?)```", re.DOTALL)


def _prompt_files() -> list[Path]:
    return sorted(prompts_dir().glob("*.md"))


def _commands(text: str) -> list[list[str]]:
    """Every `vassi document` invocation in a prompt, as its argument list.

    The arguments of `vassi review` are only parsed, because the command does not end.

    Raises on any line the parser cannot account for. A parser that skipped what
    it did not understand would let a malformed command pass the budget check by
    never being checked at all.
    """
    out: list[list[str]] = []
    for block in _BASH_BLOCK.findall(text):
        for line in block.replace("\\\n", " ").splitlines():
            words = line.split()
            if not words or line.lstrip().startswith("#"):
                continue
            if words[:2] == ["vassi", "review"]:
                _ = build_parser().parse_args(words[1:])
                continue
            if words[:2] != ["vassi", "document"]:
                raise AssertionError(f"unparsed line in a bash block: {line!r}")
            out.append(words[2:])
    return out


def _render(words: list[str]) -> str:
    targets = [word for word in words if not word.startswith("-")]
    return document(
        *targets,
        index="--index" in words,
        recurse="-r" in words or "--recurse" in words,
    )


def _cases() -> list[tuple[str, list[str]]]:
    """Every symbol pull written in a prompt, one case each.

    Symbol pulls only. A prompt id is never named inside a bash block, so
    pulling a prompt by id is covered by its own case list below, against its
    own ceiling.
    """
    return [
        (f"{path.name}:{position}", words)
        for path in _prompt_files()
        for position, words in enumerate(_commands(path.read_text(encoding="utf-8")), 1)
    ]


def _prompt_ids() -> list[str]:
    """Every `vassi document <prompt_id>` the tool can serve, one case each."""
    return [path.stem for path in _prompt_files()]


@pytest.mark.parametrize("case,words", _cases(), ids=lambda value: value)
def test_every_prompt_command_resolves_and_fits(case: str, words: list[str]) -> None:
    text = _render(words)  # a bad target raises ValueError naming it
    assert len(text) <= MAX_COMMAND_CHARACTERS, (
        f"{case} renders {len(text):,} characters, over the "
        f"{MAX_COMMAND_CHARACTERS:,} budget; split it across two commands"
    )


@pytest.mark.parametrize("prompt_id", _prompt_ids(), ids=lambda value: value)
def test_pulling_a_prompt_by_id_fits_its_own_budget(prompt_id: str) -> None:
    text = document(prompt_id)
    assert len(text) <= MAX_PROMPT_CHARACTERS, (
        f"`vassi document {prompt_id}` renders {len(text):,} characters, over "
        f"the {MAX_PROMPT_CHARACTERS:,} budget a whole prompt gets. A prompt "
        "ships whole, so cut prose rather than splitting the file or raising "
        "the ceiling"
    )


def test_every_prompt_ships_commands_to_run() -> None:
    for path in _prompt_files():
        assert _commands(path.read_text(encoding="utf-8")), f"{path.name} has none"


@pytest.mark.parametrize("path", _prompt_files(), ids=lambda path: path.stem)
def test_every_block_of_a_prompt_names_its_language(path: Path) -> None:
    # The tests read the bash and the python blocks. A text block runs nowhere.
    fences = re.findall(r"^ *(?:```|~~~).*$", path.read_text("utf-8"), re.MULTILINE)
    assert set(fences[::2]) <= {"```bash", "```python", "```text"}
    assert set(fences[1::2]) == {"```"}


def test_every_guide_a_prompt_names_ships() -> None:
    shipped = {path.name for path in _prompt_files()}
    for path in _prompt_files():
        text = path.read_text(encoding="utf-8")
        named = set(re.findall(r"`(\w+\.md)`", text))
        assert named <= shipped, f"{path.name}: {named - shipped}"
        missing = re.search(r"\b(evaluation|optimization)\s+prompt\b", text)
        assert missing is None, f"{path.name}: {missing}"


def test_prompts_never_teach_an_unbounded_package_pull() -> None:
    """A package pulled recursively in full is the over-pull to avoid.

    No prompt uses ``-r`` today, so this passes vacuously; it is here to keep it
    that way, since a recursive full pull is the one command shape that cannot
    be brought under the budget by splitting it.
    """
    for path in _prompt_files():
        for words in _commands(path.read_text(encoding="utf-8")):
            recursive = "-r" in words or "--recurse" in words
            assert not recursive or "--index" in words, f"{path.name}: {words}"


def test_a_prompt_command_line_that_cannot_be_parsed_is_an_error() -> None:
    # The guard above is only worth having if the parser refuses what it cannot
    # read, rather than skipping it and reporting nothing.
    with pytest.raises(AssertionError, match="unparsed line"):
        _ = _commands("```bash\nvassi document a.b \\\n  a.c\necho surprise\n```")
