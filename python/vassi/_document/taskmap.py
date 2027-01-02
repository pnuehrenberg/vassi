"""Build the no-targets map of the public surface.

Three layers, no redundancy: a hand-maintained task header (the one piece not
auto-derived), a live directory of modules, and an auto-generated worked-prompts
section. The directory stops at modules because a symbol-level listing is what
``document(..., index=True)`` produces on demand, with the signatures this map
cannot afford to carry for the whole package at once.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from .introspect import Entry, entry_for, first_sentence, package_root
from .render import CHECK, frame, normalize_roles
from .views import agent_view

# Hand-maintained orientation layer (task -> area hint). Compact glob-style
# hints, not literal document() calls: the directory below names the modules
# exactly and the prompts section gives the worked path, so full calls would
# only duplicate.
TASK_MAP: list[tuple[str, str]] = [
    (
        "Build a feature kernel (speeds, angles, distances, velocities, windows)",
        "vassi.postural_features.*",
    ),
    (
        (
            "Run a kernel on a dataset (landmarks and other arrays, features toward "
            "the nearest neighbors, several extractors in one matrix)"
        ),
        "vassi.containers.sampling, vassi.containers.scoping.source_scope",
    ),
    (
        "Load / view / sample / evaluate tracking data",
        "vassi.containers.*, vassi.trajectory.*, "
        + "vassi.columnar_store.*, vassi.tabular_intervals.*",
    ),
    (
        (
            "Draw training samples / dyad negative sampling "
            "(feature matrix, class balance, indices, negatives by neighbor rank)"
        ),
        "vassi.containers.sampling, vassi.containers.scoping",
    ),
    (
        (
            "Train a behavior classifier without leakage "
            "(train/test split by animal, balanced fit, k-fold cross-validation)"
        ),
        "vassi.containers.dataset, vassi.containers.scoring, "
        + "vassi.containers.protocols, vassi.containers.sampling, "
        + "vassi.containers.scoping",
    ),
    (
        (
            "Refine and evaluate predictions "
            "(smooth probabilities, threshold/argmax discretize, clean short gaps "
            "and intervals, resolve dyad overlaps, the three macro-F1 levels)"
        ),
        "vassi.containers.dataset, vassi.containers.scoring",
    ),
    (
        (
            "Look at intervals in the video and correct them "
            "(table with filters and edits, in JupyterLab or the browser)"
        ),
        "vassi.review",
    ),
    (
        (
            "Clean / wrangle messy behavior annotations before import "
            "(sort, merge same-label, resolve overlaps, quantize, aggregate bouts)"
        ),
        "vassi.tabular_intervals",
    ),
    (
        (
            "Import behavior annotations into a labeled dataset "
            "(interval tables, categories, with_annotations, unlabeled gaps)"
        ),
        "vassi.tabular_intervals, vassi.containers",
    ),
    (
        (
            "Label, refine and evaluate behaviors that can occur at the same time "
            "(one target per set of categories that exclude each other, scores "
            "by target)"
        ),
        "vassi.containers.multi_target, vassi.containers.dataset",
    ),
    (
        (
            "Train and cross-validate a classifier for several targets "
            "(same folds and samples, missing labels, shared trees or one model "
            "per target, new recordings without labels)"
        ),
        "vassi.containers.multi_target, vassi.containers.protocols, "
        + "vassi.optimization",
    ),
    (
        (
            "Hyperparameter search "
            "(search space, compare the best trials with the present settings on new "
            "folds, choose only the postprocessing)"
        ),
        "vassi.optimization",
    ),
]

# The check the marker lines stamp, wrapped to the width the guidance is
# written at. Step 4 interpolates it rather than restating it, so the map and
# the frame cannot teach different checks.
_WRAPPED_CHECK = textwrap.fill(
    CHECK, width=79, initial_indent="   ", subsequent_indent="   "
)

# The start of the map, written for an AI agent. Most agents run `vassi document`
# themselves. In a chat that cannot run commands, the user pastes the output.
GUIDANCE = f"""\
vassi: instructions for AI agents, and an overview of the package

vassi is a Python library for analyzing animal behavior from existing tracking
data. It does not track or estimate pose itself: it reads trajectories produced
by external tools, builds postural features from them, and trains and evaluates
behavior classifiers. This overview lists the tasks with the modules for each,
the guides, and the public modules. It is not the full documentation. The
one-line summaries are not enough to write correct code, and you have not seen
vassi's real signatures.

If you can run commands where vassi is installed, run `vassi document` yourself
and read its output. If you cannot, ask the user to run it with `--clipboard`,
which copies the output, and to paste it into the chat as text. An attached file
often does not reach you. The targets in the commands below are examples.

How to help the user:
1. Map the request to the task areas below and list the modules it touches.
   A real task usually spans several related modules. Name all of them, not just
   the most obvious one. If a guide matches the task, read it first, one guide
   per command: `vassi document feature_config`. A guide has a complete example
   and the choices to settle with the user. It does not contain signatures and is
   not enough alone. Its section "Pull the reference for this prompt" has the
   commands for the pages that you need with it. Run them, and use steps 2 and 3
   for symbols that they do not cover.
2. List what a module holds before pulling any of it, the way you would run
   `ls` before opening a file. `--index` cuts every page to its signatures and
   first sentence, about a sixth of the size:

    # run in the environment where vassi is installed, or prefix with `uv run`:
    vassi document vassi.postural_features.common --index

   A package stops at the symbols it publishes. List its submodules one by one,
   by their paths below. `-r` adds all of them, which is more than 80,000
   characters for `vassi.containers`, even with `--index`.
3. Now pull in full only the functions and methods you intend to call, named
   from that listing. This is the real reference: every overload and the
   complete prose. Pull narrowly; a handful of pages is the right size for this
   step. A class counts as a container too, since its page carries every method
   it has, inherited ones included: list it with `--index`, then pull the
   methods you need by name. An inherited method is listed under the class that
   declares it, and that is the path to pull it by. If the class itself is the
   target, `--index` shows its whole description, which explains for example
   `len()` and iteration. In the listing of a module it is cut to one sentence.

    vassi document vassi.postural_features.common.distance \\
      vassi.postural_features.common.angle

4. Check that each pull arrived whole before relying on it. Both ends carry a
   `vassi-document` line stating the exact counts of the text between them.
{_WRAPPED_CHECK}
   Pull fewer targets at a time and read the missing part before going on. If a
   pull will not fit, write it to a file with `--output FILE` and read the file.
   Never treat a short bundle as complete.
5. Only write vassi code once you have those real signatures. Do not infer or
   invent a signature from a one-line summary or from a guide alone. If a page is
   missing, get it rather than guessing.

When you write code:
- Many functions are overloaded or return union types (`A | B`). Use the
  overload that matches the call; never collapse `A | B` to `A`.
- Cover every requirement the request makes. If part of it has no obvious
  representation in the symbols you pulled, ask rather than silently dropping it.
- When the request does not pin down a choice the code must make, ask before
  writing rather than guessing: a wrong assumption runs cleanly and produces a
  confidently wrong result. Grounding fixes the interface, not the data or intent.
- If you can run vassi, run it to confirm a detail you are unsure of (a source
  list, an element type, an array shape) before depending on it. If you cannot,
  ask the user rather than assuming. The "Decide first" list of each guide names
  the task-specific choices to settle this way.
- Treat decisive parameters as questions, not defaults. When a signature you
  pulled has a required argument, or an optional one whose default silently picks a
  behavior that changes the result, and the request has not already specified it,
  raise the choice to the user and ask for a decision rather than taking the
  default.
- Once you can quote the signatures you need, deliver the complete runnable
  result, not a sketch."""


# The section headers of the map. Written as string constants rather than
# appended lines so that the wrapping in the source is the wrapping the reader
# sees, at the same width as GUIDANCE above. The entry lines themselves are
# exempt: a path and its summary run as long as they run, and folding them would
# break the one-entry-per-line shape.
TASKS_HEADER = """\
Pick an area by task. `.*` stands for the modules of a package, which are listed
below. It is not a target that you can pass."""

PROMPTS_HEADER = """\
Guides for common tasks. The name in backticks is the target to pass, one guide
per command: `vassi document <name>`."""

MODULES_HEADER = """\
Every public module, one line each. This is a directory of modules, not of
symbols: to see what a module holds, with the signatures, list it with
`vassi document <dotted path> --index`. Only `vassi.doc_fixtures` is missing here.
Its modules build the small datasets of the examples in the reference."""


def _public_module_dotted_paths() -> list[str]:
    """Every shippable public module, from the .pyi/.py tree on disk.

    Prefers stubs but also picks up pure-Python packages (optimization) that
    ship only .py. A module with both a stub and a shim is listed once.
    """
    root = package_root()
    skip_top = {"_document", "doc_fixtures"}
    out: list[str] = []
    seen: set[str] = set()
    for source in sorted(root.rglob("*.py*")):
        if source.suffix not in (".pyi", ".py"):
            continue
        rel = source.relative_to(root)
        if rel.parts and rel.parts[0] in skip_top:
            continue
        if any(part.startswith("_") for part in rel.parts[:-1]):
            continue
        if rel.stem == "__init__":
            parts = rel.parts[:-1]
        else:
            parts = rel.parts[:-1] + (rel.stem,)
        if any(p.startswith("_") for p in parts):
            continue
        dotted = ".".join(("vassi", *parts)) if parts else "vassi"
        if dotted not in seen:
            seen.add(dotted)
            out.append(dotted)
    return out


def prompts_dir() -> Path:
    """The folder with one ``<prompt_id>.md`` for each worked prompt."""
    return package_root() / "_document" / "prompts"


def prompt_text(prompt_id: str) -> str:
    """A worked prompt as an AI agent reads it."""
    return agent_view((prompts_dir() / f"{prompt_id}.md").read_text(encoding="utf-8"))


def prompt_summary(prompt_id: str) -> str:
    """One-sentence summary parsed from a worked prompt.

    The H1 line is the human title; the first sentence of the first body
    paragraph (up to the first period) is the summary.
    """
    body_lines: list[str] = []
    for line in prompt_text(prompt_id).splitlines():
        if line.startswith("#") or (not line.strip() and not body_lines):
            continue
        if not line.strip():
            break
        body_lines.append(line.strip())
    return first_sentence(" ".join(body_lines))


def prompt_ids() -> list[str]:
    """The names of the guides, sorted."""
    return sorted(p.stem for p in prompts_dir().glob("*.md"))


def _map_modules() -> list[tuple[str, Entry]]:
    """Every public module that has a locatable stub, with its entry."""
    modules: list[tuple[str, Entry]] = []
    for module_dotted in _public_module_dotted_paths():
        try:
            modules.append((module_dotted, entry_for(module_dotted)))
        except ValueError:
            continue
    return modules


def build_map() -> str:
    modules = _map_modules()
    ids = prompt_ids()
    # Prompts and modules share one numbering: both are entries a reader pulls
    # by name, so one sequence numbers each of them once and the entry count on
    # the marker lines covers the whole map.
    total = len(ids) + len(modules)
    number = 1
    parts: list[str] = [GUIDANCE, "", TASKS_HEADER]
    for desc, hint in TASK_MAP:
        parts.append(f"- {desc}: {hint}")
    if ids:
        parts.extend(("", PROMPTS_HEADER))
        for prompt_id in ids:
            parts.append(
                f"[{number}/{total}] `{prompt_id}`: {prompt_summary(prompt_id)}"
            )
            number += 1
    parts.extend(("", MODULES_HEADER, ""))
    for module_dotted, entry in modules:
        summary = normalize_roles(first_sentence(entry.docstring))
        parts.append(f"[{number}/{total}] {module_dotted}: {summary}")
        number += 1
    return frame("\n".join(parts), total)
