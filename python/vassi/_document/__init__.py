"""Print guides and reference pages as text, for AI agents and for reading."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

from . import introspect, taskmap
from .introspect import Entry
from .render import frame, render_entries, unique_entries


def _is_prompt_id(target: str) -> bool:
    return (taskmap.prompts_dir() / f"{target}.md").is_file()


def _attribute(module: ModuleType, qualname: str) -> object:
    """Return the object with this qualified name in a module, or None."""
    found: object = module
    for part in qualname.split("."):
        found = getattr(found, part, None)
    return found


def _not_in_reference(obj: object) -> ValueError:
    """The error for an object whose path in the reference is not known."""
    return ValueError(
        f"cannot find {obj!r} in the reference. Pass the path of a module, class, "
        + "function, method or property of vassi as a string, for example "
        + 'document("vassi.containers.group.Group.individuals").'
    )


def _dotted_for_object(obj: object) -> str:
    if inspect.ismodule(obj):
        return obj.__name__
    if inspect.ismethod(obj):
        obj = obj.__func__
    # The wrapper of a compiled method names the class that declares it.
    declaring = getattr(obj, "__signature_source__", None)
    if inspect.isfunction(obj) and isinstance(declaring, type):
        return f"{_dotted_for_object(declaring)}.{obj.__name__}"
    name: str | None = getattr(obj, "__qualname__", None) or getattr(
        obj, "__name__", None
    )
    if not name:
        raise _not_in_reference(obj)
    mod = getattr(obj, "__module__", "") or ""
    if mod.startswith("vassi.") and _stub_has(mod, name):
        return f"{mod}.{name}"
    # Compiled classes report vassi.core as their __module__, and their methods
    # the module of the signature wrapper. Neither is the path of the re-export.
    # Compare the object itself with those in the imported vassi modules.
    for modname, module in list(sys.modules.items()):
        if not modname.startswith("vassi."):
            continue
        if _attribute(module, name) is obj and _stub_has(modname, name):
            return f"{modname}.{name}"
    raise _not_in_reference(obj)


def _stub_has(module_dotted: str, qualname: str) -> bool:
    try:
        _ = introspect.entry_for(f"{module_dotted}.{qualname}")
    except ValueError:
        return False
    return True


class _Resolved(NamedTuple):
    """What a target resolved to, and the note a completed target earns."""

    item: str | Entry
    completion: str | None


def _resolve_target(target: object | str, *, recurse: bool) -> _Resolved:
    """A worked prompt's own text, or the Entry a symbol target names.

    A target that does not resolve as written is completed against the
    documented paths ending in it, when exactly one does. Anything else keeps
    the failure the target itself produced.
    """
    if isinstance(target, str) and _is_prompt_id(target):
        return _Resolved(taskmap.prompt_text(target), None)
    dotted = target if isinstance(target, str) else _dotted_for_object(target)
    try:
        return _Resolved(introspect.entry_for(dotted, recurse=recurse), None)
    except ValueError:
        candidates = introspect.completions_for(dotted)
        if len(candidates) != 1:
            raise
        completed = candidates[0]
    return _Resolved(
        introspect.entry_for(completed, recurse=recurse),
        f"Completed '{dotted}' to '{completed}'.",
    )


_TARGET_SEP = "\n\n" + ("=" * 70) + "\n\n"


def _render_targets(
    targets: tuple[object | str, ...], *, index: bool, recurse: bool
) -> str:
    """Render every target in order under one continuous entry numbering.

    Resolving all targets before rendering any keeps the numbering exact:
    the total is the count that survives de-duplication, known only once the
    last target has been expanded. A class that is itself a target keeps its whole
    description under ``index``, also if an earlier target includes its page.
    """
    seen: set[str] = set()
    class_targets: set[str] = set()
    runs: list[tuple[str | list[Entry], str | None]] = []
    for target in targets:
        item, completion = _resolve_target(target, recurse=recurse)
        if isinstance(item, Entry) and item.kind == "class":
            class_targets.add(item.dotted_path)
        run = item if isinstance(item, str) else unique_entries([item], seen=seen)
        runs.append((run, completion))
    total = sum(len(run) for run, _ in runs if not isinstance(run, str))
    blocks: list[str] = []
    number = 1
    for run, completion in runs:
        if isinstance(run, str):
            blocks.append(run)
            continue
        block = render_entries(
            run, index=index, whole=class_targets, first=number, total=total
        )
        number += len(run)
        if block and completion is not None:
            block = f"{completion}\n\n{block}"
        blocks.append(block)
    body = _TARGET_SEP.join(block for block in blocks if block)
    return frame(body, total) if body else body


def _copy_to_clipboard(text: str) -> None:
    from ..core import clipboard_set

    clipboard_set(text)


def _print(text: str) -> None:
    """Print the text to the stream of the caller, whose encoding does not change."""
    try:
        print(text)
    except UnicodeEncodeError as error:
        note = (
            "The encoding of the standard output lacks characters of this text. Pass "
            "the path of a file as output, or start Python with the option -X utf8."
        )
        error.add_note(note)
        raise


def document(
    *targets: object | str,
    index: bool = False,
    recurse: bool = False,
    clipboard: bool = False,
    output: bool | Path | str = False,
) -> str:
    """Return guides and pages of the reference as one text.

    The command ``vassi document`` prints the same text. An AI agent that runs on
    your computer, such as Claude Code or Codex, can run this command. For a chat
    that cannot run commands, copy the text with ``clipboard=True`` and paste it
    into the chat.

    Without a target, the text is an overview of the guides and modules, with
    instructions for an AI agent. With the name of a guide, it is the guide with
    additional instructions for the agent. With a class, a function or a module,
    it is the reference: the signatures with all overloads, and the
    descriptions.

    The page of a module or a class includes the pages of everything in it, also
    of the methods that a class inherits. An inherited method is listed under the
    path of the class that defines it. The text can be long. The page of
    ``vassi.containers.dataset`` has more than 100,000 characters, and many
    agents and chats cut a text of this length. First list the contents with
    ``index=True``, and then get the pages of the methods and functions that you
    need.

    The first and the last line state how many entries, words and characters are
    between them. If the text that arrives in a chat has fewer, a part is
    missing. Each page has a number such as ``[3/21]``.

    Args:
        targets: What to include. Each target is the name of a guide, such as
            ``"feature_config"``, the path of a module, class, function or
            method, such as ``"vassi.postural_features.common"``, or the module,
            class, function or method itself. For a property, pass the path. The
            end of a path is enough if only one documented path ends in it:
            ``"Sampler"`` stands for ``"vassi.containers.sampling.Sampler"``, and
            a line in the text says so. The name of a guide takes precedence.
            ``"sampling"`` is the guide, and ``"containers.sampling"`` is the
            module. A symbol that is in several targets is included once.
        index: ``True`` shortens every page to the signatures and the first
            sentence, about a sixth of the text. Guides and the description of a
            class that is itself a target are not shortened. Defaults to
            ``False``.
        recurse: ``True`` includes all submodules of a package. For
            ``"vassi.containers"``, this is about half a million characters, so
            combine it with ``index``. Defaults to ``False``, which includes
            only the symbols that you can import from the package itself.
        clipboard: ``True`` also copies the text to the clipboard. On Linux, the
            copy can be lost when the Python process ends. If there is no
            clipboard, a message is printed to standard error, and the text is
            printed unless ``output`` is set. Defaults to ``False``.
        output: ``True`` also prints the text. With the path of a file, the text
            is also written to this file. Defaults to ``False``.

    Returns:
        The text, also if it is copied, printed or written to a file.

    Raises:
        ValueError: If a string is neither the name of a guide nor a documented
            path, unless exactly one documented path ends in it.
        ValueError: If a module, class, function or method is not part of the
            reference.
        ValueError: If ``output`` is an empty string.
        TypeError: If ``output`` is neither a bool nor a path.
        UnicodeEncodeError: If the text is printed and the encoding of the standard
            output lacks some of its characters. On Windows, this can happen if the
            output of a script goes to a file.

    Example:
        >>> from vassi import document
        >>> bundle = document("vassi.postural_features.common.BaseSegment")
        >>> bundle.startswith("vassi-document: ")
        True
        >>> "class vassi.postural_features.common.BaseSegment" in bundle
        True
        >>> bundle.splitlines()[-1].startswith("vassi-document-end: ")
        True
    """
    if not targets:
        text = taskmap.build_map()
    else:
        text = _render_targets(targets, index=index, recurse=recurse)
    if output is True:
        _print(text)
    elif output is not False:
        msg = f"output must be True, False or the path of a file, got {output!r}"
        if output == "":
            raise ValueError(msg)
        try:
            path = Path(output)
        except TypeError as error:
            raise TypeError(msg) from error
        _ = path.write_text(text, encoding="utf-8")
    if clipboard:
        try:
            _copy_to_clipboard(text)
        except RuntimeError as err:
            if output is False:
                print(
                    f"clipboard unavailable ({err}); writing the bundle to "
                    + "stdout instead:",
                    file=sys.stderr,
                )
                _print(text)
            else:
                print(f"clipboard unavailable ({err})", file=sys.stderr)
    return text
