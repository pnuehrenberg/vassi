"""Tests for vassi._document target dispatch and package data."""

from __future__ import annotations

import inspect
import io
import re
import sys
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from vassi._document import document


def _pkg_root() -> Path:
    spec = find_spec("vassi")
    assert spec is not None and spec.submodule_search_locations is not None
    return Path(spec.submodule_search_locations[0])


def test_prompts_directory_shipped() -> None:
    prompts = _pkg_root() / "_document" / "prompts"
    assert prompts.is_dir()
    assert (prompts / "feature_config.md").is_file()


def test_no_targets_returns_map() -> None:
    text = document()
    assert "Build a feature kernel" in text


def test_string_symbol_target() -> None:
    text = document("vassi.postural_features.common.BaseSegment")
    assert "class vassi.postural_features.common.BaseSegment" in text


def test_prompt_id_target() -> None:
    text = document("feature_config")
    assert "config" in text.lower()


def test_object_module_target() -> None:
    import vassi.postural_features.common as common

    text = document(common)
    assert "vassi.postural_features.common" in text


def test_unresolvable_target_raises() -> None:
    with pytest.raises(ValueError, match="no_such_symbol"):
        _ = document("no_such_symbol")


def test_output_true_writes_stdout() -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        returned = document("feature_config", output=True)
    assert buf.getvalue().strip() == returned.strip()


def test_an_output_without_the_lines_of_a_table_names_the_solutions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = io.BytesIO()
    # `newline` keeps the line ends on Windows.
    stream = io.TextIOWrapper(content, encoding="cp1252", newline="")
    monkeypatch.setattr(sys, "stdout", stream)
    with pytest.raises(UnicodeEncodeError) as raised:
        _ = document("vassi.tabular_intervals.IntervalTable.clip", output=True)
    (note,) = raised.value.__notes__
    assert "output" in note
    assert "-X utf8" in note
    # The encoding of the stream does not change.
    print("ü", flush=True)
    assert content.getvalue() == b"\xfc\n"


def test_clipboard_true_calls_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, str] = {}

    def fake_set(text: str) -> None:
        calls["text"] = text

    import vassi.core as core

    monkeypatch.setattr(core, "clipboard_set", fake_set, raising=False)
    returned = document("feature_config", clipboard=True)
    assert calls["text"] == returned


def test_clipboard_failure_falls_back_to_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import vassi.core as core

    def boom(_text: str) -> None:
        raise RuntimeError("clipboard unavailable: no display")

    monkeypatch.setattr(core, "clipboard_set", boom, raising=False)
    # The clipboard is the only channel (output defaults to False); on failure
    # the bundle must still reach the user via stdout so it is never lost.
    returned = document("feature_config", clipboard=True)
    captured = capsys.readouterr()
    assert returned in captured.out
    assert "clipboard unavailable" in captured.err


def test_clipboard_backend_failure_preserves_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import vassi.core as core

    def boom(_text: str) -> None:
        raise RuntimeError("clipboard unavailable: no display")

    monkeypatch.setattr(core, "clipboard_set", boom, raising=False)
    target = tmp_path / "out.txt"
    # The output channel still delivers; clipboard failure is reported, not fatal.
    returned = document("feature_config", clipboard=True, output=target)
    assert target.read_text(encoding="utf-8") == returned


def test_document_is_public_and_documented() -> None:
    import vassi

    assert hasattr(vassi, "document")
    assert vassi.document.__doc__ is not None
    assert "``vassi document``" in vassi.document.__doc__


def test_class_object_and_string_resolve_identically() -> None:
    from vassi.containers.group import Group

    assert document(Group) == document("vassi.containers.group.Group")


def test_a_method_of_a_compiled_class_resolves_like_its_path() -> None:
    from vassi.containers.dataset import Dataset
    from vassi.containers.group import AnnotatedGroup, Group
    from vassi.doc_fixtures.containers import annotated_dataset_two_cages

    group = "vassi.containers.group"
    dataset = "vassi.containers.dataset"
    assert document(Group.with_predictions) == document(
        f"{group}.Group.with_predictions"
    )
    assert document(AnnotatedGroup.with_predictions) == document(
        f"{group}.AnnotatedGroup.with_predictions"
    )
    assert document(Dataset.from_view) == document(f"{dataset}.Dataset.from_view")
    assert document(annotated_dataset_two_cages().k_fold_predict) == document(
        f"{dataset}.AnnotatedDataset.k_fold_predict"
    )


def test_every_public_method_of_a_container_resolves_as_an_object() -> None:
    from vassi.containers import dataset, dyad, group, individual

    methods = [
        member
        for module in (dataset, dyad, group, individual)
        for name in module.__all__
        if inspect.isclass(cls := getattr(module, name))
        for method, member in inspect.getmembers(cls, inspect.isroutine)
        if not method.startswith("_") and method not in dir(object)
    ]
    assert len(methods) > 100
    for method in methods:
        assert document(method, index=True)


def test_a_method_resolves_to_the_class_whose_page_declares_it() -> None:
    from vassi.containers.group import AnnotatedGroup, Group

    # one compiled function, declared by both stubs
    group = "vassi.containers.group"
    assert document(Group.get) == document(f"{group}.Group.get")
    assert document(AnnotatedGroup.get) == document(f"{group}.AnnotatedGroup.get")


@pytest.mark.parametrize("name", ["property", "function", "value"])
def test_an_object_without_a_page_is_refused_with_the_advice_to_pass_a_path(
    name: str,
) -> None:
    from vassi.containers.group import Group

    target = {"property": Group.individuals, "function": np.mean, "value": 5}[name]
    message = f"{re.escape(repr(target))} in the reference. Pass the path of .* string"
    with pytest.raises(ValueError, match=message):
        _ = document(target)


@pytest.mark.parametrize(
    ("output", "error"), [(None, TypeError), (3, TypeError), ("", ValueError)]
)
def test_an_output_that_is_not_a_path_is_named(
    output: object, error: type[Exception]
) -> None:
    message = f"output must be True, False or the path of a file, got {output!r}"
    with pytest.raises(error, match=message):
        _ = document("feature_config", output=output)  # pyright: ignore[reportArgumentType]


def test_the_index_of_a_class_target_has_its_whole_description() -> None:
    path = "vassi.containers.group.Group"
    description = document(path).split("[2/", 1)[0].split("\n\n", 1)[1]
    listing = document(path, index=True)
    assert description.rstrip() in listing
    assert "Args:" not in listing.replace(description.rstrip(), "")
    # also if the module of the class comes first and contains its page
    assert description.split("] ", 1)[1].rstrip() in document(
        "vassi.containers.group", path, index=True
    )


def test_the_index_of_a_module_has_only_the_first_sentence_of_a_class() -> None:
    listing = document("vassi.containers.group", index=True)
    assert "Example:" not in listing


def test_overlapping_targets_dedupe_across_targets() -> None:
    # A class already shown by its module is not rendered a second time.
    text = document(
        "vassi.postural_features.common",
        "vassi.postural_features.common.BaseSegment",
    )
    assert text.count("class vassi.postural_features.common.BaseSegment") == 1


def test_subpackage_target_recurses_only_when_asked() -> None:
    package = "vassi.postural_features"
    shallow = document(package)
    # the package's own page is there, but its submodules are not expanded
    assert "module vassi.postural_features" in shallow
    assert "module vassi.postural_features.common" not in shallow
    recursed = document(package, recurse=True)
    # a class defined in a submodule is reached only under recurse
    assert "module vassi.postural_features.common" in recursed
    assert "class vassi.postural_features.common.BaseSegment" in recursed
    assert len(shallow) < len(recursed) / 5


def _page_numbers(text: str) -> list[tuple[int, int]]:
    """Every ``[i/total]`` a bundle stamps on a page header, in order."""
    return [
        (int(position), int(total))
        for position, total in re.findall(r"^\[(\d+)/(\d+)\] ", text, re.MULTILINE)
    ]


def test_numbering_is_continuous_across_several_targets() -> None:
    text = document(
        "vassi.containers.scoring",
        "vassi.containers.protocols",
        "vassi.containers.scoring.f1_score",  # already shown by its module
    )
    numbers = _page_numbers(text)
    totals = {total for _, total in numbers}
    assert len(totals) == 1  # one total for the whole bundle, not one per target
    assert [position for position, _ in numbers] == list(range(1, len(numbers) + 1))
    # the de-duplicated target contributes no page and consumes no number
    assert numbers[-1][0] == totals.pop()


def test_an_interleaved_prompt_consumes_no_page_number() -> None:
    text = document(
        "vassi.containers.scoring", "feature_config", "vassi.containers.protocols"
    )
    numbers = _page_numbers(text)
    assert [position for position, _ in numbers] == list(range(1, len(numbers) + 1))
    assert "## Pull the reference for this prompt" in text  # the prompt is there


def test_a_prompt_only_bundle_is_framed_and_still_checkable() -> None:
    text = document("feature_config")
    opening, closing = text.splitlines()[0], text.splitlines()[-1]
    assert opening.startswith("vassi-document: ")
    assert closing.startswith("vassi-document-end: ")
    assert "no symbol pages" in opening
    # a prompt has no pages, so the counts are the whole check, and each line
    # states them: whichever end a truncation leaves is the one that is read
    assert opening.split(": ", 1)[1] == closing.split(": ", 1)[1]
    body = text.split("\n\n", 1)[1].rsplit("\n\n", 1)[0]
    assert f"{len(body):,} characters" in closing


def test_recurse_does_not_change_a_module_that_has_no_submodules() -> None:
    module = "vassi.postural_features.common"
    assert document(module) == document(module, recurse=True)


def test_pure_python_package_is_pullable() -> None:
    # optimization ships only .py (no .pyi stub); it must still render.
    text = document("vassi.optimization")
    assert "run_optuna" in text
