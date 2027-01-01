"""Tests for the vassi document CLI."""

from __future__ import annotations

import io
import re
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from vassi._cli import main
from vassi._document import cli, introspect
from vassi._document.taskmap import prompt_ids

# A private name, leading underscore and not a dunder, anywhere but after a
# dot.
_PRIVATE_NAME = re.compile(r"(?<![\w.])_[A-Za-z]\w*")
# A private parameter name: one that a colon follows in a signature.
_PRIVATE_PARAMETER = re.compile(r"(?<=[(,*\s])_[A-Za-z]\w*(?=:)")


def _framed_body(bundle: str) -> str:
    """The text the marker lines wrap and count."""
    return bundle.split("\n\n", 1)[1].rsplit("\n\n", 1)[0]


def _bundle(*argv: str) -> str:
    """The bundle the CLI writes for these arguments."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(["document", *argv]) == 0
    return buf.getvalue()


def test_cli_prints_to_stdout_by_default() -> None:
    assert "config" in _bundle("feature_config").lower()


def test_cli_prints_the_lines_of_a_table_into_a_pipe() -> None:
    code = "import sys; from vassi._cli import main; sys.exit(main())"
    target = "vassi.tabular_intervals.IntervalTable.clip"
    process = subprocess.run(
        [sys.executable, "-c", code, "document", target], capture_output=True
    )
    assert process.returncode == 0, process.stderr.decode()
    assert "═" in process.stdout.decode("utf-8")


@pytest.mark.parametrize("options", [[], ["--clipboard"]])
def test_cli_names_its_options_if_the_output_lacks_characters(
    options: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import vassi.core as core

    # On Windows, the command sets the encoding of its output to UTF-8.
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(core, "clipboard_available", lambda: False)
    content = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(content, encoding="cp1252"))
    target = "vassi.tabular_intervals.IntervalTable.clip"
    assert main(["document", target, *options]) == 2
    error = capsys.readouterr().err
    assert "--output FILE" in error
    assert "PYTHONUTF8=1" in error


def test_cli_output_redirects_to_file(tmp_path: Path) -> None:
    target = tmp_path / "bundle.txt"
    rc = main(["document", "feature_config", "--output", str(target)])
    assert rc == 0
    assert target.is_file() and target.read_text(encoding="utf-8")


def test_cli_no_targets_prints_map() -> None:
    assert "Build a feature kernel" in _bundle()


def test_cli_index_cuts_the_pages_but_keeps_every_one() -> None:
    def run(*argv: str) -> str:
        return _bundle("vassi.containers.scoring", *argv)

    full, index = run(), run("--index")
    assert len(index) < len(full) / 2
    # the cut is depth, not breadth: every page is still listed, with its
    # signature, and the numbering agrees across the two forms
    assert "[3/3] vassi.containers.scoring.f1_score" in index
    assert "[3/3] vassi.containers.scoring.f1_score" in full
    assert "f1_score(y_true:" in index
    assert "Raises:" in full and "Raises:" not in index


@pytest.mark.parametrize("flag", ["-r", "--recurse"])
def test_cli_recurse_expands_a_package_under_either_spelling(flag: str) -> None:
    def run(*argv: str) -> str:
        return _bundle("vassi.postural_features", *argv)

    shallow, recursed = run("--index"), run("--index", flag)
    assert "module vassi.postural_features.common" not in shallow
    assert "module vassi.postural_features.common" in recursed


def test_cli_unresolvable_target_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Nothing under vassi ends in that name: nothing to complete it to,
    # nothing to suggest.
    rc = main(["document", "no_such_symbol"])
    assert rc == 2
    err = capsys.readouterr().err
    assert (
        "'no_such_symbol' is neither the name of a guide nor a documented path" in err
    )
    assert "did you mean" not in err


def test_cli_lists_the_guides_for_an_unknown_name(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["document", "sleap"]) == 2
    err = capsys.readouterr().err
    assert "'sleap' is neither the name of a guide nor a documented path" in err
    assert prompt_ids()
    for guide in prompt_ids():
        assert guide in err


def test_cli_does_not_list_the_guides_beside_a_suggested_path(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["document", "SamplingFn"]) == 2
    err = capsys.readouterr().err
    assert "did you mean" in err
    assert "import_external_tracks" not in err


def test_cli_clipboard_suppresses_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    import vassi.core as core

    # Other systems keep the copy without a helper.
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(core, "clipboard_available", lambda: True, raising=False)
    monkeypatch.setattr(cli, "_serve_clipboard_in_background", lambda _t: None)
    # the clipboard takes over; nothing on stdout
    assert _bundle("feature_config", "--clipboard") == ""


def test_cli_clipboard_spawns_background_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vassi.core as core

    served: list[str] = []
    # Other systems keep the copy without a helper.
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(core, "clipboard_available", lambda: True, raising=False)
    monkeypatch.setattr(cli, "_serve_clipboard_in_background", served.append)
    rc = main(["document", "feature_config", "--clipboard"])
    assert rc == 0
    assert len(served) == 1 and served[0]  # the bundle was handed to the helper


def test_cli_clipboard_no_backend_falls_back_to_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vassi.core as core

    monkeypatch.setattr(core, "clipboard_available", lambda: False, raising=False)
    # the bundle is printed as the fallback
    assert "config" in _bundle("feature_config", "--clipboard").lower()


def test_cli_prints_an_alias_definition_rather_than_its_name_alone() -> None:
    # A page that drops the value leaves the alias name repeating itself; the
    # definition is the only thing the page has to say.
    out = _bundle("vassi.optimization.experiment.SamplingFn")
    assert (
        "type SamplingFn = protocols.SamplingFn[AnnotatedDataset, "
        "BaseExtractor, CategoryConfig]"
    ) in out


def test_cli_prints_a_type_variable_by_its_bound() -> None:
    # A stub names its type variables for its own use; a reader needs the
    # shapes they stand for.
    out = _bundle("vassi.containers.scoping", "-r")
    assert (
        "__init__(self, data: "
        "np.ndarray[tuple[int, int, int], np.dtype[np.float64]] | "
        "np.ndarray[tuple[int, int], np.dtype[np.float64]] | "
        "np.ndarray[tuple[int], np.dtype[np.float64]]) -> None"
    ) in out
    assert (
        "__init__(self, mapping: Mapping[int | str | "
        "tuple[int | str, int | str] | SpecificActor, Hashable]) -> None"
    ) in out
    assert (
        "__init__(self, mapping: Mapping[tuple[int | str, int | str], "
        "Hashable]) -> None"
    ) in out


def test_no_page_prints_a_private_type_name() -> None:
    # A parameter may be named privately, which is part of the call shape a
    # caller has to spell. A type may not: the reader cannot look up a name
    # the package keeps to itself.
    out = _bundle("vassi", "-r", "--index")
    assert _PRIVATE_NAME.search(_PRIVATE_PARAMETER.sub("", out)) is None


def test_cli_suggests_the_qualified_path_on_a_bare_name_miss(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A signature prints the leaf name only, so a reader guessing its module
    # gets the paths that end in that name instead of a bare refusal.
    rc = main(["document", "vassi.containers.sampling.SamplingFn"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "'SamplingFn' not found in vassi.containers.sampling" in err
    assert "did you mean" in err
    assert "vassi.containers.protocols.SamplingFn" in err


def test_cli_lists_every_home_of_an_ambiguous_short_target(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Two modules declare a SamplingFn. No one page to pick; the reader
    # disambiguates in the next call.
    rc = main(["document", "SamplingFn"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "'SamplingFn' is neither the name of a guide nor a documented path" in err
    assert "did you mean: vassi.containers.protocols.SamplingFn" in err
    assert "did you mean: vassi.optimization.experiment.SamplingFn" in err


def test_cli_reports_the_miss_when_the_package_index_is_unreadable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Completing a target walks the whole package index, which a deployment
    # that cannot locate its own root refuses; the reader still hears about
    # the target that failed.
    def unreadable(_name: str, root: str) -> list[str]:
        raise ValueError(f"no documented path {root!r}")

    monkeypatch.setattr(introspect, "paths_ending_in", unreadable)
    rc = main(["document", "MetricsSpec"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "'MetricsSpec' is neither the name of a guide nor a documented path" in err


def test_cli_completes_an_unambiguous_short_target() -> None:
    # A reader who has only seen the leaf name gets the page it names.
    out = _bundle("MetricsSpec")
    body = _framed_body(out)
    completion, blank, first_page = body.splitlines()[:3]
    assert completion == (
        "Completed 'MetricsSpec' to 'vassi.optimization.metrics.MetricsSpec'."
    )
    assert not blank
    assert first_page.endswith("class vassi.optimization.metrics.MetricsSpec")
    # the line is part of the text the marker lines count
    assert f"{len(body):,} characters" in out.splitlines()[0]


def test_cli_completes_a_dotted_tail() -> None:
    body = _framed_body(_bundle("sampling.Sampler"))
    assert body.startswith(
        "Completed 'sampling.Sampler' to 'vassi.containers.sampling.Sampler'."
    )
    assert "class vassi.containers.sampling.Sampler" in body


def test_each_completion_line_precedes_the_target_it_completed() -> None:
    body = _framed_body(_bundle("sampling.Sampler", "MetricsSpec", "--index"))
    first = body.index("Completed 'sampling.Sampler'")
    sampler = body.index("class vassi.containers.sampling.Sampler")
    second = body.index("Completed 'MetricsSpec'")
    spec = body.index("class vassi.optimization.metrics.MetricsSpec")
    assert first < sampler < second < spec
