"""Tests for vassi._document.taskmap."""

from __future__ import annotations

from vassi._document import render, taskmap


def test_map_never_dangles_a_separator():
    lines = taskmap.build_map().splitlines()
    # every module keeps its summary on the same line as its path
    assert [line for line in lines if line.endswith(": ")] == []


def test_map_has_three_layers():
    text = taskmap.build_map()
    # operator guidance + task header
    assert "paste" in text.lower()
    assert "Build a feature kernel" in text
    # module directory: a known module, with its summary
    assert "vassi.postural_features.common: " in text
    # worked-prompts section: a prompt id
    assert "feature_config" in text


def test_map_directs_symbol_lookup_to_the_index_rather_than_listing_symbols():
    text = taskmap.build_map()
    # the directory stops at modules; symbols come from `--index` on one of them
    assert [line for line in text.splitlines() if line.startswith("  vassi.")] == []
    assert "--index" in text
    # and the map, which every reader pulls first, stays inside the same budget
    # the worked-prompt commands are held to in test_document_prompts
    assert len(text) <= 24_000


def test_map_points_to_unlabeled_gaps_and_to_classifiers_for_several_targets():
    areas = dict(taskmap.TASK_MAP)
    assert any("unlabeled gaps" in task for task in areas)
    several = [area for task, area in areas.items() if "several targets" in task]
    assert several == [
        "vassi.containers.multi_target, vassi.containers.protocols, vassi.optimization"
    ]


def test_map_points_to_the_multi_target_datasets():
    [area] = [area for task, area in taskmap.TASK_MAP if "at the same time" in task]
    assert "vassi.containers.multi_target" in area.split(", ")
    assert "] vassi.containers.multi_target: Datasets with" in taskmap.build_map()


def test_map_points_to_the_extractors_for_neighbors():
    [area] = [area for task, area in taskmap.TASK_MAP if "nearest neighbors" in task]
    assert area.split(", ") == [
        "vassi.containers.sampling",
        "vassi.containers.scoping.source_scope",
    ]


def test_map_points_to_the_review_interface():
    [area] = [area for task, area in taskmap.TASK_MAP if "in the video" in task]
    assert area == "vassi.review"


def test_prompt_summary_parsed_from_file():
    summary = taskmap.prompt_summary("feature_config")
    assert summary.endswith(".")
    assert len(summary) > 0


def test_map_opens_with_exact_counts():
    header, blank, rest = taskmap.build_map().split("\n", 2)
    assert blank == ""
    assert header.startswith("vassi-document: ")
    body, closing = rest.rsplit("\n\n", 1)
    # the counts describe the body, are measured rather than estimated, and the
    # closing marker repeats them
    assert f"{len(body.split()):,} words" in header
    assert f"{len(body):,} characters" in header
    # both lines state those counts and the check to run on them, so the map is
    # checkable from whichever end a truncation leaves
    assert header.split(": ", 1)[1] == closing.split(": ", 1)[1]


def test_map_numbers_every_module_and_ends_on_the_last_one():
    lines = taskmap.build_map().splitlines()
    numbered = [line for line in lines if line.startswith("[")]
    total = len(numbered)
    assert numbered[0].startswith(f"[1/{total}] ")
    assert numbered[-1].startswith(f"[{total}/{total}] ")
    # the numbered entries are the tail of the map: the task-area bullets come
    # first, so the entries a reader pulls by name sit together in one block
    tail = lines[lines.index(numbered[-1]) :]
    assert [line for line in tail if line.startswith("- ")] == []


def test_map_teaches_the_index_first_pull():
    assert "--index" in taskmap.GUIDANCE


def test_guidance_states_the_check_the_marker_lines_carry():
    # the guidance wraps the check to its own width, so compare on words: what
    # this asserts is that the guidance carries the frame's check verbatim, the
    # two having no second wording to drift into
    guidance = " ".join(taskmap.GUIDANCE.split())
    assert " ".join(render.CHECK.split()) in guidance


def test_guidance_never_asks_for_the_last_page_number():
    # the numbering check is retired, and the guidance's own prose is the half
    # of the map the frame's check does not reach
    assert "numbered" not in taskmap.GUIDANCE
    assert "[i/total]" not in taskmap.GUIDANCE
    assert "[n/n]" not in taskmap.GUIDANCE


def test_guidance_never_asks_whether_the_closing_line_is_there():
    # a reader holding only the tail of a cut bundle has the closing line and
    # nothing else, and cannot tell that an opening line ever existed
    assert "closing line" not in taskmap.GUIDANCE
