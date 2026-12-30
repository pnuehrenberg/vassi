"""Tests of the widget in Chrome."""

from __future__ import annotations

import base64
import io
import os
import re
import time
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from shutil import copyfile

import av
import numpy as np
import pytest
from numpy.typing import NDArray
from playwright.sync_api import (
    Browser,
    FloatRect,
    Locator,
    Page,
    Route,
    expect,
    sync_playwright,
)
from pydantic import JsonValue

from tests._paths import REPO
from vassi.review import Review
from vassi.review._observations import Value
from vassi.review._project import Project
from vassi.review._server import STATIC, Server, parse_range
from vassi.review._session import Session
from vassi.review._tables import read_table
from vassi.review._video import Video
from vassi.review._widget import kernel_server

from .conftest import BIT_WIDTH, BITS, HEIGHT, WIDTH, write_tracks, write_video

pytestmark = pytest.mark.skipif(
    os.environ.get("VASSI_RUN_BROWSER_TESTS") != "1",
    reason="VASSI_RUN_BROWSER_TESTS=1 runs the tests in Google Chrome",
)

# The computers of GitHub do not have a graphics card. Chrome is too slow there to draw
# most frames of a video at its normal speed.
WITHOUT_GPU = os.environ.get("GITHUB_ACTIONS") == "true"
# Without these flags, Chrome draws without the graphics card if it does not have a
# window.
GPU = ["--use-angle=gl-egl", "--ignore-gpu-blocklist", "--enable-gpu"]
FLAGS = [] if WITHOUT_GPU else GPU
ACTOR_COLOR = "#FF0000"
# Positions in the canvas, for the numbers that `conftest.py` puts into the videos and
# the tracks.
READ_CANVASES = """
({ WIDTH, HEIGHT, BITS, BIT_WIDTH }) => {
  const root = document.querySelector("vassi-review").shadowRoot;
  const [picture, overlay] = root.querySelectorAll("canvas");
  const row = (canvas, y) =>
    canvas.getContext("2d")
      .getImageData(0, Math.round((y * canvas.height) / HEIGHT), canvas.width, 1).data;
  const code = row(picture, 20);
  let video = 0;
  for (let bit = 0; bit < BITS; bit++) {
    const x = Math.round(((bit + 0.5) * BIT_WIDTH * picture.width) / WIDTH);
    if (code[4 * x] > 127) video |= 1 << bit;
  }
  const line = row(overlay, 50);
  let [sum, count] = [0, 0];
  for (let x = 0; x < overlay.width; x++) {
    if (line[4 * x] < 200 || line[4 * x + 1] > 50) continue;
    // Pixels at the borders are partly transparent.
    sum += (x + 0.5) * line[4 * x + 3];
    count += line[4 * x + 3];
  }
  return [video, Math.round((sum / count) * (WIDTH / overlay.width) - 28)];
}
"""
EMPTY_CANVASES = """
[...document.querySelector("vassi-review").shadowRoot.querySelectorAll("canvas")].every(
  (canvas) => canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height)
    .data.every((value) => value === 0))
"""
LAYOUT = {"WIDTH": WIDTH, "HEIGHT": HEIGHT, "BITS": BITS, "BIT_WIDTH": BIT_WIDTH}
RECORD_PLAYBACK = f"""
(layout) => new Promise((resolve) => {{
  const read = {READ_CANVASES};
  const button = document.querySelector("vassi-review").shadowRoot
    .querySelector('button[aria-label="Play"]');
  const frames = [];
  button.click();
  const sample = () => {{
    frames.push(read(layout)); if (button.getAttribute("aria-label") === "Play" &&
    frames.length > 5) resolve(frames); else requestAnimationFrame(sample);
  }};
  requestAnimationFrame(sample);
}})
"""


@pytest.fixture(scope="module")
def server() -> Server:
    server = Server()
    server.start()
    return server


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", args=FLAGS)
        yield browser
        browser.close()


@pytest.fixture
def page(browser: Browser) -> Iterator[Page]:
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.set_default_timeout(8000)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    yield page
    page.close()
    assert errors == []


def open_widget(page: Page, server: Server, project: Project) -> Session:
    session = Session(project, None, {})
    _ = page.goto(f"http://127.0.0.1:{server.port}{server.add(session)}")
    return session


def cells(page: Page, title: str) -> list[str]:
    headers = page.locator("thead tr").first.locator("th").all_inner_texts()
    position = [header.split("\n")[0].strip() for header in headers].index(title) + 1
    return page.locator(f"tbody td:nth-child({position})").all_inner_texts()


def frame_label(page: Page) -> Locator:
    """The number of the frame, as soon as its picture is on the screen."""
    return page.locator(".frame[aria-busy=false]")


def slider(page: Page) -> Locator:
    return page.get_by_label("Frame", exact=True)


def last_frame(page: Page) -> int:
    return int(slider(page).get_by_role("slider").get_attribute("aria-valuemax") or 0)


def final_box(element: Locator, opened: Locator) -> FloatRect:
    """The place of an element after a dialog or menu is open completely."""
    opened.evaluate(
        """async (opened) => {
          for (const { finished } of opened.getAnimations()) await finished;
        }"""
    )
    box = element.bounding_box()
    assert box is not None
    return box


def slider_box(page: Page) -> FloatRect:
    return final_box(slider(page), page.get_by_role("dialog"))


def go_to(page: Page, frame: int) -> None:
    """Click on the slider at a frame, for ranges that start at frame 0."""
    box = slider_box(page)
    x = box["width"] * frame / last_frame(page)
    slider(page).click(position={"x": min(x, box["width"] - 1), "y": box["height"] / 2})
    expect(frame_label(page)).to_have_text(f"Frame {frame}")


def choose(page: Page, field: str, option: str) -> None:
    """Choose an option of a field with a list."""
    page.get_by_label(field, exact=True).click()
    page.get_by_role("option", name=option, exact=True).click()
    expect(page.get_by_role("option")).to_have_count(0)


def edit_menu(page: Page) -> Locator:
    """The menu with the values of the observation in the video dialog."""
    return page.locator("[data-slot=popover-content]")


def edit_line(page: Page, title: str) -> Locator:
    """The line of a column in this menu."""
    return edit_menu(page).get_by_role("option", name=re.compile(f"^{title}"))


def hold_next_edit(page: Page) -> list[Route]:
    """The next request for an edit. It waits until the test continues it."""
    waiting: list[Route] = []

    def hold(route: Route) -> None:
        if route.request.method == "PATCH" and not waiting:
            waiting.append(route)
        else:
            route.continue_()

    _ = page.route(re.compile(r"api/tables/\w+$"), hold)
    return waiting


def save_table(page: Page, path: Path) -> None:
    """Save the open table to a new file."""
    page.get_by_label("Save the table to a file").click()
    page.get_by_label("Path").fill(str(path.parent))
    page.get_by_label("Path").press("Enter")
    page.get_by_label("File name").fill(path.name)
    page.get_by_role("button", name="Save", exact=True).click()
    expect(page.get_by_label("File name")).to_have_count(0)


def choose_file(page: Page, button: str, file: Path) -> None:
    """Open a file with a button of the dialog with the files."""
    page.get_by_label(button, exact=True).click()
    page.get_by_label("Path").fill(str(file))
    page.get_by_label("Path").press("Enter")
    expect(page.get_by_label("Path")).to_have_count(0)


def open_first_video(page: Page) -> None:
    page.get_by_label("Show the video").first.click()
    expect(frame_label(page)).to_have_text("Frame 0")
    assert page.evaluate(READ_CANVASES, LAYOUT) == [0, 0]


def decode(source: bytes | Path) -> list[NDArray[np.uint8]]:
    """The images of a video file, or of a picture."""
    with av.open(
        io.BytesIO(source) if isinstance(source, bytes) else source, "r"
    ) as container:
        frames = container.decode(container.streams.video[0])
        return [frame.to_ndarray(format="rgb24").astype(np.uint8) for frame in frames]


def read_image(image: NDArray[np.uint8]) -> tuple[int, int]:
    """Frame numbers of the video and of the overlay in a picture of both."""
    height, width = image.shape[:2]
    code: NDArray[np.uint8] = image[round(20 * height / HEIGHT)]
    centers = [round((bit + 0.5) * BIT_WIDTH * width / WIDTH) for bit in range(BITS)]
    video = sum(1 << bit for bit, x in enumerate(centers) if code[x, 0] > 127)
    line = image[round(50 * height / HEIGHT)].astype(int)
    redness = np.clip(line[:, 0] - line[:, 1:].max(axis=1) - 20, 0, None)
    center = np.average(np.arange(width) + 0.5, weights=redness)
    return video, round(float(center) * WIDTH / width - 28)


def read_screenshot(page: Page) -> tuple[int, int]:
    """Frame numbers in the picture on the screen."""
    return read_image(decode(page.locator(".stage").screenshot())[0])


def video_project(
    tracks: Path,
    observations: Path,
    *videos: Path,
    convert: bool = False,
    label: bool = False,
) -> Project:
    render: dict[str, JsonValue] = {
        "cropRoi": False,
        "drawLabel": label,
        "actorColor": ACTOR_COLOR,
        "convertAlways": convert,
        "convertedHeight": 720,
    }
    return Project(
        tracks=tracks,
        observations={"labels": observations},
        videos={"one": list(videos)},
        settings={"render": render},
    )


def plain_project(
    tracks: Path, observations: Path, hidden_columns: list[JsonValue] | None = None
) -> Project:
    """A project that shows the tracks on a plain color."""
    return Project(
        tracks=tracks,
        observations={"labels": observations},
        settings={
            "render": {"background": "color"},
            "table": {"hiddenColumns": hidden_columns or []},
        },
    )


@pytest.mark.parametrize(
    ("name", "convert"),
    [
        ("reordered", False),
        ("late", False),
        ("variable", False),
        ("mpeg4", False),
        ("reordered", True),
        ("variable", True),
    ],
)
def test_video_and_overlay_show_the_same_frame(
    page: Page,
    server: Server,
    videos: dict[str, Path],
    tracks_file: Path,
    observations_file: Path,
    name: str,
    convert: bool,
) -> None:
    project = video_project(
        tracks_file, observations_file, videos[name], convert=convert
    )
    _ = open_widget(page, server, project)
    open_first_video(page)
    last = last_frame(page)
    assert last >= 55

    if WITHOUT_GPU:
        choose(page, "Speed", "0.25\u00d7")
    # Every frame that the page draws during playback.
    frames: list[tuple[int, int]] = page.evaluate(RECORD_PLAYBACK, LAYOUT)
    assert [video for video, _ in frames] == [overlay for _, overlay in frames]
    numbers = [video for video, _ in frames]
    assert numbers == sorted(numbers)
    expect(frame_label(page)).to_have_text(f"Frame {last}")
    assert len(set(numbers)) > 0.7 * last

    # Single frames, requested in any order.
    for frame in (0, last, 31, 30, 7, last - 1, 1, 44):
        go_to(page, frame)
        assert page.evaluate(READ_CANVASES, LAYOUT) == [frame, frame]
    for _ in range(3):
        page.get_by_label("Next frame").click()
    # The keys also work while the slider has the focus.
    slider(page).get_by_role("slider").focus()
    page.keyboard.press("ArrowLeft")
    page.keyboard.press("Shift+ArrowRight")
    expect(frame_label(page)).to_have_text("Frame 56")
    assert page.evaluate(READ_CANVASES, LAYOUT) == [56, 56]


@pytest.mark.parametrize("name", ["reordered", "mpeg4"])
def test_composed_picture_shows_the_same_frame(
    page: Page,
    server: Server,
    videos: dict[str, Path],
    tracks_file: Path,
    observations_file: Path,
    name: str,
) -> None:
    project = video_project(tracks_file, observations_file, videos[name])
    _ = open_widget(page, server, project)
    open_first_video(page)
    choose(page, "Speed", "0.5\u00d7")
    page.get_by_label("Looped playback").click()
    page.get_by_label("Play", exact=True).click()
    pictures = [read_screenshot(page) for _ in range(25)]
    assert [video for video, _ in pictures] == [overlay for _, overlay in pictures]
    assert len({video for video, _ in pictures}) > 10

    # A step after a pause starts from the frame on the screen.
    slider(page).click(position={"x": 100, "y": 5})
    page.wait_for_timeout(300)
    page.get_by_label("Pause", exact=True).click()
    page.wait_for_timeout(200)
    paused = int(frame_label(page).inner_text().removeprefix("Frame "))
    page.keyboard.press("ArrowRight")
    expect(frame_label(page)).to_have_text(f"Frame {paused + 1}")
    assert read_screenshot(page) == (paused + 1, paused + 1)

    # Other settings keep the frame.
    page.get_by_label("Render settings").click()
    choose(page, "Background", "Color")
    expect(frame_label(page)).to_have_text(f"Frame {paused + 1}")


RECORD_SLIDER = """
() => {
  const root = document.querySelector("vassi-review").shadowRoot;
  const slider = root.querySelector('[aria-label="Frame"] [role="slider"]');
  window.positions = [];
  const sample = () => {
    window.positions.push(Number(slider.getAttribute("aria-valuenow")));
    window.sampling = requestAnimationFrame(sample);
  };
  sample();
}
"""


def test_dialog_moves_through_the_rows_of_the_table(
    page: Page,
    server: Server,
    tracks_file: Path,
    observations_file: Path,
    videos: dict[str, Path],
) -> None:
    project = video_project(tracks_file, observations_file, videos["reordered"])
    project.settings["table"] = {"rowsPerPage": 1}
    _ = open_widget(page, server, project)
    page.get_by_role("button", name="Start", exact=True).dblclick()
    page.get_by_label("Filter Category").click()
    page.get_by_role("option", name="chase").click()
    close_menu(page)
    page.get_by_label("Show the video").click()
    dialog = page.get_by_role("dialog")
    layout_size = "(element) => [element.offsetWidth, element.offsetHeight]"
    size = dialog.evaluate(layout_size)
    before, after = (
        page.get_by_label(f"{name} observation") for name in ("Previous", "Next")
    )
    before.hover()
    expect(
        page.get_by_text("This is the first observation in the table")
    ).to_be_visible()
    expect(before).to_have_attribute("aria-disabled", "true")
    after.click()
    expect(before).to_have_attribute("aria-disabled", "false")
    expect(after).to_have_attribute("aria-disabled", "true")
    page.get_by_label("Start of the observation").click()
    expect(frame_label(page)).to_have_text("Frame 20")
    assert dialog.evaluate(layout_size) == size
    # The buttons are centered above the video, also with the settings beside it.
    for _ in range(2):
        page.get_by_label("Render settings").click()
        expect(before).to_be_visible()
        left, right, stage = (
            element.bounding_box()
            for element in (before, after, page.locator(".stage"))
        )
        assert left is not None
        assert right is not None
        assert stage is not None
        center = (left["x"] + right["x"] + right["width"]) / 2
        assert center == pytest.approx(stage["x"] + stage["width"] / 2, abs=1)
    page.keyboard.press("ArrowUp")
    expect(before).to_have_attribute("aria-disabled", "true")
    page.keyboard.press("ArrowDown")
    expect(after).to_have_attribute("aria-disabled", "true")
    # In fullscreen mode, the observation is still named, and the buttons work.
    page.get_by_role("dialog").get_by_label("Fullscreen").click()
    expect(page.get_by_label("Leave fullscreen mode")).to_be_visible()
    # The settings and their lists are there, too. Keys in a field do not move the
    # video.
    page.get_by_label("Render settings").click()
    margin = page.get_by_label("Margin around the individuals (px)")
    margin.press("ArrowUp")
    expect(margin).to_have_value("101")
    choose(page, "Background", "Color")
    page.get_by_label("Render settings").click()
    expect(margin).to_have_count(0)
    before.click()
    expect(before).to_have_attribute("aria-disabled", "true")
    after.click()
    expect(page.locator("[data-slot=dialog-title]")).to_contain_text("chase")
    page.get_by_label("Leave fullscreen mode").click()
    expect(page.get_by_label("Leave fullscreen mode")).to_have_count(0)
    close_menu(page)
    # The table shows the page with the row that was opened last.
    assert cells(page, "Start") == ["20"]
    # The button to close the dialog is beside the settings, and closes them first.
    page.get_by_label("Show the video").click()
    page.get_by_label("Render settings").click()
    expect(margin).to_be_visible()
    page.get_by_role("button", name="Close").click()
    expect(margin).to_have_count(0)
    expect(dialog).to_be_visible()
    # The next keys belong to the video again.
    expect(dialog).to_be_focused()
    page.get_by_label("Render settings").click()
    margin.press("Escape")
    expect(margin).to_have_count(0)
    expect(dialog).to_be_focused()
    page.get_by_role("button", name="Close").click()
    expect(dialog).to_have_count(0)


def test_keys_belong_to_the_video_in_fullscreen_mode(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = plain_project(tracks_file, observations_file)
    _ = open_widget(page, server, project)
    page.get_by_label("Show the video").first.click()
    expect(frame_label(page)).to_have_text("Frame 0")
    page.get_by_role("dialog").get_by_label("Fullscreen").click()
    leave = page.get_by_label("Leave fullscreen mode")
    expect(leave).to_be_visible()
    page.keyboard.press("ArrowRight")
    expect(frame_label(page)).to_have_text("Frame 1")
    # The same after a click on a button, and after a menu or the settings are closed.
    page.keyboard.press("e")
    expect(edit_menu(page)).to_be_visible()
    page.keyboard.press("ArrowRight")
    close_menu(page)
    page.keyboard.press("ArrowRight")
    expect(frame_label(page)).to_have_text("Frame 2")
    page.get_by_label("Looped playback").click()
    page.keyboard.press("Space")
    expect(page.get_by_label("Pause", exact=True)).to_be_visible()
    page.keyboard.press("Space")
    expect(page.get_by_label("Play", exact=True)).to_be_visible()
    page.get_by_label("Render settings").click()
    page.get_by_label("Margin around the individuals (px)").press("Escape")
    expect(page.get_by_label("Margin around the individuals (px)")).to_have_count(0)
    page.keyboard.press("ArrowDown")
    expect(page.locator("[data-slot=dialog-title]")).to_contain_text("background")
    expect(frame_label(page)).to_have_text("Frame 10")
    leave.click()
    expect(leave).to_have_count(0)
    page.keyboard.press("ArrowRight")
    expect(frame_label(page)).to_have_text("Frame 11")
    # The menu stays open if the browser leaves the mode.
    page.get_by_role("dialog").get_by_label("Fullscreen").click()
    expect(leave).to_be_visible()
    page.keyboard.press("e")
    edit_line(page, "Category").click()
    page.evaluate("document.exitFullscreen()")
    expect(leave).to_have_count(0)
    expect(page.get_by_placeholder("Search")).to_be_focused()
    close_menu(page)
    page.keyboard.press("ArrowRight")
    expect(frame_label(page)).to_have_text("Frame 12")


def test_menu_edits_the_values_of_the_observation(
    page: Page, server: Server, tracks_file: Path, tmp_path: Path
) -> None:
    file = tmp_path / "labels.csv"
    _ = file.write_text(
        "group,actor,recipient,category,start,stop,"
        + "mean_probability,note,score,true_category,valid,week\n"
        + "one,0,1,chase,20,39,0.9,,0.5,False,False,1\n"
        + "one,1,2,approach,60,80,0.8,,0.25,True,True,2\n"
    )
    project = plain_project(tracks_file, file, ["week"])
    session = open_widget(page, server, project)
    # The table shows the values that vassi has computed as text.
    row = page.locator("tbody tr").first
    expect(row.get_by_role("checkbox")).to_have_count(1)
    edits = row.locator("[aria-label^=Edit]")
    names = "(elements) => elements.map((element) => element.ariaLabel.slice(5))"
    assert edits.evaluate_all(names) == [
        *("Recipient", "Category", "Start", "Stop", "Note", "Score")
    ]

    page.get_by_label("Show the video").first.click()
    expect(frame_label(page)).to_have_text("Frame 0")
    menu, options = edit_menu(page), edit_menu(page).get_by_role("option")
    title = page.locator("[data-slot=dialog-title]")
    page.get_by_label("Edit values").click()
    expect(options).to_have_text(
        ["Recipient 1", "Category chase", "Note \u2013", "Score 0.500", "Valid"]
    )
    edit_line(page, "Category").click()
    options.filter(has_text="approach").click()
    expect(menu).to_have_count(0)
    expect(title).to_contain_text("approach")

    # The keys choose a line, and belong to the video again after Escape.
    for key in ("e", "ArrowRight", "i", "ArrowDown", "Enter"):
        page.keyboard.press(key)
    expect(page.get_by_placeholder("Search")).to_be_focused()
    page.get_by_label("Back", exact=True).click()
    expect(edit_line(page, "Category")).to_have_attribute("data-selected", "")
    close_menu(page)
    page.keyboard.press("ArrowRight")
    expect(frame_label(page)).to_have_text("Frame 1")

    page.keyboard.press("e")
    edit_line(page, "Recipient").click()
    expect(options).to_have_text(["1", "2"])
    expect(page.get_by_label("New value")).to_have_count(0)
    options.last.click()
    expect(menu).to_have_count(0)
    page.keyboard.press("e")
    edit_line(page, "Note").click()
    expect(page.get_by_label("New value")).to_be_focused()
    page.keyboard.type("unclear")
    page.keyboard.press("Enter")
    expect(menu).to_have_count(0)
    page.keyboard.press("e")
    edit_line(page, "Score").click()
    page.get_by_role("spinbutton", name="Score").fill("")
    page.keyboard.press("Enter")
    expect(menu).to_contain_text("Input must be numeric.")
    page.keyboard.type("0.75")
    page.get_by_role("button", name="Save", exact=True).click()
    expect(menu).to_have_count(0)

    # A checkbox changes at once, and the menu stays open.
    page.keyboard.press("e")
    valid = edit_line(page, "Valid")
    valid.click()
    expect(valid).to_be_checked()
    page.keyboard.press("Space")
    expect(valid).not_to_be_checked()
    page.keyboard.press("Enter")
    expect(valid).to_be_checked()
    # Screen readers read the state of the line. A click of a script on the checkbox
    # itself changes it once.
    checkbox = valid.locator("[data-slot=checkbox]")
    expect(checkbox).to_have_attribute("inert", "")
    checkbox.evaluate("(element) => element.click()")
    expect(valid).not_to_be_checked()
    valid.click()
    expect(valid).to_be_checked()
    close_menu(page)
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).to_have_count(0)
    expect(row.get_by_role("checkbox")).to_be_checked()
    table = session.tables["labels"]
    assert [table.value(0, key) for key in ("category", "recipient", "note")] == [
        *("approach", 2, "unclear")
    ]
    assert (table.value(0, "score"), table.value(0, "valid")) == (0.75, "True")
    checked = [edit["after"] for edit in table.history[0] if edit["column"] == "valid"]
    assert checked == ["True", "False", "True", "False", "True"]


def test_tab_stays_in_the_lines_of_the_menu(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = plain_project(tracks_file, observations_file)
    _ = open_widget(page, server, project)
    page.get_by_label("Show the video").first.click()
    expect(frame_label(page)).to_have_text("Frame 0")
    lines = edit_menu(page).get_by_role("listbox", name="Edit values")

    def check_keys() -> None:
        page.keyboard.press("e")
        for key in ("Tab", "Shift+Tab", "Shift+Tab"):
            expect(lines).to_be_focused()
            page.keyboard.press(key)
        expect(lines).to_be_focused()
        for title in ("Category", "Score"):
            page.keyboard.press("ArrowDown")
            line = edit_line(page, title)
            expect(line).to_have_attribute("data-selected", "")
            # Screen readers read the line with this id.
            marked = line.get_attribute("id")
            assert marked is not None
            expect(lines).to_have_attribute("aria-activedescendant", marked)
        close_menu(page)

    check_keys()
    page.get_by_role("dialog").get_by_label("Fullscreen").click()
    expect(page.get_by_label("Leave fullscreen mode")).to_be_visible()
    check_keys()
    expect(page.locator("[data-slot=dialog-title]")).to_contain_text("chase")


def test_menu_belongs_to_one_observation(
    page: Page, server: Server, tracks_file: Path, tmp_path: Path
) -> None:
    file = tmp_path / "labels.csv"
    _ = file.write_text(
        "group,actor,category,start,stop,valid\n"
        + "one,0,chase,20,39,False\none,1,approach,60,80,False\n"
    )
    _ = open_widget(page, server, plain_project(tracks_file, file))
    page.get_by_label("Show the video").first.click()
    title, valid = page.locator("[data-slot=dialog-title]"), edit_line(page, "Valid")
    hold_closing_menus(page)
    waiting = hold_next_edit(page)
    page.keyboard.press("e")
    with page.expect_request(lambda request: request.method == "PATCH"):
        valid.click()
    expect(valid).to_be_checked()
    for key in ("Escape", "ArrowDown", "e"):
        page.keyboard.press(key)
    expect(title).to_contain_text("approach")
    expect(edit_menu(page)).to_have_attribute("data-state", "open")
    expect(valid).not_to_be_checked()
    valid.click()
    expect(valid).to_be_checked()
    waiting[0].continue_()
    checkboxes = page.locator("tbody [data-slot=checkbox]")
    for row in range(2):
        expect(checkboxes.nth(row)).to_have_attribute("data-state", "checked")
    category, created = edit_line(page, "Category"), page.get_by_label("New value")
    category.click()
    created.fill("discarded")
    page.keyboard.press("Escape")
    page.keyboard.press("e")
    category.click()
    expect(created).to_have_value("")
    # Assistive software can press a button beside the open menu.
    created.fill("discarded")
    page.get_by_label("Previous observation").evaluate("(button) => button.click()")
    expect(title).to_contain_text("chase")
    expect(edit_menu(page)).to_have_count(0)
    expect(frame_label(page)).to_have_text("Frame 0")
    page.keyboard.press("ArrowRight")
    expect(frame_label(page)).to_have_text("Frame 1")


def test_long_editor_of_the_menu_fits_into_the_window(
    page: Page, server: Server, tracks_file: Path, tmp_path: Path
) -> None:
    page.set_viewport_size({"width": 1366, "height": 650})
    project = plain_project(tracks_file, write_many_labels(tmp_path / "labels.csv"))
    _ = open_widget(page, server, project)
    page.get_by_label("Show the video").first.click()
    expect(frame_label(page)).to_have_text("Frame 0")
    stage = final_box(page.locator(".stage"), page.get_by_role("dialog"))
    x = stage["x"] + stage["width"] / 2
    for y in (300, 324, 326, 350):
        page.mouse.click(x, y, button="right")
        edit_line(page, "Category").click()
        check_fields_around_labels(page, "Back", "Search", "New value")
        close_menu(page)


def test_right_click_on_the_video_opens_the_menu(
    page: Page,
    server: Server,
    videos: dict[str, Path],
    tracks_file: Path,
    tmp_path: Path,
) -> None:
    file = tmp_path / "labels.csv"
    # The menu does not need the picture.
    _ = file.write_text("group,actor,category,start,stop\none,0,chase,200,220\n")
    _ = open_widget(page, server, video_project(tracks_file, file, videos["mpeg4"]))
    # JupyterLab opens its menu if the page around the widget receives the event.
    page.evaluate(
        """() => {
          window.others = 0;
          document.addEventListener("contextmenu", () => (window.others += 1));
        }"""
    )
    page.get_by_label("Show the video").click()
    dialog = page.get_by_role("dialog")
    expect(dialog.get_by_role("alert")).to_contain_text("is outside of the video")
    stage = final_box(page.locator(".stage"), dialog)
    menu = edit_menu(page)

    def right_click(x: float, y: float) -> None:
        page.mouse.click(x, y, button="right")

    # The second click is beside the open menu, which covers the page. The menu opens to
    # the side with more space.
    for part, edge in ((0.3, "top"), (0.1, "top"), (0.9, "bottom")):
        x = stage["x"] + part * stage["width"]
        y = stage["y"] + part * stage["height"]
        right_click(x, y)
        expect(edit_line(page, "Category")).to_be_visible()
        _ = page.wait_for_function(
            """([menu, edge, x, y]) => {
              const box = menu.getBoundingClientRect();
              return Math.hypot(box.left - x, box[edge] - y) < 6;
            }""",
            arg=[menu.element_handle(), edge, x, y],
        )
        expect(edit_line(page, "Category")).to_have_attribute("data-selected", "")
        edit_line(page, "Category").click()
        expect(page.get_by_placeholder("Search")).to_be_focused()
    assert page.evaluate("window.others") == 0
    close_menu(page)
    page.keyboard.press("e")
    expect(edit_line(page, "Category")).to_be_visible()
    close_menu(page)
    # The menu does not open beside the video, or while another list covers the page.
    right_click(stage["x"] + 5, stage["y"] - 5)
    page.get_by_label("Speed").click()
    x, y = stage["x"] + 5, stage["y"] + 5
    video = page.locator(".stage").element_handle()
    _ = page.wait_for_function(IS_COVERED, arg=[video, x, y])
    right_click(x, y)
    assert page.evaluate("window.others") == 2
    expect(menu).to_have_count(0)


def test_menu_explains_a_refused_value(
    page: Page, server: Server, tracks_file: Path, tmp_path: Path
) -> None:
    file = tmp_path / "labels.csv"
    # Two rows have the same text. A new one would be the 257th.
    rows = [f"one,0,chase,{row},{row},text {max(1, row)}" for row in range(257)]
    _ = file.write_text("\n".join(["group,actor,category,start,stop,note", *rows]))
    project = plain_project(tracks_file, file)
    session = open_widget(page, server, project)
    page.get_by_label("Show the video").first.click()
    menu = edit_menu(page)
    page.get_by_label("Edit values").click()
    edit_line(page, "Note").click()
    page.get_by_label("New value").fill("another")
    page.keyboard.press("Enter")
    expect(menu).to_contain_text("at most 256 different texts")
    expect(page.get_by_label("New value")).to_have_value("another")
    page.get_by_label("Back", exact=True).click()
    expect(edit_line(page, "Note")).to_contain_text("text 1")
    assert not session.tables["labels"].edited


def test_a_late_answer_does_not_close_another_menu(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = plain_project(tracks_file, observations_file)
    _ = open_widget(page, server, project)
    page.get_by_label("Show the video").first.click()
    waiting = hold_next_edit(page)
    page.get_by_label("Edit values").click()
    edit_line(page, "Category").click()
    with page.expect_request(lambda request: request.method == "PATCH"):
        page.get_by_role("option", name="approach").click()
    close_menu(page)
    page.keyboard.press("e")
    expect(edit_line(page, "Category")).to_contain_text("chase")
    waiting[0].continue_()
    expect(edit_line(page, "Category")).to_contain_text("approach")
    expect(edit_menu(page)).to_have_attribute("data-state", "open")


def test_menu_is_missing_without_a_value_to_edit(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = plain_project(
        tracks_file, observations_file, ["recipient", "category", "score"]
    )
    _ = open_widget(page, server, project)
    page.get_by_label("Show the video").first.click()
    expect(page.get_by_label("Stop here")).to_be_visible()
    expect(page.get_by_label("Edit values")).to_have_count(0)


def test_start_and_stop_are_set_from_the_shown_frame(
    page: Page,
    server: Server,
    tracks_file: Path,
    observations_file: Path,
    videos: dict[str, Path],
) -> None:
    project = video_project(tracks_file, observations_file, videos["reordered"])
    session = open_widget(page, server, project)

    def boundaries() -> list[Value]:
        return [session.tables["labels"].value(0, key) for key in ("start", "stop")]

    open_first_video(page)
    before = boundaries()
    go_to(page, 30)
    start, stop = page.get_by_label("Start here"), page.get_by_label("Stop here")
    start.click()
    expect(page.get_by_label("Edit Start").first).to_have_text("30")
    # The video stays at its frame. The start and the stop can be the same frame.
    expect(frame_label(page)).to_have_text("Frame 30")
    page.keyboard.press("o")
    expect(page.get_by_label("Edit Stop").first).to_have_text("30")
    assert boundaries() == [30, 30]
    page.keyboard.press("ArrowLeft")
    expect(stop).to_have_attribute("aria-disabled", "true")
    page.keyboard.press("o")
    expect(page.get_by_role("dialog").get_by_role("alert")).to_be_visible()
    assert boundaries() == [30, 30]
    page.keyboard.press("Shift+I")
    expect(page.get_by_label("Edit Start").first).to_have_text("29")
    page.keyboard.press("Escape")
    page.get_by_label("Edits of this row").first.click()
    page.get_by_label("Undo this and all later edits").first.click()
    expect(page.get_by_label("Edit Start").first).to_have_text(str(before[0]))
    assert boundaries() == before


# A slow connection. The video does not move until it is released.
HOLD_VIDEO = """
(video) => {
  const media = HTMLMediaElement.prototype;
  const { get, set } = Object.getOwnPropertyDescriptor(media, "currentTime");
  let requested;
  Object.defineProperty(video, "currentTime", {
    configurable: true,
    get: () => get.call(video),
    set: (time) => (requested = time),
  });
  video.release = () => {
    delete video.currentTime;
    set.call(video, requested);
  };
}
"""


def test_start_and_stop_do_not_wait_for_the_picture(
    page: Page,
    server: Server,
    tracks_file: Path,
    observations_file: Path,
    videos: dict[str, Path],
) -> None:
    project = video_project(tracks_file, observations_file, videos["reordered"])
    session = open_widget(page, server, project)
    open_first_video(page)
    video = page.locator("video")
    video.evaluate(HOLD_VIDEO)
    page.get_by_label("Start of the observation").click()
    page.keyboard.press("Shift+ArrowRight")
    # The slider, the number and the buttons are at the chosen frame. The picture is
    # marked as late.
    expect(slider(page).get_by_role("slider")).to_have_attribute("aria-valuenow", "30")
    expect(page.locator(".frame")).to_have_text("Frame 30")
    expect(page.get_by_label("Loading")).to_be_visible()
    assert page.evaluate(READ_CANVASES, LAYOUT) == [0, 0]
    page.keyboard.press("i")
    expect(page.get_by_label("Edit Start").first).to_have_text("30")
    page.keyboard.press("ArrowRight")
    page.get_by_label("Stop here").click()
    expect(page.get_by_label("Edit Stop").first).to_have_text("31")
    table = session.tables["labels"]
    assert (table.value(0, "start"), table.value(0, "stop")) == (30, 31)
    video.evaluate("(video) => video.release()")
    expect(page.get_by_label("Loading")).to_have_count(0)
    expect(frame_label(page)).to_have_text("Frame 31")
    assert page.evaluate(READ_CANVASES, LAYOUT) == [31, 31]


@pytest.mark.parametrize("playing", [False, True])
def test_dragged_slider_follows_the_pointer(
    page: Page,
    server: Server,
    videos: dict[str, Path],
    tracks_file: Path,
    observations_file: Path,
    playing: bool,
) -> None:
    project = video_project(tracks_file, observations_file, videos["reordered"])
    _ = open_widget(page, server, project)
    open_first_video(page)
    box = slider_box(page)
    y = box["y"] + box["height"] / 2
    if playing:
        page.get_by_label("Play", exact=True).click()
    page.mouse.move(box["x"] + 0.2 * box["width"], y)
    page.mouse.down()
    page.evaluate(RECORD_SLIDER)
    for step in range(60):
        page.mouse.move(box["x"] + (0.2 + 0.01 * step) * box["width"], y)
        page.wait_for_timeout(8)
    page.wait_for_timeout(200)
    positions: list[int] = page.evaluate(
        "() => (cancelAnimationFrame(window.sampling), window.positions)"
    )
    page.mouse.up()
    assert positions == sorted(positions)
    # The number depends on the load of the computer.
    assert len(set(positions)) > 5
    if playing:
        expect(page.get_by_label("Pause", exact=True)).to_be_visible()
    else:
        expect(frame_label(page)).to_have_text(f"Frame {positions[-1]}")
        assert page.evaluate(READ_CANVASES, LAYOUT) == [positions[-1], positions[-1]]


def test_video_continues_in_the_next_file(
    page: Page,
    server: Server,
    videos: dict[str, Path],
    tracks_file: Path,
    observations_file: Path,
) -> None:
    count = 25
    first = write_video(tracks_file.parent / "first.mp4", frames=count)
    project = video_project(tracks_file, observations_file, first, videos["reordered"])
    _ = open_widget(page, server, project)
    open_first_video(page)
    for frame in (count - 1, count, 60):
        go_to(page, frame)
        expected = [frame if frame < count else frame - count, frame]
        assert page.evaluate(READ_CANVASES, LAYOUT) == expected


def test_unreachable_frames_are_converted(
    page: Page,
    server: Server,
    videos: dict[str, Path],
    tracks_file: Path,
    observations_file: Path,
) -> None:
    project = video_project(tracks_file, observations_file, videos["no_edit_list"])
    session = open_widget(page, server, project)
    open_first_video(page)
    for frame in (59, 60, 58, 1, 57):
        go_to(page, frame)
        assert page.evaluate(READ_CANVASES, LAYOUT) == [frame, frame]
    # A drag that ends during the conversion does not go on after it. With another stop,
    # the server has to convert the video again.
    page.get_by_role("button", name="Close").click()
    session.change("labels", lambda table: table.set_value(0, "stop", 45))
    _ = page.reload()
    open_first_video(page)
    box = slider_box(page)
    y = box["y"] + box["height"] / 2

    def release_first(route: Route) -> None:
        page.mouse.up()
        route.continue_()

    _ = page.route("**/api/clips", release_first)
    page.mouse.move(box["x"] + 0.2 * box["width"], y)
    page.mouse.down()
    page.mouse.move(box["x"] + 59 / last_frame(page) * box["width"], y)
    expect(frame_label(page)).to_have_text("Frame 59")
    page.mouse.move(box["x"] + 0.4 * box["width"], y)
    page.wait_for_timeout(200)
    expect(frame_label(page)).to_have_text("Frame 59")


LIVE_PICTURE = """
([width, height]) => {
  const root = document.querySelector("vassi-review").shadowRoot;
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  const context = canvas.getContext("2d");
  for (const layer of root.querySelectorAll("canvas")) {
    context.drawImage(layer, 0, 0, width, height);
  }
  return canvas.toDataURL("image/png").split(",")[1];
}
"""


@pytest.mark.parametrize(
    ("name", "crop"),
    [
        ("reordered", False),
        ("reordered", True),
        ("rotated_180", False),
        ("rotated_90", False),
    ],
)
def test_download_shows_the_same_as_the_page(
    browser: Browser,
    server: Server,
    videos: dict[str, Path],
    tracks_file: Path,
    observations_file: Path,
    tmp_path: Path,
    name: str,
    crop: bool,
) -> None:
    page = browser.new_page(
        viewport={"width": 1280, "height": 900}, device_scale_factor=2
    )
    project = video_project(tracks_file, observations_file, videos[name], label=True)
    render = project.settings["render"]
    assert isinstance(render, dict)
    render["cropRoi"] = crop
    if not crop:
        del render["convertedHeight"]
    _ = open_widget(page, server, project)
    page.get_by_label("Show the video").first.click()
    expect(frame_label(page)).to_have_text("Frame 0")
    with page.expect_download() as download:
        page.get_by_label("Download with the overlay").click()
    path = tmp_path / download.value.suggested_filename
    download.value.save_as(path)
    assert path.name == "one_chase_20.mp4"
    images = decode(path)
    assert len(images) == last_frame(page) + 1
    if not crop:
        original = Video(videos[name])
        assert images[0].shape == (original.height, original.width, 3)
    if name == "reordered" and not crop:
        assert [read_image(image) for image in images] == [
            (i, i) for i in range(len(images))
        ]
    height, width = images[0].shape[:2]
    for frame in (0, 19, 20, 39, 40, 69):
        go_to(page, frame)
        live = decode(base64.b64decode(page.evaluate(LIVE_PICTURE, [width, height])))[0]
        difference = np.abs(live.astype(int) - images[frame]).max(axis=-1)
        assert difference.mean() < 4
        assert (difference > 60).mean() < 0.003
    page.close()


def test_plain_background_without_a_video(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    render: dict[str, JsonValue] = {"background": "color", "backgroundColor": "#00FF00"}
    project = Project(
        tracks=tracks_file,
        observations={"labels": observations_file},
        settings={"render": {**render, "cropRoi": False}},
    )
    _ = open_widget(page, server, project)
    page.get_by_label("Show the video").first.click()
    expect(frame_label(page)).to_have_text("Frame 0")
    pixel = page.locator(".picture").evaluate(
        "(canvas) => [...canvas.getContext('2d').getImageData(3, 3, 1, 1).data]"
    )
    assert pixel == [0, 255, 0, 255]
    page.get_by_label("Play", exact=True).click()
    expect(page.get_by_label("Play", exact=True)).to_be_visible()
    expect(frame_label(page)).to_have_text("Frame 69")


# Whether the overlay contains a label, and the ratio of the sides of the picture.
READ_STAGE = """
() => {
  const root = document.querySelector("vassi-review").shadowRoot;
  const overlay = root.querySelector(".overlay");
  const { width, height } = overlay;
  const context = overlay.getContext("2d");
  const pixel = context.getImageData(width / 2, 0.9 * height, 1, 1).data;
  return [pixel[3] > 0, width / height];
}
"""


def test_picture_contains_the_pair_and_its_labels(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(
        tracks=tracks_file,
        observations={"labels": observations_file},
        settings={"render": {"background": "color", "frameRate": 30}},
    )
    session = open_widget(page, server, project)
    page.get_by_label("Show the video").first.click()
    expect(frame_label(page)).to_have_text("Frame 0")
    # The first two individuals from frame 0 to 69, with the margin of 100 pixels.
    _ = page.wait_for_function(
        f"(ratio) => Math.abs(({READ_STAGE})()[1] / ratio - 1) < 0.01", arg=386 / 220
    )
    # The observation from 60 to 80 belongs to another pair.
    labels = []
    for frame in (10, 30, 50, 65):
        go_to(page, frame)
        labels.append(page.evaluate(READ_STAGE)[0])
    assert labels == [False, True, True, False]
    page.get_by_label("Render settings").click()
    page.get_by_role("tab", name="Labels").click()
    choose(page, "Labels of", "The opened observation")
    go_to(page, 50)
    assert not page.evaluate(READ_STAGE)[0]
    # Settings are kept if the page is closed right after a change.
    _ = page.reload()
    expect(page.locator("tbody tr")).to_have_count(4)
    render = session.project.settings["render"]
    assert isinstance(render, dict)
    assert render["observations"] == "selected"


def test_speed_loop_and_space_bar(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(
        tracks=tracks_file,
        observations={"labels": observations_file},
        settings={"render": {"background": "color", "frameRate": 30}},
    )
    _ = open_widget(page, server, project)
    page.get_by_label("Show the video").first.click()
    expect(frame_label(page)).to_have_text("Frame 0")
    dialog = page.get_by_role("dialog")
    # 70 frames take 2.3 s with the normal speed, and 0.6 s with the fourfold one.
    choose(page, "Speed", "4\u00d7")
    dialog.focus()
    start = time.monotonic()
    page.keyboard.press("Space")
    expect(page.get_by_label("Pause", exact=True)).to_be_visible()
    expect(page.get_by_label("Play", exact=True)).to_be_visible()
    assert time.monotonic() - start < 2
    expect(frame_label(page)).to_have_text("Frame 69")
    page.get_by_label("Looped playback").click()
    page.keyboard.press("Space")
    # This is longer than one round.
    page.wait_for_timeout(900)
    expect(page.get_by_label("Pause", exact=True)).to_be_visible()
    page.keyboard.press("Space")
    expect(page.get_by_label("Play", exact=True)).to_be_visible()


def close_menu(page: Page) -> None:
    page.keyboard.press("Escape")
    expect(page.locator("[data-slot=popover-content]")).to_have_count(0)


# JupyterLab prevents line breaks from all elements in a cell.
PREVENT_LINE_BREAKS = """
document.querySelector("vassi-review").addEventListener("beforeinput", (event) => {
  if (event.inputType === "insertLineBreak") event.preventDefault();
})
"""


def test_titles_sort_by_one_or_several_columns(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    _ = open_widget(page, server, project)

    def title(name: str) -> Locator:
        return page.locator("thead").get_by_role("button", name=re.compile(f"^{name}"))

    def sorted_columns() -> list[str]:
        titles = page.locator("th[aria-sort=ascending], th[aria-sort=descending]")
        return [text.split()[0] for text in titles.all_inner_texts()]

    title("Start").hover()
    expect(page.locator("[data-slot=tooltip-content]")).to_contain_text("Shift")
    widths = "(cells) => cells.map((cell) => cell.offsetWidth)"
    before = page.locator("thead th").evaluate_all(widths)
    title("Start").click()
    title("Category").click()
    assert sorted_columns() == ["Category"]
    title("Start").click(modifiers=["Shift"])
    assert sorted_columns() == ["Category", "Start"]
    assert page.locator("thead th").evaluate_all(widths) == before
    title("Start").click()
    assert sorted_columns() == ["Start"]


def test_filters_sorting_and_edits(
    page: Page,
    server: Server,
    tracks_file: Path,
    observations_file: Path,
    tmp_path: Path,
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    session = open_widget(page, server, project)
    expect(page.locator("tbody tr")).to_have_count(4)
    page.evaluate(PREVENT_LINE_BREAKS)

    options = page.get_by_role("listbox").get_by_role("option")
    page.get_by_role("button", name="Start", exact=True).dblclick()
    assert cells(page, "Start") == ["90", "60", "40", "20"]
    page.get_by_label("Filter Category").click()
    page.get_by_role("option", name="chase").click()
    expect(page.locator("tbody tr")).to_have_count(2)
    # The actor filter offers all actors, or only those of the selected category.
    close_menu(page)
    page.get_by_label("Filter Actor").click()
    assert options.all_inner_texts() == ["0", "1", "2"]
    page.get_by_label("Choices depend on the filters of").click()
    page.get_by_role("option", name="Category").click()
    page.keyboard.press("Escape")
    expect(options).to_have_text(["0", "2"])
    # A selected actor still filters if the category excludes it, and can be unselected.
    page.get_by_role("option", name="0").click()
    close_menu(page)
    page.get_by_label("Filter Category").click()
    page.get_by_role("option", name="chase").click()
    page.get_by_role("option", name="approach").click()
    close_menu(page)
    expect(page.get_by_text("No matching observations")).to_be_visible()
    expect(page.get_by_label("Filter Actor")).to_have_attribute("aria-pressed", "true")
    page.get_by_label("Filter Actor").click()
    page.get_by_role("option", name="0").click()
    close_menu(page)
    expect(page.get_by_label("Filter Actor")).to_have_attribute("aria-pressed", "false")
    page.get_by_label("Filter Category").click()
    page.get_by_role("option", name="approach").click()
    page.get_by_role("option", name="chase").click()
    close_menu(page)
    expect(page.locator("tbody tr")).to_have_count(2)

    # An edited row stays until the filters are applied again.
    page.get_by_label("Edit Category").first.click()
    page.get_by_label("New value").fill("bite")
    page.get_by_label("New value").press("Enter")
    expect(
        page.get_by_text("Filters and sorting are from before your edit.")
    ).to_be_visible()
    assert cells(page, "Category") == ["bite", "chase"]
    page.get_by_role("button", name="Apply again").click()
    expect(page.locator("tbody tr")).to_have_count(1)
    category = page.get_by_label("Filter Category")
    expect(category).to_have_attribute("aria-pressed", "true")
    category.click()
    page.get_by_role("button", name="Remove filter").click()
    expect(page.locator("[data-slot=popover-content]")).to_have_count(0)
    expect(category).to_have_attribute("aria-pressed", "false")
    expect(page.locator("tbody tr")).to_have_count(4)

    # Editors only accept what fits the type. Group and actor are fixed.
    row = page.locator("tbody tr").first
    assert (
        row.get_by_label("Edit Group").count()
        == row.get_by_label("Edit Actor").count()
        == 0
    )
    row.get_by_label("Edit Stop").click()
    stop = page.get_by_role("spinbutton", name="Stop")
    stop.fill("")
    stop.press_sequentially("9x7.")
    expect(stop).to_have_value("97")
    page.keyboard.press("Enter")
    expect(stop).to_have_count(0)
    assert cells(page, "Stop")[0] == "97"
    row.get_by_label("Edit Recipient").click()
    assert options.all_inner_texts() == ["0", "1"]
    page.get_by_role("option", name="1", exact=True).click()
    expect(options).to_have_count(0)
    assert cells(page, "Recipient")[0] == "1"

    # A row can go back to the state before any of its edits.
    row.get_by_label("Edits of this row").click()
    expect(page.get_by_role("listitem")).to_have_count(3)
    page.get_by_label("Undo this and all later edits").last.click()
    expect(page.get_by_role("listitem")).to_have_count(1)
    assert (cells(page, "Stop")[0], cells(page, "Recipient")[0]) == ("99", "0")
    assert cells(page, "Category")[0] == "bite"
    close_menu(page)

    page.get_by_label("Add a column").click()
    page.get_by_role("textbox", name="Name").fill("valid")
    choose(page, "Content", "Checkbox")
    page.get_by_role("button", name="Add", exact=True).click()
    page.get_by_role("checkbox", name="Valid").first.click()
    expect(page.get_by_role("checkbox", name="Valid").first).to_be_checked()
    page.get_by_label("Filter Valid").click()
    page.get_by_role("checkbox", name="Not checked").click()
    expect(page.locator(".count")).to_have_text("1-3 of 3")
    page.get_by_role("checkbox", name="Not checked").click()
    expect(page.locator(".count")).to_have_text("1-4 of 4")
    close_menu(page)
    save_table(page, tmp_path / "checked.arrow")
    table = read_table(tmp_path / "checked.arrow")
    assert table.column("valid").tolist() == [0, 0, 0, 1]
    assert session.tables["labels"].unique("category") == [
        "approach",
        "background",
        "chase",
        "bite",
    ]


def test_page_opens_with_the_given_filters_and_order(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(
        tracks=tracks_file,
        observations={"first": observations_file, "second": observations_file},
        settings={"table": {"hiddenColumns": ["category", "stop"]}},
    )
    session = Session(project, None, {})
    filters = {"category": ["chase", "approach"], "score": (0.3, None)}
    session.start_with("second", filters, {"start": "desc"})
    _ = page.goto(f"http://127.0.0.1:{server.port}{server.add(session)}")
    expect(page.locator("tbody tr")).to_have_count(2)
    expect(page.get_by_label("Table", exact=True)).to_have_text("second")
    # The page shows a filtered column that was hidden.
    assert cells(page, "Category") == ["chase", "chase"]
    assert cells(page, "Start") == ["90", "20"]
    expect(page.get_by_label("Filter Stop")).to_have_count(0)
    expect(page.get_by_label("Filter Score")).to_have_attribute("aria-pressed", "true")
    page.get_by_label("Filter Score").click()
    page.get_by_role("button", name="Remove filter").click()
    assert cells(page, "Start") == ["90", "60", "20"]
    # Another table opens without them, and a reloaded page with them.
    choose(page, "Table", "first")
    expect(page.locator("tbody tr")).to_have_count(4)
    _ = page.reload()
    expect(page.locator("tbody tr")).to_have_count(2)


def test_search_and_enter_choose_the_visible_label(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    _ = open_widget(page, server, project)
    for text, label in (("cha", "chase"), ("app", "approach"), ("CHASE", "chase")):
        page.get_by_label("Edit Category").nth(2).click()
        page.get_by_placeholder("Search").fill(text)
        page.keyboard.press("Enter")
        expect(page.get_by_placeholder("Search")).to_have_count(0)
        assert cells(page, "Category")[2] == label


def test_values_are_added_and_removed(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    session = open_widget(page, server, project)
    page.get_by_label("Add a column").click()
    page.get_by_role("textbox", name="Name").fill("note")
    page.get_by_role("button", name="Add", exact=True).click()
    note = page.get_by_label("Edit Note")
    expect(note).to_have_count(4)
    options = page.get_by_role("option")
    created = page.get_by_label("New value")

    def create(cell: Locator, text: str) -> None:
        cell.click()
        created.fill(text)
        created.press("Enter")
        expect(created).to_have_count(0)

    # Without a value to choose, the cursor is in the field for a new one.
    note.first.click()
    expect(created).to_be_focused()
    expect(page.get_by_role("button", name="Add", exact=True)).to_be_disabled()
    page.keyboard.type("frist")
    page.get_by_role("button", name="Add", exact=True).click()
    expect(created).to_have_count(0)
    note.nth(1).click()
    expect(page.get_by_placeholder("Search")).to_be_focused()
    close_menu(page)
    create(note.nth(1), "second")
    page.get_by_label("Filter Note").click()
    page.get_by_role("option", name="second").click()
    close_menu(page)
    expect(note).to_have_count(1)
    create(note, "third")
    note.click()
    page.get_by_role("option", name="second").click()
    expect(created).to_have_count(0)

    # Only unused values can be removed. The filter of the column stays.
    note.click()
    remove = page.get_by_label("Remove the unused value")
    expect(remove).to_have_count(1)
    remove.click()
    expect(options).to_have_text(["(empty)", "frist", "second"])
    assert session.tables["labels"].column("note")["categories"] == [
        "",
        "frist",
        "second",
    ]
    expect(page.locator("tbody tr")).to_have_count(1)
    close_menu(page)
    page.get_by_label("Filter Note").click()
    page.get_by_role("button", name="Remove filter").click()
    expect(page.locator("[data-slot=popover-content]")).to_have_count(0)
    create(note.first, "first")
    page.get_by_label("Filter Note").click()
    page.get_by_role("option", name="second").click()
    close_menu(page)
    note.click()
    # The label before the selected one is removed. With the keyboard, the item is not
    # chosen.
    remove.press("Enter")
    expect(options).to_have_text(["(empty)", "second", "first"])
    expect(note).to_have_text(["second"])


def test_cut_off_texts_have_a_tooltip(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    session = open_widget(page, server, project)
    cell = page.get_by_label("Edit Category")
    tooltip = page.locator("[data-slot=tooltip-content]")
    # Without spaces, the text of the tooltip also has to break.
    long = "an observation that needs a second look " + 60 * "x"
    cell.nth(1).click()
    page.get_by_label("New value").fill(long)
    # With the mouse, because a cell with the focus from the keyboard also shows its
    # tooltip.
    page.get_by_role("button", name="Add", exact=True).click()
    expect(page.locator("[data-slot=popover-content]")).to_have_count(0)
    assert session.tables["labels"].value(1, "category") == long
    page.mouse.move(0, 0)
    expect(tooltip).to_have_count(0)
    cell.nth(2).hover()
    page.wait_for_timeout(1000)
    expect(tooltip).to_have_count(0)
    cell.nth(1).hover()
    expect(tooltip).to_have_text(long)
    assert tooltip.evaluate("(element) => element.scrollWidth <= element.clientWidth")
    cell.nth(1).click()
    expect(tooltip).to_have_count(0)
    expect(page.get_by_label("New value")).to_be_visible()


def test_first_and_last_column_stay_in_place(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    _ = open_widget(page, server, project)
    # The frame of the table does not start or end at a whole pixel.
    page.set_viewport_size({"width": 700, "height": 600})
    page.locator("vassi-review").evaluate(
        "(element) => (element.style = 'display: block; margin: 0 10.3px')"
    )
    expect(page.locator("tbody tr")).to_have_count(4)
    places: list[list[float]] = page.locator("[data-slot=table-container]").evaluate(
        """(container) => {
          const cells = container.querySelectorAll(
            "tr > :first-child, tr > :last-child");
          const places = [];
          for (let x = 0; x <= container.scrollWidth - container.clientWidth; x++) {
            container.scrollLeft = x;
            places.push([...cells].map((cell) => cell.getBoundingClientRect().left));
          }
          return places;
        }"""
    )
    assert len(places) > 100
    assert all(place == places[0] for place in places)
    # A line separates them from the others while these are partly behind them.
    row = page.locator("tbody tr").first
    has_line = """(row) => [row.firstElementChild, row.lastElementChild].map(
      (cell) => getComputedStyle(cell, "::after").display === "block")"""
    for scrolled, lines in (
        (0, [False, True]),
        (100, [True, True]),
        (10_000, [True, False]),
    ):
        page.locator("[data-slot=table-container]").evaluate(
            "(container, x) => (container.scrollLeft = x)", scrolled
        )
        page.wait_for_timeout(100)
        assert row.evaluate(has_line) == lines
    page.set_viewport_size({"width": 1600, "height": 600})
    page.wait_for_timeout(100)
    assert row.evaluate(has_line) == [False, False]


def test_numbers_change_in_steps(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    _ = open_widget(page, server, project)
    page.get_by_label("Filter Start").click()
    lower = page.get_by_role("spinbutton", name="From")
    expect(lower).to_have_value("20")
    for key, value in (
        ("ArrowUp", "21"),
        ("Shift+ArrowUp", "31"),
        ("PageUp", "41"),
        ("ArrowDown", "40"),
        ("End", "90"),
        ("Home", "20"),
        ("ArrowDown", "20"),
    ):
        lower.press(key)
        expect(lower).to_have_value(value)
    page.get_by_label("Increase").first.click(click_count=2)
    expect(lower).to_have_value("22")
    expect(page.locator("tbody tr")).to_have_count(3)
    page.get_by_label("Decrease").first.click(delay=1500)
    expect(lower).to_have_value("20")
    expect(page.locator("tbody tr")).to_have_count(4)


def test_menus_keep_input_and_explain_errors(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    _ = open_widget(page, server, project)
    # The reason for a rejected value is shown where it was typed.
    page.get_by_label("Edit Start").first.click()
    field = page.get_by_role("spinbutton", name="Start")
    field.fill("99999")
    field.press("Enter")
    expect(page.locator("[data-slot=field-error]")).to_contain_text(
        "must not be after the stop"
    )
    expect(page.locator("[data-slot=alert]")).to_have_count(0)
    close_menu(page)
    # The range is kept while quantiles are tried.
    page.get_by_label("Filter Duration", exact=True).click()
    lower = page.get_by_role("spinbutton", name="From")
    lower.press("ArrowUp")
    entered = lower.input_value()
    page.get_by_label("Quantiles").click()
    expect(lower).to_have_value("0")
    page.get_by_label("Quantiles").click()
    expect(lower).to_have_value(entered)


IS_COVERED = """
([element, x, y]) => !element.contains(element.getRootNode().elementFromPoint(x, y))
"""


def hold_closing_menus(page: Page) -> None:
    """Stop the animation at the end of a menu, in which a user can open it again."""
    page.evaluate(
        """() => {
          const style = document.createElement("style");
          style.textContent =
            "[data-slot=popover-content][data-state=closed]" +
            "{ animation-play-state: paused !important }";
          document.querySelector("vassi-review").shadowRoot.append(style);
        }"""
    )


def test_a_discarded_text_does_not_return(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    _ = open_widget(page, server, project)
    menu = page.locator("[data-slot=popover-content]")
    score = page.get_by_role("spinbutton", name="Score")
    created = page.get_by_label("New value")
    for title, field, initial in (("Score", score, "0.5"), ("Category", created, "")):
        page.get_by_label(f"Edit {title}").first.click()
        hold_closing_menus(page)
        field.fill("0.123")
        field.press("Escape")
        expect(menu).to_have_attribute("data-state", "closed")
        page.keyboard.press("Enter")
        expect(field).to_have_value(initial)
        expect(menu.locator("input").first).to_be_focused()
        _ = page.reload()


def write_many_labels(path: Path) -> Path:
    """Twelve observations, each with another category.

    The categories of the rows in the middle are the last ones of the list.
    """
    rows = [f"one,0,category {(row + 5) % 12:02},{row},{row}" for row in range(12)]
    _ = path.write_text("\n".join(["group,actor,category,start,stop", *rows]))
    return path


def check_fields_around_labels(page: Page, *fields: str) -> None:
    """Only the labels scroll. The fields around them stay in the window."""
    page.get_by_role("option").last.scroll_into_view_if_needed()
    for field in fields:
        named = page.get_by_label(field, exact=True)
        expect(named.or_(page.get_by_placeholder(field))).to_be_in_viewport(ratio=0.99)


def test_long_editor_of_a_cell_fits_into_the_window(
    page: Page, server: Server, tracks_file: Path, tmp_path: Path
) -> None:
    page.set_viewport_size({"width": 1366, "height": 650})
    file = write_many_labels(tmp_path / "labels.csv")
    _ = open_widget(page, server, Project(tracks=tracks_file, observations={"a": file}))
    values = page.get_by_label("Edit Category")
    expect(values).to_have_count(10)
    middle: int = values.evaluate_all(
        """(cells) => cells.findIndex((cell) => {
          const { bottom } = cell.getBoundingClientRect();
          return bottom > innerHeight / 2;
        })"""
    )
    for row in (middle - 1, middle):
        label = values.nth(row).inner_text()
        values.nth(row).click()
        chosen = page.get_by_role("option", name=label, exact=True)
        expect(chosen).to_be_in_viewport(ratio=0.99)
        check_fields_around_labels(page, "Search", "New value")
        close_menu(page)


def test_click_beside_a_menu_only_closes_it(
    page: Page,
    server: Server,
    tracks_file: Path,
    observations_file: Path,
    videos: dict[str, Path],
) -> None:
    project = video_project(tracks_file, observations_file, videos["reordered"])
    _ = open_widget(page, server, project)
    # A button of the page that contains the widget, such as those of JupyterLab.
    page.evaluate(
        """() => {
          const button = document.createElement("button");
          button.style =
            "position: fixed; right: 0; bottom: 0; width: 40px; height: 40px";
          button.onclick = () => (window.pressed = true);
          document.body.append(button);
        }"""
    )
    menus = page.locator("[data-slot=popover-content], [data-slot=select-content]")
    is_hovered = "(element) => element.matches(':hover')"

    def click(target: Locator, remaining: int) -> None:
        """Click on the place of an element, which another one can cover."""
        box = target.bounding_box()
        assert box is not None
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        # The menu and the area around it come to the front shortly after it opens.
        _ = page.wait_for_function(IS_COVERED, arg=[target.element_handle(), x, y])
        page.mouse.move(x, y)
        assert not target.evaluate(is_hovered)
        page.mouse.down()
        page.mouse.up()
        expect(menus).to_have_count(remaining)
        page.wait_for_timeout(200)
        expect(menus).to_have_count(remaining)

    # The label of a field opens its list, but not while the list is open.
    page.get_by_label("Filter Actor").click()
    label = page.locator(
        "[data-slot=field-label]", has_text="Choices depend on the filters of"
    )
    label.click()
    expect(menus).to_have_count(2)
    click(label, 1)
    cell = page.get_by_label("Edit Start").last
    click(cell, 0)
    assert cell.evaluate(is_hovered)
    cell.click()
    expect(menus).to_have_count(1)
    click(page.locator("body > button"), 0)
    assert not page.evaluate("window.pressed")
    page.get_by_label("Rows per page").click()
    expect(menus).to_have_count(1)
    click(page.get_by_role("button", name="Start", exact=True), 0)
    assert cells(page, "Start") == ["20", "40", "60", "90"]
    # The same in a dialog, which stays open.
    open_first_video(page)
    page.get_by_label("Speed").click()
    expect(menus).to_have_count(1)
    click(page.get_by_label("Next frame"), 0)
    expect(frame_label(page)).to_have_text("Frame 0")
    page.get_by_label("Next frame").click()
    expect(frame_label(page)).to_have_text("Frame 1")


def test_times_are_formatted_and_edited(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    session = open_widget(page, server, project)
    page.get_by_label("Table settings").click()
    choose(page, "Time unit", "hh:mm:ss.mmm")
    close_menu(page)
    assert cells(page, "Start") == ["00.667", "01.333", "02.000", "03.000"]
    page.get_by_label("Edit Stop").first.click()
    field = page.get_by_role("spinbutton", name="Stop")
    # A time keeps its form while digits are typed, and is valid all the time. The open
    # field has the focus, and typed digits replace its value.
    expect(field).to_be_focused()
    page.keyboard.type("9x")
    expect(field).to_have_value("09.000")
    close_menu(page)
    page.get_by_label("Edit Stop").first.click()
    expect(field).to_be_focused()
    field.press("ArrowUp")
    expect(field).to_have_value("01.333")
    field.press("ControlOrMeta+a")
    field.press_sequentially("9")
    field.press("Backspace")
    expect(field).to_have_value("00.000")
    field.press("ArrowDown")
    expect(field).to_have_value("00.000")
    field.press("ControlOrMeta+a")
    field.press_sequentially("0:02.5")
    expect(field).to_have_value("00:02.500")

    # The arrow keys and the buttons change the part at the cursor, which stays
    # selected.
    def expect_selected(part: str) -> None:
        _ = page.wait_for_function(
            "([input, part]) => part ==="
            + " input.value.slice(input.selectionStart, input.selectionEnd)",
            arg=[field.element_handle(), part],
        )

    steps = [
        ("Home", "00:02.500", ""),
        ("ArrowUp", "01:02.500", "01"),
        ("ArrowDown", "00:02.500", "00"),
        ("ArrowRight", "00:02.500", ""),
        ("ArrowRight", "00:02.500", ""),
        ("Shift+ArrowUp", "00:12.500", "12"),
        ("ArrowDown", "00:11.500", "11"),
        ("End", "00:11.500", ""),
        ("ArrowUp", "00:11.533", "533"),
        ("ControlOrMeta+a", "00:11.533", "00:11.533"),
        ("ArrowDown", "00:11.500", "00:11.500"),
        ("Home", "00:11.500", ""),
    ]
    for key, value, part in steps:
        field.press(key)
        expect(field).to_have_value(value)
        expect_selected(part)
    page.get_by_label("Increase").click()
    expect(field).to_have_value("01:11.500")
    expect_selected("01")
    field.press("ControlOrMeta+a")
    page.keyboard.type("0:02.5")
    field.press("Enter")
    expect(page.get_by_label("Edit Stop").first).to_have_text("02.500")
    assert session.tables["labels"].table.column("stop").tolist()[0] == 75

    # The filter uses the time after Enter, or when another element gets the focus.
    page.get_by_label("Filter Start").click()
    lower = page.get_by_role("spinbutton", name="From")
    lower.press("ControlOrMeta+a")
    lower.press_sequentially("1")
    lower.press("Backspace")
    lower.press_sequentially("02")
    expect(page.locator("tbody tr")).to_have_count(4)
    lower.press("Enter")
    expect(page.locator("tbody tr")).to_have_count(2)
    lower.press("ControlOrMeta+a")
    lower.press_sequentially("01")
    page.get_by_role("spinbutton", name="To").focus()
    expect(page.locator("tbody tr")).to_have_count(3)


def test_hidden_columns_do_not_filter(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    _ = open_widget(page, server, project)
    page.get_by_label("Filter Category").click()
    page.get_by_role("option", name="chase").click()
    page.get_by_role("option", name="approach").click()
    close_menu(page)
    expect(page.locator("tbody tr")).to_have_count(3)
    page.get_by_label("Table settings").click()
    page.get_by_role("checkbox", name="Category").click()
    expect(page.locator("tbody tr")).to_have_count(4)


def test_rows_are_deleted_and_unsaved_edits_restored(
    page: Page,
    server: Server,
    tracks_file: Path,
    observations_file: Path,
    tmp_path: Path,
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    session = open_widget(page, server, project)
    delete, restore = (
        page.get_by_label(f"{name} this row") for name in ("Delete", "Restore")
    )
    expect(page.locator("tbody tr")).to_have_count(4)
    expect(delete).to_have_count(0)
    page.get_by_label("Table settings").click()
    page.get_by_label("Allow deleting rows").click()
    close_menu(page)
    delete.nth(1).click()
    expect(restore).to_have_count(1)
    restore.click()
    expect(page.get_by_text("Not saved")).to_have_count(0)
    delete.nth(1).click()
    expect(page.get_by_text("Not saved")).to_be_visible()
    assert session.tables["labels"].deleted == {1}

    # Another session of the same file offers the edits.
    other = open_widget(page, server, project)
    offer = page.get_by_role("alert").filter(has_text="Unsaved edits")
    offer.get_by_role("button", name="Restore").click()
    expect(offer).to_have_count(0)
    expect(restore).to_have_count(1)
    assert other.tables["labels"].deleted == {1}
    save_table(page, tmp_path / "saved.csv")
    expect(page.locator("tbody tr")).to_have_count(3)
    expect(page.get_by_text("Not saved")).to_have_count(0)
    assert len(other.tables["labels"].table) == 3


def test_view_with_other_rows_does_not_change_them(
    browser: Browser, page: Page, server: Server, observations_file: Path
) -> None:
    session = open_widget(
        page, server, Project(observations={"labels": observations_file})
    )
    other = browser.new_page()
    _ = other.goto(page.url)
    expect(other.locator("tbody tr")).to_have_count(4)
    session.change("labels", lambda table: table.set_deleted(0, deleted=True))
    session.save_table("labels", observations_file)
    other.get_by_label("Edit Category").nth(1).click()
    other.get_by_role("option", name="approach").click()
    expect(other.get_by_role("alert")).to_contain_text("Your last edit was not stored")
    expect(other.locator("tbody tr")).to_have_count(3)
    # The dialog would show another observation.
    other.get_by_label("Show the video").nth(1).click()
    expect(other.get_by_role("dialog")).to_be_visible()
    session.change("labels", lambda table: table.set_deleted(0, deleted=True))
    session.save_table("labels", observations_file)
    other.get_by_label("Start here").click()
    expect(other.get_by_role("dialog")).to_have_count(0)
    expect(other.get_by_role("alert")).to_contain_text("Your last edit was not stored")
    expect(other.locator("tbody tr")).to_have_count(2)
    other.close()
    assert read_table(observations_file).column("stop").tolist() == [80, 99]
    assert not session.tables["labels"].edited


def test_quick_edits_are_stored_in_their_order(
    page: Page, server: Server, observations_file: Path, tmp_path: Path
) -> None:
    session = open_widget(
        page, server, Project(observations={"labels": observations_file})
    )
    session.change("labels", lambda table: table.add_column("valid", "checkbox"))
    _ = page.reload()

    def slowly(route: Route) -> None:
        page.wait_for_timeout(200)
        route.continue_()

    _ = page.route(re.compile(r"api/tables/\w+$"), slowly)
    boxes = page.locator("tbody").get_by_role("checkbox")
    for row in (0, 1, 1, 2):
        boxes.nth(row).click()
    expect(boxes.nth(0)).to_be_checked()
    expect(boxes.nth(1)).not_to_be_checked()
    # Saving waits for the edits.
    save_table(page, tmp_path / "saved.csv")
    lines = (tmp_path / "saved.csv").read_text().split()
    assert [line.split(",")[-1] for line in lines] == [
        *("valid", "True", "False", "True", "False")
    ]


def test_output_in_jupyterlab_loads_the_widget(
    page: Page, observations_file: Path
) -> None:
    widget = Review(observations=observations_file)
    html = widget._repr_html_()  # pyright: ignore[reportPrivateUsage]
    port = kernel_server().port
    data = (
        '<script id="jupyter-config-data" type="application/json">'
        '{"baseUrl": "/lab/"}</script>'
    )

    def answer(route: Route) -> None:
        path = route.request.url.split("/lab/")[1]
        if path == "tree":
            route.fulfill(
                body=f"<html><body>{data}{html}</body></html>", content_type="text/html"
            )
            return
        _, target, rest = path.split("/", 2)
        assert target == str(port)
        response = route.fetch(url=f"http://127.0.0.1:{port}/{rest}")
        body = response.body()
        if changed and rest.endswith("review.js"):
            body += b"\n// another script"
        route.fulfill(response=response, body=body)

    changed = False
    _ = page.route("**/lab/**", answer)
    _ = page.goto("http://127.0.0.1/lab/tree")
    expect(page.locator("tbody tr")).to_have_count(4)
    # The port of an ended kernel can belong to somebody else.
    changed = True
    _ = page.goto("http://127.0.0.1/lab/tree")
    expect(page.get_by_text("The review interface cannot be loaded")).to_be_visible()


def test_page_without_a_server_reads_files(
    page: Page,
    videos: dict[str, Path],
    tracks_file: Path,
    observations_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = tmp_path / "page"
    project = video_project(tracks_file, observations_file, videos["reordered"])
    # The folder with the documentation is not a package.
    monkeypatch.syspath_prepend(REPO / "docs")
    import_module("review_example").save_answers(project, folder)
    assert str(tmp_path) not in (folder / "api" / "state").read_text()
    _ = copyfile(STATIC / "review.js", folder / "review.js")
    _ = (folder / "page.html").write_text(
        '<vassi-review base="./"></vassi-review>'
        + '<script type="module" src="review.js"></script>'
    )
    types = {".html": "text/html", ".js": "text/javascript"}
    missing: list[str] = []

    def answer(route: Route) -> None:
        path = route.request.url.split("/docs/")[1]
        file = folder / path
        if not file.is_file():
            missing.append(path)
            route.fulfill(status=404)
            return
        content = file.read_bytes()
        requested = parse_range(route.request.headers.get("range", ""), len(content))
        # As on a server that ignores ranges, the tracks are sent as a whole.
        if requested is None or path.startswith("api/tracks"):
            route.fulfill(
                body=content, content_type=types.get(file.suffix, "text/plain")
            )
            return
        first, last = requested
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {first}-{last}/{len(content)}",
            "Content-Type": "video/mp4",
        }
        route.fulfill(status=206, headers=headers, body=content[first : last + 1])

    _ = page.route("**/docs/**", answer)
    _ = page.goto("http://127.0.0.1/docs/page.html")
    expect(page.locator("tbody tr")).to_have_count(4)
    for label in ("Save the table to a file", "Add a column", "Files"):
        expect(page.get_by_label(label)).to_have_count(0)
    # The element has the colors of the page, also if they change.
    widget = page.locator("vassi-review")
    dark = "(widget) => widget.shadowRoot.querySelector('.dark') !== null"
    for scheme in ("dark", "light"):
        page.evaluate("(s) => (document.documentElement.style.colorScheme = s)", scheme)
        assert widget.evaluate(dark) == (scheme == "dark")
    # Values are shown without a button that edits them.
    expect(page.locator("tbody td:not(:last-child) button")).to_have_count(0)
    open_first_video(page)
    for frame in (31, 7, 44):
        go_to(page, frame)
        assert page.evaluate(READ_CANVASES, LAYOUT) == [frame, frame]
    expect(page.get_by_label("Next frame")).to_have_count(1)
    for label in ("Start here", "Stop here", "Edit values", "Download"):
        expect(page.get_by_label(label)).to_have_count(0)
    # The key does not open the menu, and the browser handles the right click.
    page.evaluate(
        """() => document.addEventListener("contextmenu", (event) => {
          window.prevented = event.defaultPrevented;
        })"""
    )
    page.keyboard.press("e")
    page.locator(".stage").click(button="right")
    assert page.evaluate("window.prevented") is False
    expect(edit_menu(page)).to_have_count(0)
    assert missing == []


def test_other_address_opens_another_widget(
    page: Page, server: Server, observations_file: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other.csv"
    _ = other.write_text("group,actor,category,start,stop\na,1,bite,1,2\n")
    path = server.add(Session(Project(observations={"other": other}), None, {}))
    _ = open_widget(page, server, Project(observations={"labels": observations_file}))
    expect(page.locator("tbody tr")).to_have_count(4)
    page.locator("vassi-review").evaluate(
        "(element, base) => (element.setAttribute('base', base))", path
    )
    expect(page.locator("tbody tr")).to_have_count(1)
    server.remove(path)


# Safari cannot observe the size in pixels of the screen.
WITHOUT_PIXEL_BOX = """
const { observe } = ResizeObserver.prototype;
ResizeObserver.prototype.observe = function (target, options) {
  if (options?.box === "device-pixel-content-box") throw new TypeError("unknown box");
  observe.call(this, target, options);
};
Object.defineProperty(ResizeObserverEntry.prototype, "devicePixelContentBoxSize", {});
"""


def test_browsers_without_exact_frames_do_not_show_the_video(
    browser: Browser,
    server: Server,
    tracks_file: Path,
    observations_file: Path,
    videos: dict[str, Path],
) -> None:
    page = browser.new_page(user_agent="Mozilla/5.0 (X11; Linux x86_64) Firefox/162.0")
    _ = page.add_init_script(WITHOUT_PIXEL_BOX)
    project = Project(
        tracks=tracks_file,
        observations={"labels": observations_file},
        videos={"one": [videos["reordered"]]},
    )
    _ = open_widget(page, server, project)
    page.get_by_label("Show the video").first.click()
    expect(page.get_by_role("alert")).to_contain_text(
        "does not tell which frame it shows"
    )
    page.get_by_label("Render settings").click()
    choose(page, "Background", "Color")
    expect(frame_label(page)).to_have_text("Frame 0")
    go_to(page, 30)
    assert page.evaluate(READ_STAGE)[0]
    page.close()


def test_fullscreen_mode_shows_the_rows_that_fit(
    page: Page, server: Server, tmp_path: Path
) -> None:
    lines = [f"one,0,1,chase,{start},{start + 5}" for start in range(60)]
    path = tmp_path / "many.csv"
    _ = path.write_text(
        "\n".join(["group,actor,recipient,category,start,stop", *lines])
    )
    _ = open_widget(page, server, Project(observations={"many": path}))
    rows = page.locator("tbody tr")
    expect(rows).to_have_count(10)
    page.get_by_label("Fullscreen").click()
    expect(page.get_by_label("Rows per page")).to_have_count(0)
    expect(rows).not_to_have_count(10)
    last, count = rows.last.bounding_box(), page.locator(".count").bounding_box()
    assert last is not None
    assert count is not None
    assert 0 < count["y"] - (last["y"] + last["height"]) < 45 + 30
    page.get_by_label("Leave fullscreen mode").click()
    expect(rows).to_have_count(10)


def test_colors_and_chips(
    page: Page, server: Server, tracks_file: Path, observations_file: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    session = open_widget(page, server, project)
    # The colors follow the page.
    dark = page.locator(".dark")
    expect(dark).to_have_count(0)
    page.emulate_media(color_scheme="dark")
    expect(dark).to_have_count(1)
    page.get_by_label("Show the video").first.click()
    page.get_by_label("Render settings").click()
    page.get_by_role("tab", name="Tracks").click()
    page.get_by_label("Remove 0", exact=True).click()
    expect(page.get_by_label("Remove 1 - 2")).to_be_visible()
    expect(page.get_by_label("Remove 0 - 1")).to_have_count(0)
    page.get_by_label("Actor", exact=True).click()
    page.get_by_label("Hexadecimal color").fill("00f")
    page.keyboard.press("Enter")
    expect(page.get_by_label("Hexadecimal color")).not_to_have_value("00f")
    page.get_by_label("Hexadecimal color").fill("0000ff")
    page.keyboard.press("Enter")
    area = page.get_by_label("Saturation and brightness")
    expect(area).to_have_attribute("aria-valuetext", "Saturation 100%, brightness 100%")
    area.press("Shift+ArrowDown")
    expect(page.get_by_label("Hexadecimal color")).to_have_value("#0000E6")
    page.wait_for_timeout(700)
    render = session.project.settings["render"]
    assert isinstance(render, dict)
    assert (render["actorColor"], render["keypoints"]) == ("#0000E6", [1, 2])
    close_menu(page)
    # The first color of a category does not move the open color picker.
    page.get_by_role("tab", name="Labels").click()
    field = page.get_by_label("Color", exact=True)
    field.click()
    hexadecimal = page.get_by_label("Hexadecimal color")
    place = field.bounding_box()
    hexadecimal.fill("ffffff")
    page.keyboard.press("Enter")
    expect(hexadecimal).to_have_value("#FFFFFF")
    expect(page.get_by_text("Use the highlight color")).to_be_enabled()
    assert field.bounding_box() == place


def test_files_are_chosen_in_the_widget(
    page: Page,
    server: Server,
    videos: dict[str, Path],
    tracks_file: Path,
    observations_file: Path,
    tmp_path: Path,
) -> None:
    session = open_widget(page, server, Project())
    page.get_by_role("button", name="Open files").click()
    for button, file in (
        ("Choose the tracks", tracks_file),
        ("Add observations", observations_file),
        ("Add a video to one", videos["trimmed"]),
        ("Add the next part to one", videos["reordered"]),
    ):
        choose_file(page, button, file)
    expect(page.get_by_text("1 of 2 groups have a video")).to_be_visible()
    page.get_by_role("button", name="Done").click()
    expect(page.locator("tbody tr")).to_have_count(4)
    assert session.project.videos == {"one": [videos["trimmed"], videos["reordered"]]}
    # The project contains the settings, also those that were changed just before.
    page.get_by_label("Table settings").click()
    choose(page, "Time unit", "Seconds")
    close_menu(page)
    page.get_by_label("Files", exact=True).click()
    page.get_by_role("button", name="Save the project").click()
    page.get_by_label("Path").fill(str(tmp_path))
    page.get_by_label("Path").press("Enter")
    page.get_by_label("File name").fill(observations_file.with_suffix(".json").name)
    page.get_by_role("button", name="Save", exact=True).click()
    expect(page.get_by_label("File name")).to_have_count(0)
    project = Project.from_file(observations_file.with_suffix(".json"))
    assert (project.tracks, project.videos) == (tracks_file, session.project.videos)
    assert "seconds" in str(project.settings["table"])


def test_project_is_opened_on_the_start_page(
    page: Page, server: Server, observations_file: Path, tmp_path: Path
) -> None:
    path = tmp_path / "project.json"
    Project(observations={"labels": observations_file}).to_file(path)
    _ = open_widget(page, server, Project())
    page.get_by_role("button", name="Open a project").click()
    page.get_by_label("Path").fill(str(path))
    page.get_by_label("Path").press("Enter")
    expect(page.locator("tbody tr")).to_have_count(4)
    expect(page.get_by_role("dialog")).to_have_count(0)


def test_a_folder_that_is_read_late_keeps_later_input(
    page: Page, server: Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "folder"
    folder.mkdir()
    monkeypatch.chdir(folder)
    _ = open_widget(page, server, Project())
    path = page.get_by_label("Path")
    search = page.get_by_placeholder("Search in this folder")
    entries = page.get_by_role("option")

    def type_first(route: Route) -> None:
        search.fill("inn")
        path.fill("project.json")
        route.continue_()

    # The second dialog gets the same input as the first one.
    for names in (["inner"], ["inner", "inner 2"]):
        (folder / names[-1]).mkdir()
        page.keyboard.press("Escape")
        expect(path).to_have_count(0)
        _ = page.route("**/api/files?*", type_first, times=1)
        page.get_by_role("button", name="Open a project").click()
        expect(entries).to_have_text(names)
        expect(path).to_have_value("project.json")
        expect(search).to_have_value("inn")

    def choose_another_first(route: Route) -> None:
        page.get_by_label("Parent folder").click()
        expect(entries).to_have_text(["folder"])
        route.continue_()

    _ = page.route("**/api/files?*inner", choose_another_first, times=1)
    with page.expect_request_finished(lambda request: request.url.endswith("inner")):
        entries.first.click()
    expect(entries).to_have_text(["folder"])
    expect(path).to_have_value(str(tmp_path))

    later: list[Route] = []

    def hold(route: Route) -> None:
        later.append(route)

    def choose_another(route: Route) -> None:
        _ = page.route("**/api/files?*", hold)
        page.get_by_label("Parent folder").click()
        route.continue_()

    _ = page.route("**/api/files?*folder", choose_another, times=1)
    entries.first.click()
    expect(entries).to_have_text(["inner", "inner 2"])
    later[0].continue_()
    expect(path).to_have_value(str(tmp_path.parent))


def test_edits_are_not_dropped_without_a_question(
    page: Page,
    server: Server,
    tracks_file: Path,
    observations_file: Path,
    tmp_path: Path,
) -> None:
    empty = tmp_path / "empty.json"
    Project().to_file(empty)
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    session = open_widget(page, server, project)
    page.get_by_label("Edit Category").first.click()
    page.get_by_role("option", name="approach").click()
    expect(page.get_by_text("Not saved")).to_be_visible()
    question = page.get_by_role("alertdialog")
    page.get_by_label("Files", exact=True).click()
    page.get_by_label("Remove labels", exact=True).click()
    expect(question).to_contain_text("labels")
    question.get_by_role("button", name="Cancel").click()
    expect(question).to_have_count(0)
    assert session.tables["labels"].edited
    page.get_by_role("button", name="Open a project").click()
    page.get_by_label("Path").fill(str(empty))
    page.get_by_label("Path").press("Enter")
    # This only works if the question is in front of the other dialogs.
    question.get_by_role("button", name="Discard").click()
    expect(question).to_have_count(0)
    expect(page.get_by_label("Remove labels", exact=True)).to_have_count(0)
    assert session.tables == {}


def test_a_second_page_does_not_drop_edits(
    browser: Browser,
    page: Page,
    server: Server,
    videos: dict[str, Path],
    tracks_file: Path,
    observations_file: Path,
    tmp_path: Path,
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    session = open_widget(page, server, project)
    second = browser.new_page()
    _ = second.goto(page.url)
    expect(second.locator("tbody tr")).to_have_count(4)
    save_table(page, tmp_path / "reviewed.csv")
    page.get_by_label("Edit Category").first.click()
    page.get_by_role("option", name="approach").click()
    expect(page.get_by_text("Not saved")).to_be_visible()

    # The second page does not know the new file and the edit.
    second.get_by_label("Files", exact=True).click()
    second.get_by_label("Add a video to one", exact=True).click()
    second.get_by_label("Path").fill(str(videos["mpeg4"]))
    second.get_by_label("Path").press("Enter")
    expect(second.get_by_label("Path")).to_have_count(0)
    assert session.project.observations == {"labels": tmp_path / "reviewed.csv"}
    assert session.tables["labels"].value(0, "category") == "approach"
    second.get_by_label("Remove labels", exact=True).click()
    question = second.get_by_role("alertdialog")
    question.get_by_role("button", name="Cancel").click()
    expect(question).to_have_count(0)
    assert session.tables["labels"].edited
    second.close()


def edit_row(page: Page, start: str, category: str) -> None:
    """Change the category of the row that the page shows with this start."""
    row = cells(page, "Start").index(start)
    page.get_by_label("Edit Category").nth(row).click()
    page.get_by_role("option", name=category).click()


def test_edits_after_saving_go_to_the_row_that_is_shown(
    page: Page, server: Server, observations_file: Path
) -> None:
    session = open_widget(
        page, server, Project(observations={"labels": observations_file})
    )
    expect(page.locator("tbody tr")).to_have_count(4)
    # Another page deletes a row, which this page does not know when it saves the table.
    session.change("labels", lambda table: table.set_deleted(1, deleted=True))
    save_table(page, observations_file.with_name("saved.csv"))
    expect(page.locator("tbody tr")).to_have_count(3)
    edit_row(page, "60", "chase")
    expect(page.get_by_text("Not saved")).to_be_visible()
    table = session.tables["labels"]
    assert [table.value(row, "category") for row in range(3)] == ["chase"] * 3


def page_with_old_rows(page: Page, server: Server, file: Path) -> tuple[Session, Route]:
    """Open a table of which another page has removed the first row.

    An edit was refused, and the page waits for the new rows until the route continues.
    """
    session = open_widget(page, server, Project(observations={"labels": file}))
    expect(page.locator("tbody tr")).to_have_count(4)
    session.change("labels", lambda table: table.set_deleted(0, deleted=True))
    session.save_table("labels", file)
    waiting: list[Route] = []

    def hold(route: Route) -> None:
        if route.request.method == "GET" and len(waiting) == 0:
            waiting.append(route)
        else:
            route.continue_()

    _ = page.route(re.compile(r"api/tables/\w+$"), hold)
    edit_row(page, "40", "chase")
    expect(page.get_by_role("option")).to_have_count(0)
    page.wait_for_timeout(500)
    assert len(waiting) == 1
    assert cells(page, "Start") == ["20", "40", "60", "90"]
    return session, waiting[0]


def test_edits_during_loading_go_to_the_row_that_is_shown(
    page: Page, server: Server, observations_file: Path
) -> None:
    session, waiting = page_with_old_rows(page, server, observations_file)
    before = session.tables["labels"].columns()
    edit_row(page, "60", "background")
    waiting.continue_()
    expect(page.locator("tbody tr")).to_have_count(3)
    expect(page.get_by_role("alert")).to_contain_text("Your last edit was not stored")
    assert session.tables["labels"].columns() == before


def test_an_open_menu_closes_when_its_row_is_replaced(
    page: Page, server: Server, observations_file: Path
) -> None:
    _, waiting = page_with_old_rows(page, server, observations_file)
    page.get_by_label("Edit Stop").nth(1).click()
    stop = page.get_by_role("spinbutton", name="Stop")
    stop.fill("65")
    waiting.continue_()
    expect(page.locator("tbody tr")).to_have_count(3)
    expect(stop).to_have_count(0)


def test_filters_keep_their_labels_when_a_file_is_read_again(
    page: Page, server: Server, observations_file: Path
) -> None:
    project = Project(observations={"labels": observations_file})
    _ = open_widget(page, server, project)
    page.get_by_label("Filter Category").click()
    page.get_by_role("option", name="chase").click()
    close_menu(page)
    assert cells(page, "Category") == ["chase", "chase"]
    copy = copyfile(observations_file, observations_file.with_name("copy.csv"))
    header, *rows = observations_file.read_text().splitlines()
    lines = [header, "one,0,1,bite,1,2,0.5", *rows]
    _ = observations_file.write_text("\n".join(lines))
    page.get_by_label("Files", exact=True).click()
    choose_file(page, "Add observations", copy)
    page.get_by_role("button", name="Done").click()
    assert cells(page, "Category") == ["chase", "chase"]


def test_edits_of_very_long_numbers_are_undone(
    page: Page, server: Server, tmp_path: Path
) -> None:
    file = tmp_path / "labels.csv"
    number = 202612281530001231
    _ = file.write_text(
        f"group,actor,category,start,stop,clock\none,0,chase,1,2,{number}\n"
    )
    session = open_widget(page, server, Project(observations={"labels": file}))
    table = session.tables["labels"]
    page.get_by_label("Edit Clock").click()
    page.get_by_role("spinbutton", name="Clock").fill("7")
    page.keyboard.press("Enter")
    expect(page.get_by_label("Edit Clock")).to_have_text("7")
    page.get_by_label("Edits of this row").click()
    page.get_by_label("Undo this edit").click()
    expect(page.get_by_label("Edits of this row")).to_have_count(0)
    assert table.value(0, "clock") == number


def test_files_of_an_older_page_do_not_reset_the_settings(
    browser: Browser,
    page: Page,
    server: Server,
    tracks_file: Path,
    observations_file: Path,
) -> None:
    project = Project(observations={"labels": observations_file})
    session = open_widget(page, server, project)
    older = browser.new_page()
    _ = older.goto(page.url)
    expect(older.locator("tbody tr")).to_have_count(4)
    page.get_by_label("Table settings").click()
    choose(page, "Time unit", "Seconds")
    page.wait_for_timeout(800)
    older.get_by_label("Files", exact=True).click()
    choose_file(older, "Choose the tracks", tracks_file)
    assert session.project.tracks == tracks_file
    assert "seconds" in str(session.project.settings["table"])
    older.close()


def test_a_page_without_its_server_explains_itself(
    page: Page, observations_file: Path
) -> None:
    server = Server()
    server.start()
    session = Session(Project(observations={"labels": observations_file}), None, {})
    path = server.add(session)
    _ = page.goto(f"http://127.0.0.1:{server.port}{path}")
    expect(page.locator("tbody tr")).to_have_count(4)
    server.remove(path)
    page.get_by_label("Files", exact=True).click()
    page.get_by_label("Remove labels", exact=True).click()
    expect(page.get_by_role("alert")).to_contain_text("a server that has ended")


def test_an_older_page_shows_the_current_table(
    page: Page, server: Server, observations_file: Path
) -> None:
    session = open_widget(
        page, server, Project(observations={"labels": observations_file})
    )
    # The page keeps the row until the filter is applied again.
    page.get_by_label("Filter Category").click()
    page.get_by_role("option", name="chase").click()
    close_menu(page)
    expect(page.locator("tbody tr")).to_have_count(2)
    page.get_by_label("Edit Category").nth(1).click()
    page.get_by_role("option", name="approach").click()
    expect(page.get_by_role("option")).to_have_count(0)
    expect(page.locator("tbody tr")).to_have_count(2)
    session.change("labels", lambda table: table.set_deleted(3, deleted=True))
    session.save_table("labels", observations_file)
    page.get_by_label("Edit Category").first.click()
    page.get_by_role("option", name="approach").click()
    expect(page.get_by_role("alert")).to_contain_text("Your last edit was not stored")
    expect(page.locator("tbody tr")).to_have_count(1)


def test_restored_edits_replace_the_whole_table(
    page: Page, server: Server, observations_file: Path
) -> None:
    project = Project(observations={"labels": observations_file})
    earlier = Session(project, None, {})
    earlier.change("labels", lambda table: table.set_value(0, "stop", 41))
    session = open_widget(page, server, project)
    page.get_by_label("Add a column").click()
    page.get_by_role("textbox", name="Name").fill("note")
    page.get_by_role("button", name="Add", exact=True).click()
    expect(page.get_by_label("Edit Note")).to_have_count(4)
    page.get_by_role("button", name="Restore").click()
    question = page.get_by_role("alertdialog")
    question.get_by_role("button", name="Discard").click()
    expect(page.get_by_label("Edit Note")).to_have_count(0)
    assert cells(page, "Stop")[0] == "41"
    assert "note" not in session.tables["labels"].table.columns


def test_converted_times_are_saved_under_another_name(
    page: Page, server: Server, tmp_path: Path
) -> None:
    tracks = write_tracks(tmp_path / "tracks.arrow", timestep=0.04)
    file = tmp_path / "seconds.csv"
    _ = file.write_text("group,actor,category,start,stop\none,0,chase,0.8,1.56\n")
    arrow = file.with_suffix(".arrow")
    read_table(file).to_file(arrow)
    project = Project(tracks=tracks, observations={"seconds": arrow})
    _ = open_widget(page, server, project)
    page.get_by_label("Save the table to a file").click()
    expect(page.get_by_label("File name")).to_have_value("seconds_timestamps.arrow")
    project = Project(tracks=tracks, observations={"seconds": file})
    _ = open_widget(page, server, project)
    page.get_by_label("Save the table to a file").click()
    name = page.get_by_label("File name")
    expect(name).to_have_value("seconds_timestamps.csv")
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("start and stop are saved as timestamps")
    # The list does not show whether these files exist.
    save = page.get_by_role("button", name="Save", exact=True)
    expect(save).to_be_enabled()
    for refused in ("folder/labels.csv", ".labels.csv"):
        name.fill(refused)
        expect(save).to_be_disabled()
        expect(dialog).to_contain_text("The name cannot")
    page.keyboard.press("Escape")
    save_table(page, tmp_path / "timestamps.csv")
    page.get_by_label("Save the table to a file").click()
    expect(name).to_have_value("timestamps.csv")
    expect(dialog).not_to_contain_text("are saved as timestamps")


def test_the_dialog_explains_what_it_cannot_show(
    page: Page,
    server: Server,
    videos: dict[str, Path],
    tracks_file: Path,
    tmp_path: Path,
) -> None:
    file = tmp_path / "labels.csv"
    _ = file.write_text(
        "group,actor,category,start,stop\none,0,chase,0,20\n"
        + "one,0,chase,200,220\none,0,chase,-20,-5\nOne,0,chase,1,20\n"
    )
    project = video_project(tracks_file, file, videos["mpeg4"])
    _ = open_widget(page, server, project)
    open_first_video(page)
    dialog = page.get_by_role("dialog")
    page.keyboard.press("ArrowDown")
    for text in (
        "The interval from 200 to 220 is outside of the video",
        "The interval from -20 to -5 has negative timestamps",
        "The tracks do not contain the group One",
    ):
        expect(dialog.get_by_role("alert")).to_contain_text(text)
        assert page.evaluate(EMPTY_CANVASES)
        page.keyboard.press("ArrowDown")
    # Without the picture, the tracks are shown until their end.
    page.get_by_label("Previous observation").click()
    page.get_by_label("Previous observation").click()
    page.get_by_label("Render settings").click()
    choose(page, "Background", "Color")
    expect(dialog.get_by_role("alert")).to_have_count(0)
    expect(frame_label(page)).to_be_visible()
