import gc
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vassi._cli import main
from vassi.review import Review, _server
from vassi.review._clips import Clips
from vassi.review._errors import EXPLAINED_ERRORS, explain
from vassi.review._project import Project
from vassi.review._server import create_app, limit_range, list_folder
from vassi.review._session import Session
from vassi.review._video import Video
from vassi.review._widget import kernel_server

from .conftest import OBSERVATIONS


@pytest.fixture
def client(
    tracks_file: Path, observations_file: Path, videos: dict[str, Path]
) -> Iterator[TestClient]:
    project = Project(
        tracks=tracks_file,
        observations={"labels": observations_file},
        videos={"one": [videos["reordered"], videos["late"]]},
    )
    clips = Clips()
    yield TestClient(create_app(Session(project, None, {}), clips))
    clips.close()


def table_url(client: TestClient) -> str:
    """Address of the table with its current rows."""
    return f"/api/tables/{client.get('/api/state').json()['tables']['labels']['id']}"


def test_range_is_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_server, "MAX_RANGE_BYTES", 100)
    assert limit_range(b"bytes=5-", 1000) == b"bytes=5-104"
    assert limit_range(b"bytes=5-20", 1000) == b"bytes=5-20"
    assert limit_range(b"bytes=5-900", 1000) == b"bytes=5-104"
    assert limit_range(b"bytes=950-", 1000) == b"bytes=950-999"
    for unknown in (b"bytes=1000-", b"bytes=-", b"lines=1-2", b"bytes=0-1,5-6"):
        assert limit_range(unknown, 1000) == unknown
    assert limit_range(b"bytes=-300", 1000) == b"bytes=700-799"


def test_video_is_sent_in_parts(
    client: TestClient, videos: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_server, "MAX_RANGE_BYTES", 1000)
    data, content = b"", videos["reordered"].read_bytes()
    video = client.get("/api/state").json()["groups"][0]["video"]["files"][0]
    while len(data) < len(content):
        headers = {"Range": f"bytes={len(data)}-"}
        response = client.get(f"/api/videos/{video}/file", headers=headers)
        assert response.status_code == 206
        assert len(response.content) <= 1000
        data += response.content
    assert data == content


def test_state_describes_groups_and_tables(client: TestClient) -> None:
    state = client.get("/api/state").json()
    assert state["keypoints"] == {"pose": 3}
    assert list(state["tables"]) == ["labels"]
    assert not state["tables"]["labels"]["edited"]
    one, two = state["groups"]
    assert (one["id"], one["individuals"]) == ("one", [0, 1, 2])
    assert (one["first"], one["last"], list(one["tracks"])) == (0, 149, ["pose"])
    assert one["video"]["width"] == 640
    assert len(one["video"]["files"]) == 2
    assert two["video"] is None


def test_tracks_are_sent_in_parts(client: TestClient) -> None:
    url = (
        f"/api/tracks/{client.get('/api/state').json()['groups'][1]['tracks']['pose']}"
    )
    whole = client.get(url, headers={"Range": "bytes=0-"})
    assert whole.status_code == 206
    tracks = np.frombuffer(whole.content, dtype="<f4").reshape(150, 3, 3, 2)
    np.testing.assert_allclose(tracks[5, 1], [[125, 70], [133, 70], [141, 70]])
    assert np.isnan(tracks[:10, 2]).all()
    assert not np.isnan(tracks[10:110, 2]).any()
    # Ranges can start and end inside of a number.
    for first, last in ((0, 0), (70, 75), (71, 144), (len(whole.content) - 1, 10**9)):
        part = client.get(url, headers={"Range": f"bytes={first}-{last}"})
        assert part.content == whole.content[first : last + 1]
        stop = min(last, len(whole.content) - 1)
        assert (
            part.headers["content-range"]
            == f"bytes {first}-{stop}/{len(whole.content)}"
        )
    assert client.get(url, headers={"Range": f"bytes={10**9}-"}).status_code == 416


def test_edits_are_sent_with_the_history_of_the_row(client: TestClient) -> None:
    url = table_url(client)
    edit = {"row": 0, "column": "category", "value": "bite"}
    state = client.patch(url, json=edit).json()
    (column,) = state["columns"]
    assert column["categories"][column["values"][0]] == "bite"
    assert column["editable"]
    changes = [{"column": "category", "before": "chase", "after": "bite"}]
    assert (state["history"], state["edited"]) == ({"0": changes}, True)
    assert client.get(url).json()["history"] == {"0": changes}
    assert client.get("/api/state").json()["tables"]["labels"]["edited"]
    state = client.post(
        f"{url}/rows/0/revert", json={"keep": 0, "shown": changes}
    ).json()
    (column,) = state["columns"]
    assert column["categories"][column["values"][0]] == "chase"
    assert state["history"] == {"0": []}


def test_undo_needs_the_edits_that_the_page_shows(client: TestClient) -> None:
    url = table_url(client)
    undo = f"{url}/rows/0/revert"

    def edits(column: str, value: object) -> list[dict[str, object]]:
        edit = {"row": 0, "column": column, "value": value}
        return client.patch(url, json=edit).json()["history"]["0"]

    old = edits("stop", 41)
    _ = client.post(undo, json={"keep": 0, "shown": old})
    # As many edits as before, but another one. A missing number is `null` in JSON.
    new = edits("score", "nan")
    assert new == [{"column": "score", "before": 0.5, "after": None}]
    refused = client.post(undo, json={"keep": 0, "shown": old})
    assert refused.status_code == 409
    assert "edits of this row have changed" in refused.json()["detail"]
    assert client.get(url).json()["history"]["0"] == new
    assert client.post(undo, json={"keep": 0, "shown": new}).status_code == 200


def test_a_backup_is_the_one_that_the_page_shows(
    client: TestClient, observations_file: Path
) -> None:
    project = Project(observations={"labels": observations_file})

    def edit_elsewhere(stop: int) -> str:
        session = Session(project, None, {})
        session.change("labels", lambda table: table.set_value(0, "stop", stop))
        return client.get("/api/state").json()["tables"]["labels"]["backup"]

    backup = f"{table_url(client)}/backup"
    old = edit_elsewhere(41)
    new = edit_elsewhere(42)
    assert old != new
    for refused in (
        client.delete(backup, params={"shown": old}),
        client.post(f"{backup}/restore", json={"shown": old}),
    ):
        assert refused.status_code == 409
        assert "offered edits have changed" in refused.json()["detail"]
    state = client.delete(backup, params={"shown": new}).json()
    assert state["tables"]["labels"]["backup"] == old
    table = client.post(f"{backup}/restore", json={"shown": old}).json()
    assert table["history"]["0"][0]["after"] == 41


def test_changes_of_files_do_not_depend_on_an_old_page(
    client: TestClient, videos: dict[str, Path], tmp_path: Path
) -> None:
    """Another page still shows the project as it was before the table was saved."""
    path = str(tmp_path / "saved.csv")
    _ = client.post(f"{table_url(client)}/save", json={"path": path})
    edit = {"row": 0, "column": "category", "value": "bite"}
    _ = client.patch(table_url(client), json=edit)
    changes = {"videos": {"set/two": [str(videos["mpeg4"])]}}
    state = client.patch("/api/project", json={"changes": changes}).json()
    assert state["project"]["observations"] == {"labels": path}
    assert list(state["project"]["videos"]) == ["one", "set/two"]
    assert state["tables"]["labels"]["edited"]
    removal = {"changes": {"removed": ["labels"]}}
    refused = client.patch("/api/project", json=removal)
    assert (refused.status_code, refused.json()["tables"]) == (409, ["labels"])
    assert client.get("/api/state").json()["tables"]["labels"]["edited"]
    # A table of the same name from another folder does not replace it.
    other = tmp_path / "other"
    other.mkdir()
    _ = (other / "labels.csv").write_text(OBSERVATIONS)
    added = {"changes": {"added": [str(other / "labels.csv")]}}
    for names in (["labels", "labels (2)"], ["labels", "labels (2)", "labels (3)"]):
        state = client.patch("/api/project", json=added).json()
        assert list(state["tables"]) == names
    state = client.patch("/api/project", json={**removal, "discard": ["labels"]}).json()
    assert list(state["tables"]) == ["labels (2)", "labels (3)"]


def test_the_description_of_the_requests_is_not_sent(client: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_errors_are_explained(client: TestClient) -> None:
    def error(method: str, url: str, body: object = None) -> str:
        response = client.request(
            method, url, json=body, headers={"Range": "bytes=0-1"}
        )
        assert response.status_code == 422
        return response.json()["detail"]

    def edit(column: str, value: object) -> dict[str, object]:
        return {"row": 0, "column": column, "value": value}

    table = table_url(client)
    assert "start" in error("PATCH", table, edit("stop", 0))
    assert error("PATCH", table, edit("stop", 10**30)) != ""
    assert "missing" in error(
        "PATCH", "/api/project", {"changes": {"tracks": "/missing.arrow"}}
    )
    assert error("PATCH", table, edit("none", 0)).startswith("no column 'none'")
    assert "not open" in error("GET", "/api/videos/none/file")
    assert "does not exist" in error("GET", "/api/clips/none")
    assert "not open" in error("GET", "/api/tracks/none")


def test_replaced_video_gets_another_id(
    client: TestClient, videos: dict[str, Path]
) -> None:
    state = client.get("/api/state").json()
    changes = {"videos": {"one": [str(videos["mpeg4"])]}}
    changed = client.patch("/api/project", json={"changes": changes}).json()
    old, new = (item["groups"][0]["video"]["files"][0] for item in (state, changed))
    assert old != new
    assert client.get(f"/api/videos/{old}/file").status_code == 422


def test_clip_is_written_and_downloaded(client: TestClient) -> None:
    body = {
        **{
            "group": "one",
            "first": 145,
            "last": 154,
            "purpose": "playback",
            "rate": 30,
        },
        **{"width": 320, "height": 180},
        "region": {"x": 0, "y": 0, "width": 640, "height": 360},
    }
    clip = client.post("/api/clips", json=body).json()
    assert clip["total"] == 10
    url = f"/api/clips/{clip['id']}"
    for _ in range(500):
        if client.get(url).json()["state"] != "running":
            break
        time.sleep(0.01)
    assert client.get(url).json()["state"] == "finished"
    assert len(client.get(f"{url}/times").content) == 80
    response = client.get(f"{url}/file", params={"name": "one.mp4"})
    assert response.headers["content-disposition"] == 'attachment; filename="one.mp4"'
    assert response.content[4:8] == b"ftyp"


def is_served(path: str) -> bool:
    return httpx.get(
        f"http://127.0.0.1:{kernel_server().port}{path}api/state"
    ).is_success


@pytest.mark.usefixtures("page")
def test_displayed_widget_is_served_without_a_variable(tracks_file: Path) -> None:
    widget = Review(tracks=tracks_file)
    path = widget._path  # pyright: ignore[reportPrivateUsage]
    assert is_served(path)
    del widget
    _ = gc.collect()
    assert not is_served(path)
    html = Review(tracks=tracks_file)._repr_html_()  # pyright: ignore[reportPrivateUsage]
    _ = gc.collect()
    (path,) = re.findall('data-path="([^"]+)"></vassi-review>', html)
    assert is_served(path)


@pytest.mark.usefixtures("page")
def test_tables_of_the_widget_contain_the_edits(observations_file: Path) -> None:
    widget = Review(observations=observations_file)
    session = widget._session  # pyright: ignore[reportPrivateUsage]
    session.change("labels", lambda table: table.set_value(0, "stop", 41))
    session.change("labels", lambda table: table.set_deleted(1, deleted=True))
    assert widget.tables["labels"].stop.tolist() == [41, 80, 99]


def test_link_for_the_browser_works_once(tracks_file: Path) -> None:
    server = kernel_server()
    path = server.add(Session(Project(tracks=tracks_file), None, {}))
    address = f"http://127.0.0.1:{server.port}"
    link = address + server.link(path)
    assert httpx.get(link).headers["location"] == path
    assert httpx.get(link).status_code == 404
    server.remove(path)


def test_project_contains_the_saved_table(client: TestClient, tmp_path: Path) -> None:
    url = table_url(client)
    edit = {"row": 0, "column": "category", "value": "bite"}
    _ = client.patch(url, json=edit)
    path = str(tmp_path / "edited.arrow")
    state = client.post(f"{url}/save", json={"path": path}).json()
    assert state["project"]["observations"] == {"labels": path}
    assert not state["tables"]["labels"]["edited"]
    # The table is not read again, so that its history stays.
    _ = client.patch("/api/project", json={"changes": {}})
    assert client.get(table_url(client)).json()["history"] != {}


def test_rows_are_deleted_and_backups_offered(
    client: TestClient, tmp_path: Path
) -> None:
    url = table_url(client)
    state = client.put(f"{url}/rows/1/deleted", json=True).json()
    assert (state["deleted"], state["edited"]) == ([1], True)
    session = client.get("/api/state").json()
    assert session["tables"]["labels"]["backup"] is None
    other = TestClient(
        create_app(Session(Project(**session["project"]), None, {}), Clips())
    )
    offered = other.get("/api/state").json()["tables"]["labels"]["backup"]
    assert offered is not None
    restored = other.post(f"{table_url(other)}/backup/restore", json={"shown": offered})
    assert restored.json()["deleted"] == [1]
    assert other.get("/api/state").json()["tables"]["labels"]["backup"] is None
    _ = client.post(f"{url}/save", json={"path": str(tmp_path / "s.csv")})
    # Another view still shows the old rows. It must not change the new ones.
    edit = {"row": 1, "column": "category", "value": "bite"}
    answer = client.patch(url, json=edit)
    assert (answer.status_code, "another view" in answer.json()["detail"]) == (
        409,
        True,
    )
    url = table_url(client)
    assert len(client.get(url).json()["columns"][0]["values"]) == 3


def test_unused_labels_are_removed(client: TestClient) -> None:
    url = table_url(client)
    for label in ("aggression", "bite"):
        edit = {"row": 0, "column": "category", "value": label}
        _ = client.patch(url, json=edit)
    path = f"{url}/labels/remove"
    state = client.post(path, json={"column": "category", "label": "aggression"}).json()
    assert [column["key"] for column in state["columns"]] == ["category"]
    assert "aggression" not in state["columns"][0]["categories"]
    answer = client.post(path, json={"column": "category", "label": "bite"})
    assert answer.status_code == 422


def test_replaced_file_is_not_sent_as_the_old_video(
    tracks_file: Path, videos: dict[str, Path], tmp_path: Path
) -> None:
    video = tmp_path / "video.mp4"
    _ = video.write_bytes(videos["reordered"].read_bytes())
    project = Project(tracks=tracks_file, videos={"one": [video]})
    client = TestClient(create_app(Session(project, None, {}), Clips()))
    file = client.get("/api/state").json()["groups"][0]["video"]["files"][0]
    _ = video.write_bytes(videos["mpeg4"].read_bytes())
    answer = client.get(f"/api/videos/{file}/file")
    assert (answer.status_code, "video.mp4 has changed" in answer.json()["detail"]) == (
        422,
        True,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse the name")
def test_folders_are_listed_without_names_that_are_not_text(tmp_path: Path) -> None:
    (tmp_path / "videos").mkdir()
    _ = (tmp_path / "labels.csv").write_text("")
    _ = (tmp_path / ".hidden").write_text("")
    Path(os.fsdecode(os.fsencode(tmp_path) + b"/\xff.csv")).touch()
    names = [entry["name"] for entry in list_folder(tmp_path)["entries"]]
    assert names == ["videos", "labels.csv"]


def test_errors_of_files_are_explained(tmp_path: Path) -> None:
    file = tmp_path / "video.mp4"
    _ = file.write_text("text")
    with pytest.raises(EXPLAINED_ERRORS) as caught:
        _ = Video(file)
    assert explain(caught.value) == f"Invalid data found when processing input: {file}"


without_nohup = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows does not have nohup"
)


@pytest.mark.parametrize("background", [False, pytest.param(True, marks=without_nohup)])
def test_command_opens_its_files_and_cleans_up(
    tracks_file: Path,
    observations_file: Path,
    tmp_path: Path,
    page: Path,
    background: bool,
) -> None:
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    code = (
        "import signal, sys; from pathlib import Path; from vassi._cli import main; "
        "from vassi.review import _server; _server.STATIC = Path(sys.argv.pop(1)); "
    )
    if background:  # as `nohup` starts a command
        code += "signal.signal(signal.SIGHUP, signal.SIG_IGN); "
    code += "sys.exit(main())"
    command = [sys.executable, "-c", code, str(page), "review", "--no-browser"]
    files = ["--tracks", str(tracks_file), "--observations", str(observations_file)]
    view = ["--table", "labels", "--filter", "start=..60", "--sort", "stop:desc"]
    environment = {**os.environ, "TMPDIR": str(temporary)}
    process = subprocess.Popen(
        [*command, *files, *view],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
        # Windows sends the signal below to all processes of a group.
        creationflags=(
            subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        ),
    )
    assert process.stdout is not None
    (address,) = re.findall(r"http\S+", process.stdout.readline())
    transport = httpx.HTTPTransport(retries=5)
    with httpx.Client(transport=transport) as client:
        state = client.get(f"{address}api/state").json()
        assert (len(state["groups"]), list(state["tables"])) == (2, ["labels"])
        assert state["view"] == {
            "table": "labels",
            "filters": {"start": {"type": "range", "lower": None, "upper": 60}},
            "order": [{"key": "stop", "descending": True}],
        }
        assert len(list(temporary.iterdir())) == 1
        # The signal of a closed terminal, or of Ctrl+Break on Windows.
        process.send_signal(
            signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGHUP
        )
        if background:
            time.sleep(0.5)
            assert client.get(f"{address}api/state").status_code == 200
            process.send_signal(signal.SIGTERM)
    _, errors = process.communicate(timeout=10)
    assert (process.returncode, errors) == (0, "")
    assert list(temporary.iterdir()) == []


@pytest.mark.usefixtures("page")
def test_command_explains_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "labels.csv"
    _ = file.write_text("group\n")
    assert main(["review", "--observations", str(file)]) == 2
    assert "labels: the table lacks the columns actor" in capsys.readouterr().err
    assert main(["review", "--observations", str(file), str(file)]) == 2
    assert "have the same name" in capsys.readouterr().err
    _ = file.write_text(OBSERVATIONS)
    command = ["review", "--observations", str(file), "--filter", "category=chase"]
    assert main([*command, "--filter", "color=red", "--sort", "start"]) == 2
    assert "does not have the column 'color'" in capsys.readouterr().err


def test_missing_page_is_explained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_server, "STATIC", tmp_path)
    with pytest.raises(FileNotFoundError, match="npm --prefix frontend run build"):
        _ = Review()
    assert main(["review"]) == 2
    assert "npm --prefix frontend run build" in capsys.readouterr().err


def test_missing_packages_are_explained() -> None:
    code = (
        "import sys; sys.modules['fastapi'] = None; import vassi; "
        "from vassi._cli import main; sys.exit(main(['review']))"
    )
    process = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert process.returncode == 2
    assert process.stderr == (
        "vassi review: vassi.review needs the package fastapi. "
        'Install it with: pip install "vassi[review]"\n'
    )
