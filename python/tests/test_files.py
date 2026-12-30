"""Files that are written completely or not at all."""

from __future__ import annotations

from pathlib import Path

import pytest

from vassi._files import write_file


def test_a_replaced_file_keeps_its_permissions(tmp_path: Path) -> None:
    path = tmp_path / "project.json"
    write_file(path, "old")
    path.chmod(0o600)
    mode = path.stat().st_mode
    write_file(path, "new")
    assert (path.read_text(), path.stat().st_mode) == ("new", mode)


def test_a_text_is_stored_as_utf_8(tmp_path: Path) -> None:
    path = tmp_path / "project.json"
    write_file(path, "Käfig 雄")
    assert path.read_bytes() == b"K\xc3\xa4fig \xe9\x9b\x84"


def test_an_error_leaves_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "project.json"
    _ = path.write_text("old")

    def write_half(file: Path, text: str, encoding: str) -> None:
        _ = file.write_bytes(text[:2].encode(encoding))
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_text", write_half)
    with pytest.raises(OSError, match="No space"):
        write_file(path, "new")
    assert [file.name for file in tmp_path.iterdir()] == ["project.json"]
    assert path.read_text() == "old"


def test_a_file_without_write_access_is_not_replaced(tmp_path: Path) -> None:
    path = tmp_path / "project.json"
    _ = path.write_text("old")
    path.chmod(0o400)
    with pytest.raises(PermissionError, match=r"project\.json"):
        write_file(path, "new")
    assert path.read_text() == "old"


def test_some_drives_do_not_have_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "project.json"
    _ = path.write_text("old")

    def refuse(*_: object) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr("vassi._files.copymode", refuse)
    write_file(path, "new")
    assert path.read_text() == "new"


def test_a_link_leads_to_the_new_file(tmp_path: Path) -> None:
    path, link = tmp_path / "project.json", tmp_path / "link.json"
    _ = path.write_text("old")
    link.symlink_to(path)
    write_file(link, "new")
    assert link.is_symlink()
    assert path.read_text() == "new"
