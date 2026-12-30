"""Files that are written completely or not at all."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pytest

from tests._links import require_links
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


def _write_while_a_thread_reads(pipe: Path) -> None:
    with ThreadPoolExecutor(1) as pool:
        content = pool.submit(pipe.read_bytes)
        write_file(pipe, "a" * 1_000_000)
        assert len(content.result()) == 1_000_000


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows does not have pipes in a folder"
)
def test_another_thread_runs_while_a_text_is_written(tmp_path: Path) -> None:
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    # The text does not fit into the pipe. The process ends only if the thread can read.
    process = get_context("spawn").Process(
        target=_write_while_a_thread_reads, args=(pipe,)
    )
    process.start()
    process.join(60)
    process.kill()
    process.join()
    assert process.exitcode == 0


def test_a_file_without_write_access_is_not_replaced(tmp_path: Path) -> None:
    path = tmp_path / "project.json"
    _ = path.write_text("old")
    path.chmod(0o400)
    with pytest.raises(OSError, match=r"cannot write .*project\.json"):
        write_file(path, "new")
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]


def test_a_link_leads_to_the_new_file(tmp_path: Path) -> None:
    require_links(tmp_path)
    path, link = tmp_path / "project.json", tmp_path / "link.json"
    _ = path.write_text("old")
    link.symlink_to(path)
    write_file(link, "new")
    assert link.is_symlink()
    assert path.read_text() == "new"
