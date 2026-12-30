"""Integration test for the background clipboard helper.

Exercises the real ``clipboard_serve`` binding against a live clipboard, using
``xsel`` to observe and replace the content. The test unsets ``WAYLAND_DISPLAY``, so
that arboard and ``xsel`` use the same selection of X11, also under XWayland. It is
skipped without ``xsel`` or an X display. A text that was in the clipboard is put back
at the end.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time

import pytest
from vassi.core import clipboard_available

_SENTINEL = "VASSI-CLIPBOARD-INTEGRATION-SENTINEL"


def _xsel_read() -> str:
    result = subprocess.run(
        ["xsel", "--clipboard", "--output"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout


def _xsel_write(text: str) -> None:
    _ = subprocess.run(
        ["xsel", "--clipboard", "--input"], input=text, text=True, check=True
    )


@pytest.mark.skipif(shutil.which("xsel") is None, reason="xsel is not installed")
def test_clipboard_serve_exits_when_clipboard_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    if not clipboard_available():
        pytest.skip("no X display")

    previous = _xsel_read()
    # A detached helper would daemonize away from us; call the serve binding
    # directly in a tracked child so we can assert on its exit.
    code = f"from vassi import core; core.clipboard_serve({_SENTINEL!r})"
    proc = subprocess.Popen([sys.executable, "-c", code])
    owned = False
    try:
        # Wait until the child owns the clipboard with our sentinel.
        deadline = time.time() + 5.0
        while not (owned := _SENTINEL in _xsel_read()):
            assert proc.poll() is None, "the child ended before the text was replaced"
            assert time.time() < deadline, "xsel does not find the text of the child"
            time.sleep(0.1)

        # Replacing the clipboard must make the serving child exit on its own.
        _xsel_write("replacement content")
        returncode = proc.wait(timeout=10)
        assert returncode is not None
        assert "replacement content" in _xsel_read()
    finally:
        if proc.poll() is None:
            proc.kill()
            _ = proc.wait(timeout=5)
        if owned:
            _xsel_write(previous)
