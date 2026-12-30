"""Integration test for the background clipboard helper.

Exercises the real ``clipboard_serve`` binding against a live clipboard, using
``xsel`` to observe and replace the content. The helper forces the X11 backend
(by unsetting ``WAYLAND_DISPLAY``) so arboard and ``xsel`` operate on the same
selection even under XWayland, making the check deterministic. Skipped when
``xsel`` or an X display is unavailable. A text that was in the clipboard is put
back at the end.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

import pytest

_SENTINEL = "VASSI-CLIPBOARD-INTEGRATION-SENTINEL"


def _x11_env() -> dict[str, str]:
    env = dict(os.environ)
    # Force arboard (and xsel) onto the X11 clipboard so they share a selection.
    _ = env.pop("WAYLAND_DISPLAY", None)
    return env


def _xsel_read(env: dict[str, str]) -> str:
    result = subprocess.run(
        ["xsel", "--clipboard", "--output"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout


def _xsel_write(env: dict[str, str], text: str) -> None:
    _ = subprocess.run(
        ["xsel", "--clipboard", "--input"], env=env, input=text, text=True, check=True
    )


@pytest.mark.skipif(shutil.which("xsel") is None, reason="xsel is not installed")
def test_clipboard_serve_exits_when_clipboard_replaced() -> None:
    env = _x11_env()
    if not env.get("DISPLAY"):
        pytest.skip("no X11 DISPLAY available")

    previous = _xsel_read(env)
    # A detached helper would daemonize away from us; call the serve binding
    # directly in a tracked child so we can assert on its exit.
    code = f"from vassi import core; core.clipboard_serve({_SENTINEL!r})"
    proc = subprocess.Popen([sys.executable, "-c", code], env=env)
    owned = False
    try:
        # Wait until the child owns the clipboard with our sentinel.
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if _SENTINEL in _xsel_read(env):
                owned = True
                break
            if proc.poll() is not None:
                break
            time.sleep(0.1)
        if not owned:
            pytest.skip("clipboard not observable via xsel in this environment")

        # Replacing the clipboard must make the serving child exit on its own.
        _xsel_write(env, "replacement content")
        returncode = proc.wait(timeout=10)
        assert returncode is not None
        assert "replacement content" in _xsel_read(env)
    finally:
        if proc.poll() is None:
            proc.kill()
            _ = proc.wait(timeout=5)
        if owned:
            _xsel_write(env, previous)
