"""The tests' own ground rules (`conftest.py`): a run here and one on GitHub give the same answer."""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
# What Python itself leaves beside the code, in folders of these names.
LEFT_BY_PYTHON = ("__pycache__", ".egg-info", ".pytest_cache")


def left_out(root: Path) -> list[str]:
    """The files under `src` and `tests` that git ignores, which a commit leaves out without a word."""
    out = subprocess.run(["git", "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", "src", "tests"],
                         cwd=root, capture_output=True, text=True, encoding="utf-8")
    if out.returncode:
        pytest.skip("not a git checkout")
    return [f for f in out.stdout.split("\0")
            if f and not any(part.endswith(LEFT_BY_PYTHON) for part in Path(f).parts)]


def test_no_file_beside_the_code_is_left_out_of_the_commit():
    # The on-screen app's zip (28 Dec 2026): `.gitignore` leaves out every `*.zip`, so the tests passed where it was
    # made and failed on GitHub, and the site would have linked to nothing.
    found = left_out(ROOT)
    assert not found, (f"git ignores these, so they'd be missing from the commit: {found}. Add an exception to "
                       ".gitignore (`!path`), or keep them out of src/ and tests/")


def test_a_file_git_ignores_is_found_and_python_s_own_are_not(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / ".gitignore").write_text("*.zip\n__pycache__/\n*.egg-info/\n!src/kept.zip\n")
    for name in ("src/app.zip", "src/kept.zip", "src/new.py", "src/__pycache__/new.pyc", "src/x.egg-info/PKG-INFO",
                 "out/track.zip"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")
    assert left_out(tmp_path) == ["src/app.zip"]


def test_no_test_reaches_another_machine(_outside):
    with pytest.raises(httpx.ConnectError, match="no test reaches another machine"):
        httpx.get("https://example.com/", timeout=5)
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("192.0.2.1", 80), timeout=5)  # an address set aside for examples (RFC 5737)
    assert set(_outside.asked) == {"example.com", "192.0.2.1"}
    _outside.asked.clear()  # or this test fails for it, as any other would


def test_a_test_may_ask_a_server_of_its_own(_outside):
    with socket.create_server(("127.0.0.1", 0)) as server:
        with socket.create_connection(("localhost", server.getsockname()[1]), timeout=5):
            pass
    assert not _outside.asked
