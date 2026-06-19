# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the DockerKaos sandbox backend.

DockerKaos imports ``kaos`` (only present in kimi-cli's venv), so this whole
module is skipped where kaos is unavailable (e.g. ProgramBench's own venv).
The kaos-free runner command helpers are tested in ``test_infer_kimi.py``.
"""

from __future__ import annotations

import asyncio

import pytest

kaos = pytest.importorskip("kaos")
from programbench.infer.docker_kaos import DockerKaos  # noqa: E402


def _kaos() -> DockerKaos:
    return DockerKaos("container123", executable="docker", cwd="/workspace", home="/root")


def test_exec_argv_includes_workdir_and_container():
    dk = _kaos()
    argv = dk._exec_argv(["ls", "-la"], interactive=False)
    assert argv == [
        "docker",
        "exec",
        "-w",
        "/workspace",
        "container123",
        "ls",
        "-la",
    ]


def test_exec_argv_interactive_and_env():
    dk = _kaos()
    argv = dk._exec_argv(["cat"], interactive=True, env={"FOO": "bar"})
    assert "-i" in argv
    assert "-e" in argv and "FOO=bar" in argv
    assert argv[-1] == "cat"


def test_getcwd_and_gethome():
    dk = _kaos()
    assert str(dk.getcwd()) == "/workspace"
    assert str(dk.gethome()) == "/root"


def test_pathclass_is_posix():
    from pathlib import PurePosixPath

    assert _kaos().pathclass() is PurePosixPath


def test_readbytes_uses_cat(monkeypatch):
    dk = _kaos()
    captured: dict = {}

    async def fake_capture(command, *, input_bytes=None, shell="sh"):
        captured["command"] = command
        captured["input"] = input_bytes
        return 0, b"file-contents", b""

    monkeypatch.setattr(dk, "_capture", fake_capture)
    data = asyncio.run(dk.readbytes("/workspace/main.py"))
    assert data == b"file-contents"
    assert "cat -- /workspace/main.py" in captured["command"]


def test_writebytes_streams_stdin(monkeypatch):
    dk = _kaos()
    captured: dict = {}

    async def fake_capture(command, *, input_bytes=None, shell="sh"):
        captured["command"] = command
        captured["input"] = input_bytes
        return 0, b"", b""

    monkeypatch.setattr(dk, "_capture", fake_capture)
    n = asyncio.run(dk.writebytes("/workspace/out.txt", b"hello"))
    assert n == 5
    assert "cat > /workspace/out.txt" in captured["command"]
    assert captured["input"] == b"hello"


def test_writetext_append_mode(monkeypatch):
    dk = _kaos()
    captured: dict = {}

    async def fake_capture(command, *, input_bytes=None, shell="sh"):
        captured["command"] = command
        return 0, b"", b""

    monkeypatch.setattr(dk, "_capture", fake_capture)
    asyncio.run(dk.writetext("/workspace/log", "line\n", mode="a"))
    assert "cat >> /workspace/log" in captured["command"]


def test_readbytes_raises_on_error(monkeypatch):
    dk = _kaos()

    async def fake_capture(command, *, input_bytes=None, shell="sh"):
        return 1, b"", b"No such file"

    monkeypatch.setattr(dk, "_capture", fake_capture)
    with pytest.raises(OSError, match="No such file"):
        asyncio.run(dk.readbytes("/workspace/missing"))


def test_stat_parses_gnu_output(monkeypatch):
    dk = _kaos()

    async def fake_capture_text(command, *, shell="sh"):
        # mode(hex) size uid gid atime mtime ctime nlink ino
        return 0, "81a4 1234 0 0 100 200 300 1 42\n", ""

    monkeypatch.setattr(dk, "_capture_text", fake_capture_text)
    st = asyncio.run(dk.stat("/workspace/main.py"))
    assert st.st_size == 1234
    assert st.st_mode == 0x81A4
    assert st.st_mtime == 200.0
    assert st.st_nlink == 1


def test_iterdir_yields_children(monkeypatch):
    dk = _kaos()

    async def fake_capture_text(command, *, shell="sh"):
        assert "find" in command
        return 0, "a.py\nb.txt\nsub\n", ""

    async def collect():
        return [str(p) async for p in dk.iterdir("/workspace")]

    monkeypatch.setattr(dk, "_capture_text", fake_capture_text)
    names = asyncio.run(collect())
    assert names == ["/workspace/a.py", "/workspace/b.txt", "/workspace/sub"]
