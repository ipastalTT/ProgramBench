# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A KAOS backend that routes kimi-cli filesystem access into a docker container.

kimi-cli's file tools (``ReadFile``, ``WriteFile``, ``StrReplaceFile``, ``Glob`` …)
do not touch the filesystem directly: they go through ``KaosPath`` which dispatches
to whatever :class:`kaos.Kaos` instance is current (``get_current_kaos()``).
The default backend, ``LocalKaos``, reads/writes the host filesystem.

When kimi runs on the host but the task lives inside a cleanroom container, the
default backend lets the agent read arbitrary host paths (e.g. a real checkout of
the project under test) -- a cheating vector.  :class:`DockerKaos` closes that gap
by performing every path operation via ``docker exec`` / stdin streaming against a
single container, so the agent's file tools see exactly the container filesystem
(the same one ``DockerShell`` operates on).

All commands assume a GNU coreutils + bash userland, which the ProgramBench
cleanroom images provide.
"""

from __future__ import annotations

import asyncio
import posixpath
import shlex
import subprocess
from collections.abc import AsyncGenerator, Mapping
from pathlib import PurePath, PurePosixPath
from typing import TYPE_CHECKING, Literal

from kaos import AsyncReadable, AsyncWritable, Kaos, KaosProcess, StatResult, StrOrKaosPath
from kaos.path import KaosPath

if TYPE_CHECKING:

    def _type_check(docker: DockerKaos) -> None:
        _: Kaos = docker


WORKSPACE_DIR = "/workspace"
_QUERY_TIMEOUT = 30


class DockerKaos:
    """KAOS implementation backed by ``docker exec`` against a single container."""

    name: str = "docker"

    class Process:
        """KAOS process wrapper around ``asyncio.subprocess.Process`` (docker exec)."""

        def __init__(self, process: asyncio.subprocess.Process) -> None:
            if process.stdin is None or process.stdout is None or process.stderr is None:
                raise ValueError("Process must be created with stdin/stdout/stderr pipes.")
            self._process = process
            self.stdin: AsyncWritable = process.stdin
            self.stdout: AsyncReadable = process.stdout
            self.stderr: AsyncReadable = process.stderr

        @property
        def pid(self) -> int:
            return self._process.pid

        @property
        def returncode(self) -> int | None:
            return self._process.returncode

        async def wait(self) -> int:
            return await self._process.wait()

        async def kill(self) -> None:
            self._process.kill()

    def __init__(
        self,
        container_id: str,
        *,
        executable: str = "docker",
        cwd: str = WORKSPACE_DIR,
        home: str = "/root",
    ) -> None:
        self._container_id = container_id
        self._executable = executable
        self._cwd = cwd
        self._home = home

    @classmethod
    def create(
        cls,
        container_id: str,
        *,
        executable: str = "docker",
        cwd: str = WORKSPACE_DIR,
    ) -> DockerKaos:
        """Construct a backend, querying the container for ``$HOME`` and the real cwd."""
        home = "/root"
        home_out = cls._query(executable, container_id, 'printf %s "$HOME"')
        if home_out:
            home = home_out
        cwd_out = cls._query(executable, container_id, f"cd {shlex.quote(cwd)} && pwd -P")
        if cwd_out:
            cwd = cwd_out
        return cls(container_id, executable=executable, cwd=cwd, home=home)

    @staticmethod
    def _query(executable: str, container_id: str, command: str) -> str | None:
        try:
            result = subprocess.run(
                [executable, "exec", container_id, "sh", "-lc", command],
                capture_output=True,
                text=True,
                timeout=_QUERY_TIMEOUT,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        out = result.stdout.strip()
        return out or None

    # --- command construction (pure, unit-testable) ---------------------------

    def _exec_argv(
        self,
        args: list[str],
        *,
        interactive: bool,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
    ) -> list[str]:
        argv = [self._executable, "exec"]
        if interactive:
            argv.append("-i")
        wd = workdir if workdir is not None else self._cwd
        if wd:
            argv += ["-w", wd]
        for key, value in (env or {}).items():
            argv += ["-e", f"{key}={value}"]
        argv.append(self._container_id)
        argv += args
        return argv

    def _shell_argv(self, command: str, *, interactive: bool, shell: str = "sh") -> list[str]:
        return self._exec_argv([shell, "-lc", command], interactive=interactive)

    # --- low-level runners ----------------------------------------------------

    async def _capture(
        self, command: str, *, input_bytes: bytes | None = None, shell: str = "sh"
    ) -> tuple[int, bytes, bytes]:
        argv = self._shell_argv(command, interactive=input_bytes is not None, shell=shell)
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE if input_bytes is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await process.communicate(input=input_bytes)
        return process.returncode or 0, out, err

    async def _capture_text(self, command: str, *, shell: str = "sh") -> tuple[int, str, str]:
        rc, out, err = await self._capture(command, shell=shell)
        return rc, out.decode("utf-8", errors="replace"), err.decode("utf-8", errors="replace")

    # --- Kaos protocol --------------------------------------------------------

    def pathclass(self) -> type[PurePath]:
        return PurePosixPath

    def normpath(self, path: StrOrKaosPath) -> KaosPath:
        return KaosPath(posixpath.normpath(str(path)))

    def gethome(self) -> KaosPath:
        return KaosPath(self._home)

    def getcwd(self) -> KaosPath:
        return KaosPath(self._cwd)

    async def chdir(self, path: StrOrKaosPath) -> None:
        rc, out, err = await self._capture_text(f"cd {shlex.quote(str(path))} && pwd -P")
        if rc != 0:
            raise OSError(err.strip() or f"cd failed: {path}")
        self._cwd = out.strip() or str(path)

    async def stat(self, path: StrOrKaosPath, *, follow_symlinks: bool = True) -> StatResult:
        # GNU stat does not dereference symlinks by default; -L follows them.
        deref = "-L " if follow_symlinks else ""
        fmt = "%f %s %u %g %X %Y %Z %h %i"
        rc, out, err = await self._capture_text(
            f"stat {deref}-c {shlex.quote(fmt)} -- {shlex.quote(str(path))}"
        )
        if rc != 0:
            raise OSError(err.strip() or f"stat failed: {path}")
        parts = out.split()
        if len(parts) != 9:
            raise OSError(f"unexpected stat output for {path}: {out!r}")
        mode_hex, size, uid, gid, atime, mtime, ctime, nlink, ino = parts
        return StatResult(
            st_mode=int(mode_hex, 16),
            st_ino=int(ino),
            st_dev=0,
            st_nlink=int(nlink),
            st_uid=int(uid),
            st_gid=int(gid),
            st_size=int(size),
            st_atime=float(atime),
            st_mtime=float(mtime),
            st_ctime=float(ctime),
        )

    async def iterdir(self, path: StrOrKaosPath) -> AsyncGenerator[KaosPath]:
        base = KaosPath(str(path)) if isinstance(path, str) else path
        rc, out, err = await self._capture_text(
            f"find {shlex.quote(str(path))} -maxdepth 1 -mindepth 1 -printf '%f\\n'"
        )
        if rc != 0:
            raise OSError(err.strip() or f"iterdir failed: {path}")
        for name in out.splitlines():
            if name:
                yield base / name

    async def glob(
        self, path: StrOrKaosPath, pattern: str, *, case_sensitive: bool = True
    ) -> AsyncGenerator[KaosPath]:
        base = str(path)
        opts = "shopt -s globstar nullglob dotglob"
        if not case_sensitive:
            opts += "; shopt -s nocaseglob"
        # `pattern` is intentionally unquoted so the shell expands it.
        script = f'cd {shlex.quote(base)} && {opts}; for f in {pattern}; do printf "%s\\n" "$f"; done'
        rc, out, err = await self._capture_text(script, shell="bash")
        if rc != 0:
            raise OSError(err.strip() or f"glob failed: {path}:{pattern}")
        base_path = KaosPath(base)
        for rel in out.splitlines():
            if rel:
                yield base_path / rel

    async def readbytes(self, path: StrOrKaosPath, n: int | None = None) -> bytes:
        if n is None:
            command = f"cat -- {shlex.quote(str(path))}"
        else:
            command = f"head -c {int(n)} -- {shlex.quote(str(path))}"
        rc, out, err = await self._capture(command)
        if rc != 0:
            raise OSError(err.decode("utf-8", errors="replace").strip() or f"read failed: {path}")
        return out

    async def readtext(
        self,
        path: StrOrKaosPath,
        *,
        encoding: str = "utf-8",
        errors: Literal["strict", "ignore", "replace"] = "strict",
    ) -> str:
        return (await self.readbytes(path)).decode(encoding, errors=errors)

    async def readlines(
        self,
        path: StrOrKaosPath,
        *,
        encoding: str = "utf-8",
        errors: Literal["strict", "ignore", "replace"] = "strict",
    ) -> AsyncGenerator[str]:
        text = await self.readtext(path, encoding=encoding, errors=errors)
        for line in text.splitlines():
            yield line

    async def writebytes(self, path: StrOrKaosPath, data: bytes) -> int:
        rc, _out, err = await self._capture(
            f"cat > {shlex.quote(str(path))}", input_bytes=data
        )
        if rc != 0:
            raise OSError(err.decode("utf-8", errors="replace").strip() or f"write failed: {path}")
        return len(data)

    async def writetext(
        self,
        path: StrOrKaosPath,
        data: str,
        *,
        mode: Literal["w", "a"] = "w",
        encoding: str = "utf-8",
        errors: Literal["strict", "ignore", "replace"] = "strict",
    ) -> int:
        redirect = ">>" if mode == "a" else ">"
        encoded = data.encode(encoding, errors=errors)
        rc, _out, err = await self._capture(
            f"cat {redirect} {shlex.quote(str(path))}", input_bytes=encoded
        )
        if rc != 0:
            raise OSError(err.decode("utf-8", errors="replace").strip() or f"write failed: {path}")
        return len(data)

    async def mkdir(
        self, path: StrOrKaosPath, parents: bool = False, exist_ok: bool = False
    ) -> None:
        quoted = shlex.quote(str(path))
        if parents:
            rc, _out, err = await self._capture_text(f"mkdir -p -- {quoted}")
            if rc != 0:
                raise OSError(err.strip() or f"mkdir failed: {path}")
            return
        rc, _out, err = await self._capture_text(f"mkdir -- {quoted}")
        if rc != 0:
            if exist_ok and await self._is_dir(str(path)):
                return
            raise OSError(err.strip() or f"mkdir failed: {path}")

    async def _is_dir(self, path: str) -> bool:
        rc, _out, _err = await self._capture_text(f"test -d {shlex.quote(path)}")
        return rc == 0

    async def exec(self, *args: str, env: Mapping[str, str] | None = None) -> KaosProcess:
        if not args:
            raise ValueError("At least one argument (the program to execute) is required.")
        argv = self._exec_argv(list(args), interactive=True, env=env)
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        return self.Process(process)
