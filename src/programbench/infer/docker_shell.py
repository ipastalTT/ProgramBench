# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shell tool that executes commands inside the ProgramBench docker container."""

import asyncio
import os
from collections.abc import Callable
from typing import override

from kaos import AsyncReadable
from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval
from kimi_cli.tools.shell import Shell
from kimi_cli.utils.environment import Environment

from programbench.constants import DOCKER_EXECUTABLE, WORKSPACE_DIR


class DockerShell(Shell):
    """Run shell commands via ``docker exec`` in the inference container."""

    def __init__(self, approval: Approval, environment: Environment, runtime: Runtime):
        super().__init__(approval, environment, runtime)

    @override
    async def _run_shell_command(
        self,
        command: str,
        stdout_cb: Callable[[bytes], None],
        stderr_cb: Callable[[bytes], None],
        timeout: int,
    ) -> int:
        container_id = os.environ["PROGRAMBENCH_CONTAINER_ID"]
        executable = os.environ.get("PROGRAMBENCH_DOCKER_EXECUTABLE", DOCKER_EXECUTABLE)

        async def _read_stream(stream: AsyncReadable, cb: Callable[[bytes], None]) -> None:
            while True:
                line = await stream.readline()
                if line:
                    cb(line)
                else:
                    break

        process = await asyncio.create_subprocess_exec(
            executable,
            "exec",
            "-i",
            "-w",
            WORKSPACE_DIR,
            container_id,
            "/bin/bash",
            "-lc",
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            assert process.stdout is not None
            assert process.stderr is not None
            await asyncio.wait_for(
                asyncio.gather(
                    _read_stream(process.stdout, stdout_cb),
                    _read_stream(process.stderr, stderr_cb),
                ),
                timeout,
            )
            return await process.wait()
        except asyncio.CancelledError:
            process.kill()
            raise
        except TimeoutError:
            process.kill()
            raise
