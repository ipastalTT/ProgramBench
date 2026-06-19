# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A ``Submit`` tool that finalizes a ProgramBench run.

kimi-cli has no native submit/finish tool: a ``--print`` turn simply ends when the
model stops emitting tool calls (or hits the step/wall-time limits), and the runner
snapshots ``/workspace`` whenever that happens. That gives the model no explicit
"definition of done" and no validation that its solution actually builds.

``Submit`` adds both:

* It verifies the benchmark's definition of done -- ``./compile.sh`` builds an
  executable ``./executable`` inside the container -- and returns actionable
  feedback if not, so the model can fix and call ``Submit`` again.
* On success it records an explicit-submission marker (so the runner can tell a
  deliberate submission from "ran out of steps") and ends the turn cleanly by
  returning a pure :class:`ToolRejectedError` (kimi's root-agent turn terminator).
"""

import asyncio
import os
from typing import override

from kosong.tooling import CallableTool2, ToolError, ToolReturnValue
from pydantic import BaseModel, Field

from kimi_cli.soul.agent import Runtime
from kimi_cli.tools.utils import ToolRejectedError

from programbench.constants import DOCKER_EXECUTABLE, WORKSPACE_DIR

_DESCRIPTION = """\
Finalize and submit your solution for grading.

Before calling this, make sure that:
- `./compile.sh` exists in the workspace root and builds the program.
- Running `./compile.sh` produces an executable at `./executable`.
- Your submission contains original source code (do NOT wrap or ship the provided
  reference `./executable`).

When you call Submit, it runs `./compile.sh` and checks that `./executable` is
produced. If the build fails, you'll get the error output and should fix it and
call Submit again. If it succeeds, the task is finished and your work is submitted.

Only call Submit when you believe the task is complete.\
"""

_DEFAULT_TIMEOUT = int(os.environ.get("PROGRAMBENCH_SUBMIT_TIMEOUT", "1800"))
_OUTPUT_TAIL_CHARS = 4000


class Params(BaseModel):
    summary: str = Field(
        default="",
        description="A short summary of your implementation and how it was verified.",
    )


class Submit(CallableTool2[Params]):
    name: str = "Submit"
    description: str = _DESCRIPTION
    params: type[Params] = Params

    def __init__(self, runtime: Runtime) -> None:
        super().__init__()
        self._runtime = runtime

    @override
    async def __call__(self, params: Params) -> ToolReturnValue:
        container_id = os.environ.get("PROGRAMBENCH_CONTAINER_ID")
        if not container_id:
            return ToolError(
                message="Submission is not available (no container is configured).",
                brief="Submit unavailable",
            )
        executable = os.environ.get("PROGRAMBENCH_DOCKER_EXECUTABLE", DOCKER_EXECUTABLE)

        if not await self._exists(container_id, executable, "compile.sh"):
            return ToolError(
                message=(
                    "`compile.sh` not found in the workspace root. Create a `compile.sh` "
                    "that builds your source into `./executable`, then call Submit again."
                ),
                brief="Missing compile.sh",
            )

        rc, output = await self._run(
            container_id,
            executable,
            "bash compile.sh",
            timeout=_DEFAULT_TIMEOUT,
        )
        if rc != 0:
            return ToolError(
                message=(
                    "`./compile.sh` failed (exit "
                    f"{rc}). Fix the build and call Submit again.\n\n"
                    f"Build output (tail):\n{_tail(output)}"
                ),
                brief="compile.sh failed",
            )

        if not await self._exists(container_id, executable, "executable", flag="-x"):
            return ToolError(
                message=(
                    "`./compile.sh` ran but did not produce an executable `./executable`. "
                    "Ensure the build writes an executable file named `executable` to the "
                    "workspace root, then call Submit again."
                ),
                brief="No executable produced",
            )

        self._record_submission(params.summary)
        return ToolRejectedError(
            message=(
                "Submission accepted: `./compile.sh` built `./executable` successfully. "
                "The task is complete."
            ),
            brief="Submitted",
            has_feedback=False,
        )

    @staticmethod
    def _record_submission(summary: str) -> None:
        marker = os.environ.get("PROGRAMBENCH_SUBMIT_MARKER")
        if not marker:
            return
        try:
            with open(marker, "w", encoding="utf-8") as f:
                f.write(summary or "submitted")
        except OSError:
            pass

    async def _exists(
        self, container_id: str, executable: str, path: str, *, flag: str = "-f"
    ) -> bool:
        rc, _ = await self._run(container_id, executable, f"test {flag} {path}", timeout=30)
        return rc == 0

    async def _run(
        self, container_id: str, executable: str, command: str, *, timeout: int
    ) -> tuple[int, str]:
        process = await asyncio.create_subprocess_exec(
            executable,
            "exec",
            "-w",
            WORKSPACE_DIR,
            container_id,
            "/bin/bash",
            "-lc",
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout)
        except TimeoutError:
            process.kill()
            return 124, f"command timed out after {timeout}s"
        return process.returncode or 0, stdout.decode("utf-8", errors="replace")


def _tail(text: str, limit: int = _OUTPUT_TAIL_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[-limit:]
