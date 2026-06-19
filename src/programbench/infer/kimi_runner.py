# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""In-process kimi-cli launcher that routes file tools into a docker container.

This module is executed by **kimi-cli's own Python interpreter** (so that
``kimi_cli`` and ``kaos`` are importable) with ProgramBench's ``src`` on
``PYTHONPATH`` (so that ``programbench.infer`` is importable):

    <kimi-venv>/bin/python -m programbench.infer.kimi_runner --print --yolo ...

It installs :class:`~programbench.infer.docker_kaos.DockerKaos` as the current
KAOS backend *before* invoking the kimi CLI.  kimi's ``cli()`` runs its main loop
via ``asyncio.run``, which copies the current ``contextvars`` context into the
event-loop task, so the backend set here propagates to every file tool.

Notably we do **not** pass ``--work-dir``: kimi derives the work directory from
``KaosPath.cwd()`` which now resolves to the container's ``/workspace``.  Passing
``--work-dir /workspace`` would fail because Typer validates its existence on the
host.
"""

from __future__ import annotations

import os
import sys


def main() -> None:
    container_id = os.environ.get("PROGRAMBENCH_CONTAINER_ID")
    if not container_id:
        raise SystemExit("PROGRAMBENCH_CONTAINER_ID is not set")
    executable = os.environ.get("PROGRAMBENCH_DOCKER_EXECUTABLE", "docker")

    from kaos import set_current_kaos

    from programbench.infer.docker_kaos import DockerKaos

    set_current_kaos(DockerKaos.create(container_id, executable=executable))

    from kimi_cli.cli import cli

    cli(args=sys.argv[1:], prog_name="kimi")


if __name__ == "__main__":
    main()
