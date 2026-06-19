# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import shlex
import subprocess
import tarfile
from pathlib import Path

from programbench.constants import DOCKER_CP_TIMEOUT, DOCKER_EXECUTABLE, DOCKER_RUN_TIMEOUT, WORKSPACE_DIR
from programbench.container import ContainerEnvironment
from programbench.infer.defaults import (
    CONTAINER_KEEPALIVE,
    DOCKER_CPUS,
    DOCKER_MEMORY,
    DOCKER_NETWORK,
    DOCKER_USER,
)

log = logging.getLogger(__name__)


def inference_docker_run_args(
    *,
    network: str = DOCKER_NETWORK,
    docker_memory: str = DOCKER_MEMORY,
    docker_user: str | None = DOCKER_USER,
) -> list[str]:
    """Docker run args for inference containers (workspace comes from the image)."""
    args = [
        "--network",
        network,
        "--memory",
        docker_memory,
        "--memory-swap",
        docker_memory,
        "--cap-drop",
        "SYS_PTRACE",
    ]
    if docker_user:
        args.extend(["--user", docker_user])
    return args


def start_inference_container(
    *,
    image: str,
    docker_cpus: int = DOCKER_CPUS,
    network: str = DOCKER_NETWORK,
    docker_memory: str = DOCKER_MEMORY,
    docker_user: str | None = DOCKER_USER,
    container_keepalive: str = CONTAINER_KEEPALIVE,
) -> ContainerEnvironment:
    """Start a cleanroom container; /workspace is provided by the image."""
    container = ContainerEnvironment(
        image=image,
        cwd=WORKSPACE_DIR,
        cpus=docker_cpus,
        keepalive=container_keepalive,
        run_args=inference_docker_run_args(
            network=network,
            docker_memory=docker_memory,
            docker_user=docker_user,
        ),
    )
    container.execute(
        'git config --global user.name "kimi-cli" && '
        'git config --global user.email "kimi-cli@programbench.local"'
    )
    return container


def copy_submission_from_container(
    container: ContainerEnvironment,
    dest: Path,
    *,
    src: str = WORKSPACE_DIR,
) -> None:
    """Tar the container workspace and copy submission.tar.gz to the host.

    The provided reference ``./executable`` is observation-only and is not
    readable by the container ``agent`` user; it is excluded from the submission
    (eval wipes the workspace and rebuilds via ``compile.sh`` anyway).
    ``--ignore-failed-read`` keeps tar from aborting on any other unreadable
    reference file.
    """
    container_tar = "/tmp/_programbench_submission.tar.gz"
    result = container.execute(
        f"tar --ignore-failed-read --exclude=./executable -czf {container_tar} "
        f"-C {shlex.quote(src)} .",
        timeout=120,
    )
    if result["returncode"] != 0:
        raise RuntimeError(f"tar submission in container failed: {result['output'].strip()}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cp = subprocess.run(
        [DOCKER_EXECUTABLE, "cp", f"{container.container_id}:{container_tar}", str(dest)],
        capture_output=True,
        text=True,
        timeout=DOCKER_CP_TIMEOUT,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"docker cp submission failed: {cp.stderr.strip()}")


def pack_submission(workspace: Path, dest: Path) -> None:
    """Create submission.tar.gz from a host workspace directory."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tar:
        for path in sorted(workspace.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(workspace).as_posix())


def pull_image(image: str) -> None:
    log.info("Pulling %s", image)
    result = subprocess.run(
        [DOCKER_EXECUTABLE, "pull", image],
        capture_output=True,
        text=True,
        timeout=DOCKER_RUN_TIMEOUT,
    )
    if result.returncode != 0:
        raise RuntimeError(f"docker pull failed for {image}: {result.stderr.strip()}")
