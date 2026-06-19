# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import platform
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from jinja2 import Template
from tqdm import tqdm

from programbench.constants import DOCKER_EXECUTABLE, PACKAGE_ROOT, WORKSPACE_DIR
from programbench.infer.bootstrap import ensure_kimi_executable, kimi_pythonpath_env
from programbench.infer.defaults import (
    CONTAINER_KEEPALIVE,
    DOCKER_CPUS,
    DOCKER_MEMORY,
    DOCKER_NETWORK,
    DOCKER_USER,
    IMAGE_TAG,
    MAX_STEPS_PER_TURN,
    WALL_TIME_SECONDS,
)
from programbench.infer.kimi_config import write_kimi_config
from programbench.infer.trajectory import export_trajectory
from programbench.infer.workspace import copy_submission_from_container, pull_image, start_inference_container
from programbench.utils.instance_filters import filter_instances
from programbench.utils.load_data import load_all_instances

log = logging.getLogger(__name__)

KIMI_DATA_DIR = PACKAGE_ROOT / "data" / "kimi"


def _load_template(name: str) -> Template:
    return Template((KIMI_DATA_DIR / name).read_text())


def render_instance_prompt(instance: dict) -> str:
    return _load_template("instance_prompt.md").render(
        system=platform.system(),
        release=platform.release(),
        version=platform.version(),
        machine=platform.machine(),
        instance=instance,
    )


def kimi_python_executable(kimi_executable: str) -> str:
    """Resolve the Python interpreter from kimi-cli's venv console script.

    kimi-cli is installed in its own venv (``.../bin/kimi``); we must run the
    in-process launcher with that same interpreter so ``kimi_cli`` and ``kaos``
    are importable. Falls back to the console script's sibling ``python``.
    """
    bin_dir = Path(kimi_executable).resolve().parent
    for name in ("python", "python3"):
        candidate = bin_dir / name
        if candidate.exists():
            return str(candidate)
    # Last resort: the kimi script itself (works if it accepts -m via shebang env).
    return str(bin_dir / "python")


def build_kimi_cmd(
    *,
    python_executable: str,
    config_path: Path,
    prompt: str,
    max_steps_per_turn: int,
) -> list[str]:
    """Build the argv that runs kimi via the DockerKaos in-process launcher.

    Note: ``--work-dir`` is intentionally omitted. The launcher installs
    :class:`DockerKaos` whose ``getcwd()`` returns the container ``/workspace``,
    which kimi uses as the work directory. Passing ``--work-dir /workspace`` would
    fail Typer's host-side existence check.
    """
    agent_file = KIMI_DATA_DIR / "agent.yaml"
    return [
        python_executable,
        "-m",
        "programbench.infer.kimi_runner",
        "--print",
        "--yolo",
        "--agent-file",
        str(agent_file),
        "--config-file",
        str(config_path),
        "--max-steps-per-turn",
        str(max_steps_per_turn),
        "--prompt",
        prompt,
    ]


def run_kimi_cli(
    *,
    share_dir: Path,
    config_path: Path,
    prompt: str,
    container_id: str,
    max_steps_per_turn: int,
    wall_time_seconds: int,
    kimi_executable: str,
    submit_marker: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run kimi-cli on the host; file tools and shell go into the container.

    File tools resolve through :class:`DockerKaos` (``docker exec``/stdin), and
    ``DockerShell`` runs bash via ``docker exec``. Session/trajectory files are
    written to the host ``share_dir`` (``KIMI_SHARE_DIR``), isolated per instance.
    """
    env = {
        **os.environ,
        **kimi_pythonpath_env(),
        "PROGRAMBENCH_CONTAINER_ID": container_id,
        "PROGRAMBENCH_DOCKER_EXECUTABLE": DOCKER_EXECUTABLE,
        "KIMI_SHARE_DIR": str(share_dir),
    }
    if submit_marker is not None:
        env["PROGRAMBENCH_SUBMIT_MARKER"] = str(submit_marker)
    cmd = build_kimi_cmd(
        python_executable=kimi_python_executable(kimi_executable),
        config_path=config_path,
        prompt=prompt,
        max_steps_per_turn=max_steps_per_turn,
    )
    log.info("Running: %s", " ".join(shlex.quote(part) for part in cmd))
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=wall_time_seconds,
        env=env,
    )


def process_instance(
    instance: dict,
    *,
    output_dir: Path,
    image_tag: str,
    docker_cpus: int,
    docker_memory: str,
    docker_user: str | None,
    container_keepalive: str,
    network: str,
    provider_base_url: str,
    model_id: str,
    model_key: str,
    api_key: str,
    max_context_size: int,
    capabilities: list[str],
    reasoning_key: str,
    max_steps_per_turn: int,
    wall_time_seconds: int,
    kimi_executable: str,
    pull: bool,
) -> dict:
    iid = instance["instance_id"]
    instance_dir = output_dir / iid
    instance_dir.mkdir(parents=True, exist_ok=True)
    # Per-instance kimi share dir (sessions, wire logs, metadata). Isolated here
    # because every instance shares the same container work_dir path (/workspace),
    # so a shared host share dir would collide across instances.
    share_dir = instance_dir / ".kimi"
    submission_path = instance_dir / "submission.tar.gz"
    log_path = instance_dir / f"{iid}.kimi.log"
    config_path = instance_dir / "kimi.config.toml"
    submit_marker = instance_dir / ".submitted"

    image = f"{instance['image_name']}:{image_tag}"
    if pull:
        pull_image(image)

    container = start_inference_container(
        image=image,
        docker_cpus=docker_cpus,
        network=network,
        docker_memory=docker_memory,
        docker_user=docker_user,
        container_keepalive=container_keepalive,
    )
    write_kimi_config(
        config_path,
        provider_name="programbench-local",
        base_url=provider_base_url,
        api_key=api_key,
        model_id=model_id,
        model_key=model_key,
        max_context_size=max_context_size,
        capabilities=capabilities,
        reasoning_key=reasoning_key,
    )

    prompt = render_instance_prompt(instance)
    info: dict = {"instance_id": iid, "image": image, "container_id": container.container_id}
    kimi_stdout = ""
    kimi_stderr = ""
    try:
        result = run_kimi_cli(
            share_dir=share_dir,
            config_path=config_path,
            prompt=prompt,
            container_id=container.container_id,
            max_steps_per_turn=max_steps_per_turn,
            wall_time_seconds=wall_time_seconds,
            kimi_executable=kimi_executable,
            submit_marker=submit_marker,
        )
        kimi_stdout = result.stdout
        kimi_stderr = result.stderr
        log_path.write_text(
            "\n".join(
                [
                    f"returncode={result.returncode}",
                    "=== stdout ===",
                    result.stdout,
                    "=== stderr ===",
                    result.stderr,
                ]
            )
        )
        info["returncode"] = result.returncode
        if result.returncode != 0:
            info["exit_status"] = "kimi_error"
            info["error"] = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
    except subprocess.TimeoutExpired as exc:
        info["exit_status"] = "timeout"
        info["error"] = f"kimi-cli exceeded wall time ({wall_time_seconds}s)"
        kimi_stdout = (exc.stdout or b"").decode(errors="replace")
        kimi_stderr = (exc.stderr or b"").decode(errors="replace")
        log_path.write_text(kimi_stdout + kimi_stderr)
    finally:
        try:
            copy_submission_from_container(container, submission_path)
            info["submission"] = str(submission_path)
        except Exception as exc:
            log.error("Failed to copy submission for %s: %s", iid, exc)
            info["submission_copy_error"] = str(exc)
        container.cleanup()

    traj_summary = export_trajectory(
        workspace=Path(WORKSPACE_DIR),
        instance_dir=instance_dir,
        instance_id=iid,
        max_steps_limit=max_steps_per_turn,
        stdout=kimi_stdout,
        stderr=kimi_stderr,
        kimi_share_dir=share_dir,
        # DockerKaos.name; kept as a literal because DockerKaos imports `kaos`,
        # which is only available in kimi-cli's venv, not ProgramBench's.
        kaos_name="docker",
    )
    info["trajectory"] = traj_summary
    info["submitted"] = submit_marker.exists()
    if traj_summary.get("max_steps_reached") or traj_summary.get("max_steps_reached_reported"):
        info["exit_status"] = info.get("exit_status") or "max_steps_reached"
    return info


def run_kimi_batch(
    *,
    output: Path,
    filter_spec: str = "",
    slice_spec: str = "",
    shuffle: bool = False,
    redo_existing: bool = False,
    workers: int = 1,
    image_tag: str = IMAGE_TAG,
    docker_cpus: int = DOCKER_CPUS,
    docker_memory: str = DOCKER_MEMORY,
    docker_user: str | None = DOCKER_USER,
    container_keepalive: str = CONTAINER_KEEPALIVE,
    network: str = DOCKER_NETWORK,
    provider_base_url: str = "http://127.0.0.1:8000/v1",
    model_id: str = "Qwen/Qwen3.6-27B",
    model_key: str = "qwen3.6-27b",
    api_key: str = "dummy",
    max_context_size: int = 262144,
    capabilities: list[str] | None = None,
    reasoning_key: str = "reasoning",
    max_steps_per_turn: int = MAX_STEPS_PER_TURN,
    wall_time_seconds: int = WALL_TIME_SECONDS,
    kimi_executable: str = "kimi",
    bootstrap_kimi: bool = True,
    pull: bool = True,
) -> list[dict]:
    kimi_executable = ensure_kimi_executable(kimi_executable, bootstrap=bootstrap_kimi)

    output.mkdir(parents=True, exist_ok=True)
    instances = load_all_instances(include_tests=False)
    instances = filter_instances(instances, filter_spec=filter_spec, slice_spec=slice_spec, shuffle=shuffle)

    if not redo_existing:
        existing = {i["instance_id"] for i in instances if (output / i["instance_id"] / "submission.tar.gz").exists()}
        if existing:
            log.info("Skipping %d existing instances", len(existing))
            instances = [i for i in instances if i["instance_id"] not in existing]

    if not instances:
        log.info("No instances to run")
        return []

    caps = capabilities if capabilities is not None else ["thinking"]
    results: list[dict] = []
    common = dict(
        output_dir=output,
        image_tag=image_tag,
        docker_cpus=docker_cpus,
        docker_memory=docker_memory,
        docker_user=docker_user,
        container_keepalive=container_keepalive,
        network=network,
        provider_base_url=provider_base_url,
        model_id=model_id,
        model_key=model_key,
        api_key=api_key,
        max_context_size=max_context_size,
        capabilities=caps,
        reasoning_key=reasoning_key,
        max_steps_per_turn=max_steps_per_turn,
        wall_time_seconds=wall_time_seconds,
        kimi_executable=kimi_executable,
        pull=pull,
    )

    if workers == 1:
        for instance in tqdm(instances, desc="kimi-cli infer"):
            results.append(process_instance(instance, **common))
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_instance, instance, **common): instance["instance_id"] for instance in instances}
        for future in tqdm(as_completed(futures), total=len(futures), desc="kimi-cli infer"):
            iid = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                log.error("Error processing %s: %s", iid, exc, exc_info=True)
                results.append({"instance_id": iid, "exit_status": type(exc).__name__, "error": str(exc)})
    return results
