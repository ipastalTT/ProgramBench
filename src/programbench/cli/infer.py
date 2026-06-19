# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import time
from pathlib import Path

import typer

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

app = typer.Typer(
    name="infer",
    help="Run agents on ProgramBench instances to produce submissions.",
    no_args_is_help=True,
    add_completion=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)

kimi_app = typer.Typer(
    name="kimi",
    help="Run kimi-cli on ProgramBench cleanroom instances.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(kimi_app)


@kimi_app.callback(invoke_without_command=True)
def kimi_infer(
    output: str = typer.Option(
        "",
        "-o",
        "--output",
        help="Output directory (default: ./programbench_kimi_<timestamp> in cwd)",
    ),
    workers: int = typer.Option(1, "-w", "--workers", help="Parallel instances"),
    filter_spec: str = typer.Option("", "--filter", help="Filter instance IDs by regex"),
    slice_spec: str = typer.Option("", "--slice", help="Slice specification (e.g. '0:5')"),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle instances"),
    redo_existing: bool = typer.Option(False, "--redo-existing", help="Re-run instances with existing submissions"),
    image_tag: str = typer.Option(IMAGE_TAG, "--image-tag", help="Docker image tag"),
    docker_cpus: int = typer.Option(DOCKER_CPUS, "--docker-cpus", help="CPUs per container (mini-swe-agent baseline: 20)"),
    docker_memory: str = typer.Option(DOCKER_MEMORY, "--docker-memory", help="Memory limit per container (baseline: 60g)"),
    docker_user: str = typer.Option(
        DOCKER_USER,
        "--docker-user",
        help="User inside the container (baseline: agent). Pass empty string to run as root.",
    ),
    container_keepalive: str = typer.Option(
        CONTAINER_KEEPALIVE,
        "--container-keepalive",
        help="How long the inference container stays alive (baseline: 7h)",
    ),
    network: str = typer.Option(
        DOCKER_NETWORK,
        "--network",
        help="Docker network for inference containers",
    ),
    provider_base_url: str = typer.Option(
        "http://127.0.0.1:8000/v1",
        "--provider-base-url",
        help="OpenAI-compatible API base URL for kimi-cli on the host",
    ),
    model_id: str = typer.Option("Qwen/Qwen3.6-27B", "--model-id", help="Model id sent to the API"),
    model_key: str = typer.Option("qwen3.6-27b", "--model-key", help="Key in kimi config.toml [models.*]"),
    api_key: str = typer.Option("dummy", "--api-key", help="API key for the provider"),
    max_context_size: int = typer.Option(262144, "--max-context-size", help="Model context size"),
    capabilities: str = typer.Option("thinking", "--capabilities", help="Comma-separated kimi model capabilities"),
    reasoning_key: str = typer.Option(
        "reasoning",
        "--reasoning-key",
        help="Reasoning field name for openai_legacy providers (Qwen3.6 uses 'reasoning')",
    ),
    max_steps_per_turn: int = typer.Option(
        MAX_STEPS_PER_TURN,
        "--max-steps-per-turn",
        help="kimi-cli agent step limit (mini-swe-agent baseline: 1000)",
    ),
    wall_time_seconds: int = typer.Option(
        WALL_TIME_SECONDS,
        "--wall-time-seconds",
        help="Per-instance kimi-cli timeout (mini-swe-agent baseline: 21600)",
    ),
    kimi_executable: str = typer.Option("kimi", "--kimi-executable", help="kimi-cli executable"),
    bootstrap_kimi: bool = typer.Option(
        True,
        "--bootstrap-kimi/--no-bootstrap-kimi",
        help="Install kimi-cli via `uv tool install` when not found on PATH",
    ),
    pull: bool = typer.Option(True, "--pull/--no-pull", help="Pull docker images before running"),
) -> None:
    """Run kimi-cli on ProgramBench instances.

    Output layout matches ``programbench eval`` expectations::

        <output>/<instance_id>/submission.tar.gz
        <output>/<instance_id>/<instance_id>.kimi.log

    \b
    Examples:
        programbench infer kimi --slice 0:1 --filter 'chmln__sd.*'
        programbench infer kimi -o runs/qwen -w 2
        programbench eval runs/qwen
    """
    from programbench.infer.kimi_batch import run_kimi_batch

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    output_path = Path(output) if output else Path(f"programbench_kimi_{int(time.time())}")
    caps = [c.strip() for c in capabilities.split(",") if c.strip()]
    docker_user_value = docker_user if docker_user else None
    results = run_kimi_batch(
        output=output_path,
        filter_spec=filter_spec,
        slice_spec=slice_spec,
        shuffle=shuffle,
        redo_existing=redo_existing,
        workers=workers,
        image_tag=image_tag,
        docker_cpus=docker_cpus,
        docker_memory=docker_memory,
        docker_user=docker_user_value,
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
        bootstrap_kimi=bootstrap_kimi,
        pull=pull,
    )
    failed = [r for r in results if r.get("exit_status") or r.get("returncode", 0) not in (0, None)]
    typer.echo(f"Finished {len(results)} instance(s); output: {output_path.resolve()}")
    if failed:
        typer.echo(f"{len(failed)} instance(s) reported errors (submissions may still exist).")
