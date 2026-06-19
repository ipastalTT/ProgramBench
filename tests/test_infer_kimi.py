# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for kimi-cli inference support."""

import tarfile
import tomllib
from pathlib import Path

from typer.testing import CliRunner

from programbench.cli.main import app
from programbench.infer.kimi_batch import (
    build_kimi_cmd,
    kimi_python_executable,
    render_instance_prompt,
)
from programbench.infer.kimi_config import render_kimi_config
from programbench.infer.workspace import inference_docker_run_args, pack_submission

runner = CliRunner()


def test_infer_help_lists_kimi():
    result = runner.invoke(app, ["infer", "--help"])
    assert result.exit_code == 0
    assert "kimi" in result.output


def test_infer_kimi_help():
    result = runner.invoke(app, ["infer", "kimi", "--help"])
    assert result.exit_code == 0
    assert "provider-base-url" in result.output
    assert "model-id" in result.output
    assert "llm-host" not in result.output


def test_render_kimi_config_includes_reasoning_key():
    text = render_kimi_config(
        provider_name="local",
        base_url="http://127.0.0.1:8000/v1",
        api_key="dummy",
        model_id="Qwen/Qwen3.6-27B",
        model_key="qwen",
        max_context_size=262144,
        capabilities=["thinking"],
        reasoning_key="reasoning",
    )
    assert 'reasoning_key = "reasoning"' in text
    assert 'model = "Qwen/Qwen3.6-27B"' in text


def test_render_kimi_config_dotted_key_parses_correctly():
    """Dotted model/provider keys must round-trip as single keys, not nested tables."""
    text = render_kimi_config(
        provider_name="programbench-local",
        base_url="http://127.0.0.1:8000/v1",
        api_key="dummy",
        model_id="Qwen/Qwen3.6-27B",
        model_key="qwen3.6-27b",
        max_context_size=262144,
        capabilities=["thinking"],
        reasoning_key="reasoning",
    )
    parsed = tomllib.loads(text)
    assert parsed["default_model"] in parsed["models"]
    assert parsed["models"]["qwen3.6-27b"]["model"] == "Qwen/Qwen3.6-27B"
    assert parsed["providers"]["programbench-local"]["type"] == "openai_legacy"


def test_render_instance_prompt_includes_instance_id():
    prompt = render_instance_prompt(
        {
            "instance_id": "testorg__calculator.abc1234",
            "language": "bash",
        }
    )
    assert "testorg__calculator.abc1234" in prompt
    assert "./executable" in prompt


def test_pack_submission_roundtrip(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "compile.sh").write_text("#!/bin/sh\necho ok\n")
    dest = tmp_path / "submission.tar.gz"
    pack_submission(workspace, dest)
    with tarfile.open(dest, "r:gz") as tar:
        names = tar.getnames()
    assert "compile.sh" in names


def test_inference_docker_run_args_match_baseline():
    args = inference_docker_run_args()
    assert "--memory" in args and "60g" in args
    assert "--memory-swap" in args
    assert "--cap-drop" in args and "SYS_PTRACE" in args
    assert "--user" in args and "agent" in args
    assert "--network" in args and "none" in args
    assert "-v" not in args


def test_build_kimi_cmd_omits_work_dir_and_uses_runner():
    cmd = build_kimi_cmd(
        python_executable="/venv/bin/python",
        config_path=Path("/runs/x/kimi.config.toml"),
        prompt="do the task",
        max_steps_per_turn=42,
    )
    assert cmd[0] == "/venv/bin/python"
    assert cmd[1:3] == ["-m", "programbench.infer.kimi_runner"]
    # work-dir is derived from DockerKaos.getcwd() (=/workspace), never passed.
    assert "--work-dir" not in cmd
    assert "--print" in cmd and "--yolo" in cmd
    assert cmd[cmd.index("--max-steps-per-turn") + 1] == "42"
    assert cmd[cmd.index("--prompt") + 1] == "do the task"
    assert cmd[cmd.index("--config-file") + 1] == "/runs/x/kimi.config.toml"


def test_kimi_python_executable_prefers_sibling_python(tmp_path: Path):
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "kimi").write_text("#!/bin/sh\n")
    (bin_dir / "python").write_text("#!/bin/sh\n")
    assert kimi_python_executable(str(bin_dir / "kimi")) == str(bin_dir / "python")


def test_kimi_python_executable_falls_back_to_python3(tmp_path: Path):
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "kimi").write_text("#!/bin/sh\n")
    (bin_dir / "python3").write_text("#!/bin/sh\n")
    assert kimi_python_executable(str(bin_dir / "kimi")) == str(bin_dir / "python3")
