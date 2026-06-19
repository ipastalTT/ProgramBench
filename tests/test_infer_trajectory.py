# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
from pathlib import Path

from programbench.infer.trajectory import (
    MAX_STEPS_RE,
    export_trajectory,
    find_session_dir,
    summarize_kimi_output,
    summarize_wire,
    work_dir_sessions_hash,
)


def test_work_dir_sessions_hash_stable():
    assert work_dir_sessions_hash(Path("/tmp/ws")) == work_dir_sessions_hash(Path("/tmp/ws"))


def test_find_session_dir_uses_share_dir(tmp_path: Path):
    """With kimi_share_dir, sessions live at <share>/sessions/<hash>/<id>."""
    workspace = Path("/workspace")
    share_dir = tmp_path / ".kimi"
    session_id = "11111111-1111-1111-1111-111111111111"
    session_dir = share_dir / "sessions" / work_dir_sessions_hash(workspace) / session_id
    session_dir.mkdir(parents=True)
    (session_dir / "wire.jsonl").write_text("{}\n")

    found = find_session_dir(
        workspace,
        stderr=f"To resume this session: kimi -r {session_id}",
        kimi_share_dir=share_dir,
    )
    assert found == session_dir


def test_find_session_dir_docker_kaos_prefix(tmp_path: Path):
    """DockerKaos sessions live under a ``docker_<hash>`` folder."""
    workspace = Path("/workspace")
    share_dir = tmp_path / ".kimi"
    session_id = "22222222-2222-2222-2222-222222222222"
    session_dir = (
        share_dir / "sessions" / f"docker_{work_dir_sessions_hash(workspace)}" / session_id
    )
    session_dir.mkdir(parents=True)
    (session_dir / "wire.jsonl").write_text("{}\n")

    found = find_session_dir(
        workspace,
        stderr=f"kimi -r {session_id}",
        kimi_share_dir=share_dir,
        kaos_name="docker",
    )
    assert found == session_dir


def test_summarize_kimi_output_detects_max_steps():
    out = summarize_kimi_output("Max number of steps reached: 1000\n", "To resume this session: kimi -r abc")
    assert out["max_steps_reached_reported"] is True
    assert out["max_steps_reported"] == 1000


def test_summarize_wire_counts_steps(tmp_path: Path):
    wire = tmp_path / "wire.jsonl"
    wire.write_text(
        "\n".join(
            [
                '{"type":"metadata","protocol_version":"1.10"}',
                json.dumps({"message": {"type": "StepBegin", "payload": {"n": 1}}}),
                json.dumps({"message": {"type": "ToolCall", "payload": {}}}),
                json.dumps({"message": {"type": "StepBegin", "payload": {"n": 2}}}),
                json.dumps({"message": {"type": "TurnEnd", "payload": {}}}),
            ]
        )
    )
    summary = summarize_wire(wire, max_steps_limit=1000)
    assert summary["n_steps"] == 2
    assert summary["n_tool_calls"] == 1
    assert summary["max_steps_reached"] is False


def test_summarize_wire_max_steps_reached(tmp_path: Path):
    wire = tmp_path / "wire.jsonl"
    wire.write_text(
        json.dumps({"message": {"type": "StepBegin", "payload": {"n": 5}}}) + "\n",
    )
    summary = summarize_wire(wire, max_steps_limit=5)
    assert summary["max_steps_reached"] is True


def test_max_steps_regex():
    assert MAX_STEPS_RE.search("Max number of steps reached: 42").group(1) == "42"
