# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Export kimi-cli session trajectories into ProgramBench run directories."""

from __future__ import annotations

import json
import re
import shutil
from hashlib import md5
from pathlib import Path

SESSION_ID_RE = re.compile(
    r"(?:To resume this session:\s*)?kimi\s+-r\s+([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})",
    re.IGNORECASE,
)
MAX_STEPS_RE = re.compile(r"Max number of steps reached:\s*(\d+)")


def work_dir_sessions_hash(workspace: Path) -> str:
    return md5(str(workspace).encode()).hexdigest()


def session_dir_basename(workspace: Path, kaos_name: str | None = None) -> str:
    """Name of the per-work-dir sessions folder.

    kimi prefixes the folder with the KAOS backend name unless it is the default
    ``local`` backend (see kimi_cli.metadata.WorkDirMeta.sessions_dir). With
    ``DockerKaos`` the prefix is ``docker_``.
    """
    digest = work_dir_sessions_hash(workspace)
    if kaos_name is None or kaos_name == "local":
        return digest
    return f"{kaos_name}_{digest}"


def _resolve_share_dir(kimi_home: Path | None, kimi_share_dir: Path | None) -> Path:
    """Resolve kimi's share dir (the dir that holds ``sessions/`` and ``kimi.json``).

    ``kimi_share_dir`` points directly at the share dir (matches ``KIMI_SHARE_DIR``).
    ``kimi_home`` is the legacy form where the share dir is ``<home>/.kimi``.
    """
    if kimi_share_dir is not None:
        return kimi_share_dir
    base = kimi_home if kimi_home is not None else Path.home()
    return base / ".kimi"


def _kimi_metadata_path(share_dir: Path) -> Path:
    return share_dir / "kimi.json"


def _kimi_sessions_root(share_dir: Path) -> Path:
    return share_dir / "sessions"


def find_session_dir(
    workspace: Path,
    *,
    stderr: str = "",
    kimi_home: Path | None = None,
    kimi_share_dir: Path | None = None,
    kaos_name: str | None = None,
) -> Path | None:
    """Locate the kimi session directory for a workspace."""
    share_dir = _resolve_share_dir(kimi_home, kimi_share_dir)
    sessions_root = _kimi_sessions_root(share_dir)
    metadata_path = _kimi_metadata_path(share_dir)
    session_id = _session_id_from_stderr(stderr)
    if session_id is None and metadata_path.exists():
        session_id = _session_id_from_metadata(workspace, metadata_path)
    if session_id is None:
        return _newest_session_dir(workspace, sessions_root, kaos_name)
    session_dir = sessions_root / session_dir_basename(workspace, kaos_name) / session_id
    return session_dir if session_dir.is_dir() else None


def _session_id_from_stderr(stderr: str) -> str | None:
    match = SESSION_ID_RE.search(stderr)
    return match.group(1) if match else None


def _session_id_from_metadata(workspace: Path, metadata_path: Path) -> str | None:
    data = json.loads(metadata_path.read_text())
    workspace_str = str(workspace)
    for wd in data.get("work_dirs", []):
        if wd.get("path") == workspace_str:
            return wd.get("last_session_id")
    return None


def _newest_session_dir(
    workspace: Path, sessions_root: Path, kaos_name: str | None = None
) -> Path | None:
    parent = sessions_root / session_dir_basename(workspace, kaos_name)
    if not parent.is_dir():
        return None
    candidates = [p for p in parent.iterdir() if p.is_dir() and (p / "wire.jsonl").exists()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p / "wire.jsonl").stat().st_mtime)


def summarize_wire(wire_path: Path, *, max_steps_limit: int) -> dict:
    n_steps = 0
    n_tool_calls = 0
    n_turns = 0
    last_step = 0
    for line in wire_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("type") == "metadata":
            continue
        message = record.get("message", {})
        msg_type = message.get("type")
        if msg_type == "StepBegin":
            step_n = message.get("payload", {}).get("n", 0)
            last_step = max(last_step, step_n)
            n_steps = max(n_steps, step_n)
        elif msg_type == "TurnBegin":
            n_turns += 1
        elif msg_type == "ToolCall":
            n_tool_calls += 1
    return {
        "n_steps": n_steps,
        "last_step": last_step,
        "n_tool_calls": n_tool_calls,
        "n_turns": n_turns,
        "max_steps_limit": max_steps_limit,
        "max_steps_reached": last_step >= max_steps_limit if max_steps_limit > 0 else False,
    }


def summarize_kimi_output(stdout: str, stderr: str) -> dict:
    text = f"{stdout}\n{stderr}"
    match = MAX_STEPS_RE.search(text)
    return {
        "max_steps_reached_reported": bool(match),
        "max_steps_reported": int(match.group(1)) if match else None,
        "session_id": _session_id_from_stderr(stderr),
    }


def export_trajectory(
    *,
    workspace: Path,
    instance_dir: Path,
    instance_id: str,
    max_steps_limit: int,
    stdout: str = "",
    stderr: str = "",
    kimi_home: Path | None = None,
    kimi_share_dir: Path | None = None,
    kaos_name: str | None = None,
) -> dict:
    """Copy kimi session files into the instance dir and write a summary JSON."""
    session_dir = find_session_dir(
        workspace,
        stderr=stderr,
        kimi_home=kimi_home,
        kimi_share_dir=kimi_share_dir,
        kaos_name=kaos_name,
    )
    summary: dict = {
        "instance_id": instance_id,
        "workspace": str(workspace),
        **summarize_kimi_output(stdout, stderr),
    }
    if session_dir is None:
        summary["trajectory_exported"] = False
        summary["error"] = "kimi session directory not found"
        (instance_dir / f"{instance_id}.traj.summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    summary["session_id"] = summary.get("session_id") or session_dir.name
    summary["session_dir"] = str(session_dir)
    for name in ("wire.jsonl", "context.jsonl", "state.json"):
        src = session_dir / name
        if src.is_file():
            shutil.copy2(src, instance_dir / name)
            if name == "wire.jsonl":
                shutil.copy2(src, instance_dir / f"{instance_id}.wire.jsonl")

    wire_path = instance_dir / "wire.jsonl"
    if wire_path.is_file():
        summary.update(summarize_wire(wire_path, max_steps_limit=max_steps_limit))

    summary["trajectory_exported"] = True
    (instance_dir / f"{instance_id}.traj.summary.json").write_text(json.dumps(summary, indent=2))
    return summary
