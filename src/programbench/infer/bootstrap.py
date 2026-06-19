# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import shutil
import subprocess
from pathlib import Path

from programbench.constants import PACKAGE_ROOT

log = logging.getLogger(__name__)

KIMI_CLI_PACKAGE = "kimi-cli"


def programbench_src_path() -> Path:
    """Directory that must be on PYTHONPATH so kimi can import programbench.infer.docker_shell."""
    return PACKAGE_ROOT.parent


def kimi_pythonpath_env() -> dict[str, str]:
    src = str(programbench_src_path())
    existing = os.environ.get("PYTHONPATH", "")
    merged = src if not existing else f"{src}{os.pathsep}{existing}"
    return {"PYTHONPATH": merged}


def ensure_kimi_executable(explicit: str, *, bootstrap: bool) -> str:
    """Resolve the kimi CLI binary, optionally installing via ``uv tool install``."""
    if explicit != "kimi":
        path = Path(explicit)
        if path.is_file():
            return str(path.resolve())
        found = shutil.which(explicit)
        if found:
            return found
        raise RuntimeError(f"kimi executable not found: {explicit!r}")

    found = shutil.which("kimi")
    if found:
        return found

    if not bootstrap:
        raise RuntimeError(
            "kimi not found on PATH. Install with `uv tool install kimi-cli` "
            "or pass --kimi-executable /path/to/kimi"
        )

    if shutil.which("uv") is None:
        raise RuntimeError(
            "kimi not found on PATH and uv is not available to bootstrap it. "
            "Install kimi-cli (`uv tool install kimi-cli`) or pass --kimi-executable."
        )

    log.info("Bootstrapping %s via `uv tool install`", KIMI_CLI_PACKAGE)
    subprocess.run(["uv", "tool", "install", KIMI_CLI_PACKAGE], check=True)
    found = shutil.which("kimi")
    if found is None:
        tool_bin = Path.home() / ".local" / "bin" / "kimi"
        if tool_bin.is_file():
            return str(tool_bin)
        raise RuntimeError("uv tool install kimi-cli completed but kimi is still not on PATH")
    return found
