# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path


def render_kimi_config(
    *,
    provider_name: str,
    base_url: str,
    api_key: str,
    model_id: str,
    model_key: str,
    max_context_size: int,
    capabilities: list[str],
    reasoning_key: str = "reasoning",
) -> str:
    caps = ", ".join(f'"{c}"' for c in capabilities)
    # Quote the table keys: provider/model keys may contain dots (e.g. "qwen3.6-27b"),
    # which TOML would otherwise interpret as nested tables.
    return f"""default_model = "{model_key}"
default_yolo = true

[providers."{provider_name}"]
type = "openai_legacy"
base_url = "{base_url}"
api_key = "{api_key}"
reasoning_key = "{reasoning_key}"

[models."{model_key}"]
provider = "{provider_name}"
model = "{model_id}"
max_context_size = {max_context_size}
capabilities = [{caps}]
"""


def write_kimi_config(path: Path, **kwargs) -> Path:
    path.write_text(render_kimi_config(**kwargs))
    return path
