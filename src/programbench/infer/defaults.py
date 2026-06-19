# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Defaults aligned with mini-swe-agent's ProgramBench baseline config.

See: https://github.com/SWE-agent/mini-swe-agent/blob/main/src/minisweagent/config/benchmarks/programbench.yaml
"""

WALL_TIME_SECONDS = 6 * 60 * 60
CONTAINER_KEEPALIVE = "7h"
MAX_STEPS_PER_TURN = 1000
DOCKER_CPUS = 20
DOCKER_MEMORY = "60g"
DOCKER_USER = "agent"
DOCKER_NETWORK = "none"
IMAGE_TAG = "task_cleanroom_v6"
