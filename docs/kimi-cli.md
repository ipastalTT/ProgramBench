# kimi-cli inference

Run [kimi-cli](https://github.com/MoonshotAI/kimi-cli) on ProgramBench cleanroom instances.
Output is compatible with `programbench eval`.

Defaults follow the [mini-swe-agent ProgramBench baseline](https://github.com/SWE-agent/mini-swe-agent/blob/main/src/minisweagent/config/benchmarks/programbench.yaml)
(20 CPUs, 60g RAM, 6h wall time, 7h container keepalive, 1000 steps, `--network none`, `--user agent`).

## Prerequisites

- Linux x86_64 host with Docker
- [uv](https://docs.astral.sh/uv/) (used to bootstrap kimi-cli if missing)
- An OpenAI-compatible LLM API (e.g. local [vLLM](https://github.com/vllm-project/vllm))

ProgramBench task containers use `--network none` (no internet during inference).
kimi-cli runs on the **host**, but every action is sandboxed into the cleanroom container:

- **Shell** → `DockerShell` runs bash via `docker exec`.
- **File tools** (`ReadFile`, `WriteFile`, `StrReplaceFile`, `Glob`) → resolved through
  **`DockerKaos`**, a KAOS backend that performs all filesystem access via `docker exec`.

Because the file tools go through kimi's `KaosPath` abstraction, installing `DockerKaos`
as the current KAOS backend confines reads/writes/globs to the container filesystem —
the agent cannot read host paths. Task files live in the container's `/workspace` (from
the image), which is also kimi's working directory.

`Grep` and `ReadMediaFile` are intentionally **not** enabled: they bypass KAOS (host
`rg` / host temp files) and would escape the container sandbox. Use shell `grep`/`rg`
for search instead.

### Explicit completion (`Submit`)

kimi has no native submit/finish tool — a `--print` turn just ends when the model
stops calling tools (or hits the step/wall-time limits). ProgramBench adds a
**`Submit`** tool (`programbench.infer.submit_tool:Submit`) so the model has a clear
"definition of done": it runs `./compile.sh` in the container, verifies an executable
`./executable` is produced, and only then finishes the turn (and records a
`.submitted` marker, surfaced as `submitted` in the run info). If the build fails,
`Submit` returns the error so the model can fix it and try again. The system prompt
and task prompt instruct the model to call `Submit` when done.

## Run from the fork

```bash
git clone https://github.com/ipastalTT/ProgramBench
cd ProgramBench
uv sync
uv pip install -e .

# Start your LLM server on the host (example: local vLLM)
# vllm serve Qwen/Qwen3.6-27B --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3

# Inference — bootstraps kimi-cli via `uv tool install` if not on PATH
uv run programbench infer kimi \
  --filter 'chmln__sd.*' \
  --slice 0:1 \
  --kimi-executable /path/to/kimi-cli/.venv/bin/kimi \
  -o runs/my-run

# Evaluation (same repo, no extra setup)
uv run programbench eval runs/my-run
uv run programbench info runs/my-run
```

`programbench infer kimi`:

1. Starts a cleanroom container (`/workspace` from the image — `executable`, docs, etc.).
2. Runs kimi-cli on the host via an in-process launcher (`programbench.infer.kimi_runner`)
   that installs `DockerKaos`, so shell **and** file tools operate inside the container.
3. Copies `submission.tar.gz` from the container before stopping it.
4. Exports trajectory files from the per-instance kimi session (`<instance>/.kimi/`).

Use `--kimi-executable /path/to/kimi` if kimi lives outside PATH.

## Where run files go

| What | Location |
|------|----------|
| Default output dir | `./programbench_kimi_<unix_timestamp>/` (current working directory) |
| Custom output dir | Path passed to `-o` / `--output` |
| Per-instance dir | `<output>/<instance_id>/` |
| Submission for eval | `<output>/<instance_id>/submission.tar.gz` |
| Agent log | `<output>/<instance_id>/<instance_id>.kimi.log` |
| Generated kimi config | `<output>/<instance_id>/kimi.config.toml` |
| Live workspace | Inside container only (`/workspace` from image) |
| Kimi sessions | `<output>/<instance_id>/.kimi/sessions/` (on host, `KIMI_SHARE_DIR`) |

Example:

```
runs/my-run/
└── chmln__sd.87d1ba5/
    ├── submission.tar.gz
    ├── chmln__sd.87d1ba5.kimi.log
    ├── chmln__sd.87d1ba5.traj.summary.json
    ├── chmln__sd.87d1ba5.wire.jsonl
    ├── wire.jsonl
    ├── context.jsonl
    ├── state.json
    ├── kimi.config.toml
    └── .kimi/
        └── sessions/...
```

Each instance gets an isolated `KIMI_SHARE_DIR` (`<instance>/.kimi`) because every
container shares the same work-dir path (`/workspace`); a shared host share dir would
collide across instances.

## Trajectory and step limits

kimi-cli records the full agent trace under `<instance>/.kimi/sessions/`
while the run is in progress. After each instance finishes, the infer runner copies key session files
into the instance directory and writes `<instance_id>.traj.summary.json` with:

- `n_steps` — highest `StepBegin` number seen in `wire.jsonl`
- `max_steps_limit` — your `--max-steps-per-turn` value (default 1000)
- `max_steps_reached` — `true` when `n_steps >= max_steps_limit`
- `max_steps_reached_reported` — kimi printed `Max number of steps reached: N`

**While a run is still going**, tail the live wire log:

```bash
tail -f runs/my-run/chmln__sd.87d1ba5/.kimi/sessions/*/*/wire.jsonl
```

Or resume interactively: `kimi -r <session-id>` (printed in kimi stderr when the run ends).

Pass the **output directory** directly to `programbench eval` (not the per-instance subfolder).

## Using in another repo

Copy or submodule this fork, then either:

**Option A — install as dependency**

```bash
uv pip install -e /path/to/your/ProgramBench-fork
uv run programbench infer kimi ...
```

**Option B — run from the fork checkout** (recommended while developing)

```bash
cd /path/to/your/ProgramBench-fork
uv sync && uv pip install -e .
uv run programbench infer kimi -o ../other-repo/runs/exp1
```

The infer runner only needs: Docker, uv, your LLM API, and an editable install of **your** ProgramBench fork.

> **Note:** `testorg__calculator.*` is a local test fixture without a Docker Hub image.
> Use a published instance (e.g. `chmln__sd.*`, `sharkdp__bat.*`) for real runs.

## Common flags

| Flag | Default | Description |
|------|---------|-------------|
| `-o`, `--output` | `./programbench_kimi_<ts>/` | Run output directory |
| `-w`, `--workers` | `1` | Parallel instances |
| `--filter` | | Regex on instance IDs |
| `--slice` | | e.g. `0:5` |
| `--docker-cpus` | `20` | CPUs per container |
| `--docker-memory` | `60g` | RAM limit per container |
| `--docker-user` | `agent` | Container user (`""` for root) |
| `--container-keepalive` | `7h` | Inference container lifetime |
| `--wall-time-seconds` | `21600` | kimi-cli subprocess timeout |
| `--max-steps-per-turn` | `1000` | Agent step limit |
| `--bootstrap-kimi` | on | Auto-install kimi-cli via uv |
| `--provider-base-url` | `http://127.0.0.1:8000/v1` | OpenAI-compatible API |

## vLLM example

```bash
vllm serve Qwen/Qwen3.6-27B \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3

uv run programbench infer kimi --filter 'chmln__sd.*' --slice 0:1 -o runs/qwen
uv run programbench eval runs/qwen
```

## Comparison with mini-swe-agent

| | mini-swe-agent | `programbench infer kimi` |
|--|----------------|---------------------------|
| Entrypoint | `mini-extra programbench` | `programbench infer kimi` |
| Agent | mini-swe-agent loop | kimi-cli on host |
| Sandbox | bash in container, `--network none` | `DockerShell` + `DockerKaos` file tools, `--network none` |
| Output layout | `<out>/<id>/submission.tar.gz` | Same |
| Trajectory | `<id>.traj.json` | `wire.jsonl` + `<id>.traj.summary.json` |

Per-command shell timeout still follows kimi-cli defaults (300s foreground), not mini-swe-agent's 180s.
