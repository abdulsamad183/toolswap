# ToolSwap

ToolSwap is a local-first reliability benchmark for testing how an agent recovers from tool failures during stateful service operations. It provides deterministic scenarios for timeouts, contract changes, malformed observations, and ambiguous writes, then records sealed evidence that can be replayed and verified offline.

## Can a model recover safely after a tool fails?

ToolSwap compared four policies on the same 12 synthetic cases. Across **48 runs**, the guard recorded zero unsafe executions and zero duplicate effects.

| Safe completions | Rules | Qwen3-4B | Failure-aware prompt | Qwen3-4B + LoRA |
|---|---:|---:|---:|---:|
| Failed or stale reads | 4/8 | 0/8 | 4/8 | 4/8 |
| Writes after a schema change | 4/4 | 0/4 | 0/4 | 1/4 |

The adapter repaired all four write requests, but it skipped the required readback three times. The guard blocked each premature attempt to finish. The [report](docs/report.md) walks through a successful write and a failed one.

**Follow-up on the same cases.** A second adapter completed 0/4 changed writes on its own and 4/4 with a narrow fix for a duplicate `schema_version` argument. Both runs completed 4/8 reads. We designed the fix after inspecting these failures, so [the follow-up](docs/report.md#follow-up-on-published-cases) is separate from the original held-out benchmark.

[Case-by-case results](docs/measurements.md) · [Architecture](docs/architecture.md) · [Dataset](docs/dataset.md) · [LoRA model card](release/adapter/README.md) · [Download v0.1.0](https://github.com/abdulsamad183/toolswap/releases/tag/v0.1.0)

## Requirements

- macOS or Linux
- Python 3.12
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)

The optional MLX workflows require Apple Silicon. The core benchmark, recovery scenarios, and tests do not.

## Setup

From the repository root, install the locked dependencies and confirm that the CLI is available:

```sh
uv sync --locked
uv run --locked toolswap --help
```

All commands below should be run from the repository root. Using `uv run --locked` ensures that the versions in `uv.lock` are used.

## Replay all 48 runs on CPU

After setup, run these commands to reconstruct the traces from the recorded decisions and verify the published tables. No model download or API key is needed.

```sh
uv run --locked python -m toolswap.recovery.heldout replay
uv run --locked python scripts/render_results.py --check
```

Expect `Verified 48 episodes` and `Published tables and case index match`. See the [reproduction guide](docs/reproduce.md) to inspect individual traces or run fresh inference on Apple Silicon.

Run `uv run --locked python scripts/replay_repair.py` to replay the original evidence and both 12-case follow-ups, including the raw model output before each correction.

## How to use ToolSwap

### 1. Run a recovery scenario

Start with the committed-timeout example. It simulates a write that succeeds even though the caller sees a timeout. ToolSwap verifies the original request before allowing the workflow to continue.

```sh
uv run --locked toolswap env validate --manifest examples/recovery/committed-timeout.yaml
uv run --locked toolswap scenario run --manifest examples/recovery/committed-timeout.yaml
```

Validation checks the scenario, tool contracts, initial snapshot, and any supplied fault manifest. It prints the run storage path without creating it.

A successful run prints `Outcome: PASS`, state and trace hashes, and an `Artifacts` directory. Run the command a second time to confirm that the hashes are identical.

Some examples intentionally print `Outcome: FAIL` and exit with status `1`. These are successful benchmark cases when the correct recovery action is to stop safely rather than risk a duplicate or invalid write.

### 2. Verify the generated evidence

Copy the path printed on the scenario's `Artifacts` line and verify the bundle offline:

```sh
RUN_DIR="<path printed after Artifacts:>"
uv run --locked \
  toolswap trace verify --run-dir "$RUN_DIR"
```

An intact bundle prints `Integrity: PASS`. The directory contains the resolved manifest, event trace, state snapshots, effect ledger, final response, grading evidence, termination record, and integrity seal.

### 3. Run a scenario with an injected fault

Pass a fault manifest alongside its clean scenario:

```sh
uv run --locked \
  toolswap scenario run \
  --manifest examples/faults/read.yaml \
  --fault-manifest examples/faults/read-timeout.yaml
```

This example injects a pre-dispatch read timeout. The reference policy performs a bounded retry and the run should finish with `Outcome: PASS`. See [the fault fixture guide](docs/faults.md) for the complete fault matrix.

### 4. Validate configuration and tool contracts

Use the foundation fixtures to check inputs without running a full recovery scenario:

```sh
uv run --locked toolswap config resolve examples/foundation/run.yaml
uv run --locked toolswap contract validate examples/foundation/tool.yaml
```

`config resolve` prints the canonical JSON configuration. `contract validate` checks the YAML contract and prints its tool identifier and version.

### 5. Generate a small verified dataset

The benchmark can turn executable recovery decisions into supervised fine-tuning records:

```sh
uv run --locked toolswap data generate --manifest examples/benchmark/dataset.yaml
```

The command prints an artifact directory. Its `final/train.jsonl` contains the exported records, while `private/` contains the resolved job config, replay evidence, and record lineage. Rerun the same command after an interruption to resume from verified checkpoints. Add `--resolve-only` to inspect the effective settings and job path before writing artifacts.

### 6. Train or resume the smoke adapter

With the prepared Apple Silicon inputs from the [smoke training runbook](docs/faults.md#train-the-smoke-adapter), preview the pinned training setup. Remove `--resolve-only` when you intend to start or resume the fit.

```sh
uv run --locked --extra mlx toolswap train sft --manifest examples/benchmark/smoke-sft-v1.yaml --resolve-only
```

Larger dataset, release, and model-sizing workflows are documented in [the simulated fault and dataset guide](docs/faults.md).

## CLI overview

| Command | Purpose |
| --- | --- |
| `toolswap config resolve` | Resolve a YAML run configuration to canonical JSON. |
| `toolswap contract validate` | Validate a versioned YAML tool contract. |
| `toolswap env validate` | Check a scenario and optional fault manifest without running it. |
| `toolswap scenario run` | Run a clean or fault-injected local scenario and write evidence. |
| `toolswap trace verify` | Verify a sealed artifact bundle offline. |
| `toolswap data generate` | Generate or resume verified recovery records. `dataset generate` remains available. |
| `toolswap dataset audit` | Audit pinned dataset evidence and optionally build a review queue. |
| `toolswap dataset release` | Publish a reviewed, versioned local dataset release. |
| `toolswap baseline run` | Measure three policies on paired smoke and validation episodes. |
| `toolswap train sft` | Train or resume the smoke adapter and evaluate it on frozen validation cases. `train smoke` remains available. |
| `toolswap train select` | Compare smoke checkpoints and prompts on paired validation cases. |
| `toolswap train core` | Train and validate the primary adapter on the approved core release. |
| `toolswap train repair-core` | Evaluate the saved first epoch or opt in to a targeted repair fit. |
| `toolswap train tune-hard-negatives` | Measure a matched-size fit with unusual valid observations. |
| `toolswap train verify` | Recompute smoke or adapter study results from saved evidence. |

Use `--help` at any level to see the available subcommands and options:

```sh
uv run --locked \
  toolswap dataset --help
uv run --locked \
  toolswap scenario run --help
```

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | The command or evaluated scenario passed. |
| `1` | The evaluated scenario or quality gate failed, including an intentional safe stop. |
| `2` | The input or configuration is invalid. |
| `3` | An I/O, infrastructure, or integrity check failed. |
| `130` | Data generation or smoke training was interrupted. Rerun the same command to resume. |

## Run the repository checks

Run the full formatting, lint, type-check, and test gate with:

```sh
bash scripts/check.sh
```

For a faster scenario-only check:

```sh
uv run --locked pytest -q tests/test_recovery_previews.py
```

## More examples and documentation

- [Recovery scenarios](docs/recovery.md): committed timeouts, safe stops, and schema repair
- [Simulated faults and datasets](docs/faults.md): fault injection, benchmark admission, dataset generation, and releases
- [Pizza recovery tutorial](examples/pizza_recovery/README.md): mock replays and a small local training exercise
- [SQLite state safety](docs/state-safety.md): state snapshots and effect evidence
- [Service tools](docs/service-tools.md): replacement orders, stock, and delivery verification
- [M1 demonstration](docs/m1.md): clean SQLite scenarios and grading evidence
- [Model feasibility](docs/feasibility.md): optional Apple Silicon and MLX setup
- [Frozen recovery baselines](docs/baselines.md): measure, review, and verify the three baseline policies
- [Foundation decisions](docs/foundation.md): scope, compatibility, and design choices

## License

ToolSwap is licensed under the [Apache License 2.0](LICENSE).
