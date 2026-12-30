# Reproduce the ToolSwap comparison

Use the tagged source for the published result. The protocol includes a package digest, the dependency lock, prompts, adapter checksums and case identities. Changes to runtime files require a new study directory.

## Replay the published decisions on CPU

From the repository root on macOS or Linux with Python 3.12 and [uv](https://docs.astral.sh/uv/), run the following commands.

```sh
uv sync --locked
uv run --locked python -m toolswap.recovery.heldout replay
uv run --locked python scripts/render_results.py --check
```

Expect `Verified 48 episodes` and `Published tables and case index match`. This path needs no model download, API key or private training folder. It regenerates the simulator traces from the recorded decisions and checks each initial observation, trace hash, guard outcome and score. It also recomputes the deterministic policy. The model text and generation times are recorded measurements.

To regenerate the Markdown tables, run `uv run --locked python scripts/render_results.py`. Each case links to its recorded episode. The summary and tables come from the same evidence.

## Replay the repair follow-up

Use the current main branch for this additional experiment. The v0.1.0 tag contains the original study. From the repository root, run the following command after installing the locked dependencies.

```sh
uv run --locked python scripts/replay_repair.py
```

Expect verification of 48 original episodes, 12 raw repair episodes and 12 episodes with the correction. The command recreates the two experiment directories in temporary storage. It checks the reference manifests, replays the recorded decisions, reapplies the argument correction to each raw generation using the visible tool schema and checks the resulting traces and paired metrics.

[Raw repair](../results/repair-followup-v1/) and [corrected repair](../results/repair-normalized-v1/) use the same case order. For the corrected run, compare corresponding lines in `raw.jsonl`, `episodes.jsonl` and `cases.jsonl`. The field `normalized_indices` lists zero-based decision positions changed before the guard ran. The generation token counts and timings describe the model output before this step.

CPU replay uses no weights. The separate 2,000-step training checkpoint is archived privately. The downloadable 640-step adapter reproduces the original comparison.

## Inspect a full trace

Use a fresh output directory to retain the regenerated traces. For example, to inspect how the rules handle the first changed note contract, run the following.

```sh
uv run --locked python -m toolswap.recovery.heldout replay --save-traces artifacts/review
CASE=artifacts/review/rule/structured_note-1
cat "$CASE/episode.json"
for RUN in "$CASE"/private/evidence/runs/*; do
  uv run --locked toolswap trace verify --run-dir "$RUN"
  cat "$RUN/metrics.json" "$RUN/effects.jsonl"
done
```

The two folders contain the clean execution and the faulted one. Match `replay.run_id` in `episode.json` to the faulted directory. Follow `trace.jsonl` from the rejected update to the guard, dispatch, readback and final state. Substitute `base`, `prompted` or `lora` in the path to inspect another policy.

## Run model inference on Apple Silicon

The repository includes the small adapter in [release/adapter](../release/adapter/). A separate download is available from the [GitHub Release](https://github.com/abdulsamad183/toolswap/releases/tag/v0.1.0). The base model must be prepared separately. The initial preparation downloads the pinned Qwen3-4B snapshot and converts it to 4-bit MLX weights.

```sh
(cd release/adapter && shasum -a 256 -c SHA256SUMS)
uv sync --locked --extra mlx
uv run --locked --extra mlx python scripts/model_spike.py prepare --candidate 4b
```

Leave `HF_HUB_OFFLINE` unset during conversion. Forcing offline mode can write an extra `local_files_only` setting to the tokenizer configuration, which changes its checksum. CPU replay of the published decisions works offline once the dependencies are installed.

Start with two validation cases. These eight runs are separate from the held-out results.

```sh
uv run --locked --extra mlx python -m toolswap.recovery.heldout freeze --development --run-dir artifacts/dev-check
uv run --locked --extra mlx python -m toolswap.recovery.heldout run --development --run-dir artifacts/dev-check
```

To reproduce the full comparison, use the published protocol and a new output folder. Stop if the protocol comparison fails.

```sh
set -e
uv run --locked --extra mlx python -m toolswap.recovery.heldout freeze
cmp results/heldout-v1/protocol.json artifacts/heldout-v1/inputs/protocol.json
uv run --locked --extra mlx python -m toolswap.recovery.heldout run
uv run --locked --extra mlx python -m toolswap.recovery.heldout verify
```

The default output is `artifacts/heldout-v1/`. If interrupted, repeat the run command. It checks completed episodes and executes only missing work. A completed study cannot silently replace a missing episode. Hardware and generation time can vary across installations. Compare case outcomes and trace hashes before comparing timing.

The [model card](../release/adapter/README.md) specifies the adapter and runtime. Reproduction checks stable weights, tokenizer and settings. Local conversion duration and memory vary, so the original preparation file stays with the private training archive.
