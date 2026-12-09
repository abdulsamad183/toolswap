"""Resumable, manifest-bound fits for checkpoint selection and core training."""

import math
import platform
from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Literal

from toolswap.contracts import SCHEMA_VERSION, ContentHash, JsonObject, VersionedRecord
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.baseline_runtime import runtime_versions, verify_model_files
from toolswap.recovery.baselines import _read, _require
from toolswap.recovery.evidence import record_line
from toolswap.recovery.size_runtime import (
    FIT_OPTIONS,
    MEMORY_LIMIT,
    MLX_LM_VERSION,
    completion_loss,
)
from toolswap.recovery.smoke_training import (
    INTERVAL,
    SEED,
    STATE_FILES,
    Checkpoint,
    CheckpointRef,
    EncodedRow,
    _save_checkpoint,
    padded_width,
    sequence_hash,
)
from toolswap.replay import ArtifactError


class FitRecipe(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    learning_rate: Literal["0.0001", "0.00005"]
    epochs: Literal[1, 2]

    @property
    def options(self) -> JsonObject:
        return FIT_OPTIONS | {"learning_rate": float(self.learning_rate)}


@dataclass(frozen=True)
class FitJob:
    root: Path
    model: Path
    model_files: dict[str, ContentHash]
    export_hash: ContentHash
    rows: tuple[EncodedRow, ...]
    recipe: FitRecipe

    @cached_property
    def steps(self) -> tuple[int, ...]:
        size = len(self.rows)
        return tuple(
            sorted(
                set(range(INTERVAL, size * self.recipe.epochs + 1, INTERVAL))
                | {size * epoch for epoch in range(1, self.recipe.epochs + 1)}
            )
        )

    @cached_property
    def identity(self) -> ContentHash:
        return content_hash(
            canonical_json(
                [
                    self.recipe.model_dump(mode="json"),
                    self.recipe.options,
                    self.export_hash,
                    dict(self.model_files),
                    content_hash(_read(Path(__file__).resolve())),
                ]
            )
        )

    def cached(self) -> "FitJob":
        return FitJob(
            self.root / stable_id("fit", SEED, self.identity),
            self.model,
            self.model_files,
            self.export_hash,
            self.rows,
            self.recipe,
        )


def _read_checkpoint(
    path: Path, job: FitJob, step: int, rows: tuple[EncodedRow, ...]
) -> CheckpointRef:
    data = _read(path / "checkpoint.json")
    _require(
        _read(path / "checkpoint.sha256") == content_hash(data).encode() + b"\n",
        "training checkpoint record checksum differs",
    )
    stored = Checkpoint.model_validate_json(data)
    prefix = rows[: stored.step]
    _require(
        record_line(stored) == data
        and stored.job_hash == job.identity
        and stored.export_hash == job.export_hash
        and path.name == f"step-{stored.step:04d}"
        and stored.step == step
        and stored.sequence_hash == sequence_hash(prefix)
        and stored.input_tokens == sum(len(row.tokens) for row in prefix)
        and stored.completion_tokens == sum(row.completion_tokens for row in prefix)
        and 0 < stored.peak_memory_bytes <= MEMORY_LIMIT
        and stored.elapsed_ns > 0
        and stored.loss >= 0
        and stored.runtime.get("mlx-lm") == MLX_LM_VERSION
        and set(stored.files) == set(STATE_FILES),
        "training checkpoint metadata differs from the resolved run",
    )
    _require(
        {entry.name for entry in path.iterdir()}
        == set(STATE_FILES) | {"checkpoint.json", "checkpoint.sha256"},
        "unexpected training checkpoint files",
    )
    for name, digest in stored.files.items():
        _read(path / name, digest)
    return CheckpointRef(path, stored)


def checkpoints(job: FitJob) -> tuple[CheckpointRef, ...]:
    directory = job.root / "checkpoints"
    if not directory.exists() and not directory.is_symlink():
        return ()
    _require(
        directory.resolve() == directory and directory.is_dir(), "invalid checkpoint directory"
    )
    paths = sorted(directory.iterdir())
    steps = job.steps[: len(paths)]
    _require(
        [path.name for path in paths] == [f"step-{step:04d}" for step in steps],
        "missing or unexpected training checkpoint",
    )
    rows = job.rows * job.recipe.epochs
    return tuple(
        _read_checkpoint(path, job, step, rows) for path, step in zip(paths, steps, strict=True)
    )


def fit(job: FitJob, *, through: int | None = None) -> None:
    rows = job.rows * job.recipe.epochs
    target = job.steps[-1] if through is None else through
    _require(target in job.steps, "fit limit must be a durable checkpoint")
    previous = checkpoints(job)
    if previous and previous[-1].record.step >= target:
        return
    runtime = runtime_versions() | {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    _require(runtime["mlx-lm"] == MLX_LM_VERSION, "expected the locked MLX training runtime")
    _require(
        all(checkpoint.record.runtime == runtime for checkpoint in previous),
        "training runtime differs from the saved checkpoints",
    )
    verify_model_files(job.model, job.model_files)
    try:
        mx = import_module("mlx.core")
        mlx_lm = import_module("mlx_lm")
    except ImportError as exc:
        raise ArtifactError(f"could not initialize the local MLX runtime: {exc}") from exc
    nn = import_module("mlx.nn")
    adam = import_module("mlx.optimizers").Adam
    utils = import_module("mlx.utils")
    convert = import_module("mlx_lm.tuner.utils").linear_to_lora_layers

    mx.random.seed(SEED)
    mx.reset_peak_memory()
    start = perf_counter_ns()
    model, _ = mlx_lm.load(str(job.model), trust_remote_code=False)
    _require(model.model_type == "qwen3", "training requires the pinned Qwen3 model")
    model.freeze()
    convert(model, FIT_OPTIONS["num_layers"], FIT_OPTIONS["lora_parameters"])
    model.train()
    optimizer = adam(learning_rate=float(job.recipe.learning_rate))
    cursor, elapsed, peak = 0, 0, 0
    if previous:
        saved = previous[-1]
        model.load_weights(str(saved.path / STATE_FILES[0]), strict=False)
        optimizer.state = utils.tree_unflatten(mx.load(str(saved.path / STATE_FILES[1])))
        rng = mx.load(str(saved.path / STATE_FILES[2]))
        current_rng = {str(index): value for index, value in enumerate(mx.random.state)}
        # Seeded LoRA initialization reconstructs the PRNG state. The locked dropout-free
        # fit does not consume random draws during optimizer updates.
        _require(
            rng.keys() == current_rng.keys()
            and all(mx.array_equal(rng[key], value).item() for key, value in current_rng.items()),
            "checkpoint PRNG state differs from deterministic initialization",
        )
        cursor = saved.record.step
        elapsed, peak = saved.record.elapsed_ns, saved.record.peak_memory_bytes
        _require(int(optimizer.step.item()) == cursor, "optimizer state differs from resume cursor")
        print(f"Resuming at update {cursor + 1}/{len(rows)}", flush=True)
    optimizer.init(model.trainable_parameters())
    width = max(row.completion_tokens for row in rows)

    def loss(model: object, batch: object, lengths: object) -> tuple[object, object]:
        return completion_loss(model, batch, lengths, width)

    loss_and_grad = nn.value_and_grad(model, loss)
    state = [model.state, optimizer.state, mx.random.state]

    def update(batch: object, lengths: object) -> tuple[object, object]:
        (value, count), grads = loss_and_grad(model, batch, lengths)
        optimizer.update(model, grads)
        return value, count

    step_fn = mx.compile(update, inputs=state, outputs=state)
    for step in range(cursor + 1, target + 1):
        row = rows[step - 1]
        padded = [*row.tokens, *([0] * (padded_width(len(row.tokens)) - len(row.tokens)))]
        value, count = step_fn(
            mx.array([padded], mx.int32),
            mx.array([[row.prompt_tokens, len(row.tokens)]]),
        )
        mx.eval(state, value, count)
        loss_value = float(value.item())
        peak = max(peak, int(mx.get_peak_memory()))
        _require(
            math.isfinite(loss_value)
            and loss_value >= 0
            and 0 < peak <= MEMORY_LIMIT
            and count.item() == row.completion_tokens,
            "nonfinite loss, memory ceiling, or completion-mask mismatch",
        )
        if step in job.steps:
            prefix = rows[:step]
            with TemporaryDirectory(prefix=".sft-tensors-", dir=job.root.parent) as scratch:
                folder = Path(scratch)
                for name, values in zip(
                    STATE_FILES,
                    (
                        dict(utils.tree_flatten(model.trainable_parameters())),
                        dict(utils.tree_flatten(optimizer.state)),
                        {str(index): value for index, value in enumerate(mx.random.state)},
                    ),
                    strict=True,
                ):
                    mx.save_safetensors(str(folder / name), dict(sorted(values.items())))
                tensors = {name: (folder / name).read_bytes() for name in STATE_FILES}
            checkpoint = Checkpoint(
                job_hash=job.identity,
                export_hash=job.export_hash,
                step=step,
                sequence_hash=sequence_hash(prefix),
                input_tokens=sum(len(r.tokens) for r in prefix),
                completion_tokens=sum(r.completion_tokens for r in prefix),
                elapsed_ns=elapsed + perf_counter_ns() - start,
                peak_memory_bytes=peak,
                loss=loss_value,
                runtime=runtime,
                files={name: content_hash(data) for name, data in tensors.items()},
            )
            _save_checkpoint(job.root, checkpoint, tensors)
            print(f"Checkpoint {step}/{len(rows)} (loss {loss_value:.6f})", flush=True)
