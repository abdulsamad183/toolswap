"""Encode smoke rows and execute exact, checkpointed MLX updates."""

import math
import platform
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Literal

from toolswap.config import InputError
from toolswap.contracts import SCHEMA_VERSION, ContentHash, Count, Identifier, VersionedRecord
from toolswap.determinism import canonical_json, content_hash
from toolswap.recovery.baseline_runtime import CONTEXT_TOKENS, runtime_versions, verify_model_files
from toolswap.recovery.baselines import _read, _record, _require
from toolswap.recovery.evidence import record_line
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.size_runtime import (
    FIT_OPTIONS,
    MEMORY_LIMIT,
    MLX_LM_VERSION,
    completion_loss,
)
from toolswap.recovery.smoke_gate import SmokeTokenizer
from toolswap.replay import ArtifactError

RECORDS = 320
INTERVAL = 32
SEED = 0
STATE_FILES = ("adapters.safetensors", "optimizer.safetensors", "random.safetensors")
CHAT_MARKERS = (b"<|im_start|>", b"<|im_end|>", b"<|endoftext|>")


class EncodedRow(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    record_id: Identifier
    prompt_tokens: Count
    target_hash: ContentHash
    tokens: tuple[Count, ...]

    @property
    def completion_tokens(self) -> int:
        return len(self.tokens) - self.prompt_tokens


class ExportReceipt(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    rows_hash: ContentHash
    eos_token: Count


def encode_rows(records: dict[str, SFTRecord], encoder: SmokeTokenizer) -> tuple[EncodedRow, ...]:
    rows = []
    for key, record in records.items():
        public = canonical_json(record.input.model_dump(mode="json"))
        target = canonical_json(record.target.model_dump(mode="json"))
        if any(marker in public or marker in target for marker in CHAT_MARKERS):
            raise InputError(f"chat role marker in smoke row {key}")
        encoded = encoder.encode(record)
        if isinstance(encoded, str):
            raise InputError(f"smoke row {key} failed tokenization: {encoded}")
        rows.append(
            EncodedRow(
                record_id=key,
                prompt_tokens=encoded.counts.prompt,
                target_hash=content_hash(target),
                tokens=tuple(encoded.tokens),
            )
        )
    # Match the sizing pilot's length sort and seeded NumPy permutation.
    ordered = sorted(rows, key=lambda row: len(row.tokens))
    np = import_module("numpy")
    return tuple(ordered[index] for index in np.random.RandomState(SEED).permutation(len(ordered)))


def read_export(root: Path, records: dict[str, SFTRecord] | None = None) -> tuple[EncodedRow, ...]:
    receipt = _record(root / "export.json", ExportReceipt)
    data = _read(root / "encoded.jsonl", receipt.rows_hash)
    rows = tuple(EncodedRow.model_validate_json(line) for line in data.splitlines())
    ids = {row.record_id for row in rows}
    _require(len(rows) == len(ids) == RECORDS, "expected 320 distinct smoke training records")
    _require(data == b"".join(map(record_line, rows)), "encoded export is not canonical")
    for row in rows:
        _require(
            0 < row.prompt_tokens
            and row.completion_tokens >= 2
            and len(row.tokens) <= CONTEXT_TOKENS
            and row.tokens[-1] == receipt.eos_token,
            "invalid completion boundary in smoke export",
        )
    if records is not None:
        _require(ids == records.keys(), "smoke export record roster differs from its release")
        _require(
            all(
                row.target_hash
                == content_hash(
                    canonical_json(records[row.record_id].target.model_dump(mode="json"))
                )
                for row in rows
            ),
            "smoke export target differs from its release",
        )
    return rows


class Checkpoint(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    job_hash: ContentHash
    export_hash: ContentHash
    step: Count
    sequence_hash: ContentHash
    input_tokens: Count
    completion_tokens: Count
    elapsed_ns: Count
    peak_memory_bytes: Count
    loss: float
    runtime: dict[str, str]
    files: dict[str, ContentHash]


@dataclass(frozen=True)
class CheckpointRef:
    path: Path
    record: Checkpoint


def sequence_hash(rows: tuple[EncodedRow, ...]) -> ContentHash:
    return content_hash(canonical_json([row.record_id for row in rows]))


def padded_width(length: int) -> int:
    return min(1 + 32 * ((length + 31) // 32), CONTEXT_TOKENS)


def _read_checkpoint(
    path: Path, job_hash: ContentHash, export_hash: ContentHash, rows: tuple[EncodedRow, ...]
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
        and stored.job_hash == job_hash
        and stored.export_hash == export_hash
        and path.name == f"step-{stored.step:04d}"
        and 0 < stored.step <= len(rows)
        and stored.step % INTERVAL == 0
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


def checkpoints(
    root: Path, job_hash: ContentHash, export_hash: ContentHash, rows: tuple[EncodedRow, ...]
) -> tuple[CheckpointRef, ...]:
    directory = root / "checkpoints"
    if not directory.exists() and not directory.is_symlink():
        return ()
    _require(
        directory.resolve() == directory and directory.is_dir(), "invalid checkpoint directory"
    )
    paths = sorted(directory.iterdir())
    _require(
        [path.name for path in paths]
        == [f"step-{step:04d}" for step in range(INTERVAL, (len(paths) + 1) * INTERVAL, INTERVAL)],
        "missing or unexpected training checkpoint",
    )
    return tuple(_read_checkpoint(path, job_hash, export_hash, rows) for path in paths)


def _save_checkpoint(root: Path, record: Checkpoint, tensors: dict[str, bytes]) -> None:
    data = record_line(record)
    # A killed writer may leave scratch files outside the published checkpoint inventory.
    with TemporaryDirectory(prefix=".sft-stage-", dir=root.parent) as scratch:
        staged = Path(scratch) / "checkpoint"
        staged.mkdir()
        for name, content in tensors.items():
            (staged / name).write_bytes(content)
        (staged / "checkpoint.json").write_bytes(data)
        (staged / "checkpoint.sha256").write_bytes(content_hash(data).encode() + b"\n")
        directory = root / "checkpoints"
        directory.mkdir(exist_ok=True)
        staged.rename(directory / f"step-{record.step:04d}")


def fit(
    root: Path,
    model_dir: Path,
    model_files: dict[str, ContentHash],
    job_hash: ContentHash,
    export_hash: ContentHash,
    rows: tuple[EncodedRow, ...],
) -> None:
    previous = checkpoints(root, job_hash, export_hash, rows)
    if previous and previous[-1].record.step == len(rows):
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
    verify_model_files(model_dir, model_files)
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
    model, _ = mlx_lm.load(str(model_dir), trust_remote_code=False)
    _require(model.model_type == "qwen3", "training requires the pinned Qwen3 model")
    model.freeze()
    convert(model, FIT_OPTIONS["num_layers"], FIT_OPTIONS["lora_parameters"])
    model.train()
    optimizer = adam(learning_rate=FIT_OPTIONS["learning_rate"])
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
    for step in range(cursor + 1, len(rows) + 1):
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
        if step % INTERVAL == 0:
            prefix = rows[:step]
            with TemporaryDirectory(prefix=".sft-tensors-", dir=root.parent) as scratch:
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
                job_hash=job_hash,
                export_hash=export_hash,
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
            _save_checkpoint(root, checkpoint, tensors)
            print(f"Checkpoint {step}/{len(rows)} (loss {loss_value:.6f})", flush=True)
