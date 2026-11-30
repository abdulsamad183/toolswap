"""Run one dataset-size fit or serve its adapter in an isolated MLX process."""

import argparse
import json
import math
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any, Literal, cast

from pydantic import Field

from toolswap.config import InputError
from toolswap.contracts import SCHEMA_VERSION, Count, JsonObject, VersionedRecord
from toolswap.determinism import canonical_json
from toolswap.recovery.dataset_audit import _published_rows
from toolswap.recovery.evidence import record_line
from toolswap.recovery.records import FaultPolicyInput
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.smoke_gate import (
    EncodedRecovery,
    load_smoke_tokenizer,
    recovery_prompt_tokens,
)
from toolswap.replay import ArtifactError

MLX_LM_VERSION = "0.32.2"
MEMORY_LIMIT = 28_000_000_000
MAX_OUTPUT_TOKENS = 256
FIT_OPTIONS: JsonObject = {
    "seed": 0,
    "fine_tune_type": "lora",
    "mask_prompt": True,
    "optimizer": "adam",
    "learning_rate": 0.0001,
    "batch_size": 1,
    "grad_accumulation_steps": 1,
    "max_seq_length": 2048,
    "num_layers": 4,
    "lora_parameters": {
        "rank": 8,
        "scale": 20.0,
        "dropout": 0.0,
        "keys": ["self_attn.q_proj", "self_attn.v_proj"],
    },
}
ADAPTER_FILES = ("adapter_config.json", "adapters.safetensors")


class FitMetrics(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    optimizer_steps: Count
    input_tokens: Count
    completion_tokens: Count
    elapsed_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    peak_memory_bytes: Count
    final_loss: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class EncodedDataset(list[EncodedRecovery]):
    @staticmethod
    def process(row: EncodedRecovery) -> tuple[list[int], int]:
        return row.tokens, row.counts.prompt


class FitProgress:
    def __init__(self) -> None:
        self.step = 0
        self.loss = math.nan
        self.completion_tokens = 0

    def on_train_loss_report(self, metrics: dict[str, float]) -> None:
        self.step = int(metrics["iteration"])
        self.loss = metrics["train_loss"]
        self.completion_tokens = int(metrics["trained_tokens"])
        if not math.isfinite(self.loss) or metrics["peak_memory"] * 1e9 > MEMORY_LIMIT:
            raise ArtifactError("pilot loss or peak memory exceeded its bounds")
        print(
            f"Pilot update {self.step} at {metrics['iterations_per_second']:.2f} updates/s",
            flush=True,
        )


def completion_loss(model: Any, batch: Any, lengths: Any, width: int) -> tuple[Any, Any]:
    mx = import_module("mlx.core")
    nn = import_module("mlx.nn")
    positions = lengths[:, :1] + mx.arange(width)
    safe = mx.minimum(positions, batch.shape[1] - 1)
    hidden = model.model(batch[:, :-1])
    # Only project features that predict completion tokens. Never score batch padding.
    completion = mx.take_along_axis(hidden, (safe - 1)[..., None], axis=1)
    head = model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
    targets = mx.take_along_axis(batch, safe, axis=1)
    mask = positions < lengths[:, 1:]
    losses = nn.losses.cross_entropy(head(completion), targets)
    count = mask.sum()
    return (losses.astype(mx.float32) * mask).sum() / count, count


def _require_runtime() -> None:
    if version("mlx-lm") != MLX_LM_VERSION:
        raise InputError("the size study requires the locked MLX extra")


def train(model_dir: Path, training_file: Path) -> None:
    _require_runtime()
    mx = import_module("mlx.core")
    mlx_lm = import_module("mlx_lm")
    tuner = import_module("mlx_lm.tuner.trainer")
    cache = import_module("mlx_lm.tuner.datasets").CacheDataset
    convert = import_module("mlx_lm.tuner.utils").linear_to_lora_layers
    optim = import_module("mlx.optimizers")
    numpy = import_module("numpy")
    rows = _published_rows(training_file.read_bytes(), SFTRecord, "pilot/training")
    tokenizer = load_smoke_tokenizer(model_dir)
    encoded = EncodedDataset()
    for row in rows.values():
        example = tokenizer.encode(row)
        if isinstance(example, str):
            raise InputError(f"pilot record {row.record_id} failed tokenization: {example}")
        encoded.append(example)
    if not encoded:
        raise InputError("pilot training input is empty")

    numpy.random.seed(FIT_OPTIONS["seed"])
    mx.random.seed(FIT_OPTIONS["seed"])
    mx.reset_peak_memory()
    started = perf_counter()
    model, _ = mlx_lm.load(str(model_dir), trust_remote_code=False)
    if model.model_type != "qwen3":
        raise InputError("the pilot completion loss requires the pinned Qwen3 model")
    model.freeze()
    convert(model, FIT_OPTIONS["num_layers"], FIT_OPTIONS["lora_parameters"])
    progress = FitProgress()
    width = max(example.counts.completion + 1 for example in encoded)

    def loss(model: Any, batch: Any, lengths: Any) -> tuple[Any, Any]:
        return completion_loss(model, batch, lengths, width)

    args = tuner.TrainingArgs(
        batch_size=FIT_OPTIONS["batch_size"],
        iters=len(encoded),
        max_seq_length=FIT_OPTIONS["max_seq_length"],
        grad_accumulation_steps=FIT_OPTIONS["grad_accumulation_steps"],
        steps_per_report=20,
        steps_per_save=len(encoded) + 1,
        adapter_file=Path("adapters.safetensors"),
    )
    tuner.train(
        model=model,
        args=args,
        optimizer=optim.Adam(learning_rate=FIT_OPTIONS["learning_rate"]),
        train_dataset=cache(encoded),
        loss=loss,
        training_callback=progress,
    )
    options = FIT_OPTIONS | {"iters": len(encoded), "model": tokenizer.identity.repository}
    Path("adapter_config.json").write_bytes(canonical_json(options) + b"\n")
    expected_completion = sum(example.counts.completion + 1 for example in encoded)
    if progress.step != len(encoded) or progress.completion_tokens != expected_completion:
        raise ArtifactError("pilot did not complete one epoch with the expected completion mask")
    peak = int(mx.get_peak_memory())
    if not 0 < peak <= MEMORY_LIMIT:
        raise ArtifactError("pilot peak memory exceeded its bounds")
    metrics = FitMetrics(
        optimizer_steps=progress.step,
        input_tokens=sum(len(example) for example in encoded),
        completion_tokens=progress.completion_tokens,
        elapsed_seconds=perf_counter() - started,
        peak_memory_bytes=peak,
        final_loss=progress.loss,
    )
    Path("metrics.json").write_bytes(record_line(metrics))


def serve(model_dir: Path, adapter_dir: Path) -> None:
    _require_runtime()
    mx = import_module("mlx.core")
    mlx_lm = import_module("mlx_lm")
    sampler = import_module("mlx_lm.sample_utils").make_sampler(temp=0)
    encoder = load_smoke_tokenizer(model_dir)
    mx.random.seed(FIT_OPTIONS["seed"])
    mx.reset_peak_memory()
    model, tokenizer = mlx_lm.load(
        str(model_dir), adapter_path=str(adapter_dir), trust_remote_code=False
    )
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        request = FaultPolicyInput.model_validate_json(line)
        tokens = recovery_prompt_tokens(encoder.engine, request)
        budget = min(MAX_OUTPUT_TOKENS, encoder.identity.sequence_limit - len(tokens))
        output = (
            cast(
                str,
                mlx_lm.generate(
                    model,
                    tokenizer,
                    prompt=tokens,
                    max_tokens=budget,
                    sampler=sampler,
                    verbose=False,
                ),
            )
            if tokens and budget > 0
            else ""
        )
        if mx.get_peak_memory() > MEMORY_LIMIT:
            raise ArtifactError("pilot inference exceeded its peak memory limit")
        print(canonical_json({"output": output}).decode(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "serve"))
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    if args.stage == "train":
        train(args.model, args.input)
    else:
        serve(args.model, args.input)


if __name__ == "__main__":
    main()
