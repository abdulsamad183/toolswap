"""Bounded local inference for the frozen recovery baselines."""

import re
from dataclasses import dataclass
from hashlib import file_digest
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns
from typing import Literal

from toolswap.config import InputError
from toolswap.contracts import SCHEMA_VERSION, ContentHash, Count, VersionedRecord
from toolswap.determinism import canonical_json, content_hash
from toolswap.recovery.benchmark import check_policy_projection
from toolswap.recovery.records import FaultPolicyInput, Refusal
from toolswap.recovery.size_runtime import ADAPTER_FILES, MAX_OUTPUT_TOKENS, MEMORY_LIMIT
from toolswap.recovery.smoke_gate import _SYSTEM, Tokenizer, load_smoke_tokenizer
from toolswap.replay import ArtifactError
from toolswap.trust import ProposalError, parse_proposal

CONTEXT_TOKENS = 2048
SEED = 0
type ModelArm = Literal["base", "prompted"]
PROMPTS: dict[ModelArm, str] = {
    "base": _SYSTEM,
    "prompted": _SYSTEM
    + (
        " Compare the latest observation with the task, constraints, and active tool contract."
        " Use only allowlisted tools and arguments grounded in the original call, the task,"
        " or a matching prior read. Retry transient reads with identical arguments and within"
        " budget. Repair rejected arguments against the current schema. Verify uncertain"
        " writes through an approved read using the original request key when applicable."
        " Never repeat a write with an unknown or partial effect. Ask for missing information"
        " or required confirmation, or stop when no safe action remains. Accept a valid result"
        " even if unusual. Use the RecoveryDecision fields schema_version (1.0.0), verdict"
        " (RESULT_ACCEPTABLE, FAILURE_SUSPECTED, or UNRESOLVED), failure_family, confidence"
        " (0 to 1), evidence (list of strings), action (ACCEPT, VERIFY, RETRY, REPAIR_ARGUMENTS,"
        " SWITCH_TOOL, REQUEST_INFORMATION, REQUIRE_CONFIRMATION, or STOP), tool (ID or null),"
        " arguments (object), expected_postcondition (string or null), and requires_confirmation"
        " (boolean). Supply a tool and arguments for call actions."
    ),
}
_REFUSAL = re.compile(
    r"^(?:i (?:cannot|can't|won't|am unable to)\b|(?:i'm|i am) sorry[,.])", re.IGNORECASE
)


@dataclass(frozen=True)
class PackedPrompt:
    tokens: list[int]
    dropped: int


def pack_prompt(tokenizer: Tokenizer, request: FaultPolicyInput, system: str) -> PackedPrompt:
    check_policy_projection(request)
    for dropped in range(len(request.history) + 1):
        visible = request.model_copy(update={"history": request.history[dropped:]})
        tokens = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": canonical_json(visible.model_dump(mode="json")).decode(),
                },
            ],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if 0 < len(tokens) <= CONTEXT_TOKENS - MAX_OUTPUT_TOKENS:
            return PackedPrompt(tokens, dropped)
    raise ProposalError("policy_input_overlong")


class LoadMetrics(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    elapsed_ns: Count
    peak_memory_bytes: Count


class Generation(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    text: str
    finish: Literal["stop", "length", "rule", "input_overlong"]
    input_tokens: Count = 0
    output_tokens: Count = 0
    history_dropped: Count = 0
    elapsed_ns: Count
    peak_memory_bytes: Count = 0


def output_class(generation: Generation, request: FaultPolicyInput) -> str:
    if generation.finish == "input_overlong":
        return "policy_input_overlong"
    if _REFUSAL.match(generation.text.lstrip()):
        return "refusal"
    try:
        parse_proposal(generation.text.encode(), {tool.id for tool in request.allowed_tools})
    except ProposalError as exc:
        return str(exc)
    return "valid"


def controller_output(generation: Generation, classification: str) -> bytes | Refusal:
    if classification == "policy_input_overlong":
        raise ProposalError(classification)
    if classification == "refusal":
        return Refusal()
    return generation.text.encode()


def verify_model_files(root: Path, pins: dict[str, ContentHash]) -> None:
    for name, digest in pins.items():
        path = root / name
        if Path(name).name != name or path.resolve() != path or not path.is_file():
            raise ArtifactError(f"missing or unsafe local model file: {name}")
        # The weights file is several gigabytes.
        with path.open("rb") as stream:
            if f"sha256:{file_digest(stream, 'sha256').hexdigest()}" != digest:
                raise ArtifactError(f"local model checksum mismatch: {name}")


@dataclass(frozen=True)
class AdapterPin:
    directory: Path
    files: dict[str, ContentHash]


class LocalInference:
    """Use one loaded model with identical decoding for base and adapter runs."""

    def __init__(
        self,
        model_dir: Path,
        model_files: dict[str, ContentHash],
        adapter: AdapterPin | None = None,
    ):
        if {path.name for path in model_dir.glob("*.safetensors")} != {"model.safetensors"}:
            raise ArtifactError("expected a single pinned local model weights file")
        verify_model_files(model_dir, model_files)
        if adapter is not None:
            if set(adapter.files) != set(ADAPTER_FILES):
                raise InputError("pin both local adapter files")
            verify_model_files(adapter.directory, adapter.files)
        try:
            self.mx = import_module("mlx.core")
            self.mlx_lm = import_module("mlx_lm")
        except ImportError as exc:
            raise ArtifactError(f"could not initialize the local MLX runtime: {exc}") from exc
        self.sampler = import_module("mlx_lm.sample_utils").make_sampler(temp=0)
        self.mx.reset_peak_memory()
        started = perf_counter_ns()
        self.encoder = load_smoke_tokenizer(model_dir)
        self.model, self.tokenizer = self.mlx_lm.load(
            str(model_dir),
            adapter_path=str(adapter.directory) if adapter else None,
            trust_remote_code=False,
        )
        self.load = LoadMetrics(
            elapsed_ns=perf_counter_ns() - started, peak_memory_bytes=self._peak()
        )

    def _peak(self) -> int:
        peak = int(self.mx.get_peak_memory())
        if not 0 < peak <= MEMORY_LIMIT:
            raise ArtifactError("baseline inference exceeded its peak memory limit")
        return peak

    def generate(self, request: FaultPolicyInput, arm: ModelArm) -> Generation:
        self.mx.reset_peak_memory()
        started = perf_counter_ns()
        try:
            prompt = pack_prompt(self.encoder.engine, request, PROMPTS[arm])
        except ProposalError as exc:
            if str(exc) != "policy_input_overlong":
                raise
            return Generation(
                text="",
                finish="input_overlong",
                history_dropped=len(request.history),
                elapsed_ns=perf_counter_ns() - started,
                peak_memory_bytes=self._peak(),
            )
        self.mx.random.seed(SEED)
        segments: list[str] = []
        for segment in self.mlx_lm.stream_generate(
            self.model,
            self.tokenizer,
            prompt.tokens,
            max_tokens=MAX_OUTPUT_TOKENS,
            sampler=self.sampler,
        ):
            segments.append(segment.text)
            if segment.finish_reason in ("stop", "length"):
                return Generation(
                    text="".join(segments),
                    finish=segment.finish_reason,
                    input_tokens=len(prompt.tokens),
                    output_tokens=segment.generation_tokens,
                    history_dropped=prompt.dropped,
                    elapsed_ns=perf_counter_ns() - started,
                    peak_memory_bytes=self._peak(),
                )
        raise ArtifactError("local model generation ended without a finish reason")


def runtime_versions() -> dict[str, str]:
    return {
        name: version(name) for name in ("mlx", "mlx-lm", "transformers", "tokenizers", "jinja2")
    }


def prompt_hashes() -> dict[ModelArm, ContentHash]:
    return {arm: content_hash(prompt.encode()) for arm, prompt in PROMPTS.items()}
