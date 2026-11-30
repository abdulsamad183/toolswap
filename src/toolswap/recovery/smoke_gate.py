"""Select smoke quotas from verified candidates and check their tokenizer encoding."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal, Protocol, cast

from toolswap.config import InputError
from toolswap.contracts import (
    SCHEMA_VERSION,
    Action,
    ContentHash,
    Count,
    Identifier,
    Reference,
    Seed,
    Version,
    VersionedRecord,
)
from toolswap.determinism import canonical_json, content_hash
from toolswap.recovery.records import FaultPolicyInput
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.smoke_cases import (
    SMOKE_CATALOG,
    SMOKE_GROUPS,
    SMOKE_RECORD_COUNT,
    SmokeFamily,
)
from toolswap.replay import ArtifactError

TOKENIZER_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
TOKENIZER_DIRECTORY = Path("models/feasibility/4b") / TOKENIZER_REVISION
TOKENIZER_FILES = {
    name: f"sha256:{digest}"
    for name, digest in {
        "chat_template.jinja": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
        "tokenizer.json": "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
        "tokenizer_config.json": "ee8f6d44bf2353e6d3686c3adaf70e1ccfe9e6ed6822d0ab2f28cafdd7754792",
    }.items()
}
_RUNTIME = {"transformers": "5.24.1", "tokenizers": "0.23.3", "jinja2": "3.1.6"}
_SYSTEM = "Use the supplied runtime evidence. Return exactly one RecoveryDecision JSON object."
_MAX_TOKENS = 2048


class Tokenizer(Protocol):
    eos_token_id: int | None
    chat_template: str

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        return_dict: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]: ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def decode(
        self, tokens: list[int], *, skip_special_tokens: bool, clean_up_tokenization_spaces: bool
    ) -> str: ...


class TokenizerIdentity(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    repository: Literal["Qwen/Qwen3-4B"] = "Qwen/Qwen3-4B"
    revision: str = TOKENIZER_REVISION
    files: dict[str, ContentHash]
    runtime_versions: dict[str, Version]
    prompt_format: Literal["recovery_sft_nonthinking_v1"] = "recovery_sft_nonthinking_v1"
    system_prompt_hash: ContentHash = content_hash(_SYSTEM.encode())
    sequence_limit: Count = _MAX_TOKENS
    eos_token_id: Count


@dataclass(frozen=True)
class TokenCounts:
    prompt: int
    completion: int

    @property
    def total(self) -> int:
        return self.prompt + self.completion + 1


type TokenRejection = Literal["empty_encoding", "oversized", "target_round_trip"]


def recovery_prompt_tokens(engine: Tokenizer, request: FaultPolicyInput) -> list[int]:
    return engine.apply_chat_template(
        [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": canonical_json(request.model_dump(mode="json")).decode()},
        ],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@dataclass(frozen=True)
class EncodedRecovery:
    tokens: list[int]
    counts: TokenCounts

    def __len__(self) -> int:
        return len(self.tokens)


@dataclass(frozen=True)
class SmokeTokenizer:
    engine: Tokenizer
    identity: TokenizerIdentity

    def measure(self, row: SFTRecord) -> TokenCounts | TokenRejection:
        encoded = self.encode(row)
        return encoded.counts if isinstance(encoded, EncodedRecovery) else encoded

    def encode(self, row: SFTRecord) -> EncodedRecovery | TokenRejection:
        target = canonical_json(row.target.model_dump(mode="json")).decode()
        prompt = recovery_prompt_tokens(self.engine, row.input)
        completion = self.engine.encode(target, add_special_tokens=False)
        if not prompt or not completion:
            return "empty_encoding"
        counts = TokenCounts(len(prompt), len(completion))
        if counts.total > self.identity.sequence_limit:
            return "oversized"
        if (
            self.engine.decode(
                completion, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            != target
        ):
            return "target_round_trip"
        return EncodedRecovery([*prompt, *completion, self.identity.eos_token_id], counts)


def load_smoke_tokenizer(folder: Path) -> SmokeTokenizer:
    try:
        hashes = {name: content_hash((folder / name).read_bytes()) for name in TOKENIZER_FILES}
    except FileNotFoundError as exc:
        raise InputError("provide the prepared Qwen3-4B tokenizer with --tokenizer-dir") from exc
    if hashes != TOKENIZER_FILES:
        raise ArtifactError("smoke tokenizer files differ from the pinned revision")
    try:
        actual_versions = {name: version(name) for name in _RUNTIME}
    except PackageNotFoundError as exc:
        raise InputError("install the locked tokenizer runtime from the MLX extra") from exc
    if actual_versions != _RUNTIME:
        raise InputError("smoke tokenizer requires the locked tokenizer runtime versions")
    try:
        engine = cast(
            Tokenizer,
            import_module("transformers").AutoTokenizer.from_pretrained(
                str(folder.resolve()), local_files_only=True, trust_remote_code=False
            ),
        )
    except (ImportError, OSError, ValueError) as exc:
        raise InputError("could not load the pinned local smoke tokenizer") from exc
    if (
        engine.chat_template != (folder / "chat_template.jinja").read_text()
        or engine.eos_token_id is None
    ):
        raise ArtifactError("local tokenizer does not use the pinned chat template and end token")
    return SmokeTokenizer(
        engine,
        TokenizerIdentity(
            files=hashes, runtime_versions=actual_versions, eos_token_id=engine.eos_token_id
        ),
    )


class SmokeQuota(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    case_id: Identifier
    ordinal: Count
    family: SmokeFamily
    action: Action
    required: Count
    accepted: Count = 0


class TokenSummary(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    checked_records: Count
    min_total: Count
    p95_total: Count
    max_total: Count
    max_prompt: Count
    max_completion: Count


class SmokeManifest(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    catalog: Reference = SMOKE_CATALOG
    namespace: Literal["train"] = "train"
    root_seed: Seed
    shard_count: Count
    unit_count: Count
    work_hash: ContentHash
    candidate_records: Count
    eligible_records: Count
    record_count: Count
    rejections: dict[str, Count]
    quota_counts: tuple[SmokeQuota, ...]
    family_counts: dict[SmokeFamily, Count]
    action_counts: dict[Action, Count]
    tokenizer: TokenizerIdentity
    token_counts: TokenSummary
    checksums: dict[str, ContentHash]


class SmokeShortfall(ValueError):
    """Verified records could not satisfy the declared smoke quotas."""


@dataclass(frozen=True)
class SmokeCandidate:
    row: SFTRecord
    case_id: str
    ordinal: int
    family: SmokeFamily
    variant_ordinal: int


@dataclass(frozen=True)
class SmokeSelection:
    record_ids: frozenset[str]
    candidates: int
    eligible: int
    rejections: dict[str, int]
    quotas: tuple[SmokeQuota, ...]
    families: dict[SmokeFamily, int]
    actions: dict[Action, int]
    tokens: TokenSummary


def select_smoke_rows(
    candidates: Iterable[SmokeCandidate], tokenizer: SmokeTokenizer
) -> SmokeSelection:
    quotas = {
        (group.case.id, ordinal): SmokeQuota(
            case_id=group.case.id,
            ordinal=ordinal,
            family=group.family,
            action=action,
            required=count,
        )
        for group in SMOKE_GROUPS
        for ordinal, (action, count) in enumerate(zip(group.actions, group.quotas, strict=True))
    }
    accepted: Counter[tuple[str, int]] = Counter()
    families: Counter[SmokeFamily] = Counter()
    actions: Counter[Action] = Counter()
    rejected: Counter[str] = Counter()
    selected: dict[str, TokenCounts] = {}
    seen_inputs: set[bytes] = set()
    eligible = 0
    ordered = sorted(
        candidates,
        key=lambda item: (item.case_id, item.ordinal, item.variant_ordinal, item.row.record_id),
    )
    for item in ordered:
        key = (item.case_id, item.ordinal)
        quota = quotas.get(key)
        if quota is None or item.family != quota.family:
            raise ArtifactError("verified smoke evidence does not match its authored quota")
        if item.row.target.action != quota.action:
            rejected["unexpected_target_action"] += 1
            continue
        request = canonical_json(item.row.input.model_dump(mode="json"))
        if request in seen_inputs:
            raise ArtifactError("duplicate policy input reached smoke selection")
        seen_inputs.add(request)
        tokens = tokenizer.measure(item.row)
        if isinstance(tokens, str):
            rejected[tokens] += 1
            continue
        eligible += 1
        if accepted[key] < quota.required:
            selected[item.row.record_id] = tokens
            accepted[key] += 1
            families[quota.family] += 1
            actions[item.row.target.action] += 1
    missing = [
        f"{quota.case_id} decision {quota.ordinal} ({quota.action}): "
        f"{accepted[key]}/{quota.required}"
        for key, quota in quotas.items()
        if accepted[key] < quota.required
    ]
    if missing:
        reasons = ", ".join(f"{name}={count}" for name, count in sorted(rejected.items()))
        raise SmokeShortfall(
            "smoke quota shortfall: "
            + "; ".join(missing)
            + (f". Selection rejections: {reasons}" if reasons else "")
        )
    if (
        len(selected) != SMOKE_RECORD_COUNT
        or set(actions) != set(Action)
        or min(actions.values()) < 12
    ):
        raise ArtifactError("smoke selection does not satisfy total and action coverage")
    totals = sorted(item.total for item in selected.values())
    return SmokeSelection(
        frozenset(selected),
        len(ordered),
        eligible,
        dict(rejected),
        tuple(
            quota.model_copy(update={"accepted": accepted[key]}) for key, quota in quotas.items()
        ),
        dict(families),
        dict(actions),
        TokenSummary(
            checked_records=len(selected),
            min_total=totals[0],
            p95_total=totals[(95 * len(totals) + 99) // 100 - 1],
            max_total=totals[-1],
            max_prompt=max(item.prompt for item in selected.values()),
            max_completion=max(item.completion for item in selected.values()),
        ),
    )
