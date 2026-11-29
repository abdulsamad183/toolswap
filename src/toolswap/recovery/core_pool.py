"""Tokenize complete, replay-verified core variants and publish the candidate pool."""

from collections import defaultdict
from typing import TYPE_CHECKING, Literal

from toolswap.contracts import (
    SCHEMA_VERSION,
    ContentHash,
    Count,
    Identifier,
    JsonObject,
    Reference,
    Seed,
    VersionedRecord,
)
from toolswap.determinism import canonical_json, content_hash
from toolswap.recovery.evidence import record_line
from toolswap.recovery.smoke_cases import CORE_CATALOG, CORE_GROUPS, CORE_ROOT_SEED, CORE_SHARDS
from toolswap.recovery.smoke_gate import (
    SmokeTokenizer,
    TokenCounts,
    TokenizerIdentity,
    TokenSummary,
)
from toolswap.replay import ArtifactError

if TYPE_CHECKING:
    from toolswap.recovery.dataset import DecisionCheckpoint, UnitResult


class PoolRecord(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    record_id: Identifier
    tokens: TokenCounts


class PoolVariant(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    unit_id: Identifier
    case_id: Identifier
    ordinal: Count
    records: tuple[PoolRecord, ...]


class CoreDiscard(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    unit_id: Identifier
    case_id: Identifier
    reason: Identifier


class CorePoolManifest(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    catalog: Reference = CORE_CATALOG
    namespace: Literal["train"] = "train"
    root_seed: Seed = CORE_ROOT_SEED
    shard_count: Count = CORE_SHARDS
    work_hash: ContentHash
    unit_count: Count
    record_count: Count
    variants: tuple[PoolVariant, ...]
    rejections: tuple[CoreDiscard, ...]
    tokenizer: TokenizerIdentity
    token_counts: TokenSummary
    checksums: dict[str, ContentHash]


def summarize_tokens(counts: tuple[TokenCounts, ...]) -> TokenSummary:
    totals = sorted(count.total for count in counts)
    return TokenSummary(
        checked_records=len(totals),
        min_total=totals[0] if totals else 0,
        p95_total=totals[(95 * len(totals) + 99) // 100 - 1] if totals else 0,
        max_total=totals[-1] if totals else 0,
        max_prompt=max((count.prompt for count in counts), default=0),
        max_completion=max((count.completion for count in counts), default=0),
    )


def _measure_variant(result: "UnitResult", tokenizer: SmokeTokenizer) -> PoolVariant | CoreDiscard:
    unit = result.unit
    ordinal = unit.variant_ordinal
    actions = next(
        (group.smoke.actions for group in CORE_GROUPS if group.smoke.case.id == unit.case.id),
        None,
    )
    if ordinal is None or actions is None:
        raise ArtifactError("core evidence is outside the pinned training catalog")
    reason: str | None = None
    records = []
    if result.admission.proof is None:
        reason = "clean_rejected"
    elif len(result.decisions) != len(actions):
        reason = "incomplete_variant"
    else:
        for point, action in zip(result.decisions, actions, strict=True):
            if point.row is None:
                reason = point.label.disposition
                break
            if point.row.target.action != action:
                reason = "unexpected_target_action"
                break
            tokens = tokenizer.measure(point.row)
            if isinstance(tokens, str):
                reason = tokens
                break
            records.append(PoolRecord(record_id=point.row.record_id, tokens=tokens))
    if reason is not None:
        return CoreDiscard(unit_id=unit.id, case_id=unit.case.id, reason=reason)
    return PoolVariant(
        unit_id=unit.id, case_id=unit.case.id, ordinal=ordinal, records=tuple(records)
    )


def core_pool_artifacts(
    results: tuple["UnitResult", ...],
    work_hash: str,
    resolved_hash: str,
    tokenizer: SmokeTokenizer,
) -> tuple[CorePoolManifest, dict[str, bytes]]:
    def store_link(unit_id: str, point: "DecisionCheckpoint") -> None:
        assert point.row is not None
        record_id = point.row.record_id
        encoded = record_line(point.row)
        if rows.setdefault(record_id, encoded) != encoded:
            raise ArtifactError("core record ID matches different row bytes")
        lineage[record_id].append(
            {
                "unit_id": unit_id,
                "ordinal": point.label.ordinal,
                "label_hash": content_hash(record_line(point.label)),
            }
        )

    rows: dict[str, bytes] = {}
    lineage: dict[str, list[JsonObject]] = defaultdict(list)
    variants = []
    rejections = []
    for result in sorted(results, key=lambda item: item.unit.id):
        measured = _measure_variant(result, tokenizer)
        if isinstance(measured, CoreDiscard):
            rejections.append(measured)
            continue
        variants.append(measured)
        for point in result.decisions:
            store_link(measured.unit_id, point)
    train = b"".join(rows[k] for k in sorted(rows))
    links = b"".join(
        canonical_json({"record_id": k, "sources": [*lineage[k]]}) + b"\n" for k in sorted(rows)
    )
    files = {"final/train.jsonl": train, "private/lineage/records.jsonl": links}
    manifest = CorePoolManifest(
        work_hash=work_hash,
        unit_count=len(results),
        record_count=len(rows),
        variants=tuple(
            sorted(variants, key=lambda item: (item.case_id, item.ordinal, item.unit_id))
        ),
        rejections=tuple(rejections),
        tokenizer=tokenizer.identity,
        token_counts=summarize_tokens(
            tuple(record.tokens for variant in variants for record in variant.records)
        ),
        checksums={k: content_hash(data) for k, data in files.items()}
        | {"private/config/resolved.json": resolved_hash},
    )
    files["final/manifest.json"] = record_line(manifest)
    return manifest, files
