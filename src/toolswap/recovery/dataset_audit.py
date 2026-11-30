"""Read-only audit of the generated record and replay evidence."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    PositiveInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

from toolswap.config import InputError, scoped_path
from toolswap.contracts import (
    SCHEMA_VERSION,
    ContentHash,
    Count,
    Identifier,
    NonEmpty,
    Reference,
    Seed,
    VersionedRecord,
)
from toolswap.determinism import canonical_json, content_hash
from toolswap.recovery.benchmark import OracleProof
from toolswap.recovery.core_pool import CorePoolManifest
from toolswap.recovery.dataset import DatasetConfig, UnitResult, read_dataset_evidence
from toolswap.recovery.evidence import record_line
from toolswap.recovery.faults import ResolvedFault
from toolswap.recovery.labels import RunReference
from toolswap.recovery.release_cases import EVAL_CATALOG
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.smoke_cases import SMOKE_CATALOG, SmokeFamily
from toolswap.recovery.smoke_gate import TOKENIZER_FILES, TOKENIZER_REVISION, SmokeManifest
from toolswap.replay import ArtifactError

type SourceKind = Literal["smoke", "evaluation", "core"]
Revision = Annotated[str, StringConstraints(pattern=r"^(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})$")]
_RECORD_ID = re.compile(r"sft_[a-f0-9]{64}")
_MANIFEST = "final/manifest.json"
_LINEAGE = "private/lineage/records.jsonl"
_CONFIG = "private/config/resolved.json"


class SourcePin(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    kind: SourceKind
    run_dir: NonEmpty
    manifest_hash: ContentHash
    generation_revision: Revision


class ReleaseConfig(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    sources: tuple[SourcePin, ...]
    split_version: Literal["1.0.0"] = SCHEMA_VERSION
    review_seed: Seed = 0
    release_dir: NonEmpty = "artifacts/dataset-releases"

    @model_validator(mode="after")
    def validate_sources(self) -> Self:
        kinds = {source.kind for source in self.sources}
        if "smoke" not in kinds or "core" in kinds or len(kinds) != len(self.sources):
            raise ValueError("pin one smoke source and at most one evaluation source")
        if len({source.run_dir for source in self.sources}) != len(self.sources):
            raise ValueError("source jobs must have distinct directories")
        return self


class EvaluationManifest(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    catalog: Reference
    namespace: Literal["heldout"]
    root_seed: Seed
    shard_count: PositiveInt
    unit_count: Count
    work_hash: ContentHash
    record_count: Count
    rejections: dict[Identifier, Count]
    checksums: dict[str, ContentHash]


class Finding(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    code: Identifier
    artifact: NonEmpty
    record_id: Identifier | None = None


class AuditFailure(ValueError):
    """Report a stable finding without exposing artifact content."""

    def __init__(self, code: str, artifact: str, record_id: str | None = None):
        self.finding = Finding(code=code, artifact=artifact, record_id=record_id)
        super().__init__(f"{code} in {artifact}")


class LineageSource(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    unit_id: Identifier
    ordinal: Count
    label_hash: ContentHash


class PublishedLineage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    record_id: Identifier
    sources: tuple[LineageSource, ...]


class ToolBinding(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    tool: Reference
    contract_hash: ContentHash
    side_effect: Literal["none", "reversible", "consequential"]


class VerifiedReplay(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    target_hash: ContentHash
    run: RunReference


class RecordEvidence(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    source: SourceKind
    unit_id: Identifier
    ordinal: Count
    scenario: Reference
    template: Reference | None
    tools: tuple[ToolBinding, ...]
    faults: tuple[ResolvedFault, ...]
    seed: Seed
    oracle: OracleProof
    reference: RunReference
    decision_event: Identifier
    label_hash: ContentHash
    replay: RunReference
    accepted_replays: tuple[VerifiedReplay, ...]


@dataclass(frozen=True)
class AuditedRow:
    row: SFTRecord
    sources: tuple[RecordEvidence, ...]
    family: SmokeFamily
    accepted_hash: str


@dataclass(frozen=True)
class AuditedSource:
    pin: SourcePin
    root: Path
    manifest: SmokeManifest | EvaluationManifest | CorePoolManifest
    rows: tuple[AuditedRow, ...]


def canonical_root(workspace: Path, value: str) -> Path:
    relative, root = scoped_path(workspace, value)
    if relative != value or workspace.resolve() / relative != root:
        raise InputError("artifact roots must use canonical workspace paths")
    return root


def read_artifact(root: Path, relative: str, artifact: str) -> bytes:
    path = root / relative
    try:
        if path.resolve() != path or not path.is_file():
            raise AuditFailure("missing_or_unsafe_artifact", artifact)
        return path.read_bytes()
    except (OSError, RuntimeError) as exc:
        raise AuditFailure("unreadable_artifact", artifact) from exc


def _published_rows[T: BaseModel](data: bytes, model: type[T], artifact: str) -> dict[str, T]:
    rows: dict[str, T] = {}
    for number, line in enumerate(data.splitlines(keepends=True), 1):
        location = f"{artifact}:{number}"
        try:
            row = model.model_validate_json(line)
        except ValidationError as exc:
            match = re.search(rb'"record_id":"(sft_[0-9a-f]{64})"', line)
            raise AuditFailure(
                "invalid_row_schema", location, match[1].decode() if match else None
            ) from exc
        values = row.model_dump(mode="json")
        record_id = values["record_id"]
        if not _RECORD_ID.fullmatch(record_id):
            raise AuditFailure("invalid_record_id", location)
        if canonical_json(values) + b"\n" != line:
            raise AuditFailure("noncanonical_jsonl", location, record_id)
        if record_id in rows:
            raise AuditFailure("duplicate_record_id", location, record_id)
        rows[record_id] = row
    if not rows:
        raise AuditFailure("empty_record_file", artifact)
    return rows


def _check_inventory(root: Path, paths: set[str], kind: SourceKind) -> None:
    directories = {Path(path).parent for path in paths | {_MANIFEST}}
    for folder in sorted(directories):
        try:
            inventory = {item.relative_to(root).as_posix() for item in (root / folder).iterdir()}
        except OSError as exc:
            raise AuditFailure("unreadable_inventory", f"{kind}/{folder}") from exc
        if inventory != {path for path in paths | {_MANIFEST} if Path(path).parent == folder}:
            raise AuditFailure("unexpected_inventory", f"{kind}/{folder}")


def _read_source_manifest(root: Path, pin: SourcePin) -> SmokeManifest | EvaluationManifest:
    artifact = f"{pin.kind}/{_MANIFEST}"
    payload = read_artifact(root, _MANIFEST, artifact)
    if content_hash(payload) != pin.manifest_hash:
        raise AuditFailure("manifest_checksum_mismatch", artifact)
    model = SmokeManifest if pin.kind == "smoke" else EvaluationManifest
    try:
        manifest = model.model_validate_json(payload)
    except ValidationError as exc:
        raise AuditFailure("invalid_manifest_schema", artifact) from exc
    if record_line(manifest) != payload:
        raise AuditFailure("noncanonical_manifest", artifact)
    if isinstance(manifest, SmokeManifest):
        if (
            manifest.catalog != SMOKE_CATALOG
            or manifest.record_count != 360
            or manifest.token_counts.checked_records != 360
            or manifest.tokenizer.files != TOKENIZER_FILES
            or manifest.tokenizer.revision != TOKENIZER_REVISION
        ):
            raise AuditFailure("invalid_smoke_identity", artifact)
    elif manifest.catalog != EVAL_CATALOG:
        raise AuditFailure("invalid_evaluation_identity", artifact)
    return manifest


def _record_evidence(
    row: SFTRecord, link: LineageSource, result: UnitResult, kind: SourceKind
) -> tuple[RecordEvidence, str]:
    unit = result.unit
    if (
        link.ordinal >= len(result.decisions)
        or result.admission.proof is None
        or result.reference is None
        or result.family is None
    ):
        raise AuditFailure("missing_decision", unit.id, row.record_id)
    checkpoint = result.decisions[link.ordinal]
    label = checkpoint.label
    registry = unit.prepared.faulted.registry
    visible_tools = {
        *row.input.allowed_tools,
        row.input.observation.call.tool,
        *(observation.call.tool for observation in row.input.history),
    }
    try:
        for ref in visible_tools:
            registry.contract(ref)
    except InputError as exc:
        raise AuditFailure("unknown_tool_reference", unit.id, row.record_id) from exc
    if (
        checkpoint.row is None
        or record_line(checkpoint.row.input) != record_line(row.input)
        or label.ordinal != link.ordinal
        or content_hash(record_line(label)) != link.label_hash
    ):
        raise AuditFailure("label_lineage_mismatch", unit.id, row.record_id)
    matches = [
        candidate
        for candidate in label.results
        if candidate.outcome == "verified"
        and candidate.decision is not None
        and record_line(candidate.decision) == record_line(row.target)
    ]
    if not matches or all(
        record_line(row.target) != record_line(target) for target in label.accepted
    ):
        raise AuditFailure("non_executable_target", unit.id, row.record_id)
    if record_line(checkpoint.row.target) != record_line(row.target):
        raise AuditFailure("target_selection_mismatch", unit.id, row.record_id)
    refs = set(unit.prepared.clean.scenario.allowed_tools) | set(
        unit.prepared.faulted.scenario.allowed_tools
    )
    tools = tuple(
        ToolBinding(
            tool=ref,
            contract_hash=content_hash(record_line(contract)),
            side_effect=contract.side_effect,
        )
        for ref in sorted(refs, key=lambda ref: (ref.id, ref.version))
        for contract in (registry.contract(ref),)
    )
    replays = tuple(
        VerifiedReplay(
            target_hash=content_hash(record_line(target)),
            run=min(
                (
                    item.replay
                    for item in label.results
                    if item.outcome == "verified" and item.decision == target
                ),
                key=lambda run: run.run_id,
            ),
        )
        for target in label.accepted
    )
    return (
        RecordEvidence(
            source=kind,
            unit_id=unit.id,
            ordinal=label.ordinal,
            scenario=unit.case.scenario,
            template=unit.case.template,
            tools=tools,
            faults=unit.prepared.faulted.plan or (),
            seed=unit.seed,
            oracle=result.admission.proof,
            reference=result.reference,
            decision_event=label.input_event,
            label_hash=link.label_hash,
            replay=min(matches, key=lambda item: item.replay.run_id).replay,
            accepted_replays=replays,
        ),
        content_hash(canonical_json([target.model_dump(mode="json") for target in label.accepted])),
    )


def audit_source(pin: SourcePin, workspace: Path, fixtures: Path) -> AuditedSource:
    root = canonical_root(workspace, pin.run_dir)
    manifest = _read_source_manifest(root, pin)
    rows_file = f"final/{manifest.namespace}.jsonl"
    paths = {rows_file, _CONFIG, _LINEAGE}
    if manifest.checksums.keys() != paths:
        raise AuditFailure("unexpected_checksum_inventory", f"{pin.kind}/{_MANIFEST}")
    _check_inventory(root, paths, pin.kind)
    data = {path: read_artifact(root, path, f"{pin.kind}/{path}") for path in sorted(paths)}
    for path in sorted(paths):
        if content_hash(data[path]) != manifest.checksums[path]:
            raise AuditFailure("artifact_checksum_mismatch", f"{pin.kind}/{path}")
    rows = _published_rows(data[rows_file], SFTRecord, f"{pin.kind}/{rows_file}")
    lineage = _published_rows(data[_LINEAGE], PublishedLineage, f"{pin.kind}/{_LINEAGE}")
    if rows.keys() != lineage.keys() or len(rows) != manifest.record_count:
        raise AuditFailure("record_inventory_mismatch", f"{pin.kind}/{_LINEAGE}")
    config = DatasetConfig(
        catalog=manifest.catalog,
        namespace=manifest.namespace,
        seeds=(manifest.root_seed,),
        shard_count=manifest.shard_count,
    )
    try:
        results = read_dataset_evidence(
            root, fixtures, config, manifest.work_hash, manifest.unit_count
        )
    except InputError as exc:
        raise AuditFailure("unknown_scenario_or_tool", f"{pin.kind}/{_CONFIG}") from exc
    except (ArtifactError, ValidationError, OSError) as exc:
        raise AuditFailure("invalid_sealed_replay", f"{pin.kind}/private/evidence") from exc
    units = {result.unit.id: result for result in results}
    audited = []
    for record_id, row in sorted(rows.items()):
        links = lineage[record_id].sources
        if not links or len({(link.unit_id, link.ordinal) for link in links}) != len(links):
            raise AuditFailure("invalid_lineage", f"{pin.kind}/{_LINEAGE}", record_id)
        evidence = []
        accepted: set[str] = set()
        families: set[SmokeFamily] = set()
        for link in links:
            if (result := units.get(link.unit_id)) is None:
                raise AuditFailure("unknown_scenario_variant", link.unit_id, record_id)
            verified, accepted_hash = _record_evidence(row, link, result, pin.kind)
            assert result.family is not None
            evidence.append(verified)
            accepted.add(accepted_hash)
            families.add(result.family)
        if len(accepted) != 1 or len(families) != 1:
            raise AuditFailure("conflicting_lineage", f"{pin.kind}/{_LINEAGE}", record_id)
        audited.append(AuditedRow(row, tuple(evidence), families.pop(), accepted.pop()))
    return AuditedSource(pin, root, manifest, tuple(audited))
