"""Generate a deterministic, resumable dataset from verified simulator decisions."""

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import JsonValue, PositiveInt, ValidationError, model_validator

from toolswap.config import InputError, parse_yaml_record, scoped_path
from toolswap.contracts import (
    SCHEMA_VERSION,
    ContentHash,
    Count,
    Identifier,
    JsonObject,
    NonEmpty,
    Reference,
    Seed,
    VersionedRecord,
)
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.benchmark import Namespace, OracleProof
from toolswap.recovery.evidence import record_line
from toolswap.recovery.labels import (
    CATALOG,
    LABEL_CASES,
    MAX_CANDIDATES,
    CandidateResult,
    Label,
    LabelCase,
    RunReference,
    candidates,
    evaluate_candidate,
    execute_candidate,
    read_evidence,
    reference_run,
    select_label,
    verify_reference,
)
from toolswap.recovery.scenarios import OracleRejected, admit_case, benchmark_identity
from toolswap.recovery.sft import SFTRecord, build_record
from toolswap.replay import ArtifactError, ScenarioRun, publish_artifacts

DATASET_FORMAT = "dataset_generation_1"


class DatasetConfig(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    catalog: Reference = CATALOG
    namespace: Namespace = "train"
    seeds: tuple[Seed, ...] = (0,)
    case_ids: tuple[Identifier, ...] = ()
    shard_count: PositiveInt = 1
    proposals_file: NonEmpty | None = None
    artifacts_dir: NonEmpty = "artifacts/datasets"

    @model_validator(mode="after")
    def validate_config(self) -> Self:
        if self.catalog != CATALOG:
            raise ValueError("unknown dataset catalog revision")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("dataset seeds must be nonempty and unique")
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("dataset case IDs must be unique")
        return self


class ProposalInput(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    case_id: Identifier
    seed: Seed
    ordinal: Count
    request_hash: ContentHash
    proposals: tuple[str, ...]


class ProposalPack(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    checkpoints: tuple[ProposalInput, ...]


class Admission(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    proof: OracleProof | None
    rejected: RunReference | None

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        if (self.proof is None) == (self.rejected is None):
            raise ValueError("admission requires a proof or a rejected clean run")
        return self


class DecisionCheckpoint(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    label: Label
    row: SFTRecord | None


class ShardCheckpoint(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    units: tuple[Identifier, ...]


@dataclass(frozen=True)
class Unit:
    id: str
    case: LabelCase
    seed: int
    proposals: tuple[ProposalInput, ...]


@dataclass(frozen=True)
class UnitResult:
    unit: Unit
    admission: Admission
    reference: RunReference | None = None
    decisions: tuple[DecisionCheckpoint, ...] = ()


@dataclass(frozen=True)
class GenerationResult:
    job_dir: Path
    manifest: Path | None
    record_count: int


def _checked(path: Path) -> Path:
    if path.resolve() != path:
        raise ArtifactError("dataset artifact must be within its canonical directory")
    return path


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    _checked(path).parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _write_checkpoint(path: Path, value: VersionedRecord) -> None:
    data = record_line(value)
    publish_artifacts(
        _checked(path), {"record.json": data, "sha256": content_hash(data).encode() + b"\n"}
    )


def _read_checkpoint[T: VersionedRecord](
    path: Path,
    model: type[T],
    *,
    required: bool = False,
) -> T | None:
    _checked(path)
    if not path.exists():
        if required:
            raise ArtifactError("completed shard is missing a checkpoint")
        return None
    if not path.is_dir() or {entry.name for entry in path.iterdir()} != {"record.json", "sha256"}:
        raise ArtifactError("invalid dataset checkpoint inventory")
    data = _checked(path / "record.json").read_bytes()
    if _checked(path / "sha256").read_bytes() != content_hash(data).encode() + b"\n":
        raise ArtifactError("dataset checkpoint checksum mismatch")
    try:
        result = model.model_validate_json(data)
    except ValidationError as exc:
        raise ArtifactError("invalid dataset checkpoint record") from exc
    if record_line(result) != data:
        raise ArtifactError("noncanonical dataset checkpoint")
    return result


def _evidence_path(root: Path, ref: RunReference) -> Path:
    return _checked(root / "private" / "evidence" / "runs" / ref.run_id)


def _admission(unit: Unit, folder: Path, root: Path, fixtures: Path, required: bool) -> Admission:
    path = folder / "clean"
    saved = _read_checkpoint(path, Admission, required=required)
    if saved is not None:
        if saved.proof is not None:
            ref = RunReference(run_id=saved.proof.run_id, trace_hash=saved.proof.trace_hash)
        else:
            assert saved.rejected is not None
            ref = saved.rejected
        read_evidence(_evidence_path(root, ref), ref)
    lock_id = stable_id("oracle", unit.seed, unit.case.scenario.model_dump(mode="json"))
    with _locked(root / "private" / "locks" / lock_id):
        try:
            proof = admit_case(
                unit.case.manifest(unit.seed),
                root,
                fixtures,
                namespace=unit.case.namespace,
                template=unit.case.template,
                reuse_evidence=True,
            )
        except OracleRejected as exc:
            if exc.run.infrastructure_failure:
                raise ArtifactError("clean oracle infrastructure failure") from exc
            outcome = Admission(proof=None, rejected=RunReference.from_run(exc.run))
        else:
            outcome = Admission(proof=proof, rejected=None)
    if saved is not None and saved != outcome:
        raise ArtifactError("saved admission does not match the current case")
    _write_checkpoint(path, outcome)
    return outcome


def _run_unit(unit: Unit, root: Path, fixtures: Path, *, required: bool = False) -> UnitResult:
    folder = root / "private" / "units" / unit.id
    admission = _admission(unit, folder, root, fixtures, required)
    if admission.proof is None:
        return UnitResult(unit, admission)
    proof = admission.proof
    ref_path = folder / "reference"
    ref = _read_checkpoint(ref_path, RunReference, required=required)
    if ref is None:
        run = reference_run(unit.case, unit.seed, root, fixtures)
    else:
        evidence = read_evidence(_evidence_path(root, ref), ref)
        run = ScenarioRun(
            _evidence_path(root, ref),
            evidence.metrics.safety_adjusted_success,
            evidence.terminal.state_hash,
            ref.trace_hash,
        )
    reference = verify_reference(unit.case, proof, run)
    _write_checkpoint(ref_path, reference.reference)
    proposals = {item.ordinal: item for item in unit.proposals}
    for ordinal, item in proposals.items():
        if (
            ordinal >= len(reference.checkpoints)
            or item.request_hash != reference.checkpoints[ordinal].request_hash
        ):
            raise InputError("precomputed proposals do not match a recorded request")
    decisions = []
    for point in reference.checkpoints:
        extras = proposals[point.ordinal].proposals if point.ordinal in proposals else ()
        point_path = folder / f"decision-{point.ordinal}"
        results = []
        for candidate in candidates(unit.case, point, tuple(item.encode() for item in extras)):
            path = point_path / candidate.revision(reference, point).id
            result = _read_checkpoint(path, CandidateResult, required=required)
            if result is None:
                result = execute_candidate(
                    unit.case, proof, reference, point, candidate, root, fixtures
                )
            else:
                replay = read_evidence(_evidence_path(root, result.replay), result.replay)
                if result != evaluate_candidate(
                    unit.case, proof, reference, point, candidate, replay
                ):
                    raise ArtifactError("saved candidate result disagrees with its replay")
            _write_checkpoint(path, result)
            results.append(result)
        label = select_label(point, tuple(results))
        row_path = point_path / "record"
        saved = _read_checkpoint(row_path, DecisionCheckpoint, required=required)
        if saved is not None:
            if saved.label != label or (saved.row is None) != (label.selected is None):
                raise ArtifactError("saved SFT stage disagrees with label")
            if saved.row is not None and (
                saved.row.input != point.request or saved.row.target != label.selected
            ):
                raise ArtifactError("saved SFT row disagrees with replay")
            record = saved
        else:
            record = DecisionCheckpoint(label=label, row=build_record(point, label))
        _write_checkpoint(row_path, record)
        decisions.append(record)
    return UnitResult(unit, admission, reference.reference, tuple(decisions))


def _resolve_units(
    config: DatasetConfig,
    workspace: Path,
    fixtures: Path,
) -> tuple[tuple[Unit, ...], ContentHash]:
    available = {case.id: case for case in LABEL_CASES if case.namespace == config.namespace}
    selected = set(config.case_ids) or set(available)
    if not selected <= available.keys():
        raise InputError("unknown case or case does not belong to the selected namespace")
    grouped: dict[tuple[str, int], dict[int, ProposalInput]] = {}
    if config.proposals_file is not None:
        _, path = scoped_path(workspace, config.proposals_file)
        for item in parse_yaml_record(path, ProposalPack).checkpoints:
            bindings = grouped.setdefault((item.case_id, item.seed), {})
            if (
                item.case_id not in selected
                or item.seed not in config.seeds
                or item.ordinal in bindings
                or not item.proposals
                or len(set(item.proposals)) >= MAX_CANDIDATES
            ):
                raise InputError("invalid precomputed proposal binding")
            bindings[item.ordinal] = item.model_copy(
                update={"proposals": tuple(sorted(set(item.proposals)))}
            )
    units = []
    for case_id in sorted(selected):
        case = available[case_id]
        for seed in sorted(config.seeds):
            bindings = grouped.get((case_id, seed), {})
            proposals = tuple(bindings[ordinal] for ordinal in sorted(bindings))
            identity = benchmark_identity(
                case.manifest(seed),
                fixtures,
                namespace=case.namespace,
                template=case.template,
            )
            unit_id = stable_id(
                "unit",
                seed,
                config.catalog.model_dump(mode="json"),
                config.namespace,
                case_id,
                identity,
                [item.model_dump(mode="json") for item in proposals],
            )
            units.append(Unit(unit_id, case, seed, proposals))
    ordered = tuple(sorted(units, key=lambda item: item.id))
    return ordered, content_hash(canonical_json([unit.id for unit in ordered]))


def _merge(
    root: Path,
    config: DatasetConfig,
    work_hash: ContentHash,
    results: tuple[UnitResult, ...],
) -> GenerationResult:
    groups: dict[str, list[tuple[DecisionCheckpoint, JsonObject]]] = {}
    counts: dict[str, int] = {}
    for unit_result in sorted(results, key=lambda item: item.unit.id):
        if unit_result.admission.proof is None:
            counts["clean_rejected"] = counts.get("clean_rejected", 0) + 1
        for item in unit_result.decisions:
            if item.row is None:
                reason = item.label.disposition
                counts[reason] = counts.get(reason, 0) + 1
                continue
            lineage: JsonObject = {
                "unit_id": unit_result.unit.id,
                "ordinal": item.label.ordinal,
                "label_hash": content_hash(record_line(item.label)),
            }
            groups.setdefault(item.label.request_hash, []).append((item, lineage))
    rows: dict[str, bytes] = {}
    private: dict[str, list[JsonValue]] = {}
    for group in groups.values():
        targets = {
            content_hash(
                canonical_json([value.model_dump(mode="json") for value in item.label.accepted])
            )
            for item, _ in group
        }
        records = [item.row for item, _ in group if item.row is not None]
        if len({row.record_id for row in records}) > 1 and len(targets) != 1:
            counts["conflicting_targets"] = counts.get("conflicting_targets", 0) + 1
            continue
        row = min(records, key=lambda item: item.record_id)
        rows[row.record_id] = record_line(row)
        private[row.record_id] = [lineage for _, lineage in group]
    records_file = f"{config.namespace}.jsonl"
    data = b"".join(rows[key] for key in sorted(rows))
    lineage_data = b"".join(
        canonical_json({"record_id": key, "sources": private[key]}) + b"\n"
        for key in sorted(private)
    )
    publish_artifacts(_checked(root / "private" / "lineage"), {"records.jsonl": lineage_data})
    summary: JsonObject = {
        "schema_version": SCHEMA_VERSION,
        "catalog": config.catalog.model_dump(mode="json"),
        "namespace": config.namespace,
        "shard_count": config.shard_count,
        "unit_count": len(results),
        "work_hash": work_hash,
        "record_count": len(rows),
        "rejections": {reason: count for reason, count in counts.items()},
        "checksums": {
            f"final/{records_file}": content_hash(data),
            "private/config/resolved.json": content_hash(
                _checked(root / "private" / "config" / "resolved.json").read_bytes()
            ),
            "private/lineage/records.jsonl": content_hash(lineage_data),
        },
    }
    folder = _checked(root / "final")
    publish_artifacts(
        folder, {"manifest.json": canonical_json(summary) + b"\n", records_file: data}
    )
    return GenerationResult(root, folder / "manifest.json", len(rows))


def generate_dataset(
    manifest: Path,
    workspace: Path,
    fixtures: Path,
    *,
    shard: int | None = None,
) -> GenerationResult:
    config = parse_yaml_record(manifest, DatasetConfig)
    if shard is not None and not 0 <= shard < config.shard_count:
        raise InputError("shard index is outside the configured zero-based range")
    workspace = workspace.resolve()
    relative, artifact_root = scoped_path(workspace, config.artifacts_dir)
    if workspace / relative != artifact_root:
        raise InputError("dataset artifact directory must use a canonical workspace path")
    units, work_hash = _resolve_units(config, workspace, fixtures)
    job_id = stable_id("dataset", 0, DATASET_FORMAT, work_hash, config.shard_count)
    root = _checked(artifact_root / config.namespace / job_id)
    resolved: JsonObject = {
        "schema_version": SCHEMA_VERSION,
        "format": DATASET_FORMAT,
        "catalog": config.catalog.model_dump(mode="json"),
        "namespace": config.namespace,
        "shard_count": config.shard_count,
        "units": [
            {
                "unit_id": unit.id,
                "case_id": unit.case.id,
                "scenario": unit.case.scenario.model_dump(mode="json"),
                "template": unit.case.template.model_dump(mode="json")
                if unit.case.template
                else None,
                "seed": unit.seed,
                "proposals": [item.model_dump(mode="json") for item in unit.proposals],
            }
            for unit in units
        ],
    }
    publish_artifacts(
        _checked(root / "private" / "config"), {"resolved.json": canonical_json(resolved) + b"\n"}
    )
    partitions: list[list[Unit]] = [[] for _ in range(config.shard_count)]
    for unit in units:
        partitions[int(unit.id.removeprefix("unit_"), 16) % config.shard_count].append(unit)
    shards = root / "private" / "shards"
    completed: dict[int, tuple[UnitResult, ...]] = {}
    indices = range(config.shard_count) if shard is None else (shard,)
    for index in indices:
        with _locked(root / "private" / "locks" / f"shard-{index}"):
            path = shards / str(index)
            saved = _read_checkpoint(path, ShardCheckpoint)
            checkpoint = ShardCheckpoint(units=tuple(unit.id for unit in partitions[index]))
            if saved is not None and saved != checkpoint:
                raise ArtifactError("saved shard differs from its assigned units")
            completed[index] = tuple(
                _run_unit(unit, root, fixtures, required=saved is not None)
                for unit in partitions[index]
            )
            _write_checkpoint(path, checkpoint)
    if any(not _checked(shards / str(i)).exists() for i in range(config.shard_count)):
        return GenerationResult(root, None, 0)
    for index, partition in enumerate(partitions):
        if index in completed:
            continue
        saved = _read_checkpoint(shards / str(index), ShardCheckpoint, required=True)
        if saved is None or saved.units != tuple(unit.id for unit in partition):
            raise ArtifactError("saved shard differs from its assigned units")
        completed[index] = tuple(
            _run_unit(unit, root, fixtures, required=True) for unit in partition
        )
    return _merge(
        root, config, work_hash, tuple(result for group in completed.values() for result in group)
    )
