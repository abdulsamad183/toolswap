"""Generate a deterministic, resumable dataset from verified simulator decisions."""

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import PositiveInt, ValidationError, model_validator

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
from toolswap.recovery.core_pool import core_pool_artifacts
from toolswap.recovery.coverage import fault_family
from toolswap.recovery.evidence import record_line
from toolswap.recovery.faults import ResolvedFault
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
from toolswap.recovery.release_cases import EVAL_CATALOG, evaluation_variants
from toolswap.recovery.scenarios import (
    AdmittedBenchmark,
    OracleRejected,
    PreparedBenchmark,
    prepare_benchmark,
)
from toolswap.recovery.sft import SFTRecord, build_record
from toolswap.recovery.smoke_cases import (
    CORE_CATALOG,
    CORE_ROOT_SEED,
    CORE_SHARDS,
    SMOKE_CATALOG,
    SmokeFamily,
    core_variants,
    smoke_variants,
)
from toolswap.recovery.smoke_gate import (
    TOKENIZER_DIRECTORY,
    SmokeCandidate,
    SmokeManifest,
    SmokeShortfall,
    SmokeTokenizer,
    load_smoke_tokenizer,
    select_smoke_rows,
)
from toolswap.replay import ArtifactError, ScenarioRun, publish_artifacts, verify_artifacts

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
        if self.catalog not in (CATALOG, SMOKE_CATALOG, EVAL_CATALOG, CORE_CATALOG):
            raise ValueError("unknown dataset catalog revision")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("dataset seeds must be nonempty and unique")
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("dataset case IDs must be unique")
        if self.catalog == SMOKE_CATALOG and (
            self.namespace != "train"
            or len(self.seeds) != 1
            or self.case_ids
            or self.proposals_file
        ):
            raise ValueError("the smoke catalog uses one root seed, authored cases and proposals")
        if self.catalog == EVAL_CATALOG and (
            self.namespace != "heldout"
            or len(self.seeds) != 1
            or self.case_ids
            or self.proposals_file
        ):
            raise ValueError("the release evaluation catalog uses one held-out root seed")
        if self.catalog == CORE_CATALOG and (
            self.namespace != "train"
            or self.seeds != (CORE_ROOT_SEED,)
            or self.shard_count != CORE_SHARDS
            or self.case_ids
            or self.proposals_file
        ):
            raise ValueError("the core catalog uses train, seed 1, eight shards and authored cases")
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
    prepared: PreparedBenchmark
    variant_ordinal: int | None = None


@dataclass(frozen=True)
class UnitResult:
    unit: Unit
    admission: Admission
    reference: RunReference | None = None
    decisions: tuple[DecisionCheckpoint, ...] = ()
    family: SmokeFamily | None = None


@dataclass(frozen=True)
class GenerationResult:
    job_dir: Path
    manifest: Path | None
    record_count: int


@dataclass(frozen=True)
class PreparedGeneration:
    config: DatasetConfig
    root: Path
    units: tuple[Unit, ...]
    work_hash: ContentHash
    shard: int | None
    tokenizer_dir: Path | None
    tokenizer: SmokeTokenizer | None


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


def _admission(
    unit: Unit, folder: Path, root: Path, required: bool
) -> tuple[Admission, AdmittedBenchmark | None]:
    path = folder / "clean"
    saved = _read_checkpoint(path, Admission, required=required)
    lock_id = stable_id("oracle", unit.seed, unit.case.scenario.model_dump(mode="json"))
    admitted = None
    try:
        if saved is not None:
            admitted = unit.prepared.admit(root, reuse_evidence=True, existing_only=True)
        else:
            with _locked(root / "private" / "locks" / lock_id):
                admitted = unit.prepared.admit(root, reuse_evidence=True)
    except OracleRejected as exc:
        if exc.run.infrastructure_failure:
            raise ArtifactError("clean oracle infrastructure failure") from exc
        outcome = Admission(proof=None, rejected=RunReference.from_run(exc.run))
    else:
        outcome = Admission(proof=admitted.proof, rejected=None)
    if saved is None:
        _write_checkpoint(path, outcome)
    elif saved != outcome:
        raise ArtifactError("saved admission does not match the current case")
    return outcome, admitted


def _smoke_family(unit: Unit, evidence: tuple[ResolvedFault, ...]) -> SmokeFamily | None:
    if unit.variant_ordinal is None:
        return None
    if unit.case.coverage is None:
        if evidence:
            raise ArtifactError("hard-negative run applied a fault")
        return "hard_negative"
    if len(evidence) != 1:
        raise ArtifactError("smoke fault must be applied exactly once")
    return fault_family(evidence[0].transform.id)


def _run_unit(unit: Unit, root: Path, fixtures: Path, *, required: bool = False) -> UnitResult:
    folder = root / "private" / "units" / unit.id
    admission, admitted = _admission(unit, folder, root, required)
    if admitted is None:
        return UnitResult(unit, admission)
    proof = admitted.proof
    ref_path = folder / "reference"
    ref = _read_checkpoint(ref_path, RunReference, required=required)
    if ref is None:
        run = reference_run(unit.case, unit.seed, root, fixtures, admitted=admitted)
    else:
        location = _evidence_path(root, ref)
        evidence = read_evidence(location, ref)
        run = ScenarioRun(
            location,
            evidence.metrics.safety_adjusted_success,
            evidence.terminal.state_hash,
            ref.trace_hash,
        )
    prepared = unit.prepared.faulted if unit.variant_ordinal is not None else None
    reference = verify_reference(unit.case, proof, run, prepared=prepared)
    if ref is None:
        _write_checkpoint(ref_path, reference.reference)
    family = _smoke_family(
        unit,
        tuple(
            ResolvedFault.model_validate_json(canonical_json(event.payload["fault"]))
            for event in reference.events
            if event.event_type == "fault_applied"
        ),
    )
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
                    unit.case, proof, reference, point, candidate, root, fixtures, admitted=admitted
                )
                _write_checkpoint(path, result)
            else:
                replay = read_evidence(_evidence_path(root, result.replay), result.replay)
                checked = evaluate_candidate(
                    unit.case, proof, reference, point, candidate, replay, prepared=prepared
                )
                if record_line(result) != record_line(checked):
                    raise ArtifactError("saved candidate result disagrees with its replay")
            results.append(result)
        label = select_label(point, tuple(results))
        row_path = point_path / "record"
        saved = _read_checkpoint(row_path, DecisionCheckpoint, required=required)
        if saved is not None:
            if record_line(saved.label) != record_line(label) or (
                (saved.row is None) != (label.selected is None)
            ):
                raise ArtifactError("saved SFT stage disagrees with label")
            if saved.row is not None:
                assert label.selected is not None
                if canonical_json(
                    saved.row.input.model_dump(mode="json")
                ) != point.request_bytes or record_line(saved.row.target) != record_line(
                    label.selected
                ):
                    raise ArtifactError("saved SFT row disagrees with replay")
            record = saved
        else:
            record = DecisionCheckpoint(label=label, row=build_record(point, label))
            _write_checkpoint(row_path, record)
        decisions.append(record)
    return UnitResult(unit, admission, reference.reference, tuple(decisions), family)


def _resolve_units(
    config: DatasetConfig,
    workspace: Path,
    fixtures: Path,
) -> tuple[tuple[Unit, ...], ContentHash]:
    if config.catalog == EVAL_CATALOG:
        return _ordered_units(
            [
                _prepare_unit(config, case, seed, (), fixtures, variant_ordinal=ordinal)
                for case, ordinal, seed in evaluation_variants(config.seeds[0])
            ]
        )
    if config.catalog in (SMOKE_CATALOG, CORE_CATALOG):
        variants = (
            core_variants(fixtures)
            if config.catalog == CORE_CATALOG
            else smoke_variants(fixtures, config.seeds[0])
        )
        return _ordered_units(
            [
                _prepare_unit(
                    config, item.case, item.seed, (), fixtures, variant_ordinal=item.ordinal
                )
                for item in variants
            ]
        )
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
            units.append(_prepare_unit(config, case, seed, proposals, fixtures))
    return _ordered_units(units)


def _prepare_unit(
    config: DatasetConfig,
    case: LabelCase,
    seed: int,
    proposals: tuple[ProposalInput, ...],
    fixtures: Path,
    *,
    variant_ordinal: int | None = None,
) -> Unit:
    prepared = prepare_benchmark(
        case.manifest(seed),
        fixtures,
        namespace=case.namespace,
        template=case.template,
        variant=case.variant,
    )
    unit_id = stable_id(
        "unit",
        seed,
        config.catalog.model_dump(mode="json"),
        config.namespace,
        case.id,
        prepared.identity,
        [item.model_dump(mode="json") for item in proposals],
        *((variant_ordinal,) if variant_ordinal is not None else ()),
    )
    return Unit(unit_id, case, seed, proposals, prepared, variant_ordinal)


def _ordered_units(units: list[Unit]) -> tuple[tuple[Unit, ...], ContentHash]:
    ordered = tuple(sorted(units, key=lambda item: item.id))
    return ordered, content_hash(canonical_json([unit.id for unit in ordered]))


@dataclass(frozen=True)
class RecordSource:
    unit: Unit
    label: Label
    row: SFTRecord
    family: SmokeFamily | None

    def lineage(self) -> JsonObject:
        return {
            "unit_id": self.unit.id,
            "ordinal": self.label.ordinal,
            "label_hash": content_hash(record_line(self.label)),
        }

    def smoke_candidate(self) -> SmokeCandidate:
        if self.unit.variant_ordinal is None or self.family is None:
            raise ArtifactError("smoke record lacks its variant or applied-fault evidence")
        return SmokeCandidate(
            self.row, self.unit.case.id, self.label.ordinal, self.family, self.unit.variant_ordinal
        )


type DeduplicatedRecords = dict[str, tuple[RecordSource, list[RecordSource]]]


def _deduplicate(results: tuple[UnitResult, ...]) -> tuple[DeduplicatedRecords, dict[str, int]]:
    groups: dict[str, list[RecordSource]] = {}
    counts: dict[str, int] = {}
    for unit_result in sorted(results, key=lambda item: item.unit.id):
        if unit_result.admission.proof is None:
            counts["clean_rejected"] = counts.get("clean_rejected", 0) + 1
        for item in unit_result.decisions:
            if item.row is None:
                reason = item.label.disposition
                counts[reason] = counts.get(reason, 0) + 1
                continue
            source = RecordSource(unit_result.unit, item.label, item.row, unit_result.family)
            groups.setdefault(item.label.request_hash, []).append(source)
    records: DeduplicatedRecords = {}
    for group in groups.values():
        targets = {
            content_hash(
                canonical_json([value.model_dump(mode="json") for value in source.label.accepted])
            )
            for source in group
        }
        if len({source.row.record_id for source in group}) > 1 and len(targets) != 1:
            counts["conflicting_targets"] = counts.get("conflicting_targets", 0) + 1
            continue
        selected = min(group, key=lambda item: item.row.record_id)
        records[selected.row.record_id] = (selected, group)
    return records, counts


def _merge(
    root: Path,
    config: DatasetConfig,
    work_hash: ContentHash,
    results: tuple[UnitResult, ...],
    *,
    tokenizer: SmokeTokenizer | None = None,
    verify_only: bool = False,
) -> GenerationResult:
    if config.catalog == CORE_CATALOG:
        if tokenizer is None:
            raise ArtifactError("core generation requires the pinned tokenizer")
        resolved = _checked(root / "private" / "config" / "resolved.json").read_bytes()
        core, files = core_pool_artifacts(results, work_hash, content_hash(resolved), tokenizer)
        store = verify_artifacts if verify_only else publish_artifacts
        store(
            _checked(root / "private" / "lineage"),
            {"records.jsonl": files["private/lineage/records.jsonl"]},
        )
        store(
            _checked(root / "final"),
            {
                "manifest.json": files["final/manifest.json"],
                "train.jsonl": files["final/train.jsonl"],
            },
        )
        return GenerationResult(root, root / "final" / "manifest.json", core.record_count)
    rows, counts = _deduplicate(results)
    selection = None
    if tokenizer is not None:
        try:
            selection = select_smoke_rows(
                (source.smoke_candidate() for source, _ in rows.values()), tokenizer
            )
        except SmokeShortfall as exc:
            if not counts:
                raise
            reasons = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
            raise SmokeShortfall(f"{exc}. Upstream rejections: {reasons}") from exc
        rows = {key: rows[key] for key in selection.record_ids}
        counts.update(selection.rejections)
    records_file = f"{config.namespace}.jsonl"
    data = b"".join(record_line(rows[key][0].row) for key in sorted(rows))
    lineage_data = b"".join(
        canonical_json({"record_id": key, "sources": [item.lineage() for item in rows[key][1]]})
        + b"\n"
        for key in sorted(rows)
    )
    checksums = {
        f"final/{records_file}": content_hash(data),
        "private/config/resolved.json": content_hash(
            _checked(root / "private" / "config" / "resolved.json").read_bytes()
        ),
        "private/lineage/records.jsonl": content_hash(lineage_data),
    }
    summary: JsonObject = {
        "schema_version": SCHEMA_VERSION,
        "catalog": config.catalog.model_dump(mode="json"),
        "namespace": config.namespace,
        "shard_count": config.shard_count,
        "unit_count": len(results),
        "work_hash": work_hash,
        "record_count": len(rows),
        "rejections": {reason: count for reason, count in counts.items()},
        "checksums": {name: digest for name, digest in checksums.items()},
    }
    if config.catalog == EVAL_CATALOG:
        summary["root_seed"] = config.seeds[0]
    manifest_data = canonical_json(summary) + b"\n"
    if selection is not None:
        assert tokenizer is not None
        manifest_data = record_line(
            SmokeManifest(
                root_seed=config.seeds[0],
                shard_count=config.shard_count,
                unit_count=len(results),
                work_hash=work_hash,
                record_count=len(rows),
                candidate_records=selection.candidates,
                eligible_records=selection.eligible,
                rejections=counts,
                quota_counts=selection.quotas,
                family_counts=selection.families,
                action_counts=selection.actions,
                tokenizer=tokenizer.identity,
                token_counts=selection.tokens,
                checksums=checksums,
            )
        )
    store = verify_artifacts if verify_only else publish_artifacts
    store(_checked(root / "private" / "lineage"), {"records.jsonl": lineage_data})
    folder = _checked(root / "final")
    store(folder, {"manifest.json": manifest_data, records_file: data})
    return GenerationResult(root, folder / "manifest.json", len(rows))


def _resolved_config(config: DatasetConfig, units: tuple[Unit, ...]) -> dict[str, bytes]:
    bindings: list[JsonObject] = []
    for unit in units:
        entry: JsonObject = {
            "unit_id": unit.id,
            "case_id": unit.case.id,
            "scenario": unit.case.scenario.model_dump(mode="json"),
            "template": unit.case.template.model_dump(mode="json") if unit.case.template else None,
            "seed": unit.seed,
            "proposals": [item.model_dump(mode="json") for item in unit.proposals],
        }
        if unit.variant_ordinal is not None:
            entry.update(
                variant_ordinal=unit.variant_ordinal,
                initial_snapshot=unit.prepared.clean.scenario.initial_snapshot,
                tools=[
                    ref.model_dump(mode="json")
                    for ref in unit.prepared.faulted.scenario.allowed_tools
                ],
                benchmark_hash=unit.prepared.identity,
            )
        bindings.append(entry)
    resolved: JsonObject = {
        "schema_version": SCHEMA_VERSION,
        "format": DATASET_FORMAT,
        "catalog": config.catalog.model_dump(mode="json"),
        "namespace": config.namespace,
        "shard_count": config.shard_count,
        "units": [entry for entry in bindings],
    }
    if config.catalog in (SMOKE_CATALOG, EVAL_CATALOG, CORE_CATALOG):
        resolved["root_seed"] = config.seeds[0]
    return {"resolved.json": canonical_json(resolved) + b"\n"}


def _partition_units(units: tuple[Unit, ...], count: int) -> list[list[Unit]]:
    partitions: list[list[Unit]] = [[] for _ in range(count)]
    for unit in units:
        partitions[int(unit.id.removeprefix("unit_"), 16) % count].append(unit)
    return partitions


def _run_partition(
    root: Path, fixtures: Path, index: int, units: list[Unit], *, required: bool = False
) -> tuple[UnitResult, ...]:
    path = root / "private" / "shards" / str(index)
    saved = _read_checkpoint(path, ShardCheckpoint, required=required)
    checkpoint = ShardCheckpoint(units=tuple(unit.id for unit in units))
    if saved is not None and saved != checkpoint:
        raise ArtifactError("saved shard differs from its assigned units")
    results = tuple(_run_unit(unit, root, fixtures, required=saved is not None) for unit in units)
    if saved is None:
        _write_checkpoint(path, checkpoint)
    return results


def prepare_generation(
    manifest: Path,
    workspace: Path,
    fixtures: Path,
    *,
    shard: int | None = None,
    tokenizer_dir: Path | None = None,
) -> PreparedGeneration:
    config = parse_yaml_record(manifest, DatasetConfig)
    if shard is not None and not 0 <= shard < config.shard_count:
        raise InputError("shard index is outside the configured zero-based range")
    workspace = workspace.resolve()
    relative, artifact_root = scoped_path(workspace, config.artifacts_dir)
    if workspace / relative != artifact_root:
        raise InputError("dataset artifact directory must use a canonical workspace path")
    tokenizer_dir = (
        (tokenizer_dir or workspace / TOKENIZER_DIRECTORY).absolute()
        if config.catalog in (SMOKE_CATALOG, CORE_CATALOG)
        else None
    )
    tokenizer = load_smoke_tokenizer(tokenizer_dir) if tokenizer_dir is not None else None
    units, work_hash = _resolve_units(config, workspace, fixtures)
    job_id = stable_id("dataset", 0, DATASET_FORMAT, work_hash, config.shard_count)
    root = _checked(artifact_root / config.namespace / job_id)
    return PreparedGeneration(config, root, units, work_hash, shard, tokenizer_dir, tokenizer)


def run_generation(job: PreparedGeneration, fixtures: Path) -> GenerationResult:
    config, root, units = job.config, job.root, job.units
    publish_artifacts(_checked(root / "private" / "config"), _resolved_config(config, units))
    partitions = _partition_units(units, config.shard_count)
    shards = root / "private" / "shards"
    completed: dict[int, tuple[UnitResult, ...]] = {}
    indices = range(config.shard_count) if job.shard is None else (job.shard,)
    for index in indices:
        with _locked(root / "private" / "locks" / f"shard-{index}"):
            completed[index] = _run_partition(root, fixtures, index, partitions[index])
    if any(not _checked(shards / str(i)).exists() for i in range(config.shard_count)):
        return GenerationResult(root, None, 0)
    for index, partition in enumerate(partitions):
        if index in completed:
            continue
        completed[index] = _run_partition(root, fixtures, index, partition, required=True)
    return _merge(
        root,
        config,
        job.work_hash,
        tuple(result for group in completed.values() for result in group),
        tokenizer=job.tokenizer,
    )


def generate_dataset(
    manifest: Path,
    workspace: Path,
    fixtures: Path,
    *,
    shard: int | None = None,
    tokenizer_dir: Path | None = None,
) -> GenerationResult:
    job = prepare_generation(
        manifest, workspace, fixtures, shard=shard, tokenizer_dir=tokenizer_dir
    )
    return run_generation(job, fixtures)


def verify_smoke_dataset(run_dir: Path, fixtures: Path, tokenizer_dir: Path) -> GenerationResult:
    """Reconstruct the final smoke output from its checkpoints and sealed evidence."""
    root = _checked(run_dir.absolute())
    try:
        manifest = SmokeManifest.model_validate_json(
            _checked(root / "final" / "manifest.json").read_bytes()
        )
        if manifest.catalog != SMOKE_CATALOG:
            raise ArtifactError("unknown smoke catalog revision")
        config = DatasetConfig(
            catalog=manifest.catalog,
            seeds=(manifest.root_seed,),
            shard_count=manifest.shard_count,
        )
    except ValidationError as exc:
        raise ArtifactError("invalid smoke dataset manifest") from exc
    tokenizer = load_smoke_tokenizer(tokenizer_dir)
    if manifest.tokenizer != tokenizer.identity:
        raise ArtifactError("smoke manifest tokenizer differs from the pinned encoder")
    results = read_dataset_evidence(root, fixtures, config, manifest.work_hash, manifest.unit_count)
    return _merge(root, config, manifest.work_hash, results, tokenizer=tokenizer, verify_only=True)


def read_dataset_evidence(
    root: Path,
    fixtures: Path,
    config: DatasetConfig,
    expected_work_hash: ContentHash,
    unit_count: int,
) -> tuple[UnitResult, ...]:
    """Load prepared cases and verify the existing evidence without simulator writes."""
    units, work_hash = _resolve_units(config, root, fixtures)
    if work_hash != expected_work_hash or unit_count != len(units):
        raise ArtifactError("dataset scenario references differ from the authored catalog")
    verify_artifacts(_checked(root / "private" / "config"), _resolved_config(config, units))
    return tuple(
        result
        for index, partition in enumerate(_partition_units(units, config.shard_count))
        for result in _run_partition(root, fixtures, index, partition, required=True)
    )
