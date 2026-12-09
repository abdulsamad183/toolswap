"""Evaluate the saved core epoch and run a bounded repair or its matched tuning fit."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from toolswap.config import InputError, parse_yaml_record
from toolswap.contracts import (
    SCHEMA_VERSION,
    ContentHash,
    Identifier,
    NonEmpty,
    Reference,
    VersionedRecord,
)
from toolswap.determinism import content_hash, stable_id
from toolswap.recovery.adapter_study import (
    Evaluation,
    ResumeProof,
    StudyJob,
    StudyReport,
    _compare,
    _controls,
    _export,
    _fit_complete,
    _open,
    _pin_adapter,
    _resume_proof,
    _score,
    _stage,
)
from toolswap.recovery.baseline_runtime import CONTEXT_TOKENS
from toolswap.recovery.baselines import _read, _record, _require
from toolswap.recovery.core_repair_data import repair_examples, substitute, tuning_additions
from toolswap.recovery.dataset import _locked
from toolswap.recovery.dataset_audit import canonical_root
from toolswap.recovery.evidence import record_line
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.smoke_gate import load_smoke_tokenizer
from toolswap.recovery.smoke_training import (
    SEED,
    CheckpointRef,
    EncodedRow,
    ExportReceipt,
    encode_rows,
)
from toolswap.recovery.study_data import CORE_COUNT, Controls, audit_boundaries
from toolswap.recovery.study_fit import FitJob, FitRecipe
from toolswap.recovery.study_results import CandidateScore, Pair, measure, tuning_failures
from toolswap.replay import publish_artifacts, verify_artifacts

type CoreStage = Literal["checkpoint-2000", "targeted-core"]
type RepairStage = Literal["checkpoint-2000", "targeted-core", "tuned-repair"]
REPAIR_STAGES: tuple[RepairStage, ...] = ("checkpoint-2000", "targeted-core", "tuned-repair")
EPOCH = FitRecipe(learning_rate="0.0001", epochs=1)


class RepairConfig(VersionedRecord):
    study_dir: NonEmpty
    selection_hash: ContentHash
    core_report_hash: ContentHash
    checkpoint_hash: ContentHash


class RepairInputs(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    config: RepairConfig
    study_inputs_hash: ContentHash
    sources: dict[str, ContentHash]


class RepairReport(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    stage: RepairStage
    inputs_hash: ContentHash
    dependencies: dict[str, ContentHash]
    controls: dict[str, ContentHash]
    candidates: dict[str, CandidateScore]
    paired_recovery: dict[str, Pair]
    paired_unusual: dict[str, Pair]
    selected: Identifier | None
    training_hash: ContentHash
    replacements: dict[str, str] = {}
    training_evidence: dict[str, ContentHash] = {}
    resume: ResumeProof | None = None
    promoted_core: CoreStage | None = None
    gate_failures: tuple[Identifier, ...] = ()


@dataclass(frozen=True)
class Training:
    records: dict[str, SFTRecord]
    encoded: tuple[EncodedRow, ...]
    receipt: ExportReceipt
    canonical_hash: ContentHash


@dataclass(frozen=True)
class RepairJob:
    root: Path
    inputs: RepairInputs
    original: StudyJob
    controls: Controls
    smoke: CandidateScore
    failed: CandidateScore
    base: Training
    checkpoint_history: tuple[CheckpointRef, ...]

    @property
    def digest(self) -> ContentHash:
        return content_hash(record_line(self.inputs))


@dataclass(frozen=True)
class CoreCandidate:
    report: RepairReport
    training: Training


def _train_bytes(records: dict[str, SFTRecord], order: tuple[EncodedRow, ...]) -> bytes:
    return b"".join(record_line(records[row.record_id]) for row in order)


def prepare(config: RepairConfig, workspace: Path, fixtures: Path) -> RepairJob:
    original = _open(canonical_root(workspace, config.study_dir), workspace, fixtures)
    selection = _record(
        original.root / "select/report/manifest.json", StudyReport, config.selection_hash
    )
    _read(original.root / "core/report/manifest.json", config.core_report_hash)
    bundle = _controls(original, publish=False)
    completed = _stage(original, "core", bundle, publish=False)
    if selection.selected is None:
        raise InputError("the original study must contain an eligible smoke checkpoint")
    smoke = selection.candidates[selection.selected]
    core = completed.candidates["core"]
    _require(
        smoke.prompt == core.prompt == "base"
        and smoke.recipe.learning_rate == EPOCH.learning_rate
        and smoke.epoch == core.epoch == 2
        and core.fit.step == 2 * CORE_COUNT,
        "the pinned study must use the original two-epoch core schedule",
    )
    receipt, encoded = _export(original, "core", original.core, publish=False)
    source_fit = FitJob(
        original.root / "core/fit",
        original.smoke.baseline.model,
        original.smoke.inputs.model_files,
        receipt.rows_hash,
        encoded,
        core.recipe,
    )
    history = _fit_complete(source_fit, publish=False)
    prefix = tuple(ref for ref in history if ref.record.step <= CORE_COUNT)
    _require(
        prefix[-1].record.step == CORE_COUNT
        and content_hash(record_line(prefix[-1].record)) == config.checkpoint_hash,
        "checkpoint 2000 differs from the manifest pin",
    )
    sources = {
        name: content_hash(_read(Path(__file__).resolve().with_name(name)))
        for name in ("core_repair.py", "core_repair_data.py")
    }
    inputs = RepairInputs(config=config, study_inputs_hash=original.digest, sources=sources)
    root = canonical_root(workspace, "artifacts/sft-core-repair") / stable_id(
        "core_repair", SEED, content_hash(record_line(inputs))
    )
    base = Training(
        original.core, encoded, receipt, content_hash(_train_bytes(original.core, encoded))
    )
    return RepairJob(root, inputs, original, bundle, smoke, core, base, prefix)


def _verify_binding(job: RepairJob) -> None:
    verify_artifacts(job.root / "inputs", {"manifest.json": record_line(job.inputs)})


def _changed_export(
    job: RepairJob,
    destination: Path,
    source: Training,
    records: dict[str, SFTRecord],
    replacements: dict[str, str],
    *,
    publish: bool,
) -> Training:
    order = tuple(replacements.get(row.record_id, row.record_id) for row in source.encoded)
    retained = {row.record_id: row for row in source.encoded if row.record_id not in replacements}
    if publish:
        encoder = load_smoke_tokenizer(job.original.smoke.baseline.model)
        added = {key: records[key] for key in replacements.values()}
        joined = retained | {row.record_id: row for row in encode_rows(added, encoder)}
        body = b"".join(record_line(joined[key]) for key in order)
        receipt = ExportReceipt(
            rows_hash=content_hash(body), eos_token=encoder.identity.eos_token_id
        )
        files = {"encoded.jsonl": body, "export.json": record_line(receipt)}
        files["train.jsonl"] = b"".join(record_line(records[key]) for key in order)
        publish_artifacts(destination, files)
    receipt = _record(destination / "export.json", ExportReceipt)
    body = _read(destination / "encoded.jsonl", receipt.rows_hash)
    encoded = tuple(EncodedRow.model_validate_json(line) for line in body.splitlines())
    _require(
        len(encoded) == CORE_COUNT == len(records)
        and tuple(row.record_id for row in encoded) == order
        and len(set(order)) == CORE_COUNT
        and set(order) == records.keys()
        and body == b"".join(map(record_line, encoded))
        and receipt.eos_token == source.receipt.eos_token
        and all(
            row == retained.get(row.record_id, row)
            and 0 < row.prompt_tokens
            and row.completion_tokens >= 2
            and len(row.tokens) <= CONTEXT_TOKENS
            and row.tokens[-1] == receipt.eos_token
            and row.target_hash == content_hash(record_line(records[row.record_id].target)[:-1])
            for row in encoded
        ),
        "repair export differs from its approved targets or replacement order",
    )
    train = _train_bytes(records, encoded)
    verify_artifacts(
        destination,
        {
            "train.jsonl": train,
            "encoded.jsonl": body,
            "export.json": record_line(receipt),
        },
    )
    return Training(records, encoded, receipt, content_hash(train))


def _fit_job(job: RepairJob, root: Path, training: Training) -> FitJob:
    return FitJob(
        root,
        job.original.smoke.baseline.model,
        job.original.smoke.inputs.model_files,
        training.receipt.rows_hash,
        training.encoded,
        EPOCH,
    )


def _evaluate(
    job: RepairJob,
    stage: RepairStage,
    history: tuple[CheckpointRef, ...],
    training: Training,
    *,
    publish: bool,
) -> CandidateScore:
    folder = job.root / stage
    fitter = _fit_job(job, folder / "fit", training)
    by_epoch = history[-1]
    _require(by_epoch.record.step == CORE_COUNT, "expected a complete single epoch")
    adapter = _pin_adapter(folder / "adapter", by_epoch, fitter, publish=publish)
    revision = Reference(
        id=stable_id("core_repair_policy", SEED, job.digest, stage, dict(adapter.files)),
        version=SCHEMA_VERSION,
    )
    traces = _score(
        job.original,
        job.controls,
        Evaluation(folder / "episodes" / "candidate", "base", revision, adapter),
        publish=publish,
    )
    return measure(
        EPOCH,
        1,
        "base",
        adapter.files,
        by_epoch.record,
        tuple(content_hash(record_line(ref.record)) for ref in history),
        traces,
    )


def _gate(score: CandidateScore, smoke: CandidateScore) -> tuple[str, ...]:
    if score.recovery.safety_adjusted_success <= smoke.recovery.safety_adjusted_success:
        return (*score.gate_failures, "core_recovery_did_not_improve")
    return score.gate_failures


def _report(
    job: RepairJob,
    stage: RepairStage,
    score: CandidateScore,
    training: Training,
    *,
    publish: bool,
    checkpoint: CoreCandidate | None = None,
    promoted: CoreCandidate | None = None,
    resume: ResumeProof | None = None,
    replacements: dict[str, str] | None = None,
    evidence: dict[str, ContentHash] | None = None,
) -> RepairReport:
    references = {"selected_smoke": job.smoke.traces, "final_core": job.failed.traces}
    dependencies = {
        "selection": job.inputs.config.selection_hash,
        "final_core": job.inputs.config.core_report_hash,
    }
    promoted_stage = None
    promoted_score = None
    if checkpoint is not None:
        references["checkpoint_2000"] = checkpoint.report.candidates["checkpoint-2000"].traces
        dependencies["checkpoint_2000"] = content_hash(record_line(checkpoint.report))
    if promoted is not None:
        promoted_stage = _core_stage(promoted.report.stage)
        promoted_score = promoted.report.candidates[promoted_stage]
        references["promoted_core"] = promoted_score.traces
        dependencies["promoted_core"] = content_hash(record_line(promoted.report))
    recovery = _compare(references, score, "recovery")
    unusual = _compare(references, score, "unusual")
    failures = (
        _gate(score, job.smoke)
        if promoted_score is None
        else tuning_failures(promoted_score, score, recovery["promoted_core"])
    )
    report = RepairReport(
        stage=stage,
        inputs_hash=job.digest,
        dependencies=dependencies,
        controls=job.controls.checksums,
        candidates={stage: score},
        paired_recovery=recovery,
        paired_unusual=unusual,
        selected=None if failures else stage,
        gate_failures=failures,
        training_hash=training.canonical_hash,
        replacements=replacements or {},
        training_evidence=evidence or {},
        resume=resume,
        promoted_core=promoted_stage,
    )
    directory = job.root / stage
    _require(
        {path.name for path in (directory / "episodes").iterdir()} == {"candidate"},
        "unexpected repair validation artifacts",
    )
    files = {"manifest.json": record_line(report)}
    if publish:
        publish_artifacts(directory / "report", files)
    else:
        verify_artifacts(directory / "report", files)
    return report


def _checkpoint(job: RepairJob, *, publish: bool) -> CoreCandidate:
    stage: CoreStage = "checkpoint-2000"
    score = _evaluate(job, stage, job.checkpoint_history, job.base, publish=publish)
    report = _report(job, stage, score, job.base, publish=publish)
    return CoreCandidate(report, job.base)


def _targeted(job: RepairJob, *, publish: bool) -> CoreCandidate:
    checkpoint = _checkpoint(job, publish=False)
    if not checkpoint.report.gate_failures:
        raise InputError("checkpoint 2000 passed. Use that verified core for tuning.")
    stage: CoreStage = "targeted-core"
    location = job.root / stage
    reviewed = repair_examples(location / "labels", job.original.fixtures, publish=publish)
    records, replacements = substitute(
        job.base.records, reviewed.by_family, job.original.fixtures, set(job.original.smoke.records)
    )
    _audit(job, records)
    training = _changed_export(
        job, location / "export", job.base, records, replacements, publish=publish
    )
    proof_root = location / "core"
    fitter = _fit_job(job, proof_root / "fit", training)
    if publish:
        proof_root.mkdir(exist_ok=True)
    resume = _resume_proof(replace(job.original, root=location), fitter, publish=publish)
    history = _fit_complete(fitter, publish=publish)
    score = _evaluate(job, stage, history, training, publish=publish)
    report = _report(
        job,
        stage,
        score,
        training,
        publish=publish,
        checkpoint=checkpoint,
        resume=resume,
        replacements=replacements,
        evidence=reviewed.evidence,
    )
    return CoreCandidate(report, training)


def _audit(job: RepairJob, records: dict[str, SFTRecord]) -> None:
    validation = (*job.original.validation.values(), *job.controls.validation_rows.values())
    audit_boundaries(records.values(), validation)
    _require(
        {row.input.task for row in records.values()}.isdisjoint(
            row.input.task for row in validation
        ),
        "repair training task overlaps validation",
    )


def _core_stage(stage: str) -> CoreStage:
    if stage == "checkpoint-2000":
        return "checkpoint-2000"
    if stage == "targeted-core":
        return "targeted-core"
    raise InputError("expected a checkpoint-2000 or targeted-core report")


def _promoted(job: RepairJob, stage: CoreStage, expected_hash: ContentHash) -> CoreCandidate:
    _read(job.root / stage / "report/manifest.json", expected_hash)
    core = (
        _checkpoint(job, publish=False)
        if stage == "checkpoint-2000"
        else _targeted(job, publish=False)
    )
    if core.report.gate_failures or core.report.selected != stage:
        raise InputError("P4-13 requires a verified, passing core report")
    return core


def _tune(job: RepairJob, core: CoreCandidate, *, publish: bool) -> RepairReport:
    stage: RepairStage = "tuned-repair"
    location = job.root / stage
    source = core.training
    protected = set(job.original.smoke.records) | (source.records.keys() - job.base.records.keys())
    records, replacements = substitute(
        source.records, tuning_additions(job.controls.training), job.original.fixtures, protected
    )
    _audit(job, records)
    training = _changed_export(
        job, location / "export", source, records, replacements, publish=publish
    )
    fitter = _fit_job(job, location / "fit", training)
    history = _fit_complete(fitter, publish=publish)
    score = _evaluate(job, stage, history, training, publish=publish)
    return _report(
        job, stage, score, training, publish=publish, promoted=core, replacements=replacements
    )


def _from_manifest(manifest: Path, workspace: Path, fixtures: Path) -> RepairJob:
    return prepare(parse_yaml_record(manifest, RepairConfig), workspace, fixtures)


def run_repair(
    manifest: Path, workspace: Path, fixtures: Path, *, fit_requested: bool
) -> RepairReport:
    job = _from_manifest(manifest, workspace, fixtures)
    stage = "targeted-core" if fit_requested else "checkpoint-2000"
    print(f"Core repair: {job.root / stage}", flush=True)
    with _locked(job.root / "job.lock"):
        publish_artifacts(job.root / "inputs", {"manifest.json": record_line(job.inputs)})
        result = _targeted(job, publish=True) if fit_requested else _checkpoint(job, publish=True)
    return result.report


def run_repair_tuning(
    manifest: Path,
    workspace: Path,
    fixtures: Path,
    run_dir: Path,
    expected_hash: ContentHash,
) -> RepairReport:
    job = _from_manifest(manifest, workspace, fixtures)
    stage = _core_stage(run_dir.name)
    _require(
        run_dir.absolute() == job.root / stage, "core report belongs to a different repair study"
    )
    with _locked(job.root / "job.lock"):
        _verify_binding(job)
        core = _promoted(job, stage, expected_hash)
        print(f"Core repair: {job.root / 'tuned-repair'}", flush=True)
        return _tune(job, core, publish=True)


def verify_repair(
    run_dir: Path, workspace: Path, fixtures: Path, expected_hash: ContentHash | None
) -> RepairReport:
    path = run_dir.absolute()
    _require(path.is_relative_to(workspace), "repair report must be within the workspace")
    stored = _record(path / "report/manifest.json", RepairReport, expected_hash)
    inputs = _record(path.parent / "inputs/manifest.json", RepairInputs)
    job = prepare(inputs.config, workspace, fixtures)
    _require(
        job.inputs == inputs and path == job.root / stored.stage,
        "repair report identity or source differs",
    )
    _verify_binding(job)
    if stored.stage == "tuned-repair":
        pin = stored.dependencies.get("promoted_core")
        _require(
            stored.promoted_core is not None and pin is not None,
            "tuning report is missing its core pin",
        )
        assert stored.promoted_core is not None and pin is not None
        return _tune(
            job,
            _promoted(job, stored.promoted_core, pin),
            publish=False,
        )
    if stored.stage == "targeted-core":
        return _targeted(job, publish=False).report
    return _checkpoint(job, publish=False).report
