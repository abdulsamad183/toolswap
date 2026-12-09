"""Freeze validation-only adapter selection, core SFT, and unusual-result tuning."""

import os
import signal
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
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
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.baseline_runtime import (
    AdapterPin,
    LocalInference,
    ModelArm,
    runtime_versions,
)
from toolswap.recovery.baselines import (
    ARMS,
    VALIDATION_FILE,
    Arm,
    BaselineCase,
    _check_episode,
    _execute_episode,
    _read,
    _record,
    _require,
)
from toolswap.recovery.core_release import CoreReleaseManifest
from toolswap.recovery.dataset import _locked
from toolswap.recovery.dataset_audit import _published_rows, canonical_root
from toolswap.recovery.evidence import record_line
from toolswap.recovery.phase3_gate import Phase3Report
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.size_runtime import MLX_LM_VERSION
from toolswap.recovery.smoke_gate import load_smoke_tokenizer
from toolswap.recovery.smoke_sft import (
    TRAIN_FILE,
    SmokeJob,
    SmokeReport,
    _adapter,
    _fit_records,
    _open_job,
    _read_inputs,
    _report,
)
from toolswap.recovery.smoke_training import (
    SEED,
    CheckpointRef,
    EncodedRow,
    ExportReceipt,
    encode_rows,
)
from toolswap.recovery.study_data import (
    CORE_COUNT,
    Controls,
    ControlWitness,
    audit_boundaries,
    control_cases,
    controls,
    tuning_rows,
)
from toolswap.recovery.study_fit import FitJob, FitRecipe, checkpoints, fit
from toolswap.recovery.study_results import (
    STAGES,
    CandidateScore,
    Cohort,
    Pair,
    Stage,
    TraceScore,
    measure,
    pair,
    select_candidate,
    trace_score,
    tuning_failures,
)
from toolswap.replay import publish_artifacts, verify_artifacts

type Epoch = Literal[1, 2]
RATES: tuple[Literal["0.0001", "0.00005"], ...] = ("0.0001", "0.00005")
EPOCHS: tuple[Epoch, ...] = (1, 2)
PROMPT_ARMS: tuple[ModelArm, ...] = ("base", "prompted")


class StudyConfig(VersionedRecord):
    smoke_dir: NonEmpty
    smoke_hash: ContentHash
    core_hash: ContentHash
    artifacts_dir: NonEmpty = "artifacts/sft-study"


class StudyInputs(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    config: StudyConfig
    baseline_hash: ContentHash
    phase3_hash: ContentHash
    training_hash: ContentHash
    validation_hash: ContentHash
    lockfile_hash: ContentHash
    sources: dict[str, ContentHash]


@dataclass(frozen=True)
class StudyJob:
    root: Path
    workspace: Path
    fixtures: Path
    inputs: StudyInputs
    smoke: SmokeJob
    core: dict[str, SFTRecord]
    validation: dict[str, SFTRecord]

    @property
    def digest(self) -> ContentHash:
        return content_hash(record_line(self.inputs))

    @property
    def control_dir(self) -> Path:
        revision = self.inputs.sources["study_data.py"]
        return self.root.parent / stable_id("controls", SEED, revision, self.inputs.phase3_hash)

    @property
    def recovery(self) -> tuple[BaselineCase, ...]:
        return self.smoke.cases


class ResumeProof(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    interrupt_step: Literal[32]
    compare_step: Literal[64]
    interrupted_checkpoint: ContentHash
    uninterrupted_checkpoint: ContentHash
    sequence_hash: ContentHash
    files: dict[str, ContentHash]


class StudyReport(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    stage: Stage
    inputs_hash: ContentHash
    dependencies: dict[str, ContentHash]
    controls: dict[str, ContentHash]
    candidates: dict[str, CandidateScore]
    references: dict[str, tuple[TraceScore, ...]]
    paired_recovery: dict[str, Pair]
    paired_unusual: dict[str, Pair]
    selected: Identifier | None
    removed_core_records: tuple[Identifier, ...] = ()
    resume: ResumeProof | None = None
    gate_failures: tuple[Identifier, ...] = ()


def _read_core(
    smoke: SmokeJob, config: StudyConfig
) -> tuple[Phase3Report, dict[str, SFTRecord], dict[str, SFTRecord], Path]:
    inputs = smoke.baseline.inputs
    workspace = smoke.workspace
    phase = _record(
        canonical_root(workspace, inputs.config.phase3_dir) / "phase3-manifest.json",
        Phase3Report,
        inputs.config.phase3_hash,
    )
    release = phase.core.release
    root = canonical_root(workspace, release.run_dir)
    _require(release.manifest_hash == config.core_hash, "core release differs from its Study pin")
    manifest = _record(root / "dataset_manifest.json", CoreReleaseManifest, config.core_hash)
    _require(
        manifest.training_files == (TRAIN_FILE,)
        and manifest.validation_files == (VALIDATION_FILE,),
        "core release input inventory differs",
    )
    core_path, val_path = root / TRAIN_FILE, root / VALIDATION_FILE
    train, validation = manifest.checksums[TRAIN_FILE], manifest.checksums[VALIDATION_FILE]
    _require(
        phase.core.training == {core_path.relative_to(workspace).as_posix(): train}
        and phase.core.validation == {val_path.relative_to(workspace).as_posix(): validation}
        and validation == inputs.validation_hash,
        "core train or validation hash differs from the frozen handoff",
    )
    core = _published_rows(_read(core_path, train), SFTRecord, TRAIN_FILE)
    val = _published_rows(_read(val_path, validation), SFTRecord, VALIDATION_FILE)
    _require(
        len(core) == manifest.counts.cohorts.get("train") == CORE_COUNT
        and len(val) == 24
        and all(core.get(key) == row for key, row in smoke.records.items()),
        "core row roster differs from the frozen release",
    )
    audit_boundaries(core.values(), val.values())
    return phase, core, val, root


def prepare(config: StudyConfig, workspace: Path, fixtures: Path) -> StudyJob:
    smoke = _open_job(canonical_root(workspace, config.smoke_dir), workspace, fixtures)
    _read(smoke.root / "report/manifest.json", config.smoke_hash)
    phase, core, val, core_dir = _read_core(smoke, config)
    location = canonical_root(workspace, config.artifacts_dir)
    protected = (
        smoke.root.parent,
        core_dir.parent,
        smoke.baseline.root.parent,
        smoke.baseline.model,
        canonical_root(workspace, smoke.baseline.inputs.config.phase3_dir),
        canonical_root(workspace, phase.study),
    )
    _require(
        all(
            not location.is_relative_to(path) and not path.is_relative_to(location)
            for path in protected
        ),
        "adapter study destination overlaps frozen evidence",
    )
    source = Path(__file__).resolve().parent
    inputs = StudyInputs(
        config=config,
        baseline_hash=smoke.inputs.config.baseline_hash,
        phase3_hash=smoke.baseline.inputs.config.phase3_hash,
        validation_hash=smoke.baseline.inputs.validation_hash,
        training_hash=next(iter(phase.core.training.values())),
        lockfile_hash=smoke.inputs.lockfile_hash,
        sources={
            name: content_hash(_read(source / name))
            for name in ("adapter_study.py", "study_data.py", "study_fit.py", "study_results.py")
        }
        | smoke.inputs.source_hashes,
    )
    root = location / stable_id("adapter_study", SEED, content_hash(record_line(inputs)))
    return StudyJob(root, workspace, fixtures, inputs, smoke, core, val)


def _open(root: Path, workspace: Path, fixtures: Path) -> StudyJob:
    expected = _record(root / "inputs/manifest.json", StudyInputs)
    job = prepare(expected.config, workspace, fixtures)
    _require(root == job.root and expected == job.inputs, "adapter study inputs differ")
    return job


def _controls(job: StudyJob, *, publish: bool) -> Controls:
    if publish:
        with _locked(job.control_dir.parent / (job.control_dir.name + ".lock")):
            bundle = controls(job.control_dir, job.fixtures, publish=True)
    else:
        bundle = controls(job.control_dir, job.fixtures, publish=False)
    audit_boundaries(
        (*job.core.values(), *bundle.training.values()),
        (*job.validation.values(), *bundle.validation_rows.values()),
    )
    return bundle


def _smoke_evidence(job: StudyJob) -> tuple[FitJob, AdapterPin, SmokeReport]:
    receipt, rows = _read_inputs(job.smoke)
    records = _fit_records(job.smoke, receipt, rows)
    adapter = _adapter(job.smoke, records, publish=False)
    report = _report(job.smoke, receipt, records, adapter)
    verify_artifacts(job.smoke.root / "report", {"manifest.json": record_line(report)})
    _require(not report.gate_failures, "frozen smoke run did not pass its gate")
    return (
        _fit_job(job, receipt, rows, FitRecipe(learning_rate=RATES[0], epochs=2)),
        adapter,
        report,
    )


def _export(
    job: StudyJob,
    stage: Stage,
    rows: dict[str, SFTRecord],
    *,
    replacements: dict[str, str] | None = None,
    publish: bool,
) -> tuple[ExportReceipt, tuple[EncodedRow, ...]]:
    folder = job.root / stage / "export"
    if publish:
        tokenizer = load_smoke_tokenizer(job.smoke.baseline.model)
        items = encode_rows(rows, tokenizer)
        if replacements is not None:
            _, core_order = _export(job, "core", job.core, publish=False)
            by_id = {row.record_id: row for row in items}
            items = tuple(
                by_id[replacements.get(row.record_id, row.record_id)] for row in core_order
            )
        encoded = b"".join(map(record_line, items))
        receipt = ExportReceipt(
            rows_hash=content_hash(encoded), eos_token=tokenizer.identity.eos_token_id
        )
        publish_artifacts(folder, {"export.json": record_line(receipt), "encoded.jsonl": encoded})
    receipt = _record(folder / "export.json", ExportReceipt)
    data = _read(folder / "encoded.jsonl", receipt.rows_hash)
    items = tuple(EncodedRow.model_validate_json(line) for line in data.splitlines())
    _require(
        data == b"".join(map(record_line, items))
        and len(items) == CORE_COUNT
        and {row.record_id for row in items} == rows.keys()
        and all(
            0 < row.prompt_tokens
            and row.completion_tokens >= 2
            and len(row.tokens) <= 2048
            and row.tokens[-1] == receipt.eos_token
            and row.target_hash == content_hash(record_line(rows[row.record_id].target)[:-1])
            for row in items
        ),
        "core training export has an invalid boundary, record, or target",
    )
    if replacements is not None:
        _, core_order = _export(job, "core", job.core, publish=False)
        _require(
            tuple(row.record_id for row in items)
            == tuple(replacements.get(row.record_id, row.record_id) for row in core_order),
            "tuned export changed the unreplaced core record order",
        )
    verify_artifacts(folder, {"export.json": record_line(receipt), "encoded.jsonl": data})
    return receipt, items


def _fit_job(
    job: StudyJob, receipt: ExportReceipt, rows: tuple[EncodedRow, ...], recipe: FitRecipe
) -> FitJob:
    return FitJob(
        job.root.parent / "fits",
        job.smoke.baseline.model,
        job.smoke.inputs.model_files,
        receipt.rows_hash,
        rows,
        recipe,
    ).cached()


def _fit_worker(fitter: FitJob, through: int | None) -> None:
    try:
        with _locked(fitter.root / "job.lock"):
            fit(fitter, through=through)
    except KeyboardInterrupt:
        raise SystemExit(130) from None


def _fit_run(fitter: FitJob, *, through: int | None = None, interrupt: bool = False) -> None:
    worker = get_context("spawn").Process(target=_fit_worker, args=(fitter, through))
    worker.start()
    interrupted = False
    try:
        while worker.is_alive():
            worker.join(timeout=0.25)
            if (
                interrupt
                and not interrupted
                and worker.is_alive()
                and (fitter.root / "checkpoints/step-0032/checkpoint.sha256").is_file()
            ):
                assert worker.pid is not None
                os.kill(worker.pid, signal.SIGINT)
                interrupted = True
    except KeyboardInterrupt:
        worker.terminate()
        worker.join()
        raise
    _require(
        worker.exitcode == (130 if interrupt else 0) and interrupted == interrupt,
        f"fit worker exited with status {worker.exitcode}",
    )


def _fit_complete(fitter: FitJob, *, publish: bool) -> tuple[CheckpointRef, ...]:
    history = checkpoints(fitter)
    if publish and len(history) < len(fitter.steps):
        _fit_run(fitter)
        history = checkpoints(fitter)
    _require(len(history) == len(fitter.steps), "missing completed fit checkpoints")
    return history


def _resume_proof(job: StudyJob, fitter: FitJob, *, publish: bool) -> ResumeProof:
    reference = replace(fitter, root=job.root / "core/resume-reference")
    folder = job.root / "core/resume"
    if publish and not folder.exists():
        if not (reference.root.exists() or reference.root.is_symlink()):
            with TemporaryDirectory(prefix=".resume-reference-", dir=folder.parent) as scratch:
                staged = replace(reference, root=Path(scratch) / "fit")
                _fit_run(staged, through=64)
                staged.root.rename(reference.root)
        if not checkpoints(fitter):
            print("Interrupt core after checkpoint 32", flush=True)
            _fit_run(fitter, interrupt=True)
        interrupted = checkpoints(fitter)
        _require(
            tuple(item.record.step for item in interrupted) == (32,),
            "expected an interrupted core fit at checkpoint 32",
        )
        publish_artifacts(
            folder,
            {
                "interrupt.json": record_line(interrupted[0].record),
            },
        )
    primary = checkpoints(fitter)
    _require(len(primary) >= 1, "core interruption evidence is missing")
    verify_artifacts(folder, {"interrupt.json": record_line(primary[0].record)})
    if publish and len(primary) == 1:
        _fit_run(fitter, through=64)
        primary = checkpoints(fitter)
    clean = checkpoints(reference)
    _require(len(primary) >= 2 and len(clean) == 2, "core resume witness is incomplete")
    resumed, uninterrupted = primary[1].record, clean[1].record
    _require(
        resumed.step == uninterrupted.step == 64
        and resumed.sequence_hash == uninterrupted.sequence_hash
        and resumed.files == uninterrupted.files,
        "resumed core training diverged from the uninterrupted reference",
    )
    return ResumeProof(
        interrupt_step=32,
        compare_step=64,
        interrupted_checkpoint=content_hash(record_line(primary[0].record)),
        uninterrupted_checkpoint=content_hash(record_line(uninterrupted)),
        sequence_hash=resumed.sequence_hash,
        files=resumed.files,
    )


def _pin_adapter(
    path: Path, checkpoint: CheckpointRef, fitter: FitJob, *, publish: bool
) -> AdapterPin:
    weights = _read(
        checkpoint.path / "adapters.safetensors", checkpoint.record.files["adapters.safetensors"]
    )
    payload = {
        "adapters.safetensors": weights,
        "adapter_config.json": canonical_json(
            fitter.recipe.options | {"iters": checkpoint.record.step, "model": "Qwen/Qwen3-4B"}
        )
        + b"\n",
    }
    if publish:
        publish_artifacts(path, payload)
    else:
        verify_artifacts(path, payload)
    return AdapterPin(path, {name: content_hash(data) for name, data in payload.items()})


@dataclass(frozen=True)
class Evaluation:
    folder: Path
    arm: Arm
    revision: Reference
    adapter: AdapterPin | None
    include_recovery: bool = True


def _cases(
    job: StudyJob, bundle: Controls, spec: Evaluation
) -> tuple[tuple[Cohort, BaselineCase], ...]:
    recovery: tuple[tuple[Cohort, BaselineCase], ...] = (
        tuple(("recovery", case) for case in job.recovery) if spec.include_recovery else ()
    )
    return recovery + tuple(("unusual", case) for case in bundle.validation)


def _eval_worker(job: StudyJob, spec: Evaluation) -> None:
    inference = None
    versions = {}
    cases: list[BaselineCase] = []
    if spec.include_recovery:
        cases.extend(job.recovery)
    for case in control_cases(job.fixtures, "validation"):
        witness = _record(
            job.control_dir / "validation" / case.pin.id / "receipt/manifest.json", ControlWitness
        )
        cases.append(replace(case, pin=witness.case))
    for case in cases:
        directory = spec.folder / case.pin.id
        if directory.exists() or directory.is_symlink():
            _check_episode(directory, case, spec.arm, spec.revision)
            continue
        if inference is None and spec.adapter is not None:
            versions = runtime_versions()
            _require(versions["mlx-lm"] == MLX_LM_VERSION, "unexpected MLX evaluation runtime")
            inference = LocalInference(
                job.smoke.baseline.model, job.smoke.inputs.model_files, spec.adapter
            )
        _execute_episode(directory, case, spec.arm, spec.revision, inference, versions)


def _eval_process(root: Path, workspace: Path, fixtures: Path, spec: Evaluation) -> None:
    _eval_worker(_open(root, workspace, fixtures), spec)


def _score(
    job: StudyJob, bundle: Controls, spec: Evaluation, *, publish: bool
) -> tuple[TraceScore, ...]:
    cases = _cases(job, bundle, spec)
    if publish and not all((spec.folder / case.pin.id).is_dir() for _, case in cases):
        print(f"Validate {spec.folder.name} on {len(cases)} paired episodes", flush=True)
        worker = get_context("spawn").Process(
            target=_eval_process, args=(job.root, job.workspace, job.fixtures, spec)
        )
        worker.start()
        try:
            worker.join()
        except KeyboardInterrupt:
            worker.terminate()
            worker.join()
            raise
        _require(worker.exitcode == 0, f"validation worker exited with status {worker.exitcode}")
    _require(
        {path.name for path in spec.folder.iterdir()} == {case.pin.id for _, case in cases},
        "candidate validation episode inventory differs",
    )
    return tuple(
        trace_score(
            cohort,
            case.pin.template,
            _check_episode(spec.folder / case.pin.id, case, spec.arm, spec.revision),
        )
        for cohort, case in cases
    )


def _candidate(
    job: StudyJob,
    stage: Stage,
    bundle: Controls,
    name: str,
    fitter: FitJob,
    history: tuple[CheckpointRef, ...],
    epoch: Epoch,
    prompt: ModelArm,
    *,
    publish: bool,
) -> CandidateScore:
    location = job.root / stage
    by_epoch = history[-1]
    adapter = _pin_adapter(location / "adapters" / name, by_epoch, fitter, publish=publish)
    revision = Reference(
        id=stable_id(
            "study_policy", SEED, job.digest, fitter.identity, epoch, prompt, dict(adapter.files)
        ),
        version=SCHEMA_VERSION,
    )
    traces = _score(
        job,
        bundle,
        Evaluation(location / "episodes" / name, prompt, revision, adapter),
        publish=publish,
    )
    return measure(
        fitter.recipe,
        epoch,
        prompt,
        adapter.files,
        by_epoch.record,
        tuple(content_hash(record_line(ref.record)) for ref in history),
        traces,
    )


def _references(
    job: StudyJob, bundle: Controls, adapter: AdapterPin, report: SmokeReport, *, publish: bool
) -> dict[str, tuple[TraceScore, ...]]:
    baseline = job.smoke.baseline
    refs: dict[str, tuple[TraceScore, ...]] = {
        arm: tuple(
            trace_score(
                "recovery",
                case.pin.template,
                _check_episode(
                    baseline.root / "episodes" / arm / case.pin.id,
                    case,
                    arm,
                    baseline.inputs.policies[arm],
                ),
            )
            for case in job.recovery
        )
        for arm in ARMS
    }
    refs["smoke"] = tuple(
        trace_score(
            "recovery",
            case.pin.template,
            _check_episode(
                job.smoke.root / "episodes/adapted" / case.pin.id, case, "base", report.policy
            ),
        )
        for case in job.recovery
    )
    control_arms: tuple[tuple[str, Arm, Reference, AdapterPin | None], ...] = (
        ("rule", "rule", baseline.inputs.policies["rule"], None),
        ("smoke", "base", report.policy, adapter),
    )
    for name, arm, revision, pin in control_arms:
        refs[name] += _score(
            job,
            bundle,
            Evaluation(job.root / "select/episodes" / name, arm, revision, pin, False),
            publish=publish,
        )
    return refs


def _compare(
    references: dict[str, tuple[TraceScore, ...]], score: CandidateScore, cohort: Cohort
) -> dict[str, Pair]:
    def slice_cohort(traces: tuple[TraceScore, ...]) -> tuple[TraceScore, ...]:
        return tuple(row for row in traces if row.cohort == cohort)

    return {
        key: pair(other, slice_cohort(score.traces))
        for key, traces in references.items()
        if (other := slice_cohort(traces))
    }


def _selection(job: StudyJob, bundle: Controls, *, publish: bool) -> StudyReport:
    smoke_fit, smoke_adapter, smoke_report = _smoke_evidence(job)
    fits = []
    for rate in RATES:
        fitter = replace(
            smoke_fit, root=job.root.parent / "fits", recipe=FitRecipe(learning_rate=rate, epochs=2)
        ).cached()
        history = _fit_complete(fitter, publish=publish)
        if rate == RATES[0]:
            one_epoch = next(ref for ref in history if ref.record.step == len(fitter.rows))
            _require(
                one_epoch.record.files["adapters.safetensors"]
                == smoke_adapter.files["adapters.safetensors"],
                "selection control differs from the verified one-epoch smoke fit",
            )
        fits.append((fitter, history))
    scores = {}
    for index, (fitter, history) in enumerate(fits, 1):
        for epoch in EPOCHS:
            prefix = tuple(ref for ref in history if ref.record.step <= epoch * len(fitter.rows))
            for prompt in PROMPT_ARMS:
                name = f"rate{index}-epoch{epoch}-{prompt}"
                scores[name] = _candidate(
                    job, "select", bundle, name, fitter, prefix, epoch, prompt, publish=publish
                )
    selected = select_candidate(scores)
    references = _references(job, bundle, smoke_adapter, smoke_report, publish=publish)
    paired_recovery = {}
    paired_unusual = {}
    for name, score in scores.items():
        paired_recovery.update(
            {
                f"{name}/{peer}": value
                for peer, value in _compare(references, score, "recovery").items()
            }
        )
        paired_unusual.update(
            {
                f"{name}/{peer}": value
                for peer, value in _compare(references, score, "unusual").items()
            }
        )
    return StudyReport(
        stage="select",
        inputs_hash=job.digest,
        dependencies={"smoke": job.inputs.config.smoke_hash},
        controls=bundle.checksums,
        candidates=scores,
        references=references,
        selected=selected,
        paired_recovery=paired_recovery,
        paired_unusual=paired_unusual,
        gate_failures=() if selected else ("no_eligible_checkpoint",),
    )


def _completed(
    job: StudyJob,
    stage: Literal["core", "tune"],
    bundle: Controls,
    selection: StudyReport,
    core: StudyReport | None,
    *,
    publish: bool,
) -> StudyReport:
    if selection.selected is None:
        raise InputError("checkpoint selection has no eligible adapter")
    selected = selection.candidates[selection.selected]
    recipe = FitRecipe(learning_rate=selected.recipe.learning_rate, epochs=selected.epoch)
    resume = None
    removed: tuple[str, ...] = ()
    replacements = None
    train = job.core
    dependencies = {"selection": content_hash(record_line(selection))}
    if core is not None:
        if core.candidates["core"].gate_failures:
            raise InputError("core safety, structured output, or resource gate failed")
        train, removed = tuning_rows(train, bundle.training, job.fixtures)
        replacements = dict(zip(removed, sorted(bundle.training), strict=True))
        dependencies["core"] = content_hash(record_line(core))
    receipt, rows = _export(job, stage, train, replacements=replacements, publish=publish)
    fitter = replace(_fit_job(job, receipt, rows, recipe), root=job.root / stage / "fit")
    if stage == "core":
        resume = _resume_proof(job, fitter, publish=publish)
    history = _fit_complete(fitter, publish=publish)
    score = _candidate(
        job, stage, bundle, stage, fitter, history, recipe.epochs, selected.prompt, publish=publish
    )
    references = {"selected_smoke": selected.traces}
    for name in ("base", "prompted", "rule", "smoke"):
        references[name] = selection.references[name]
    if core is not None:
        references["core"] = core.candidates["core"].traces
    recovery = _compare(references, score, "recovery")
    unusual = _compare(references, score, "unusual")
    failures = list(score.gate_failures)
    if core is None:
        if score.recovery.safety_adjusted_success <= selected.recovery.safety_adjusted_success:
            failures.append("core_recovery_did_not_improve")
    else:
        failures = list(tuning_failures(core.candidates["core"], score, recovery["core"]))
        if core.gate_failures:
            failures.append("core_quality_gate_open")
    return StudyReport(
        stage=stage,
        inputs_hash=job.digest,
        dependencies=dependencies,
        controls=bundle.checksums,
        candidates={stage: score},
        references={},
        selected=stage if not failures else None,
        removed_core_records=removed,
        resume=resume,
        paired_recovery=recovery,
        paired_unusual=unusual,
        gate_failures=tuple(failures),
    )


def _inventory(job: StudyJob, report: StudyReport) -> None:
    root = job.root / report.stage
    names = set(report.candidates)
    peers = {"rule", "smoke"} if report.stage == "select" else set()
    _require(
        {path.name for path in (root / "episodes").iterdir()} == names | peers
        and {path.name for path in (root / "adapters").iterdir()} == names,
        "unexpected study evaluation or adapter artifacts",
    )


def _stage(job: StudyJob, stage: Stage, bundle: Controls, *, publish: bool) -> StudyReport:
    if stage == "select":
        report = _selection(job, bundle, publish=publish)
    else:
        selection = _stage(job, "select", bundle, publish=False)
        core = _stage(job, "core", bundle, publish=False) if stage == "tune" else None
        report = _completed(job, stage, bundle, selection, core, publish=publish)
    _inventory(job, report)
    folder = job.root / stage / "report"
    files = {"manifest.json": record_line(report)}
    if publish:
        publish_artifacts(folder, files)
    else:
        verify_artifacts(folder, files)
    return report


def run_study(
    manifest: Path, stage: Stage, workspace: Path, fixtures: Path
) -> tuple[Path, StudyReport]:
    job = prepare(parse_yaml_record(manifest, StudyConfig), workspace, fixtures)
    print(f"Adapter study: {job.root / stage}", flush=True)
    with _locked(job.root / "study.lock"):
        publish_artifacts(job.root / "inputs", {"manifest.json": record_line(job.inputs)})
        bundle = _controls(job, publish=True)
        report = _stage(job, stage, bundle, publish=True)
    return job.root / stage, report


def verify_study(
    run_dir: Path, workspace: Path, fixtures: Path, expected_hash: ContentHash | None
) -> StudyReport:
    path = run_dir.absolute()
    stage = next((stage for stage in STAGES if stage == path.name), None)
    if stage is None or not path.is_relative_to(workspace):
        raise InputError("expected the select, core, or tune directory of a local adapter study")
    _read(path / "report/manifest.json", expected_hash)
    job = _open(path.parent, workspace, fixtures)
    return _stage(job, stage, _controls(job, publish=False), publish=False)
