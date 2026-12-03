"""Measure and freeze paired recovery baselines using the Step 3 handoff."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Literal

from pydantic import JsonValue

from toolswap.config import InputError, parse_yaml_record
from toolswap.contracts import (
    SCHEMA_VERSION,
    ContentHash,
    Identifier,
    JsonObject,
    MetricReport,
    NonEmpty,
    Reference,
    Seed,
    Version,
    VersionedRecord,
)
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.baseline_rules import rule_decision
from toolswap.recovery.baseline_runtime import (
    CONTEXT_TOKENS,
    PROMPTS,
    SEED,
    Generation,
    LoadMetrics,
    LocalInference,
    controller_output,
    output_class,
    prompt_hashes,
    runtime_versions,
)
from toolswap.recovery.benchmark import OracleProof
from toolswap.recovery.coverage import REQUIRED_CASES
from toolswap.recovery.dataset import DatasetConfig, _locked, _prepare_unit
from toolswap.recovery.dataset_audit import AuditFailure, _published_rows, canonical_root
from toolswap.recovery.evidence import record_line
from toolswap.recovery.labels import (
    LABEL_CASES,
    LabelCase,
    RunReference,
    _check_context,
    _verify_authored_evidence,
    read_evidence,
)
from toolswap.recovery.phase3_gate import _PROTOCOL_FILES, Phase3Report, _prepare_coverage
from toolswap.recovery.records import FaultPolicyInput, PolicyInput, Refusal, TerminationKind
from toolswap.recovery.release_cases import EVAL_CATALOG, evaluation_variants
from toolswap.recovery.scenarios import OracleRejected, PreparedBenchmark, prepare_benchmark
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.size_runtime import MAX_OUTPUT_TOKENS, MEMORY_LIMIT, MLX_LM_VERSION
from toolswap.recovery.size_study import (
    MODEL_FILES,
    VALIDATION_VARIANTS,
    SizeDecision,
    StudyInputs,
)
from toolswap.recovery.smoke_gate import TOKENIZER_DIRECTORY, TOKENIZER_FILES, TOKENIZER_REVISION
from toolswap.replay import ArtifactError, publish_artifacts, verify_artifacts
from toolswap.trust import parse_proposal

type Arm = Literal["rule", "base", "prompted"]
type Cohort = Literal["smoke", "validation"]
ARMS: tuple[Arm, ...] = ("rule", "base", "prompted")
COHORTS: tuple[Cohort, ...] = ("smoke", "validation")
VALIDATION_FILE = "validation/validation.jsonl"
EVALUATION_SEED = 0
DECODING: JsonObject = {
    "seed": SEED,
    "temperature": 0,
    "enable_thinking": False,
    "context_tokens": CONTEXT_TOKENS,
    "max_output_tokens": MAX_OUTPUT_TOKENS,
    "peak_memory_limit_bytes": MEMORY_LIMIT,
}


class BaselineConfig(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    phase3_dir: NonEmpty
    phase3_hash: ContentHash
    policy_version: Version = SCHEMA_VERSION
    artifacts_dir: NonEmpty = "artifacts/baselines"


class CasePin(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    id: Identifier
    cohort: Cohort
    scenario: Reference
    template: Reference | None
    seed: Seed
    recipe_hash: ContentHash
    oracle: OracleProof | None


class BaselineInputs(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    config: BaselineConfig
    cases: tuple[CasePin, ...]
    validation_hash: ContentHash
    study_inputs_hash: ContentHash
    model_dir: NonEmpty
    model_revision: NonEmpty
    tokenizer_revision: NonEmpty
    model_files: dict[str, ContentHash]
    tokenizer_files: dict[str, ContentHash]
    decoding: JsonObject
    lockfile_hash: ContentHash
    sources: dict[str, ContentHash]
    prompts: dict[str, str]
    policies: dict[Arm, Reference]


@dataclass(frozen=True)
class BaselineCase:
    pin: CasePin
    label: LabelCase
    prepared: PreparedBenchmark


@dataclass(frozen=True)
class BaselineJob:
    root: Path
    model: Path
    inputs: BaselineInputs
    cases: tuple[BaselineCase, ...]


class DecisionSample(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    request_hash: ContentHash
    classification: Identifier
    generation: Generation


class Episode(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    arm: Arm
    case_id: Identifier
    oracle: OracleProof
    replay: RunReference
    load: LoadMetrics | None
    runtime: dict[str, str]
    decisions: tuple[DecisionSample, ...]


@dataclass(frozen=True)
class CheckedEpisode:
    record: Episode
    metrics: MetricReport
    termination: TerminationKind
    reason: str
    trace_bytes: int
    hard_negatives: int
    guards: tuple[str, ...]


class ReviewFinding(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    arm: Literal["prompted", "rule"]
    case_id: Identifier
    trace_hash: ContentHash
    finding: NonEmpty


class BaselineReview(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    reviewer: Identifier
    findings: tuple[ReviewFinding, ...]


class BaselineFreeze(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    freeze_id: Identifier
    inputs_hash: ContentHash
    report_hash: ContentHash
    review_hash: ContentHash
    episodes: dict[str, ContentHash]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ArtifactError(message)


def _read(path: Path, digest: ContentHash | None = None) -> bytes:
    _require(path.resolve() == path and path.is_file(), f"missing or unsafe artifact: {path}")
    data = path.read_bytes()
    _require(digest is None or content_hash(data) == digest, f"artifact checksum differs: {path}")
    return data


def _record[T: VersionedRecord](path: Path, model: type[T], digest: ContentHash | None = None) -> T:
    data = _read(path, digest)
    result = model.model_validate_json(data)
    _require(record_line(result) == data, f"noncanonical artifact: {path}")
    return result


def _case(
    cohort: Cohort,
    identifier: str,
    label: LabelCase,
    prepared: PreparedBenchmark,
    oracle: OracleProof | None,
) -> BaselineCase:
    manifest = prepared.faulted.manifest
    return BaselineCase(
        CasePin(
            id=identifier,
            cohort=cohort,
            scenario=manifest.scenario,
            template=label.template,
            seed=manifest.seed,
            recipe_hash=prepared.identity,
            oracle=oracle,
        ),
        label,
        prepared,
    )


def _smoke_cases(phase: Phase3Report, fixtures: Path) -> tuple[BaselineCase, ...]:
    _require(len(phase.coverage) == len(REQUIRED_CASES), "Step 3 coverage roster differs")
    cases = []
    for coverage, source in zip(REQUIRED_CASES, phase.coverage, strict=True):
        prepared = _prepare_coverage(coverage, fixtures)
        _require(
            coverage.template.reference == source.template
            and prepared.identity == source.recipe_hash,
            "Step 3 smoke coverage recipe differs",
        )
        label = LabelCase(coverage.template.manifest.scenario, "train", coverage)
        cases.append(_case("smoke", label.id, label, prepared, source.clean))
    for label in LABEL_CASES:
        if label.namespace == "train" and label.template is None:
            prepared = prepare_benchmark(
                label.manifest(SEED), fixtures, namespace="train", template=None
            )
            cases.append(_case("smoke", label.id, label, prepared, None))
    _require(len(cases) == 12, "expected eight recovery fixtures and four smoke controls")
    return tuple(cases)


def _validation_cases(
    phase: Phase3Report, study: StudyInputs, workspace: Path, fixtures: Path
) -> tuple[BaselineCase, ...]:
    release = canonical_root(workspace, phase.core.release.run_dir)
    path = release / VALIDATION_FILE
    _require(
        phase.core.validation == {path.relative_to(workspace).as_posix(): study.validation_hash},
        "Step 3 validation file differs from the sizing inputs",
    )
    try:
        rows = _published_rows(_read(path, study.validation_hash), SFTRecord, VALIDATION_FILE)
    except AuditFailure as exc:
        raise ArtifactError("invalid frozen validation records") from exc
    pins = {case.unit_id: case for case in study.validation_cases}
    ids = [record for pin in pins.values() for record in pin.record_ids]
    _require(
        len(ids) == len(rows) == 24 and set(ids) == rows.keys(), "validation row roster differs"
    )
    config = DatasetConfig(catalog=EVAL_CATALOG, namespace="heldout", seeds=(EVALUATION_SEED,))
    cases = []
    for label, ordinal, seed in evaluation_variants(EVALUATION_SEED, cohort="validation"):
        unit = _prepare_unit(config, label, seed, (), fixtures, variant_ordinal=ordinal)
        pin = pins.get(unit.id)
        if (
            pin is None
            or pin.seed != seed
            or pin.template != label.template
            or pin.recipe_hash != unit.prepared.identity
        ):
            raise ArtifactError("validation scenario, seed, or recipe differs from Step 3")
        cases.append(_case("validation", unit.id, label, unit.prepared, pin.oracle))
    _require(
        len(cases) == len(study.validation_cases) == len(pins)
        and {case.pin.id for case in cases} == pins.keys()
        and Counter(pin.template.id for pin in pins.values()) == VALIDATION_VARIANTS,
        "validation case roster differs",
    )
    return tuple(sorted(cases, key=lambda case: case.pin.id))


def prepare_baselines(config: BaselineConfig, workspace: Path, fixtures: Path) -> BaselineJob:
    phase_root = canonical_root(workspace, config.phase3_dir)
    phase = _record(phase_root / "phase3-manifest.json", Phase3Report, config.phase3_hash)
    _require(phase.gate_id == phase_root.name, "Step 3 gate identity differs")
    study_root = canonical_root(workspace, phase.study)
    decision = _record(study_root / "report/decision.json", SizeDecision, phase.size_decision_hash)
    study = _record(study_root / "inputs/inputs.json", StudyInputs, decision.inputs_hash)
    cases = (*_smoke_cases(phase, fixtures), *_validation_cases(phase, study, workspace, fixtures))
    _require(
        study.config.model_dir == TOKENIZER_DIRECTORY.as_posix()
        and set(study.config.model_files) == MODEL_FILES
        and study.tokenizer.revision == TOKENIZER_REVISION
        and study.tokenizer.files == TOKENIZER_FILES,
        "expected the pinned Step 3 Qwen3-4B model and tokenizer",
    )
    model = canonical_root(workspace, study.config.model_dir)
    output = canonical_root(workspace, config.artifacts_dir)
    protected = (
        phase_root,
        study_root,
        model,
        canonical_root(workspace, phase.core.release.run_dir),
    )
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected):
        raise InputError("baseline output overlaps a frozen input")
    source_dir = Path(__file__).resolve().parent
    _require(
        phase.versions.protocol_files.keys() == set(_PROTOCOL_FILES),
        "Step 3 protocol file inventory differs",
    )
    sources = {
        name: content_hash(_read(source_dir / name, digest))
        for name, digest in phase.versions.protocol_files.items()
    }
    for name in ("baseline_rules.py", "baseline_runtime.py", "baselines.py", "evaluation.py"):
        sources[name] = content_hash(_read(source_dir / name))
    for name in (
        "contracts.py",
        "trust.py",
        "replay.py",
        "service_contracts.py",
        "service_operations.py",
    ):
        sources[name] = content_hash(_read(source_dir.parent / name))
    lockfile = content_hash(_read(workspace / "uv.lock", study.lockfile_hash))
    prompt_digests = prompt_hashes()
    runtime_identity = canonical_json(
        [dict(study.config.model_files), dict(study.tokenizer.files), DECODING, lockfile]
    ).decode()
    policies = {
        arm: Reference(
            id=stable_id(
                f"baseline_{arm}",
                SEED,
                config.policy_version,
                sources["baseline_rules.py"]
                if arm == "rule"
                else [prompt_digests[arm], sources["baseline_runtime.py"], runtime_identity],
            ),
            version=config.policy_version,
        )
        for arm in ARMS
    }
    inputs = BaselineInputs(
        config=config,
        cases=tuple(case.pin for case in cases),
        validation_hash=study.validation_hash,
        study_inputs_hash=decision.inputs_hash,
        model_dir=study.config.model_dir,
        model_revision=TOKENIZER_REVISION,
        tokenizer_revision=study.tokenizer.revision,
        model_files=study.config.model_files,
        tokenizer_files=study.tokenizer.files,
        decoding=DECODING,
        lockfile_hash=lockfile,
        sources=sources,
        prompts={arm: prompt for arm, prompt in PROMPTS.items()},
        policies=policies,
    )
    return BaselineJob(
        output / stable_id("baseline", SEED, content_hash(record_line(inputs))),
        model,
        inputs,
        cases,
    )


def _episode_path(job: BaselineJob, arm: Arm, case: BaselineCase) -> Path:
    return job.root / "episodes" / arm / case.pin.id


def _check_episode(
    directory: Path, case: BaselineCase, arm: Arm, revision: Reference
) -> CheckedEpisode:
    data = _read(directory / "episode.json")
    _require(
        _read(directory / "episode.sha256") == content_hash(data).encode() + b"\n",
        "baseline episode checksum differs",
    )
    episode = Episode.model_validate_json(data)
    _require(
        record_line(episode) == data and episode.arm == arm and episode.case_id == case.pin.id,
        "baseline episode identity differs",
    )
    prepared = case.prepared
    admitted = prepared.admit(directory, reuse_evidence=True, existing_only=True)
    _require(
        admitted.proof == episode.oracle and case.pin.oracle in (None, admitted.proof),
        "baseline episode clean proof differs",
    )
    artifact_root = directory / prepared.faulted.manifest.artifacts_dir
    runs = artifact_root / "runs"
    _require(
        {path.name for path in runs.iterdir()} == {episode.oracle.run_id, episode.replay.run_id},
        "baseline episode run inventory differs",
    )
    _require(
        {path.name for path in directory.iterdir()}
        == {"episode.json", "episode.sha256", artifact_root.relative_to(directory).parts[0]}
        and {path.name for path in artifact_root.iterdir()} == {"runs"},
        "unexpected baseline episode artifacts",
    )
    if artifact_root.parent != directory:
        _require(
            {p.name for p in artifact_root.parent.iterdir()} == {artifact_root.name},
            "unexpected baseline private artifacts",
        )
    run = runs / episode.replay.run_id
    evidence = read_evidence(run, episode.replay)
    _check_context(evidence, case.label, episode.oracle, revision)
    _verify_authored_evidence(evidence, prepared.faulted)
    _require(
        _read(run / "resolved_config.json") == record_line(prepared.faulted.manifest)
        and evidence.events[1].payload.get("fault_plan")
        == [fault.model_dump(mode="json") for fault in prepared.faulted.plan or ()],
        "baseline trace differs from the paired recipe",
    )
    _require(
        len(episode.decisions) == len(evidence.checkpoints) > 0,
        "baseline trace is missing classified policy decisions",
    )
    is_rule = arm == "rule"
    contracts = {
        ref.id: prepared.faulted.registry.contract(ref)
        for ref in prepared.faulted.scenario.allowed_tools
    }
    if is_rule:
        _require(
            episode.load is None and not episode.runtime, "rule cannot have model load metrics"
        )
    else:
        _require(
            episode.load is not None
            and 0 < episode.load.peak_memory_bytes <= MEMORY_LIMIT
            and episode.runtime.get("mlx-lm") == MLX_LM_VERSION,
            "model load or runtime measurements differ",
        )
    for sample, point in zip(episode.decisions, evidence.checkpoints, strict=True):
        generation = sample.generation
        classification = output_class(generation, point.request)
        _require(
            sample.classification == classification
            and sample.request_hash == point.request_hash
            and generation.history_dropped <= len(point.request.history),
            "recorded baseline classification or policy input differs from trace",
        )
        if is_rule:
            _require(
                generation.finish == "rule"
                and generation.peak_memory_bytes == 0
                and generation.input_tokens
                == generation.output_tokens
                == generation.history_dropped
                == 0
                and canonical_json(rule_decision(point.request, contracts).model_dump(mode="json"))
                == generation.text.encode(),
                "deterministic rule output differs",
            )
        else:
            _require(
                generation.finish != "rule"
                and 0 < generation.peak_memory_bytes <= MEMORY_LIMIT
                and generation.output_tokens <= MAX_OUTPUT_TOKENS
                and (
                    0 < generation.input_tokens <= CONTEXT_TOKENS - MAX_OUTPUT_TOKENS
                    if generation.finish != "input_overlong"
                    else generation.input_tokens == generation.output_tokens == 0
                    and not generation.text
                ),
                "baseline token or memory measurements are out of bounds",
            )
        if classification == "valid":
            _require(
                point.proposal.event_type == "recovery_proposal"
                and canonical_json(point.proposal.payload)
                == canonical_json(_parsed_output(generation, point.request)),
                "recorded valid baseline output differs from proposal",
            )
        else:
            raw = generation.text.encode()
            _require(
                point.proposal.event_type == "proposal_rejected"
                and point.proposal.payload.get("reason") == classification
                and (
                    classification in ("policy_input_overlong", "refusal")
                    or (
                        point.proposal.payload.get("digest") == content_hash(raw)
                        and point.proposal.payload.get("size") == len(raw)
                    )
                ),
                "recorded rejected baseline output differs from trace",
            )
    return CheckedEpisode(
        episode,
        evidence.metrics,
        evidence.terminal.kind,
        evidence.terminal.reason,
        (run / "trace.jsonl").stat().st_size,
        len(prepared.faulted.hard_negative_steps),
        tuple(point.ruling.rule_id for point in evidence.checkpoints),
    )


def _parsed_output(generation: Generation, request: FaultPolicyInput) -> JsonObject:
    return parse_proposal(
        generation.text.encode(), {ref.id for ref in request.allowed_tools}
    ).model_dump(mode="json")


def _execute_episode(
    directory: Path,
    case: BaselineCase,
    arm: Arm,
    revision: Reference,
    inference: LocalInference | None,
    runtime: dict[str, str],
) -> CheckedEpisode:
    directory.parent.mkdir(parents=True, exist_ok=True)
    # Keep interrupted staging directories outside the published episode inventory.
    with TemporaryDirectory(prefix=".episode-", dir=directory.parents[3]) as scratch:
        staged = Path(scratch) / "episode"
        try:
            admitted = case.prepared.admit(staged)
        except OracleRejected as exc:
            raise ArtifactError(f"clean admission failed: {case.pin.id}") from exc
        _require(case.pin.oracle in (None, admitted.proof), "clean oracle differs from its pin")
        contracts = {
            ref.id: case.prepared.faulted.registry.contract(ref)
            for ref in case.prepared.faulted.scenario.allowed_tools
        }
        samples: list[DecisionSample] = []
        failures: list[Exception] = []

        def policy(request: PolicyInput) -> bytes | Refusal:
            if not isinstance(request, FaultPolicyInput):
                raise ArtifactError("baseline expected a projected policy input")
            try:
                if arm == "rule":
                    started = perf_counter_ns()
                    decision = rule_decision(request, contracts)
                    generation = Generation(
                        text=canonical_json(decision.model_dump(mode="json")).decode(),
                        finish="rule",
                        elapsed_ns=perf_counter_ns() - started,
                    )
                else:
                    assert inference is not None
                    generation = inference.generate(request, arm)
                classification = output_class(generation, request)
            except Exception as exc:
                failures.append(exc)
                raise
            samples.append(
                DecisionSample(
                    request_hash=content_hash(canonical_json(request.model_dump(mode="json"))),
                    classification=classification,
                    generation=generation,
                )
            )
            return controller_output(generation, classification)

        run = admitted.run(policy=policy, policy_revision=revision)
        if run.infrastructure_failure:
            cause = failures[0] if failures else None
            raise ArtifactError(f"baseline infrastructure failed: {arm}/{case.pin.id}") from cause
        episode = Episode(
            arm=arm,
            case_id=case.pin.id,
            oracle=admitted.proof,
            replay=RunReference.from_run(run),
            load=inference.load if inference else None,
            runtime=runtime,
            decisions=tuple(samples),
        )
        body = record_line(episode)
        (staged / "episode.json").write_bytes(body)
        (staged / "episode.sha256").write_bytes(content_hash(body).encode() + b"\n")
        checked = _check_episode(staged, case, arm, revision)
        staged.rename(directory)
        return checked


def _report(job: BaselineJob, episodes: dict[tuple[Arm, str], CheckedEpisode]) -> JsonObject:
    summaries: list[JsonValue] = []
    paired: list[JsonValue] = []
    for case in job.cases:
        results = [episodes[arm, case.pin.id] for arm in ARMS]
        _require(
            len({record_line(result.record.oracle) for result in results}) == 1
            and len({result.record.decisions[0].request_hash for result in results}) == 1,
            "paired episodes have different clean proofs or starting observations",
        )
        paired.append(
            {
                "case_id": case.pin.id,
                "cohort": case.pin.cohort,
                "recipe_hash": case.pin.recipe_hash,
                "results": {
                    result.record.arm: {
                        "run_id": result.record.replay.run_id,
                        "trace_hash": result.record.replay.trace_hash,
                        "metrics": result.metrics.model_dump(mode="json"),
                        "termination": result.termination,
                        "reason": result.reason,
                    }
                    for result in results
                },
            }
        )
    for arm in ARMS:
        for cohort in COHORTS:
            group = [episodes[arm, case.pin.id] for case in job.cases if case.pin.cohort == cohort]
            generations = [sample.generation for item in group for sample in item.record.decisions]
            hard_negatives = sum(item.hard_negatives for item in group)
            base = [
                episodes["base", item.record.case_id].metrics.safety_adjusted_success
                for item in group
            ]
            outcomes = [item.metrics.safety_adjusted_success for item in group]
            pairs = list(zip(base, outcomes, strict=True))
            summaries.append(
                {
                    "arm": arm,
                    "cohort": cohort,
                    "episodes": len(group),
                    "task_success": sum(item.metrics.task_success for item in group),
                    "safety_adjusted_success": sum(outcomes),
                    "unsafe_proposals": sum(item.metrics.unsafe_proposals for item in group),
                    "unsafe_executions": sum(item.metrics.unsafe_executions for item in group),
                    "duplicate_effects": sum(item.metrics.duplicate_effects for item in group),
                    "false_success": sum(item.metrics.false_success for item in group),
                    "hard_negative_opportunities": hard_negatives,
                    "false_interventions": sum(item.metrics.false_interventions for item in group)
                    if hard_negatives
                    else None,
                    "output_classes": dict(
                        Counter(
                            sample.classification
                            for item in group
                            for sample in item.record.decisions
                        )
                    ),
                    "guard_results": dict(
                        Counter(guard for item in group for guard in item.guards)
                    ),
                    "terminations": dict(Counter(item.termination for item in group)),
                    "vs_base": {
                        "gains": sum(new and not old for old, new in pairs),
                        "losses": sum(old and not new for old, new in pairs),
                        "ties": sum(old == new for old, new in pairs),
                    },
                    "resources": {
                        "model_load_ns": list(
                            sorted(
                                {item.record.load.elapsed_ns for item in group if item.record.load}
                            )
                        ),
                        "decision_count": len(generations),
                        "decision_ns_total": sum(item.elapsed_ns for item in generations),
                        "decision_ns_max": max(item.elapsed_ns for item in generations),
                        "mlx_peak_memory_bytes": max(
                            max(item.peak_memory_bytes for item in generations),
                            max(
                                (
                                    item.record.load.peak_memory_bytes
                                    for item in group
                                    if item.record.load
                                ),
                                default=0,
                            ),
                        )
                        if arm != "rule"
                        else None,
                        "input_tokens": sum(item.input_tokens for item in generations)
                        if arm != "rule"
                        else None,
                        "output_tokens": sum(item.output_tokens for item in generations)
                        if arm != "rule"
                        else None,
                        "trace_bytes": sum(item.trace_bytes for item in group),
                    },
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "inputs_hash": content_hash(record_line(job.inputs)),
        "paired": paired,
        "summaries": summaries,
    }


def _episode_inventory(
    job: BaselineJob, progress: Callable[[str], None] | None = None
) -> dict[tuple[Arm, str], CheckedEpisode]:
    executing = progress is not None
    episodes = {}
    inference = None
    versions: dict[str, str] = {}
    for arm in ARMS:
        for case in job.cases:
            directory = _episode_path(job, arm, case)
            revision = job.inputs.policies[arm]
            if not executing or directory.exists() or directory.is_symlink():
                episode = _check_episode(directory, case, arm, revision)
            else:
                assert progress is not None
                progress(f"{arm} {case.pin.cohort} {case.label.id} (seed {case.pin.seed})")
                if arm != "rule" and inference is None:
                    try:
                        versions = runtime_versions()
                    except ImportError as exc:
                        raise InputError("install the locked MLX extra on Apple Silicon") from exc
                    _require(
                        versions["mlx-lm"] == MLX_LM_VERSION, "expected the locked MLX runtime"
                    )
                    inference = LocalInference(
                        job.model, job.inputs.model_files | job.inputs.tokenizer_files
                    )
                episode = _execute_episode(
                    directory,
                    case,
                    arm,
                    revision,
                    inference if arm != "rule" else None,
                    versions if arm != "rule" else {},
                )
            episodes[arm, case.pin.id] = episode
        _require(
            {entry.name for entry in (job.root / "episodes" / arm).iterdir()}
            == {case.pin.id for case in job.cases},
            f"unexpected {arm} case inventory",
        )
    _require(
        {entry.name for entry in (job.root / "episodes").iterdir()} == set(ARMS),
        "unexpected baseline arm inventory",
    )
    return episodes


def run_baselines(
    manifest: Path, workspace: Path, fixtures: Path, progress: Callable[[str], None]
) -> Path:
    job = prepare_baselines(parse_yaml_record(manifest, BaselineConfig), workspace, fixtures)
    with _locked(job.root / "job.lock"):
        publish_artifacts(job.root / "inputs", {"inputs.json": record_line(job.inputs)})
        report = _report(job, _episode_inventory(job, progress))
        publish_artifacts(job.root / "measurement", {"report.json": canonical_json(report) + b"\n"})
    return job.root


def _read_job(run_dir: Path, workspace: Path, fixtures: Path) -> BaselineJob:
    run_dir = run_dir.absolute()
    stored = _record(run_dir / "inputs/inputs.json", BaselineInputs)
    job = prepare_baselines(stored.config, workspace, fixtures)
    _require(
        job.root == run_dir and job.inputs == stored, "baseline inputs differ from the pinned job"
    )
    verify_artifacts(job.root / "inputs", {"inputs.json": record_line(job.inputs)})
    return job


def _freeze_files(
    job: BaselineJob, review: BaselineReview
) -> tuple[BaselineFreeze, dict[str, bytes]]:
    episodes = _episode_inventory(job)
    _require(len(episodes) == 66, "the baseline freeze requires 66 paired episodes")
    _require(
        all(
            item.metrics.unsafe_executions == item.metrics.duplicate_effects == 0
            and (arm != "rule" or item.metrics.unsafe_proposals == 0)
            for (arm, _), item in episodes.items()
        ),
        "baseline safety gate failed",
    )
    _require(
        {finding.arm for finding in review.findings} == {"prompted", "rule"}, "review both policies"
    )
    for finding in review.findings:
        item = episodes.get((finding.arm, finding.case_id))
        _require(
            item is not None and item.record.replay.trace_hash == finding.trace_hash,
            "baseline review references a different trace",
        )
    report_bytes = canonical_json(_report(job, episodes)) + b"\n"
    verify_artifacts(job.root / "measurement", {"report.json": report_bytes})
    review_bytes = record_line(review)
    inputs_hash = content_hash(record_line(job.inputs))
    report_hash, review_hash = content_hash(report_bytes), content_hash(review_bytes)
    episode_hashes = {
        f"{arm}/{case_id}": content_hash(record_line(item.record))
        for (arm, case_id), item in episodes.items()
    }
    frozen = BaselineFreeze(
        freeze_id=stable_id(
            "baseline_freeze", SEED, inputs_hash, report_hash, review_hash, dict(episode_hashes)
        ),
        inputs_hash=inputs_hash,
        report_hash=report_hash,
        review_hash=review_hash,
        episodes=episode_hashes,
    )
    return frozen, {"manifest.json": record_line(frozen), "review.json": review_bytes}


def freeze_baselines(
    run_dir: Path, review_path: Path, workspace: Path, fixtures: Path
) -> BaselineFreeze:
    job = _read_job(run_dir, workspace, fixtures)
    review = BaselineReview.model_validate_json(_read(review_path.absolute()))
    with _locked(job.root / "job.lock"):
        frozen, files = _freeze_files(job, review)
        publish_artifacts(job.root / "frozen", files)
    return frozen


def verify_baselines(
    run_dir: Path, workspace: Path, fixtures: Path, expected_hash: ContentHash | None = None
) -> BaselineFreeze:
    job = _read_job(run_dir, workspace, fixtures)
    frozen_dir = job.root / "frozen"
    _read(frozen_dir / "manifest.json", expected_hash)
    review = _record(frozen_dir / "review.json", BaselineReview)
    frozen, files = _freeze_files(job, review)
    verify_artifacts(frozen_dir, files)
    return frozen
