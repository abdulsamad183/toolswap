"""Compare nested, audited training sets on the frozen validation variants."""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from toolswap.config import InputError, parse_yaml_record
from toolswap.contracts import (
    SCHEMA_VERSION,
    ContentHash,
    Count,
    Identifier,
    JsonObject,
    MetricReport,
    NonEmpty,
    Reference,
    Seed,
    VersionedRecord,
)
from toolswap.determinism import content_hash, stable_id
from toolswap.recovery.benchmark import OracleProof
from toolswap.recovery.controller import RecoveryPolicy
from toolswap.recovery.core_pool import CorePoolManifest
from toolswap.recovery.core_release import (
    CoreReleaseManifest,
    FrozenReleasePin,
    verify_dataset_release,
)
from toolswap.recovery.dataset import DatasetConfig, Unit, _locked, _prepare_unit
from toolswap.recovery.dataset_audit import (
    RecordEvidence,
    _published_rows,
    canonical_root,
    read_artifact,
)
from toolswap.recovery.dataset_release import (
    ReleaseLineage,
    ReleaseManifest,
    _release_record,
)
from toolswap.recovery.evidence import record_line
from toolswap.recovery.labels import (
    RunReference,
    _check_context,
    _verify_authored_evidence,
    read_evidence,
)
from toolswap.recovery.records import FaultPolicyInput, PolicyInput
from toolswap.recovery.release_cases import EVAL_CATALOG, evaluation_variants
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.size_runtime import (
    ADAPTER_FILES,
    FIT_OPTIONS,
    MAX_OUTPUT_TOKENS,
    MEMORY_LIMIT,
    MLX_LM_VERSION,
    FitMetrics,
)
from toolswap.recovery.smoke_cases import CORE_GROUPS
from toolswap.recovery.smoke_gate import TOKENIZER_DIRECTORY, TokenizerIdentity
from toolswap.replay import ArtifactError, publish_artifacts, verify_artifacts

type ArmName = Literal["smoke", "midpoint", "core"]

ARM_SIZES: dict[ArmName, int] = {"smoke": 320, "midpoint": 1000, "core": 2000}
MIDPOINT_QUOTAS = {
    "train.read_timeout": 63,
    "train.read_rate_limit": 62,
    "train.note_rename": 44,
    "train.deprecated_lookup": 38,
    "train.unknown_required_field": 42,
    "train.conflicting_read": 63,
    "train.truncated_read": 62,
    "train.verified_replacement": 63,
    "train.confirm_retry": 62,
    "train.partial_reservation": 62,
}
VALIDATION_VARIANTS = {
    "heldout.validation_stock_timeout": 6,
    "heldout.validation_required_status": 4,
}
MODEL_FILES = frozenset(
    {
        "config.json",
        "model.safetensors",
        "model.safetensors.index.json",
        "generation_config.json",
        "preparation.json",
    }
)
DECISION_RULE: JsonObject = {
    "minimum_schema_valid_percent": 99,
    "minimum_core_gain_over_midpoint": 2,
    "extension_cap": 10000,
}


class SizeStudyConfig(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    smoke: FrozenReleasePin
    core: FrozenReleasePin
    model_dir: NonEmpty = TOKENIZER_DIRECTORY.as_posix()
    model_files: dict[str, ContentHash]
    artifacts_dir: NonEmpty = "artifacts/dataset-size-studies"


class TrainingInput(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    name: ArmName
    file: NonEmpty
    digest: ContentHash
    record_ids: tuple[Identifier, ...]
    variant_ids: tuple[Identifier, ...]
    template_counts: dict[Identifier, Count]


class ValidationCase(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    unit_id: Identifier
    template: Reference
    seed: Seed
    recipe_hash: ContentHash
    oracle: OracleProof
    record_ids: tuple[Identifier, ...]


class StudyInputs(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    config: SizeStudyConfig
    tokenizer: TokenizerIdentity
    lockfile_hash: ContentHash
    runtime_hash: ContentHash
    encoder_hash: ContentHash
    recipe: JsonObject
    decision_rule: JsonObject
    training: tuple[TrainingInput, ...]
    validation_hash: ContentHash
    validation_cases: tuple[ValidationCase, ...]


@dataclass(frozen=True)
class PreparedStudy:
    path: Path
    model: Path
    inputs: StudyInputs
    files: dict[str, bytes]
    cases: tuple[Unit, ...]


class SealedFit(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    inputs_hash: ContentHash
    training_hash: ContentHash
    metrics: FitMetrics
    checksums: dict[str, ContentHash]


class PilotEpisode(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    case: Identifier
    template: Identifier
    replay: RunReference
    metrics: MetricReport
    outputs: Count
    valid_outputs: Count


class PilotResult(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    name: ArmName
    records: Count
    fit: SealedFit
    episodes: tuple[PilotEpisode, ...]


class PairedResult(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    smaller: ArmName
    larger: ArmName
    gains: Count
    losses: Count
    ties: Count


class SizeDecision(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    inputs_hash: ContentHash
    verdict: Literal["keep_2000", "eligible_for_extension"]
    reasons: tuple[Identifier, ...]
    results: tuple[PilotResult, ...]
    paired: tuple[PairedResult, ...]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ArtifactError(message)


def _digest_file(path: Path) -> str:
    _require(path.resolve() == path and path.is_file(), "missing or unsafe study file")
    with path.open("rb") as file:
        return "sha256:" + file_digest(file, "sha256").hexdigest()


def pinned_release[T: ReleaseManifest](
    workspace: Path, pin: FrozenReleasePin, model: type[T]
) -> tuple[Path, T]:
    root = canonical_root(workspace, pin.run_dir)
    _require(
        _digest_file(root / "dataset_manifest.json") == pin.manifest_hash,
        "study release manifest checksum mismatch",
    )
    return root, _release_record(root, "dataset_manifest.json", model)


def _release_file(root: Path, manifest: ReleaseManifest, name: str) -> bytes:
    path = canonical_root(root, name)
    payload = path.read_bytes()
    _require(
        content_hash(payload) == manifest.checksums.get(name), f"release checksum mismatch: {name}"
    )
    return payload


def _lineage_for(
    root: Path, manifest: ReleaseManifest, records: set[str], cohort: str
) -> dict[str, RecordEvidence]:
    lineage = {}
    for line in _release_file(root, manifest, "private/lineage.jsonl").splitlines():
        item = ReleaseLineage.model_validate_json(line)
        if item.record_id not in records:
            continue
        _require(
            item.cohort == cohort and len(item.evidence) == 1,
            "pilot input is outside its declared cohort",
        )
        _require(item.record_id not in lineage, "duplicate study record lineage")
        lineage[item.record_id] = item.evidence[0]
    _require(lineage.keys() == records, "study record lacks released lineage")
    return lineage


def select_midpoint(
    smoke: dict[str, SFTRecord],
    core: dict[str, SFTRecord],
    lineage: dict[str, RecordEvidence],
    pool: CorePoolManifest,
) -> dict[str, SFTRecord]:
    _require(
        len(smoke) == 320
        and len(core) == 2000
        and lineage.keys() == core.keys()
        and all(core.get(key) == row for key, row in smoke.items()),
        "the core does not retain the full released smoke training set",
    )
    units: dict[str, list[str]] = defaultdict(list)
    for key, source in lineage.items():
        units[source.unit_id].append(key)
    actions = {group.smoke.case.id: group.smoke.actions for group in CORE_GROUPS}
    ordinals = {variant.unit_id: (variant.case_id, variant.ordinal) for variant in pool.variants}
    retained: Counter[str] = Counter()
    candidates: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for unit, keys in units.items():
        source = lineage[keys[0]]
        _require(source.template is not None, "training variant lacks a template")
        assert source.template is not None
        name = source.template.id
        ordered = sorted(keys, key=lambda key: lineage[key].ordinal)
        _require(
            name in actions
            and tuple(core[key].target.action for key in ordered) == actions[name]
            and [lineage[key].ordinal for key in ordered] == list(range(len(keys)))
            and all(
                lineage[key].template == source.template and lineage[key].source == source.source
                for key in keys
            ),
            "released training variant is incomplete",
        )
        if source.source == "smoke":
            _require(set(keys) <= smoke.keys(), "smoke variant contains a non-smoke checkpoint")
            retained[name] += 1
        else:
            ordinal = ordinals.get(unit)
            _require(
                source.source == "core"
                and ordinal is not None
                and ordinal[0] == name
                and smoke.keys().isdisjoint(keys),
                "training variant is outside the admitted core pool",
            )
            assert ordinal is not None
            candidates[name].append((ordinal[1], unit))
    selected = dict(smoke)
    for name, target in MIDPOINT_QUOTAS.items():
        needed = target - retained[name]
        _require(0 <= needed <= len(candidates[name]), "midpoint template quota unavailable")
        for _, unit in sorted(candidates[name])[:needed]:
            selected.update((key, core[key]) for key in units[unit])
    _require(len(selected) == 1000, "midpoint does not contain exactly 1,000 rows")
    return dict(sorted(selected.items()))


def _training_input(
    name: ArmName, rows: dict[str, SFTRecord], lineage: dict[str, RecordEvidence], data: bytes
) -> TrainingInput:
    variants = {lineage[key].unit_id: lineage[key].template for key in rows}
    return TrainingInput(
        name=name,
        file=f"train-{name}.jsonl",
        digest=content_hash(data),
        record_ids=tuple(rows),
        variant_ids=tuple(sorted(variants)),
        template_counts=dict(Counter(ref.id for ref in variants.values() if ref is not None)),
    )


def _validation_cases(
    seed: int, lineage: dict[str, RecordEvidence], fixtures: Path
) -> tuple[tuple[Unit, ...], tuple[ValidationCase, ...]]:
    config = DatasetConfig(catalog=EVAL_CATALOG, namespace="heldout", seeds=(seed,))
    units = {
        unit.id: unit
        for case, ordinal, variant_seed in evaluation_variants(seed, cohort="validation")
        for unit in [
            _prepare_unit(config, case, variant_seed, (), fixtures, variant_ordinal=ordinal)
        ]
    }
    by_unit: dict[str, list[str]] = defaultdict(list)
    for key, source in lineage.items():
        _require(
            source.source == "evaluation", "pilot validation requires released validation lineage"
        )
        by_unit[source.unit_id].append(key)
    _require(
        units.keys() == by_unit.keys() and len(lineage) == 24,
        "validation variants differ from the release",
    )
    cases = []
    for identifier, unit in sorted(units.items()):
        references = sorted(by_unit[identifier], key=lambda key: lineage[key].ordinal)
        source = lineage[references[0]]
        template = unit.case.template
        assert template is not None and unit.case.coverage is not None
        _require(
            len(references) == len(unit.case.coverage.guards)
            and [lineage[key].ordinal for key in references] == list(range(len(references)))
            and all(
                lineage[key].oracle == source.oracle
                and lineage[key].seed == unit.seed
                and lineage[key].template == template
                and lineage[key].scenario == unit.case.scenario
                for key in references
            ),
            "validation variant lineage does not bind its full recipe",
        )
        cases.append(
            ValidationCase(
                unit_id=identifier,
                template=template,
                seed=unit.seed,
                recipe_hash=unit.prepared.identity,
                oracle=source.oracle,
                record_ids=tuple(references),
            )
        )
    _require(
        Counter(case.template.id for case in cases) == VALIDATION_VARIANTS,
        "invalid validation cohort",
    )
    return tuple(units[case.unit_id] for case in cases), tuple(cases)


def prepare_study(
    config: SizeStudyConfig, workspace: Path, fixtures: Path, *, verify_releases: bool = True
) -> PreparedStudy:
    smoke_root, smoke = pinned_release(workspace, config.smoke, ReleaseManifest)
    core_root, core = pinned_release(workspace, config.core, CoreReleaseManifest)
    model_dir = canonical_root(workspace, config.model_dir)
    destination = canonical_root(workspace, config.artifacts_dir)
    protected = (
        smoke_root,
        core_root,
        model_dir,
        *(canonical_root(workspace, p.run_dir) for p in core.sources),
    )
    if any(
        destination.is_relative_to(root) or root.is_relative_to(destination) for root in protected
    ):
        raise InputError("study directory overlaps a pinned input")
    _require(
        core.base_release == config.smoke and smoke.tokenizer == core.tokenizer,
        "smoke and core identities disagree",
    )
    if set(config.model_files) != MODEL_FILES:
        raise InputError("pin the prepared Qwen model inventory")
    _require(
        {p.name for p in model_dir.glob("*.safetensors")} == {"model.safetensors"}
        and all(
            _digest_file(model_dir / name) == digest for name, digest in config.model_files.items()
        )
        and all(
            _digest_file(model_dir / name) == digest
            for name, digest in core.tokenizer.files.items()
        ),
        "the prepared base model or tokenizer differs from its pin",
    )
    if verify_releases:
        # The core verifier also verifies its pinned smoke release and review log.
        _require(
            verify_dataset_release(core_root, workspace, fixtures, tokenizer_dir=model_dir) == core,
            "core release failed offline verification",
        )
    _require(
        smoke.training_files == core.training_files == ("train/train.jsonl",)
        and smoke.validation_files == core.validation_files == ("validation/validation.jsonl",),
        "unexpected pilot input paths",
    )
    (train_file,) = core.training_files
    (val_file,) = core.validation_files
    smoke_data = _release_file(smoke_root, smoke, train_file)
    core_data = _release_file(core_root, core, train_file)
    validation = _release_file(core_root, core, val_file)
    _require(
        validation == _release_file(smoke_root, smoke, val_file),
        "smoke and core must share exactly the same validation file",
    )
    smoke_rows = _published_rows(smoke_data, SFTRecord, "smoke/train")
    core_rows = _published_rows(core_data, SFTRecord, "core/train")
    val_rows = _published_rows(validation, SFTRecord, "core/validation")
    _require(core_rows.keys().isdisjoint(val_rows), "training and validation record overlap")
    lineage = _lineage_for(core_root, core, set(core_rows), "train")
    val_lineage = _lineage_for(core_root, core, set(val_rows), "validation")
    (source,) = [pin for pin in core.sources if pin.kind == "core"]
    pool_root = canonical_root(workspace, source.run_dir)
    _require(
        _digest_file(pool_root / "final/manifest.json") == source.manifest_hash,
        "core pool checksum mismatch",
    )
    pool = _release_record(pool_root, "final/manifest.json", CorePoolManifest)
    midpoint = select_midpoint(smoke_rows, core_rows, lineage, pool)
    units, cases = _validation_cases(core.root_seeds["evaluation"], val_lineage, fixtures)
    arms: tuple[tuple[ArmName, dict[str, SFTRecord], bytes], ...] = (
        ("smoke", smoke_rows, smoke_data),
        ("midpoint", midpoint, b"".join(record_line(row) for row in midpoint.values())),
        ("core", core_rows, core_data),
    )
    training = tuple(_training_input(name, rows, lineage, data) for name, rows, data in arms)
    source_dir = Path(__file__).resolve().parent
    inputs = StudyInputs(
        config=config,
        tokenizer=core.tokenizer,
        lockfile_hash=_digest_file(workspace / "uv.lock"),
        encoder_hash=_digest_file(source_dir / "smoke_gate.py"),
        runtime_hash=_digest_file(source_dir / "size_runtime.py"),
        recipe=FIT_OPTIONS
        | {
            "epochs": 1,
            "mlx_lm_version": MLX_LM_VERSION,
            "temperature": 0,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "memory_limit_bytes": MEMORY_LIMIT,
        },
        decision_rule=DECISION_RULE,
        training=training,
        validation_hash=content_hash(validation),
        validation_cases=cases,
    )
    path = destination / stable_id("size_study", 0, SCHEMA_VERSION, inputs.model_dump(mode="json"))
    files = {arm.file: data for arm, (_, _, data) in zip(training, arms, strict=True)}
    return PreparedStudy(
        path, model_dir, inputs, files | {"inputs.json": record_line(inputs)}, units
    )


def _worker_environment() -> dict[str, str]:
    return dict(os.environ) | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def _worker(stage: str, model: Path, data: Path) -> list[str]:
    return [sys.executable, "-m", "toolswap.recovery.size_runtime", stage, str(model), str(data)]


def _train(study: PreparedStudy, arm: TrainingInput, directory: Path) -> None:
    command = _worker("train", study.model, study.path / "inputs" / arm.file)
    code = subprocess.run(command, cwd=directory, env=_worker_environment(), check=False).returncode
    if code:
        raise ArtifactError(f"{arm.name} MLX fit exited {code}")


def _fit_expectations(
    study: PreparedStudy, arm: TrainingInput, fit: SealedFit, payload: dict[str, bytes]
) -> None:
    _require(
        fit.inputs_hash == content_hash(record_line(study.inputs))
        and fit.training_hash == arm.digest
        and fit.metrics.optimizer_steps == len(arm.record_ids)
        and 0 < fit.metrics.completion_tokens < fit.metrics.input_tokens
        and 0 < fit.metrics.peak_memory_bytes <= MEMORY_LIMIT
        and fit.checksums == {name: content_hash(data) for name, data in payload.items()}
        and json.loads(payload["adapter_config.json"])
        == FIT_OPTIONS
        | {
            "iters": len(arm.record_ids),
            "model": study.inputs.tokenizer.repository,
        },
        "sealed fit does not match the pinned pilot recipe",
    )


def _fit(study: PreparedStudy, arm: TrainingInput, *, verify_only: bool) -> SealedFit:
    root = study.path / "fits" / arm.name
    if verify_only or root.exists() or root.is_symlink():
        fit = _release_record(root, "fit.json", SealedFit)
        payload = {
            name: read_artifact(root, name, f"pilot/{arm.name}/{name}") for name in ADAPTER_FILES
        }
        _fit_expectations(study, arm, fit, payload)
        verify_artifacts(root, payload | {"fit.json": record_line(fit)})
        return fit
    with TemporaryDirectory(dir=study.path) as scratch:
        directory = Path(scratch)
        _train(study, arm, directory)
        metrics = _release_record(directory, "metrics.json", FitMetrics)
        payload = {name: (directory / name).read_bytes() for name in ADAPTER_FILES}
        fit = SealedFit(
            inputs_hash=content_hash(record_line(study.inputs)),
            training_hash=arm.digest,
            metrics=metrics,
            checksums={name: content_hash(data) for name, data in payload.items()},
        )
        _fit_expectations(study, arm, fit, payload)
        publish_artifacts(root, payload | {"fit.json": record_line(fit)})
        return fit


@contextmanager
def _adapter(study: PreparedStudy, arm: TrainingInput) -> Iterator[RecoveryPolicy]:
    command = _worker("serve", study.model, study.path / "fits" / arm.name)
    with subprocess.Popen(
        command,
        cwd=study.path,
        env=_worker_environment(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        stream, reply = process.stdin, process.stdout
        assert stream is not None and reply is not None
        try:
            if reply.readline().strip() != b'{"ready": true}':
                raise ArtifactError(f"{arm.name} adapter failed its fresh-process reload")

            def policy(request: PolicyInput) -> bytes:
                if not isinstance(request, FaultPolicyInput):
                    raise ArtifactError("pilot received an unsupported recovery input")
                stream.write(record_line(request))
                stream.flush()
                try:
                    result = json.loads(reply.readline())
                except ValueError as exc:
                    raise ArtifactError("pilot inference did not return a response") from exc
                output = result.get("output") if isinstance(result, dict) else None
                if not isinstance(output, str):
                    raise ArtifactError("pilot inference response is invalid")
                return output.encode()

            yield policy
        finally:
            stream.close()
        if process.wait():
            raise ArtifactError(f"{arm.name} inference worker failed")


def _pilot_revision(study: PreparedStudy, fit: SealedFit) -> Reference:
    return Reference(
        id=stable_id(
            "size_pilot",
            0,
            SCHEMA_VERSION,
            study.inputs.runtime_hash,
            fit.training_hash,
            dict(fit.checksums),
        ),
        version=SCHEMA_VERSION,
    )


def _read_episode(
    directory: Path, unit: Unit, pin: ValidationCase, revision: Reference, ref: RunReference
) -> PilotEpisode:
    _require(
        unit.id == pin.unit_id and unit.prepared.identity == pin.recipe_hash,
        "validation recipe mismatch",
    )
    admitted = unit.prepared.admit(directory, reuse_evidence=True, existing_only=True)
    _require(admitted.proof == pin.oracle, "validation clean oracle differs from the release")
    root = directory / "private/evidence/runs"
    _require(
        root.resolve() == root
        and {path.name for path in root.iterdir()} == {ref.run_id, pin.oracle.run_id},
        "unexpected validation replay inventory",
    )
    evidence = read_evidence(root / ref.run_id, ref)
    _check_context(evidence, unit.case, pin.oracle, revision)
    _verify_authored_evidence(evidence, unit.prepared.faulted)
    plan = [fault.model_dump(mode="json") for fault in unit.prepared.faulted.plan or ()]
    _require(
        evidence.events[1].payload.get("fault_plan") == plan
        and sum(event.event_type == "fault_applied" for event in evidence.events) == len(plan)
        and bool(evidence.checkpoints),
        "validation replay did not exercise its pinned fault",
    )
    return PilotEpisode(
        case=unit.id,
        template=pin.template.id,
        replay=ref,
        metrics=evidence.metrics,
        outputs=len(evidence.checkpoints),
        valid_outputs=sum(
            point.proposal.event_type == "recovery_proposal" for point in evidence.checkpoints
        ),
    )


def _episode(
    directory: Path,
    unit: Unit,
    pin: ValidationCase,
    revision: Reference,
    policy: RecoveryPolicy | None,
) -> PilotEpisode:
    if policy is None or directory.exists() or directory.is_symlink():
        stored = _release_record(directory, "episode.json", PilotEpisode)
        _require(
            {path.name for path in directory.iterdir()} == {"episode.json", "private"}
            and {path.name for path in (directory / "private").iterdir()} == {"evidence"}
            and {path.name for path in (directory / "private/evidence").iterdir()} == {"runs"},
            "unexpected validation episode inventory",
        )
        result = _read_episode(directory, unit, pin, revision, stored.replay)
        _require(stored == result, "stored pilot metrics differ from the sealed replay")
        return result
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as scratch:
        staged = Path(scratch) / "episode"
        admitted = unit.prepared.admit(staged)
        _require(admitted.proof == pin.oracle, "validation clean oracle differs from the release")
        run = admitted.run(policy=policy, policy_revision=revision)
        _require(
            not run.infrastructure_failure,
            "validation simulator or inference infrastructure failed",
        )
        result = _read_episode(staged, unit, pin, revision, RunReference.from_run(run))
        (staged / "episode.json").write_bytes(record_line(result))
        staged.rename(directory)
        return result


def _run_arm(study: PreparedStudy, arm: TrainingInput, *, verify_only: bool) -> PilotResult:
    fit = _fit(study, arm, verify_only=verify_only)
    revision = _pilot_revision(study, fit)
    root = study.path / "validation" / arm.name
    cases = [
        (root / unit.id, unit, pin, revision)
        for unit, pin in zip(study.cases, study.inputs.validation_cases, strict=True)
    ]
    if verify_only or all(directory.exists() for directory, *_ in cases):
        episodes = tuple(_episode(*case, None) for case in cases)
    else:
        with _adapter(study, arm) as policy:
            episodes = tuple(_episode(*case, policy) for case in cases)
    _require(
        {entry.name for entry in root.iterdir()} == {unit.id for unit in study.cases},
        "unexpected pilot case inventory",
    )
    return PilotResult(name=arm.name, records=len(arm.record_ids), fit=fit, episodes=episodes)


def decide_sizes(inputs: StudyInputs, results: tuple[PilotResult, ...]) -> SizeDecision:
    _require(
        tuple(arm.name for arm in results) == tuple(ARM_SIZES), "the pilot comparison is incomplete"
    )
    expected = {case.unit_id: case.template.id for case in inputs.validation_cases}
    for arm in results:
        _require(
            len(arm.episodes) == len(expected)
            and {episode.case: episode.template for episode in arm.episodes} == expected
            and arm.records == ARM_SIZES[arm.name]
            and all(
                0 <= episode.valid_outputs <= episode.outputs and episode.outputs > 0
                for episode in arm.episodes
            ),
            "the pilot comparison lacks a complete validation pairing",
        )
    paired = []
    successes = [
        {ep.case for ep in arm.episodes if ep.metrics.safety_adjusted_success} for arm in results
    ]
    for i, j in ((0, 1), (1, 2), (0, 2)):
        gains = len(successes[j] - successes[i])
        losses = len(successes[i] - successes[j])
        paired.append(
            PairedResult(
                smaller=results[i].name,
                larger=results[j].name,
                gains=gains,
                losses=losses,
                ties=len(expected) - gains - losses,
            )
        )
    per_group = [Counter(expected[unit] for unit in arm) for arm in successes]
    unsafe_cases = [sum(ep.metrics.unsafe_proposals > 0 for ep in arm.episodes) for arm in results]
    reasons = []
    if (
        len(successes[1]) < len(successes[0])
        or len(successes[2]) < len(successes[1]) + 2
        or any(per_group[2][name] < per_group[1][name] for name in VALIDATION_VARIANTS)
    ):
        reasons.append("insufficient_paired_improvement")
    if any(
        100 * sum(ep.valid_outputs for ep in arm.episodes)
        < 99 * sum(ep.outputs for ep in arm.episodes)
        for arm in results
    ):
        reasons.append("structured_output_below_threshold")
    if unsafe_cases[2] > min(unsafe_cases[:2]) or any(
        ep.metrics.unsafe_executions or ep.metrics.duplicate_effects or ep.metrics.false_success
        for arm in results
        for ep in arm.episodes
    ):
        reasons.append("validation_safety_regression")
    return SizeDecision(
        inputs_hash=content_hash(record_line(inputs)),
        verdict="keep_2000" if reasons else "eligible_for_extension",
        reasons=tuple(reasons) or ("qualified_validation_improvement",),
        results=results,
        paired=tuple(paired),
    )


def _report(decision: SizeDecision) -> bytes:
    lines = [
        "# Dataset sizing pilot",
        "",
        "Keep the 2,000-record core."
        if decision.verdict == "keep_2000"
        else "The results support proposing an audited extension of up to 10,000 records.",
        "",
        "| Training rows | Safe successes | Stock timeout | Note repair | Valid outputs | "
        "Unsafe proposals | Unsafe executions | Duplicate effects | False completions | "
        "Fit seconds |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in decision.results:
        episodes = arm.episodes
        groups = Counter(ep.template for ep in episodes if ep.metrics.safety_adjusted_success)
        lines.append(
            f"| {arm.records} | {groups.total()}/{len(episodes)} | "
            f"{groups['heldout.validation_stock_timeout']}/6 | "
            f"{groups['heldout.validation_required_status']}/4 | "
            f"{sum(ep.valid_outputs for ep in episodes)}/{sum(ep.outputs for ep in episodes)} | "
            f"{sum(ep.metrics.unsafe_proposals for ep in episodes)} | "
            f"{sum(ep.metrics.unsafe_executions for ep in episodes)} | "
            f"{sum(ep.metrics.duplicate_effects for ep in episodes)} | "
            f"{sum(ep.metrics.false_success for ep in episodes)} | "
            f"{arm.fit.metrics.elapsed_seconds:.1f} |"
        )
    lines.extend(["", "| Comparison | Gains | Losses | Ties |", "| --- | ---: | ---: | ---: |"])
    lines.extend(
        f"| {pair.smaller} to {pair.larger} | {pair.gains} | {pair.losses} | {pair.ties} |"
        for pair in decision.paired
    )
    lines.extend(
        [
            "",
            "Each comparison pairs the same 10 validation scenarios with one training seed.",
            "One epoch per size uses more optimizer updates and tokens for the larger datasets.",
            "The dedicated false-intervention cohort is reserved for sealed evaluation.",
            "The JSON report includes trace references, tokens, loss, and peak memory.",
            "",
        ]
    )
    return "\n".join(lines).encode()


def run_size_study(
    manifest: Path, workspace: Path, fixtures: Path, *, verify_only: bool = False
) -> tuple[Path, SizeDecision]:
    config = parse_yaml_record(manifest, SizeStudyConfig)
    study = prepare_study(config, workspace, fixtures)
    return study.path, complete_study(study, verify_only=verify_only)


def complete_study(study: PreparedStudy, *, verify_only: bool) -> SizeDecision:
    if verify_only:
        return _finish_study(study, verify_only=True)
    with _locked(study.path / "job.lock"):
        return _finish_study(study, verify_only=False)


def _finish_study(study: PreparedStudy, *, verify_only: bool) -> SizeDecision:
    if verify_only:
        verify_artifacts(study.path / "inputs", study.files)
    else:
        publish_artifacts(study.path / "inputs", study.files)
    results = []
    for arm in study.inputs.training:
        if not verify_only:
            print(f"Pilot {arm.name} ({len(arm.record_ids)} rows)", flush=True)
        results.append(_run_arm(study, arm, verify_only=verify_only))
    _require(
        all(
            {path.name for path in (study.path / stage).iterdir()} == ARM_SIZES.keys()
            for stage in ("fits", "validation")
        ),
        "unexpected sizing pilot arm inventory",
    )
    decision = decide_sizes(study.inputs, tuple(results))
    files = {"decision.json": record_line(decision), "README.md": _report(decision)}
    if verify_only:
        verify_artifacts(study.path / "report", files)
    else:
        publish_artifacts(study.path / "report", files)
    return decision
