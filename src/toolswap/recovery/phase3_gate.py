"""Seal the data, coverage, and sizing evidence handed to the model phase."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from toolswap.config import InputError, parse_yaml_record
from toolswap.contracts import (
    SCHEMA_VERSION,
    Action,
    ContentHash,
    Count,
    Identifier,
    NonEmpty,
    RecoveryDecision,
    Reference,
    VersionedRecord,
)
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.benchmark import SCRIPT_REVISION, OracleProof
from toolswap.recovery.core_release import CoreReleaseManifest, FrozenReleasePin
from toolswap.recovery.coverage import REQUIRED_CASES, CoverageCase, verify_required_coverage
from toolswap.recovery.dataset import verify_smoke_dataset
from toolswap.recovery.dataset_audit import SourcePin, canonical_root
from toolswap.recovery.dataset_release import ReleaseLineage, ReleaseManifest, _release_record
from toolswap.recovery.dataset_review import ReviewLog
from toolswap.recovery.evidence import record_line
from toolswap.recovery.labels import (
    Label,
    LabelCase,
    RunReference,
    _check_context,
    _verify_authored_evidence,
    read_evidence,
)
from toolswap.recovery.scenarios import PreparedBenchmark, prepare_benchmark
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.size_study import (
    PreparedStudy,
    SizeDecision,
    SizeStudyConfig,
    _digest_file,
    _release_file,
    _require,
    complete_study,
    pinned_release,
    prepare_study,
)
from toolswap.replay import ScenarioRun, publish_artifacts, verify_artifacts

FROZEN_COUNTS = {"validation": 24, "sealed_test": 16, "schema_shift": 12, "hard_negative": 40}
_SPLIT = "private/split_policy.json"
_REVIEW_LOG = "private/review_log.json"
_SEAL = "phase3-manifest.json"
_PROTOCOL_FILES = (
    "benchmark.py",
    "controller.py",
    "coverage.py",
    "dataset_split.py",
    "faults.py",
    "guard.py",
    "labels.py",
    "records.py",
    "release_cases.py",
    "scenarios.py",
    "sft.py",
    "smoke_cases.py",
    "verifier.py",
)


class Phase3Config(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    study_manifest: NonEmpty
    artifacts_dir: NonEmpty = "artifacts/dataset-phase3"


class ReleaseHandoff(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    release: FrozenReleasePin
    training: dict[str, ContentHash]
    validation: dict[str, ContentHash]
    sealed_evaluation: dict[str, ContentHash]
    counts: dict[Identifier, Count]
    review_log_hash: ContentHash
    approved_by: dict[Identifier, Count]


class FrozenVersions(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    scenarios: tuple[Reference, ...]
    recipes: dict[Identifier, ContentHash]
    tool_contracts: dict[str, ContentHash]
    fault_templates: tuple[Reference, ...]
    fault_transforms: tuple[Reference, ...]
    schemas: dict[Identifier, ContentHash]
    protocol_files: dict[str, ContentHash]


class CoverageEvidence(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    template: Reference
    recipe_hash: ContentHash
    clean: OracleProof
    replay: RunReference


class Phase3Report(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    gate_id: Identifier
    study: NonEmpty
    size_decision_hash: ContentHash
    size_decision: Literal["keep_2000", "eligible_for_extension"]
    smoke_source: SourcePin
    smoke: ReleaseHandoff
    core: ReleaseHandoff
    split_policy_hash: ContentHash
    versions: FrozenVersions
    coverage: tuple[CoverageEvidence, ...]
    fault_families: tuple[Literal["runtime", "contract", "observation", "write"], ...]
    recovery_actions: tuple[Action, ...]
    delegated_review: NonEmpty
    checksums: dict[str, ContentHash]


def _handoff(pin: FrozenReleasePin, root: Path, manifest: ReleaseManifest) -> ReleaseHandoff:
    data = _release_file(root, manifest, _REVIEW_LOG)
    reviews = ReviewLog.model_validate_json(data)
    votes = Counter(vote.reviewer for vote in reviews.reviews if vote.reviewer is not None)
    _require(
        all(vote.verdict == "approve" for vote in reviews.reviews)
        and len(votes) > 0
        and sum(votes.values()) == len(reviews.reviews),
        "the phase gate requires resolved approvals",
    )
    return ReleaseHandoff(
        release=pin,
        training={
            f"{pin.run_dir}/{name}": manifest.checksums[name] for name in manifest.training_files
        },
        validation={
            f"{pin.run_dir}/{name}": manifest.checksums[name] for name in manifest.validation_files
        },
        sealed_evaluation={
            f"{pin.run_dir}/{name}": manifest.checksums[name]
            for name in manifest.sealed_evaluation_files
        },
        counts={key: value for key, value in manifest.counts.cohorts.items()},
        review_log_hash=content_hash(data),
        approved_by=dict(votes),
    )


def verify_frozen_releases(
    smoke_root: Path,
    smoke: ReleaseManifest,
    core_root: Path,
    core: CoreReleaseManifest,
) -> str:
    _require(
        smoke.counts.cohorts == FROZEN_COUNTS | {"train": 320}
        and core.counts.cohorts == FROZEN_COUNTS | {"train": 2000}
        and smoke.training_files == core.training_files
        and smoke.validation_files == core.validation_files
        and smoke.sealed_evaluation_files == core.sealed_evaluation_files,
        "release counts or split file lists differ from the frozen phase inputs",
    )
    for name in (*smoke.validation_files, *smoke.sealed_evaluation_files, _SPLIT):
        _require(
            _release_file(smoke_root, smoke, name) == _release_file(core_root, core, name),
            f"frozen release file changed: {name}",
        )
    for name in smoke.training_files:
        base = set(_release_file(smoke_root, smoke, name).splitlines())
        expanded = set(_release_file(core_root, core, name).splitlines())
        _require(
            len(base) == 320 and len(expanded) == 2000 and base <= expanded,
            "core training does not preserve the exact smoke rows",
        )
    return core.checksums[_SPLIT]


def _freeze_versions(root: Path, manifest: CoreReleaseManifest) -> FrozenVersions:
    lineage = _release_file(root, manifest, "private/lineage.jsonl")
    scenarios: set[Reference] = set()
    recipes: dict[str, str] = {}
    tools: dict[str, str] = {}
    templates: set[Reference] = set()
    transforms: set[Reference] = set()
    for line in lineage.splitlines():
        for link in ReleaseLineage.model_validate_json(line).evidence:
            scenarios.add(link.scenario)
            _require(
                recipes.setdefault(link.unit_id, link.oracle.recipe_hash)
                == link.oracle.recipe_hash,
                "a released variant has more than one recipe",
            )
            if link.template is not None:
                templates.add(link.template)
            transforms.update(fault.transform for fault in link.faults)
            for tool in link.tools:
                key = f"{tool.tool.id}@{tool.tool.version}"
                _require(
                    tools.setdefault(key, tool.contract_hash) == tool.contract_hash,
                    "a tool revision has more than one contract",
                )

    def order(ref: Reference) -> tuple[str, str]:
        return ref.id, ref.version

    source = Path(__file__).resolve().parent
    return FrozenVersions(
        scenarios=tuple(sorted(scenarios, key=order)),
        recipes=recipes,
        tool_contracts=tools,
        fault_templates=tuple(sorted(templates, key=order)),
        fault_transforms=tuple(sorted(transforms, key=order)),
        schemas={
            name: content_hash(canonical_json(model.model_json_schema()))
            for name, model in (
                ("label", Label),
                ("sft_record", SFTRecord),
                ("recovery_decision", RecoveryDecision),
            )
        },
        protocol_files={name: _digest_file(source / name) for name in _PROTOCOL_FILES},
    )


def _prepare_coverage(case: CoverageCase, fixtures: Path) -> PreparedBenchmark:
    return prepare_benchmark(
        case.manifest().model_copy(update={"artifacts_dir": "evidence"}),
        fixtures,
        namespace=case.template.namespace,
        template=case.template.reference,
    )


def _run_coverage(directory: Path, fixtures: Path) -> tuple[CoverageEvidence, ...]:
    refs = []
    for case in REQUIRED_CASES:
        prepared = _prepare_coverage(case, fixtures)
        admitted = prepared.admit(directory, reuse_evidence=True)
        run = admitted.run()
        refs.append(
            CoverageEvidence(
                template=case.template.reference,
                recipe_hash=prepared.identity,
                clean=admitted.proof,
                replay=RunReference.from_run(run),
            )
        )
    return tuple(refs)


def verify_phase_coverage(
    directory: Path,
    fixtures: Path,
    refs: tuple[CoverageEvidence, ...],
) -> dict[str, bytes]:
    _require(
        tuple(ref.template for ref in refs)
        == tuple(case.template.reference for case in REQUIRED_CASES),
        "required phase coverage rows are missing or reordered",
    )
    root = directory / "evidence/runs"
    expected = {run for ref in refs for run in (ref.clean.run_id, ref.replay.run_id)}
    _require(
        root.resolve() == root and {p.name for p in root.iterdir()} == expected,
        "unexpected phase coverage evidence inventory",
    )
    results = []
    for case, ref in zip(REQUIRED_CASES, refs, strict=True):
        prepared = _prepare_coverage(case, fixtures)
        admitted = prepared.admit(directory, reuse_evidence=True, existing_only=True)
        _require(
            prepared.identity == ref.recipe_hash and admitted.proof == ref.clean,
            "required coverage clean proof or recipe differs",
        )
        path = root / ref.replay.run_id
        sealed = read_evidence(path, ref.replay)
        _check_context(
            sealed,
            LabelCase(case.template.manifest.scenario, case.template.namespace, case),
            ref.clean,
            SCRIPT_REVISION,
        )
        _verify_authored_evidence(sealed, prepared.faulted)
        results.append(
            (
                case,
                ScenarioRun(
                    path,
                    sealed.metrics.task_success,
                    sealed.terminal.state_hash,
                    ref.replay.trace_hash,
                ),
            )
        )
    verify_required_coverage(results)
    return {
        p.relative_to(directory).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


def _gate_files(report: Phase3Report, evidence: dict[str, bytes]) -> dict[str, bytes]:
    note = (
        "# Phase 3 dataset gate\n\n"
        "Verified the released smoke and core datasets and all eight required recovery cases.\n\n"
        f"The sizing decision is `{report.size_decision}`.\n\n"
        f"{report.delegated_review}\n\n"
        "Use the manifest's explicit training and validation file lists in the next phase.\n"
        "The manifest also records the sealed evaluation inventory and the pinned recipes.\n"
    ).encode()
    return evidence | {_SEAL: record_line(report), "README.md": note}


def _report(
    workspace: Path,
    study: PreparedStudy,
    decision: SizeDecision,
    destination: Path,
    smoke: ReleaseHandoff,
    core: ReleaseHandoff,
    smoke_source: SourcePin,
    split_hash: str,
    versions: FrozenVersions,
    refs: tuple[CoverageEvidence, ...],
    files: dict[str, bytes],
) -> Phase3Report:
    return Phase3Report(
        gate_id=destination.name,
        study=study.path.relative_to(workspace).as_posix(),
        size_decision_hash=content_hash(record_line(decision)),
        size_decision=decision.verdict,
        smoke_source=smoke_source,
        smoke=smoke,
        core=core,
        split_policy_hash=split_hash,
        versions=versions,
        coverage=refs,
        fault_families=("runtime", "contract", "observation", "write"),
        recovery_actions=tuple(sorted(Action)),
        delegated_review=(
            "The core review log preserves 159 approvals under abdul and records 456 "
            "owner-authorized delegated replay approvals under codex."
        ),
        checksums={path: content_hash(data) for path, data in files.items()},
    )


def phase3_gate(
    manifest: Path, workspace: Path, fixtures: Path, *, verify_only: bool = False
) -> tuple[Path, Phase3Report]:
    config = parse_yaml_record(manifest, Phase3Config)
    study_config = parse_yaml_record(
        canonical_root(workspace, config.study_manifest), SizeStudyConfig
    )
    study = prepare_study(study_config, workspace, fixtures)
    decision = complete_study(study, verify_only=True)
    smoke_root, smoke = pinned_release(workspace, study_config.smoke, ReleaseManifest)
    core_root, core = pinned_release(workspace, study_config.core, CoreReleaseManifest)
    split_hash = verify_frozen_releases(smoke_root, smoke, core_root, core)
    smoke_handoff = _handoff(study_config.smoke, smoke_root, smoke)
    core_handoff = _handoff(study_config.core, core_root, core)
    _require(
        smoke_handoff.approved_by == {"abdul": 139}
        and core_handoff.approved_by == {"abdul": 159, "codex": 456},
        "phase review provenance differs from the pinned releases",
    )
    (smoke_source,) = [source for source in smoke.sources if source.kind == "smoke"]
    source_root = canonical_root(workspace, smoke_source.run_dir)
    _require(
        _digest_file(source_root / "final/manifest.json") == smoke_source.manifest_hash,
        "original smoke generation checksum mismatch",
    )
    _require(
        verify_smoke_dataset(source_root, fixtures, study.model).record_count == 360,
        "original smoke generation did not verify 360 records",
    )
    versions = _freeze_versions(core_root, core)
    root = canonical_root(workspace, config.artifacts_dir)
    protected = (
        smoke_root,
        core_root,
        study.path.parent,
        study.model,
        *(canonical_root(workspace, pin.run_dir) for pin in core.sources),
    )
    if any(root.is_relative_to(path) or path.is_relative_to(root) for path in protected):
        raise InputError("phase gate directory overlaps an input")
    destination = root / stable_id(
        "phase3_gate",
        0,
        SCHEMA_VERSION,
        content_hash(record_line(decision)),
        content_hash(record_line(versions)),
        content_hash(record_line(config)),
    )
    reading = verify_only or destination.exists() or destination.is_symlink()
    if reading:
        stored = _release_record(destination, _SEAL, Phase3Report)
        refs = stored.coverage
        evidence = verify_phase_coverage(destination, fixtures, refs)
    else:
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as scratch:
            staged = Path(scratch)
            refs = _run_coverage(staged, fixtures)
            evidence = verify_phase_coverage(staged, fixtures, refs)
    report = _report(
        workspace,
        study,
        decision,
        destination,
        smoke_handoff,
        core_handoff,
        smoke_source,
        split_hash,
        versions,
        refs,
        evidence,
    )
    files = _gate_files(report, evidence)
    if reading:
        verify_artifacts(destination, files)
    else:
        publish_artifacts(destination, files)
    return destination, report
