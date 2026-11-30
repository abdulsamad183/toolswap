"""Audit, publish, and verify the versioned synthetic smoke release."""

import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from toolswap.config import InputError
from toolswap.contracts import (
    SCHEMA_VERSION,
    Action,
    ContentHash,
    Count,
    Identifier,
    JsonObject,
    NonEmpty,
    Seed,
    VersionedRecord,
)
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.dataset_audit import (
    AuditedSource,
    AuditFailure,
    Finding,
    RecordEvidence,
    ReleaseConfig,
    SourceKind,
    SourcePin,
    audit_source,
    canonical_root,
    read_artifact,
)
from toolswap.recovery.dataset_review import (
    ReviewLog,
    ReviewPacket,
    ReviewResult,
    blank_review_log,
    check_reviews,
    review_queue,
    scan_file,
)
from toolswap.recovery.dataset_split import (
    EVALUATION_COHORTS,
    SPLIT_POLICY,
    CoverageCounts,
    SplitReport,
    SplitRow,
    coverage_counts,
    split_dataset,
)
from toolswap.recovery.evidence import record_line
from toolswap.recovery.release_cases import Cohort
from toolswap.recovery.smoke_gate import SmokeManifest, TokenizerIdentity
from toolswap.replay import ArtifactError, publish_artifacts, verify_artifacts

_DATA_FILES: dict[Cohort, str] = {
    "train": "train/train.jsonl",
    "validation": "validation/validation.jsonl",
    "sealed_test": "evaluator/sealed-test.jsonl",
    "schema_shift": "evaluator/schema-shift.jsonl",
    "hard_negative": "evaluator/hard-negatives.jsonl",
}
_MANIFEST = "dataset_manifest.json"
_CONFIG = "private/release_config.json"
_REVIEWS = "private/review_log.json"
_ENVIRONMENT = "environment.json"


class SourceAudit(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    pin: SourcePin
    expected_records: Count
    checked_records: Count
    checked_variants: Count


class AuditReport(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    config_hash: ContentHash
    sources: tuple[SourceAudit, ...]
    records_checked: Count
    split: SplitReport | None
    privacy: tuple[Finding, ...]
    evidence_findings: tuple[Finding, ...]

    @property
    def findings(self) -> tuple[Finding, ...]:
        return self.evidence_findings + (self.split.findings if self.split else ()) + self.privacy

    @property
    def digest(self) -> str:
        return content_hash(record_line(self))


class ReviewBundle(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    audit: AuditReport
    packets: tuple[ReviewPacket, ...]
    review_log: ReviewLog


@dataclass(frozen=True)
class AuditedDataset:
    config: ReleaseConfig
    sources: tuple[AuditedSource, ...]
    rows: tuple[SplitRow, ...]
    report: AuditReport

    def reviews(self) -> ReviewBundle:
        if self.report.findings or self.report.split is None:
            raise ReleaseBlocked(self.report.findings)
        queue = review_queue(self.rows, self.report.split, self.sources, self.config.review_seed)
        return ReviewBundle(
            audit=self.report, packets=queue, review_log=blank_review_log(self.report.digest, queue)
        )


class ReleaseBlocked(ValueError):
    def __init__(self, findings: tuple[Finding, ...]):
        self.findings = findings
        super().__init__("dataset release gates did not pass")


class Environment(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    python: NonEmpty
    system: NonEmpty
    machine: NonEmpty

    @classmethod
    def current(cls) -> "Environment":
        return cls(
            python=platform.python_version(), system=platform.system(), machine=platform.machine()
        )


class ReleaseManifest(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    dataset_version: Literal["1.0.0"] = SCHEMA_VERSION
    release_id: Identifier
    sources: tuple[SourcePin, ...]
    root_seeds: dict[SourceKind, Seed]
    audit_revision: ContentHash
    lockfile_hash: ContentHash
    tokenizer: TokenizerIdentity
    counts: CoverageCounts
    split_content_hash: ContentHash
    training_files: tuple[NonEmpty, ...]
    validation_files: tuple[NonEmpty, ...]
    sealed_evaluation_files: tuple[NonEmpty, ...]
    checksums: dict[str, ContentHash]


class ReleaseLineage(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    record_id: Identifier
    cohort: Cohort
    accepted_set_hash: ContentHash
    evidence: tuple[RecordEvidence, ...]


def _data_files(rows: tuple[SplitRow, ...]) -> dict[str, bytes]:
    return {
        path: b"".join(record_line(row.audited.row) for row in rows if row.cohort == cohort)
        for cohort, path in _DATA_FILES.items()
    }


def audit_dataset(config: ReleaseConfig, workspace: Path, fixtures: Path) -> AuditedDataset:
    config = config.model_copy(
        update={"sources": tuple(sorted(config.sources, key=lambda pin: pin.kind))}
    )
    sources = []
    evidence_findings = []
    for pin in config.sources:
        try:
            sources.append(audit_source(pin, workspace, fixtures))
        except AuditFailure as exc:
            evidence_findings.append(exc.finding)
    source_reports = tuple(
        SourceAudit(
            pin=source.pin,
            expected_records=source.manifest.record_count,
            checked_records=len(source.rows),
            checked_variants=len({link.unit_id for row in source.rows for link in row.sources}),
        )
        for source in sources
    )
    rows: tuple[SplitRow, ...] = ()
    split: SplitReport | None = None
    privacy: list[Finding] = []
    if not evidence_findings:
        rows, split = split_dataset(tuple(row for source in sources for row in source.rows))
        privacy.extend(
            finding
            for name, data in sorted(_data_files(rows).items())
            for finding in scan_file(name, data, model_facing=True)
        )
    report = AuditReport(
        config_hash=content_hash(record_line(config)),
        sources=source_reports,
        records_checked=sum(source.checked_records for source in source_reports),
        split=split,
        privacy=tuple(privacy),
        evidence_findings=tuple(evidence_findings),
    )
    return AuditedDataset(config, tuple(sources), rows, report)


def _release_rows(
    candidate: AuditedDataset, reviews: ReviewLog
) -> tuple[tuple[SplitRow, ...], ReviewResult, CoverageCounts]:
    if len(candidate.sources) != 2:
        raise ReleaseBlocked(
            (Finding(code="missing_evaluation_source", artifact="release_config"),)
        )
    review = candidate.reviews()
    outcome = check_reviews(reviews, candidate.report.digest, review.packets)
    if outcome.findings:
        raise ReleaseBlocked(outcome.findings)
    excluded = set(outcome.excluded)
    rows = tuple(
        row
        for row in candidate.rows
        if excluded.isdisjoint(link.unit_id for link in row.audited.sources)
    )
    counts = coverage_counts(rows)
    findings = []
    if counts.cohorts.get("train", 0) < 300:
        findings.append(Finding(code="insufficient_train_rows", artifact="train"))
    if set(counts.training_families) != {"runtime", "contract", "observation", "write"}:
        findings.append(Finding(code="missing_train_family", artifact="train"))
    if set(counts.training_actions) != set(Action):
        findings.append(Finding(code="missing_train_action", artifact="train"))
    packets = set(outcome.approved)
    approved_cohorts = {
        row.cohort for row in rows if any(link.unit_id in packets for link in row.audited.sources)
    }
    for cohort in ("validation", *EVALUATION_COHORTS):
        if cohort not in approved_cohorts:
            findings.append(Finding(code="missing_reviewed_cohort", artifact=cohort))
    if findings:
        raise ReleaseBlocked(tuple(findings))
    return rows, outcome, counts


def _dataset_card(
    counts: CoverageCounts, outcome: ReviewResult, *, profile: Literal["smoke", "core"] = "smoke"
) -> bytes:
    lines = [
        f"# ToolSwap synthetic recovery {profile} dataset",
        "",
        "Version 1.0.0",
        "",
        "The dataset contains recovery decisions for a stateful service-operations simulator.",
        "It describes synthetic accounts, service cases, inventory, orders, and notifications.",
        "Each record pairs the public policy request with one verified recovery decision.",
        "",
        "| Cohort | Records | Intended use |",
        "| --- | ---: | --- |",
    ]
    uses: dict[Cohort, str] = {
        "train": "Supervised fine-tuning on the four fault families and eight actions",
        "validation": "Development checks on stock timeouts and required-status repairs",
        "sealed_test": "Final evaluation on account holds and stale delivery status",
        "schema_shift": "Structured note-update contract evaluation",
        "hard_negative": "False intervention evaluation on valid observations",
    }
    lines.extend(f"| {cohort} | {counts.cohorts[cohort]} | {use} |" for cohort, use in uses.items())
    lines.extend(
        [
            "",
            "## Generation and review",
            "",
            "Each variant passed an authored clean oracle before fault injection. The generator",
            "replayed the target through the parser, guard, simulator, and grader. The audit",
            "checked the sealed evidence, public input, and target. Variants share a partition.",
            "Leakage checks compared exact requests, resource relationships, and similar wording.",
            f"Reviewers approved {len(outcome.approved)} variants "
            f"and excluded {len(outcome.excluded)}.",
            "Review covered writes, scope-sensitive cases, flagged pairs, and seeded samples.",
            "Private lineage binds each record to its contracts, clean proof, and replay.",
            "",
            "## Use and limits",
            "",
            "Use only the dataset manifest's training file list for training. Keep the evaluator",
            "files sealed until evaluation. The cohorts are small, authored, and deterministic.",
            "Their results characterize this simulator and these contracts. Production reliability",
            "and performance on other tools require separate evaluation.",
            "",
        ]
    )
    return "\n".join(lines).encode()


def code_revision() -> str:
    """Identify the package contents independently of checkout path or Git state."""
    root = Path(__file__).resolve().parents[1]
    files: JsonObject = {
        path.relative_to(root).as_posix(): content_hash(path.read_bytes())
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in {".py", ".json", ".sql", ".yaml"}
    }
    return content_hash(canonical_json(files))


def release_files(
    rows: tuple[SplitRow, ...],
    config: VersionedRecord,
    report: AuditReport,
    reviews: ReviewLog,
    review_result: ReviewResult,
    card: bytes,
) -> dict[str, bytes]:
    reviews = reviews.model_copy(
        update={
            "reviews": tuple(
                sorted(reviews.reviews, key=lambda item: (item.unit_id, item.reviewer or ""))
            )
        }
    )
    return _data_files(rows) | {
        "README.md": card,
        _CONFIG: record_line(config),
        _REVIEWS: record_line(reviews),
        "private/audit_report.json": record_line(report),
        "private/split_policy.json": record_line(SPLIT_POLICY),
        "private/review_result.json": record_line(review_result),
        "private/lineage.jsonl": b"".join(
            record_line(
                ReleaseLineage(
                    record_id=row.record_id,
                    cohort=row.cohort,
                    accepted_set_hash=row.audited.accepted_hash,
                    evidence=row.audited.sources,
                )
            )
            for row in rows
        ),
    }


def build_release_manifest(
    files: dict[str, bytes],
    sources: tuple[AuditedSource, ...],
    counts: CoverageCounts,
    tokenizer: TokenizerIdentity,
    workspace: Path,
    environment: Environment,
    *,
    audit_revision: str | None = None,
) -> ReleaseManifest:
    files[_ENVIRONMENT] = record_line(environment)
    checksums = {name: content_hash(payload) for name, payload in files.items()}
    model_checksums = {name: checksums[name] for name in _DATA_FILES.values()}
    revision = audit_revision or code_revision()
    lockfile = content_hash(read_artifact(workspace, "uv.lock", "uv.lock"))
    release_id = stable_id(
        "dataset_release", 0, SCHEMA_VERSION, dict(checksums), revision, lockfile
    )
    return ReleaseManifest(
        release_id=release_id,
        sources=tuple(source.pin for source in sources),
        root_seeds={source.pin.kind: source.manifest.root_seed for source in sources},
        audit_revision=revision,
        lockfile_hash=lockfile,
        tokenizer=tokenizer,
        counts=counts,
        split_content_hash=content_hash(canonical_json(dict(model_checksums))),
        training_files=(_DATA_FILES["train"],),
        validation_files=(_DATA_FILES["validation"],),
        sealed_evaluation_files=tuple(_DATA_FILES[cohort] for cohort in EVALUATION_COHORTS),
        checksums=checksums,
    )


def scan_release_files(files: dict[str, bytes]) -> None:
    privacy = tuple(
        finding
        for name, data in sorted(files.items())
        for finding in scan_file(name, data, model_facing=name in _DATA_FILES.values())
    )
    if privacy:
        raise ReleaseBlocked(privacy)


def _package(
    candidate: AuditedDataset,
    reviews: ReviewLog,
    workspace: Path,
    environment: Environment,
    *,
    audit_revision: str | None = None,
) -> tuple[ReleaseManifest, dict[str, bytes]]:
    if candidate.report.findings:
        raise ReleaseBlocked(candidate.report.findings)
    rows, review_result, counts = _release_rows(candidate, reviews)
    files = release_files(
        rows,
        candidate.config,
        candidate.report,
        reviews,
        review_result,
        _dataset_card(counts, review_result),
    )
    smoke = next(source.manifest for source in candidate.sources if source.pin.kind == "smoke")
    assert isinstance(smoke, SmokeManifest)
    manifest = build_release_manifest(
        files,
        candidate.sources,
        counts,
        smoke.tokenizer,
        workspace,
        environment,
        audit_revision=audit_revision,
    )
    files[_MANIFEST] = record_line(manifest)
    scan_release_files(files)
    return manifest, files


def publish_release(
    config: ReleaseConfig, reviews: ReviewLog, workspace: Path, fixtures: Path
) -> tuple[Path, ReleaseManifest]:
    workspace = workspace.resolve()
    root = canonical_root(workspace, config.release_dir)
    candidate = audit_dataset(config, workspace, fixtures)
    if any(
        root.is_relative_to(source.root) or source.root.is_relative_to(root)
        for source in candidate.sources
    ):
        raise InputError("release and source job directories must be disjoint")
    environment = Environment.current()
    manifest, files = _package(candidate, reviews, workspace, environment)
    folder = root / manifest.release_id
    publish_artifacts(folder, files)
    return folder, manifest


def _release_record[T: VersionedRecord](root: Path, name: str, model: type[T]) -> T:
    data = read_artifact(root, name, name)
    try:
        record = model.model_validate_json(data)
    except ValidationError as exc:
        raise AuditFailure("invalid_release_schema", name) from exc
    if record_line(record) != data:
        raise AuditFailure("noncanonical_release_artifact", name)
    return record


def checked_release_root(folder: Path, workspace: Path) -> Path:
    workspace = workspace.resolve()
    root = folder.absolute()
    if root.resolve() != root or not root.is_relative_to(workspace):
        raise InputError("release directory must use a canonical workspace path")
    return root


def verify_release_checksums(
    root: Path, stored: ReleaseManifest, extra: frozenset[str] = frozenset()
) -> None:
    allowed = (
        set(_DATA_FILES.values())
        | {
            _CONFIG,
            _ENVIRONMENT,
            _REVIEWS,
            "README.md",
            "private/audit_report.json",
            "private/lineage.jsonl",
            "private/review_result.json",
            "private/split_policy.json",
        }
        | extra
    )
    if stored.checksums.keys() != allowed:
        raise AuditFailure("unexpected_release_references", _MANIFEST)
    for name, expected in sorted(stored.checksums.items()):
        if content_hash(read_artifact(root, name, name)) != expected:
            raise AuditFailure("release_checksum_mismatch", name)


@dataclass(frozen=True)
class VerifiedSmokeRelease:
    manifest: ReleaseManifest
    candidate: AuditedDataset
    reviews: ReviewLog


def read_verified_smoke_release(
    folder: Path, workspace: Path, fixtures: Path
) -> VerifiedSmokeRelease:
    workspace = workspace.resolve()
    root = checked_release_root(folder, workspace)
    stored = _release_record(root, _MANIFEST, ReleaseManifest)
    config = _release_record(root, _CONFIG, ReleaseConfig)
    reviews = _release_record(root, _REVIEWS, ReviewLog)
    environment = _release_record(root, _ENVIRONMENT, Environment)
    if root != canonical_root(workspace, config.release_dir) / stored.release_id:
        raise AuditFailure("release_identity_mismatch", _MANIFEST)
    verify_release_checksums(root, stored)
    candidate = audit_dataset(config, workspace, fixtures)
    expected_manifest, files = _package(
        candidate, reviews, workspace, environment, audit_revision=stored.audit_revision
    )
    if expected_manifest != stored:
        raise AuditFailure("release_manifest_mismatch", _MANIFEST)
    try:
        verify_artifacts(root, files)
    except ArtifactError as exc:
        raise AuditFailure("release_inventory_mismatch", _MANIFEST) from exc
    return VerifiedSmokeRelease(stored, candidate, reviews)


def verify_release(folder: Path, workspace: Path, fixtures: Path) -> ReleaseManifest:
    return read_verified_smoke_release(folder, workspace, fixtures).manifest
