"""Audit and release the extended training set against the frozen smoke package."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import TypeAdapter, ValidationError, model_validator

from toolswap.config import InputError, read_authoring_json
from toolswap.contracts import (
    SCHEMA_VERSION,
    Action,
    ContentHash,
    Count,
    Identifier,
    NonEmpty,
    VersionedRecord,
)
from toolswap.determinism import content_hash
from toolswap.recovery.core_pool import (
    CoreDiscard,
    CorePoolManifest,
    core_pool_artifacts,
    summarize_tokens,
)
from toolswap.recovery.dataset import DatasetConfig, read_dataset_evidence
from toolswap.recovery.dataset_audit import (
    AuditedRow,
    AuditedSource,
    AuditFailure,
    Finding,
    LineageSource,
    ReleaseConfig,
    SourcePin,
    _record_evidence,
    canonical_root,
    read_artifact,
)
from toolswap.recovery.dataset_release import (
    _DATA_FILES,
    AuditReport,
    Environment,
    ReleaseBlocked,
    ReleaseManifest,
    ReviewBundle,
    SourceAudit,
    _data_files,
    _dataset_card,
    _release_record,
    build_release_manifest,
    checked_release_root,
    read_verified_smoke_release,
    release_files,
    scan_release_files,
    verify_release,
    verify_release_checksums,
)
from toolswap.recovery.dataset_review import (
    ReviewLog,
    ReviewPacket,
    ReviewResult,
    ReviewVote,
    blank_review_log,
    check_reviews,
    review_queue,
    scan_file,
)
from toolswap.recovery.dataset_split import SplitRow, split_dataset
from toolswap.recovery.evidence import record_line
from toolswap.recovery.smoke_cases import (
    CORE_CATALOG,
    CORE_GROUPS,
    CORE_ROOT_SEED,
    CORE_SHARDS,
    SMOKE_GROUPS,
    SmokeFamily,
)
from toolswap.recovery.smoke_gate import (
    TOKENIZER_DIRECTORY,
    SmokeTokenizer,
    TokenCounts,
    TokenSummary,
    load_smoke_tokenizer,
)
from toolswap.replay import ArtifactError, publish_artifacts, verify_artifacts

_BASE_COUNTS = {
    "train": 320,
    "validation": 24,
    "sealed_test": 16,
    "schema_shift": 12,
    "hard_negative": 40,
}
_FROZEN_FILES = frozenset(path for name, path in _DATA_FILES.items() if name != "train")
_MANIFEST = "dataset_manifest.json"
_HISTORY = "private/core_review_history.json"


class FrozenReleasePin(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    run_dir: NonEmpty
    manifest_hash: ContentHash


class ReviewRoundPin(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    path: NonEmpty
    review_hash: ContentHash


class CoreReleaseConfig(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    profile: Literal["core"]
    base_release: FrozenReleasePin
    core_source: SourcePin
    review_rounds: tuple[ReviewRoundPin, ...] = ()
    release_dir: NonEmpty = "artifacts/dataset-releases"

    @model_validator(mode="after")
    def validate_sources(self) -> Self:
        if self.core_source.kind != "core":
            raise ValueError("the core profile requires a core source job")
        if len({round_.review_hash for round_ in self.review_rounds}) != len(self.review_rounds):
            raise ValueError("duplicate core review round")
        return self


class CoreQuota(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    case_id: Identifier
    family: SmokeFamily
    target_variants: Count
    accepted_variants: Count
    accepted_records: Count


class InheritedReview(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    audit_hash: ContentHash
    vote: ReviewVote


class CoreAuditReport(AuditReport):
    profile: Literal["core"] = "core"
    base_release: FrozenReleasePin
    quotas: tuple[CoreQuota, ...]
    selected_variants: tuple[Identifier, ...]
    discarded: tuple[CoreDiscard, ...]
    token_counts: TokenSummary
    gate_findings: tuple[Finding, ...]
    inherited_reviews: tuple[InheritedReview, ...] = ()

    @property
    def findings(self) -> tuple[Finding, ...]:
        return super().findings + self.gate_findings


class CoreReviewBundle(ReviewBundle):
    audit: CoreAuditReport


class CoreReviewHistory(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    rounds: tuple[ReviewLog, ...]


class CoreReleaseManifest(ReleaseManifest):
    profile: Literal["core"] = "core"
    base_release: FrozenReleasePin
    quotas: tuple[CoreQuota, ...]
    token_counts: TokenSummary


@dataclass(frozen=True)
class CoreInputs:
    base_rows: tuple[SplitRow, ...]
    frozen_files: dict[str, bytes]
    base_packets: tuple[ReviewPacket, ...]
    base_reviews: ReviewLog
    base_tokens: tuple[TokenCounts, ...]
    sources: tuple[AuditedSource, ...]
    pool: CorePoolManifest


@dataclass(frozen=True)
class CoreSelection:
    rows: tuple[AuditedRow, ...]
    units: tuple[str, ...]
    quotas: tuple[CoreQuota, ...]
    discarded: tuple[CoreDiscard, ...]
    tokens: tuple[TokenCounts, ...]


@dataclass(frozen=True)
class AuditedCore:
    config: CoreReleaseConfig
    inputs: CoreInputs
    rows: tuple[SplitRow, ...]
    report: CoreAuditReport
    packets: tuple[ReviewPacket, ...]
    history: CoreReviewHistory

    def reviews(self) -> CoreReviewBundle:
        if self.report.findings:
            raise ReleaseBlocked(self.report.findings)
        inherited = defaultdict(list)
        for receipt in self.report.inherited_reviews:
            inherited[receipt.vote.unit_id].append(receipt.vote)
        pending = blank_review_log(self.report.digest, self.packets)
        log = ReviewLog(
            audit_hash=self.report.digest,
            reviews=tuple(
                vote
                for placeholder in pending.reviews
                for vote in inherited.get(placeholder.unit_id, [placeholder])
            ),
        )
        return CoreReviewBundle(audit=self.report, packets=self.packets, review_log=log)


_CONFIG_ADAPTER = TypeAdapter(ReleaseConfig | CoreReleaseConfig)
_MANIFEST_ADAPTER = TypeAdapter(ReleaseManifest | CoreReleaseManifest)


def parse_release_config(path: Path) -> ReleaseConfig | CoreReleaseConfig:
    return _CONFIG_ADAPTER.validate_json(read_authoring_json(path))


def audit_core_pool(
    pin: SourcePin, workspace: Path, fixtures: Path, tokenizer: SmokeTokenizer
) -> AuditedSource:
    root = canonical_root(workspace, pin.run_dir)
    name = "final/manifest.json"
    data = read_artifact(root, name, "core/final/manifest.json")
    if content_hash(data) != pin.manifest_hash:
        raise AuditFailure("manifest_checksum_mismatch", "core/final/manifest.json")
    manifest = _release_record(root, name, CorePoolManifest)
    if (
        manifest.catalog != CORE_CATALOG
        or manifest.root_seed != CORE_ROOT_SEED
        or manifest.shard_count != CORE_SHARDS
        or manifest.tokenizer != tokenizer.identity
    ):
        raise AuditFailure("invalid_core_pool_identity", "core/final/manifest.json")
    config = DatasetConfig(catalog=CORE_CATALOG, seeds=(CORE_ROOT_SEED,), shard_count=CORE_SHARDS)
    try:
        results = read_dataset_evidence(
            root, fixtures, config, manifest.work_hash, manifest.unit_count
        )
        resolved_hash = content_hash(
            read_artifact(root, "private/config/resolved.json", "core/private/config/resolved.json")
        )
        rebuilt, files = core_pool_artifacts(results, manifest.work_hash, resolved_hash, tokenizer)
        if rebuilt != manifest:
            raise AuditFailure("core_pool_replay_mismatch", "core/final/manifest.json")
        verify_artifacts(
            root / "final", {"manifest.json": data, "train.jsonl": files["final/train.jsonl"]}
        )
        verify_artifacts(
            root / "private/lineage", {"records.jsonl": files["private/lineage/records.jsonl"]}
        )
    except (InputError, OSError, ValidationError) as exc:
        raise AuditFailure("invalid_sealed_core_replay", "core") from exc
    units = {result.unit.id: result for result in results}
    rows = []
    for variant in manifest.variants:
        result = units[variant.unit_id]
        assert result.family is not None
        for checkpoint in result.decisions:
            row = checkpoint.row
            assert row is not None
            link = LineageSource(
                unit_id=variant.unit_id,
                ordinal=checkpoint.label.ordinal,
                label_hash=content_hash(record_line(checkpoint.label)),
            )
            evidence, accepted_hash = _record_evidence(row, link, result, "core")
            rows.append(AuditedRow(row, (evidence,), result.family, accepted_hash))
    return AuditedSource(pin, root, manifest, tuple(rows))


def _read_inputs(
    config: CoreReleaseConfig, workspace: Path, fixtures: Path, tokenizer_dir: Path | None
) -> CoreInputs:
    base_root = canonical_root(workspace, config.base_release.run_dir)
    if (
        content_hash(read_artifact(base_root, _MANIFEST, "base_release"))
        != config.base_release.manifest_hash
    ):
        raise AuditFailure("frozen_manifest_mismatch", "base_release")
    base = read_verified_smoke_release(base_root, workspace, fixtures)
    files = {
        path: read_artifact(base_root, path, f"base_release/{path}")
        for path in _DATA_FILES.values()
    }
    if base.manifest.counts.cohorts != _BASE_COUNTS or _data_files(base.candidate.rows) != files:
        raise AuditFailure("invalid_core_smoke_base", "base_release")
    hard_negatives = Counter(
        row.audited.sources[0].scenario
        for row in base.candidate.rows
        if row.cohort == "hard_negative"
    )
    expected = {
        group.case.scenario: 10 for group in SMOKE_GROUPS if group.family == "hard_negative"
    }
    if hard_negatives != expected:
        raise AuditFailure("invalid_frozen_hard_negatives", "base_release")
    tokenizer = load_smoke_tokenizer(tokenizer_dir or workspace / TOKENIZER_DIRECTORY)
    if tokenizer.identity != base.manifest.tokenizer:
        raise AuditFailure("core_tokenizer_mismatch", "base_release")
    base_tokens = []
    for row in base.candidate.rows:
        if row.cohort == "train":
            count = tokenizer.measure(row.audited.row)
            if isinstance(count, str):
                raise AuditFailure("frozen_training_tokenization", row.record_id)
            base_tokens.append(count)
    source = audit_core_pool(config.core_source, workspace, fixtures, tokenizer)
    assert isinstance(source.manifest, CorePoolManifest)
    return CoreInputs(
        base.candidate.rows,
        {name: files[name] for name in sorted(_FROZEN_FILES)},
        base.candidate.reviews().packets,
        base.reviews,
        tuple(base_tokens),
        (*base.candidate.sources, source),
        source.manifest,
    )


def _select(inputs: CoreInputs, excluded: frozenset[str]) -> CoreSelection:
    def key(row: AuditedRow) -> bytes:
        return record_line(row.row.input)

    base_training = [item.audited for item in inputs.base_rows if item.cohort == "train"]
    base_units: dict[str, set[str]] = defaultdict(set)
    for row in base_training:
        for link in row.sources:
            assert link.template is not None
            base_units[link.template.id].add(link.unit_id)
    source = inputs.sources[-1]
    by_unit: dict[str, list[AuditedRow]] = defaultdict(list)
    for row in source.rows:
        by_unit[row.sources[0].unit_id].append(row)
    seen = {key(row): row.accepted_hash for row in base_training}
    selected: list[AuditedRow] = []
    selected_units = []
    tokens = list(inputs.base_tokens)
    quotas = []
    discarded = list(inputs.pool.rejections)
    for group in CORE_GROUPS:
        case_id = group.smoke.case.id
        retained = len(base_units[case_id])
        if retained != group.smoke.quotas[0]:
            raise AuditFailure("unexpected_frozen_template_quota", case_id)
        count = retained
        for variant in inputs.pool.variants:
            if variant.case_id != case_id:
                continue
            if variant.unit_id in excluded:
                discarded.append(
                    CoreDiscard(unit_id=variant.unit_id, case_id=case_id, reason="review_excluded")
                )
                continue
            if count == group.target:
                continue
            rows = by_unit[variant.unit_id]
            keys = {key(row): row.accepted_hash for row in rows}
            overlap = keys.keys() & seen.keys()
            if overlap or len(keys) != len(rows):
                conflict = any(keys[k] != seen[k] for k in overlap)
                discarded.append(
                    CoreDiscard(
                        unit_id=variant.unit_id,
                        case_id=case_id,
                        reason="conflicting_labels" if conflict else "duplicate_input",
                    )
                )
                continue
            seen.update(keys)
            selected.extend(rows)
            selected_units.append(variant.unit_id)
            tokens.extend(record.tokens for record in variant.records)
            count += 1
        quotas.append(
            CoreQuota(
                case_id=case_id,
                family=group.smoke.family,
                target_variants=group.target,
                accepted_variants=count,
                accepted_records=count * len(group.smoke.actions),
            )
        )
    return CoreSelection(
        tuple(selected), tuple(selected_units), tuple(quotas), tuple(discarded), tuple(tokens)
    )


def _receipt_key(vote: ReviewVote) -> tuple[str, str, str]:
    return vote.unit_id, vote.evidence_hash, vote.reviewer or ""


def _candidate(
    config: CoreReleaseConfig,
    inputs: CoreInputs,
    excluded: frozenset[str],
    receipts: dict[tuple[str, str, str], InheritedReview],
    history: CoreReviewHistory,
) -> AuditedCore:
    selected = _select(inputs, excluded)
    rows, report = split_dataset((*[row.audited for row in inputs.base_rows], *selected.rows))
    files = _data_files(rows)
    ordinary = [
        Finding(code="core_quota_shortfall", artifact=quota.case_id)
        for quota in selected.quotas
        if quota.accepted_variants != quota.target_variants
    ]
    for name, data in inputs.frozen_files.items():
        if files[name] != data:
            ordinary.append(Finding(code="frozen_partition_changed", artifact=name))
    if not ordinary:
        actions: Counter[Action] = Counter()
        families: Counter[SmokeFamily] = Counter()
        for group in CORE_GROUPS:
            for action in group.smoke.actions:
                actions[action] += group.target
                families[group.smoke.family] += group.target
        if report.counts.training_actions != actions or report.counts.training_families != families:
            ordinary.append(Finding(code="core_coverage_mismatch", artifact="train"))
    privacy = tuple(
        finding
        for name, data in sorted(files.items())
        for finding in scan_file(name, data, model_facing=True)
    )
    queue: tuple[ReviewPacket, ...] = ()
    inherited: tuple[InheritedReview, ...] = ()
    if not ordinary and not report.findings and not privacy:
        new_rows = tuple(row for row in rows if row.audited.sources[0].source == "core")
        near_units = {unit for pair in report.near_duplicates for unit in pair.units}
        base_near = tuple(
            row
            for row in inputs.base_rows
            if any(link.unit_id in near_units for link in row.audited.sources)
        )
        packets = {packet.unit_id: packet for packet in inputs.base_packets}
        packets.update(
            (packet.unit_id, packet)
            for packet in review_queue(base_near, report, inputs.sources, 0, sample=False)
        )
        packets.update(
            (packet.unit_id, packet) for packet in review_queue(new_rows, report, inputs.sources, 0)
        )
        queue = tuple(packets[unit] for unit in sorted(packets))
        digests = {packet.unit_id: packet.digest for packet in queue}
        inherited = tuple(
            receipt
            for _, receipt in sorted(receipts.items())
            if digests.get(receipt.vote.unit_id) == receipt.vote.evidence_hash
        )
    audit = CoreAuditReport(
        config_hash=content_hash(record_line(config)),
        sources=tuple(
            SourceAudit(
                pin=source.pin,
                expected_records=source.manifest.record_count,
                checked_records=len({row.row.record_id for row in source.rows}),
                checked_variants=len({link.unit_id for row in source.rows for link in row.sources}),
            )
            for source in inputs.sources
        ),
        records_checked=sum(source.manifest.record_count for source in inputs.sources),
        split=report,
        privacy=privacy,
        evidence_findings=(),
        base_release=config.base_release,
        quotas=selected.quotas,
        selected_variants=selected.units,
        discarded=selected.discarded,
        token_counts=summarize_tokens(selected.tokens),
        gate_findings=tuple(ordinary),
        inherited_reviews=inherited,
    )
    return AuditedCore(config, inputs, rows, audit, queue, history)


def _review_history(config: CoreReleaseConfig, workspace: Path) -> CoreReviewHistory:
    logs = []
    for pin in config.review_rounds:
        path = canonical_root(workspace, pin.path)
        try:
            log = ReviewLog.model_validate_json(read_artifact(path.parent, path.name, pin.path))
        except ValidationError as exc:
            raise AuditFailure("invalid_core_review_round", pin.path) from exc
        logs.append(log)
    return CoreReviewHistory(rounds=tuple(logs))


def _review_outcome(candidate: AuditedCore, log: ReviewLog) -> ReviewResult:
    bundle = candidate.reviews()
    votes = set(log.reviews)
    missing = tuple(
        Finding(code="missing_inherited_review", artifact=receipt.vote.unit_id)
        for receipt in candidate.report.inherited_reviews
        if receipt.vote not in votes
    )
    if missing:
        raise ReleaseBlocked(missing)
    return check_reviews(log, bundle.audit.digest, bundle.packets)


def _apply_history(
    config: CoreReleaseConfig, inputs: CoreInputs, history: CoreReviewHistory
) -> AuditedCore:
    if len(history.rounds) != len(config.review_rounds):
        raise AuditFailure("core_review_history_mismatch", _HISTORY)
    exclusions: set[str] = set()
    receipts = {
        _receipt_key(vote): InheritedReview(audit_hash=inputs.base_reviews.audit_hash, vote=vote)
        for vote in inputs.base_reviews.reviews
        if vote.verdict == "approve"
    }
    for i, (pin, log) in enumerate(zip(config.review_rounds, history.rounds, strict=True)):
        if content_hash(record_line(log)) != pin.review_hash:
            raise AuditFailure("core_review_round_checksum_mismatch", pin.path)
        prior = config.model_copy(update={"review_rounds": config.review_rounds[:i]})
        prior_history = CoreReviewHistory(rounds=history.rounds[:i])
        state = _candidate(prior, inputs, frozenset(exclusions), receipts, prior_history)
        result = _review_outcome(state, log)
        invalid = tuple(finding for finding in result.findings if finding.code != "missing_review")
        if invalid:
            raise ReleaseBlocked(invalid)
        selected = set(state.report.selected_variants)
        assert state.report.split is not None
        for unit in result.excluded:
            affected = {unit} & selected
            if not affected:
                affected = {
                    item
                    for pair in state.report.split.near_duplicates
                    if unit in pair.units
                    for item in pair.units
                    if item in selected
                }
            if not affected:
                raise ReleaseBlocked((Finding(code="frozen_review_conflict", artifact=unit),))
            exclusions.update(affected)
        if not result.excluded:
            raise ReleaseBlocked(
                (Finding(code="core_review_round_has_no_exclusion", artifact=pin.path),)
            )
        approved = set(result.approved)
        for vote in log.reviews:
            if vote.unit_id in approved and vote.verdict == "approve":
                receipts.setdefault(
                    _receipt_key(vote), InheritedReview(audit_hash=log.audit_hash, vote=vote)
                )
    return _candidate(config, inputs, frozenset(exclusions), receipts, history)


def audit_core_dataset(
    config: CoreReleaseConfig, workspace: Path, fixtures: Path, *, tokenizer_dir: Path | None = None
) -> AuditedCore:
    inputs = _read_inputs(config, workspace, fixtures, tokenizer_dir)
    return _apply_history(config, inputs, _review_history(config, workspace))


def _package_core(
    candidate: AuditedCore,
    reviews: ReviewLog,
    workspace: Path,
    environment: Environment,
    *,
    audit_revision: str | None = None,
) -> tuple[CoreReleaseManifest, dict[str, bytes]]:
    outcome = _review_outcome(candidate, reviews)
    if outcome.findings:
        raise ReleaseBlocked(outcome.findings)
    if outcome.excluded:
        raise ReleaseBlocked(
            tuple(
                Finding(code="core_review_reselection_required", artifact=unit)
                for unit in outcome.excluded
            )
        )
    assert candidate.report.split is not None
    counts = candidate.report.split.counts
    card = _dataset_card(counts, outcome, profile="core") + (
        b"\nThe training split includes the 320 reviewed smoke rows and 1,680 additional rows. "
        b"The validation and sealed evaluation files match the pinned smoke release "
        b"byte-for-byte.\n"
    )
    files = release_files(
        candidate.rows, candidate.config, candidate.report, reviews, outcome, card
    )
    files[_HISTORY] = record_line(candidate.history)
    plain = build_release_manifest(
        files,
        candidate.inputs.sources,
        counts,
        candidate.inputs.pool.tokenizer,
        workspace,
        environment,
        audit_revision=audit_revision,
    )
    manifest = CoreReleaseManifest(
        **plain.model_dump(),
        base_release=candidate.config.base_release,
        quotas=candidate.report.quotas,
        token_counts=candidate.report.token_counts,
    )
    files[_MANIFEST] = record_line(manifest)
    scan_release_files(files)
    return manifest, files


def publish_core_release(
    config: CoreReleaseConfig,
    reviews: ReviewLog,
    workspace: Path,
    fixtures: Path,
    *,
    tokenizer_dir: Path | None = None,
) -> tuple[Path, CoreReleaseManifest]:
    workspace = workspace.resolve()
    root = canonical_root(workspace, config.release_dir)
    frozen = canonical_root(workspace, config.base_release.run_dir)
    core = audit_core_dataset(config, workspace, fixtures, tokenizer_dir=tokenizer_dir)
    if root.is_relative_to(frozen) or any(
        root.is_relative_to(source.root) or source.root.is_relative_to(root)
        for source in core.inputs.sources
    ):
        raise InputError("core release directory overlaps pinned evidence")
    manifest, files = _package_core(core, reviews, workspace, Environment.current())
    folder = root / manifest.release_id
    publish_artifacts(folder, files)
    return folder, manifest


def verify_dataset_release(
    folder: Path, workspace: Path, fixtures: Path, *, tokenizer_dir: Path | None = None
) -> ReleaseManifest:
    workspace = workspace.resolve()
    root = checked_release_root(folder, workspace)
    data = read_artifact(root, _MANIFEST, _MANIFEST)
    try:
        stored = _MANIFEST_ADAPTER.validate_json(data)
    except ValidationError as exc:
        raise AuditFailure("invalid_release_schema", _MANIFEST) from exc
    if not isinstance(stored, CoreReleaseManifest):
        return verify_release(root, workspace, fixtures)
    if record_line(stored) != data:
        raise AuditFailure("noncanonical_release_artifact", _MANIFEST)
    config = _release_record(root, "private/release_config.json", CoreReleaseConfig)
    if root != canonical_root(workspace, config.release_dir) / stored.release_id:
        raise AuditFailure("release_identity_mismatch", _MANIFEST)
    verify_release_checksums(root, stored, frozenset({_HISTORY}))
    reviews = _release_record(root, "private/review_log.json", ReviewLog)
    history = _release_record(root, _HISTORY, CoreReviewHistory)
    environment = _release_record(root, "environment.json", Environment)
    inputs = _read_inputs(config, workspace, fixtures, tokenizer_dir)
    core = _apply_history(config, inputs, history)
    manifest, files = _package_core(
        core, reviews, workspace, environment, audit_revision=stored.audit_revision
    )
    if manifest != stored:
        raise AuditFailure("release_manifest_mismatch", _MANIFEST)
    try:
        verify_artifacts(root, files)
    except ArtifactError as exc:
        raise AuditFailure("release_inventory_mismatch", _MANIFEST) from exc
    return stored
