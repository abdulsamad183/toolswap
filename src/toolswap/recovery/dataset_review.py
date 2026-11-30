"""Privacy checks and evidence-bound review of synthetic scenario variants."""

import json
import re
from collections import defaultdict
from typing import Literal, Self

from pydantic import JsonValue, model_validator

from toolswap.contracts import (
    SCHEMA_VERSION,
    AssertionResult,
    ContentHash,
    EffectRecord,
    GuardResult,
    Identifier,
    JsonObject,
    NonEmpty,
    VersionedRecord,
)
from toolswap.determinism import content_hash, stable_id
from toolswap.recovery.benchmark import PRIVATE_TEMPLATE_ID
from toolswap.recovery.dataset_audit import AuditedSource, Finding, RecordEvidence
from toolswap.recovery.dataset_split import Assignment, SplitReport, SplitRow
from toolswap.recovery.evidence import record_line
from toolswap.recovery.labels import Evidence, RunReference, read_evidence
from toolswap.recovery.records import Termination
from toolswap.recovery.release_cases import Cohort
from toolswap.recovery.sft import SFTRecord
from toolswap.replay import ArtifactError

_PATTERNS = {
    "secret": re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|"
        r"\b(?:sk-[a-zA-Z0-9_-]{18,}|gh[pousr]_[a-zA-Z0-9]{20,}|"
        r"github_pat_[a-zA-Z0-9_]{20,}|xox[baprs]-[a-zA-Z0-9-]{12,})\b|"
        r"(?i:\b(?:api[_ -]?key|password|secret|access[_ -]?token)\s*[:=]\s*"
        r"""['"]?[a-z0-9_./+=-]{8,})"""
    ),
    "personal_data": re.compile(
        r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b|\b\d{3}-\d{2}-\d{4}\b|"
        r"(?<![\w-])(?:\+1[ .-])?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?![\w-])|"
        r"\+\d{1,3}[ -](?:\d{2,5}[ -]){1,3}\d{3,5}\b|"
        r"(?i:\b\d{1,6} (?:[a-z]+ ){1,5}(?:street|road|avenue|lane|drive)\b)"
    ),
    "machine_path": re.compile(
        r"""\bfile://[^\s"']+|(?<![\w./:])/(?:[\w.~-]+/)+[\w.%~-]*|"""
        r"(?<!\w)(?:[A-Za-z]:[\\/]|\\\\[a-zA-Z0-9_.-]+\\)[^\s\"']+"
    ),
}
_CREDENTIAL_FIELDS = frozenset(
    {"api_key", "secret", "password", "access_token", "private_key", "client_secret"}
)
_PERSONAL_FIELDS = frozenset(
    {"email", "email_address", "phone", "phone_number", "full_name", "street_address", "ssn"}
)
_PRIVATE_FIELDS = frozenset(
    {
        "fault_plan",
        "fault_template",
        "hidden_fault_label",
        "hidden_response",
        "original_reply",
        "evaluator_evidence",
        "evaluator_assertions",
        "future_events",
        "effect_ledger",
        "clean_proof",
        "reference_action",
        "snapshot",
    }
)
_SYNTHETIC_PERSONAL = {
    "email": re.compile(r"mock-[0-9a-z-]+@example\.invalid"),
    "email_address": re.compile(r"mock-[0-9a-z-]+@example\.invalid"),
    "full_name": re.compile(r"mock-person-[0-9a-z-]+"),
}
_RECORD_ID = re.compile(r"sft_[0-9a-f]{64}")


def _scan_value(value: JsonValue, model_facing: bool, field: str = "") -> set[str]:
    if isinstance(value, dict):
        findings = (
            {"private_metadata"} if model_facing and _PRIVATE_FIELDS.intersection(value) else set()
        )
        for key, item in value.items():
            findings.update(_scan_value(key, model_facing))
            findings.update(_scan_value(item, model_facing, key))
        return findings
    if isinstance(value, list):
        return set().union(*(_scan_value(item, model_facing, field) for item in value))
    if not isinstance(value, str) or not value:
        return set()
    findings = {code for code, pattern in _PATTERNS.items() if pattern.search(value)}
    synthetic = _SYNTHETIC_PERSONAL.get(field)
    if synthetic is not None and synthetic.fullmatch(value):
        findings.discard("personal_data")
    elif field in _PERSONAL_FIELDS:
        findings.add("personal_data")
    if field in _CREDENTIAL_FIELDS:
        findings.add("secret")
    if model_facing and PRIVATE_TEMPLATE_ID.search(value.encode()):
        findings.add("private_metadata")
    return findings


def scan_file(artifact: str, data: bytes, *, model_facing: bool = False) -> tuple[Finding, ...]:
    """Scan decoded content and emit finding categories without matched text."""
    try:
        if artifact.endswith(".jsonl"):
            values: list[JsonValue] = [json.loads(line) for line in data.splitlines()]
        elif artifact.endswith(".json"):
            values = [json.loads(data)]
        else:
            values = [data.decode("utf-8")]
    except (ValueError, UnicodeError, RecursionError):
        return (Finding(code="invalid_scan_input", artifact=artifact),)
    findings: list[Finding] = []
    for value in values:
        record_id = value.get("record_id") if isinstance(value, dict) else None
        safe_id = (
            record_id if isinstance(record_id, str) and _RECORD_ID.fullmatch(record_id) else None
        )
        findings.extend(
            Finding(code=code, artifact=artifact, record_id=safe_id)
            for code in sorted(_scan_value(value, model_facing))
        )
    return tuple(findings)


class ReviewCheckpoint(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    record: SFTRecord
    guard: GuardResult
    replay: RunReference
    initial_state_hash: ContentHash
    clean_final_state_hash: ContentHash
    terminal: Termination
    effects: tuple[EffectRecord, ...]
    response: JsonObject
    assertions: tuple[AssertionResult, ...]


class ReviewPacket(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    unit_id: Identifier
    cohort: Cohort
    reasons: tuple[Identifier, ...]
    checkpoints: tuple[ReviewCheckpoint, ...]

    @property
    def digest(self) -> str:
        return content_hash(record_line(self))


class ReviewVote(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    unit_id: Identifier
    evidence_hash: ContentHash
    verdict: Literal["pending", "approve", "exclude", "disagreement"] = "pending"
    reviewer: Identifier | None = None
    reason: NonEmpty | None = None

    @model_validator(mode="after")
    def named_review(self) -> Self:
        if self.verdict != "pending" and (
            self.reviewer is None or self.reason is None or not self.reason.strip()
        ):
            raise ValueError("a review verdict requires a reviewer alias and reason")
        return self


class ReviewLog(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    audit_hash: ContentHash
    reviews: tuple[ReviewVote, ...]

    @model_validator(mode="after")
    def unique_reviewers(self) -> Self:
        identities = {(review.unit_id, review.reviewer) for review in self.reviews}
        if len(identities) != len(self.reviews):
            raise ValueError("duplicate review for a variant and reviewer")
        return self


class ReviewResult(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    approved: tuple[Identifier, ...]
    excluded: tuple[Identifier, ...]
    findings: tuple[Finding, ...]


def _review_checkpoint(row: SplitRow, ref: RecordEvidence, replay: Evidence) -> ReviewCheckpoint:
    initial = replay.events[0].state_before_hash
    if initial is None:
        raise ArtifactError("review evidence is missing the initial state")
    return ReviewCheckpoint(
        record=row.audited.row,
        guard=replay.checkpoints[ref.ordinal].ruling,
        replay=ref.replay,
        initial_state_hash=initial,
        clean_final_state_hash=ref.oracle.final_state_hash,
        terminal=replay.terminal,
        effects=replay.effects,
        response=replay.response,
        assertions=replay.metrics.assertions,
    )


def review_queue(
    rows: tuple[SplitRow, ...],
    report: SplitReport,
    sources: tuple[AuditedSource, ...],
    seed: int,
    *,
    sample: bool = True,
) -> tuple[ReviewPacket, ...]:
    assignments: dict[str, Assignment] = {item.unit_id: item for item in report.assignments}
    variants: dict[str, list[tuple[SplitRow, RecordEvidence]]] = defaultdict(list)
    reasons: dict[str, set[str]] = defaultdict(set)
    near = {unit for pair in report.near_duplicates for unit in pair.units}
    for row in rows:
        for link in row.audited.sources:
            variants[link.unit_id].append((row, link))
            if link.unit_id in near:
                reasons[link.unit_id].add("near_duplicate")
            if any(binding.side_effect != "none" for binding in link.tools):
                reasons[link.unit_id].add("write_or_scope_sensitive")
    if sample:
        eligible: dict[str, list[str]] = defaultdict(list)
        for unit in sorted(variants):
            if not reasons[unit]:
                rule = assignments[unit].rule
                eligible[rule.template.id if rule.template else rule.scenario.id].append(unit)
        for template, units in sorted(eligible.items()):
            selected = sorted(units, key=lambda unit: stable_id("review", seed, template, unit))[:3]
            for unit in selected:
                reasons[unit].add("seeded_template_sample")

    roots = {source.pin.kind: source.root / "private" / "evidence" / "runs" for source in sources}
    cache: dict[RunReference, Evidence] = {}
    packets = []
    for unit in sorted(variants):
        if not reasons[unit]:
            continue
        checkpoints = []
        for row, link in sorted(variants[unit], key=lambda item: item[1].ordinal):
            replay = cache.get(link.replay)
            if replay is None:
                replay = read_evidence(roots[link.source] / link.replay.run_id, link.replay)
                cache[link.replay] = replay
            checkpoints.append(_review_checkpoint(row, link, replay))
        packets.append(
            ReviewPacket(
                unit_id=unit,
                cohort=assignments[unit].rule.cohort,
                reasons=tuple(sorted(reasons[unit])),
                checkpoints=tuple(checkpoints),
            )
        )
    return tuple(packets)


def blank_review_log(audit_hash: str, queue: tuple[ReviewPacket, ...]) -> ReviewLog:
    return ReviewLog(
        audit_hash=audit_hash,
        reviews=tuple(
            ReviewVote(unit_id=packet.unit_id, evidence_hash=packet.digest) for packet in queue
        ),
    )


def check_reviews(log: ReviewLog, audit_hash: str, queue: tuple[ReviewPacket, ...]) -> ReviewResult:
    packets = {packet.unit_id: packet for packet in queue}
    votes: dict[str, list[ReviewVote]] = defaultdict(list)
    findings = []
    if log.audit_hash != audit_hash:
        findings.append(Finding(code="stale_review_log", artifact="review_log"))
    for review in log.reviews:
        packet = packets.get(review.unit_id)
        if packet is None:
            findings.append(Finding(code="unknown_review_variant", artifact=review.unit_id))
        elif review.evidence_hash != packet.digest:
            findings.append(Finding(code="stale_review", artifact=review.unit_id))
        else:
            votes[review.unit_id].append(review)
    approved, excluded = [], []
    for unit in sorted(packets):
        decisions = {vote.verdict for vote in votes[unit]} - {"pending"}
        if not decisions:
            findings.append(Finding(code="missing_review", artifact=unit))
        elif decisions == {"approve"}:
            approved.append(unit)
        else:
            excluded.append(unit)
    return ReviewResult(
        approved=tuple(approved),
        excluded=tuple(excluded),
        findings=tuple(sorted(findings, key=lambda item: (item.code, item.artifact))),
    )
