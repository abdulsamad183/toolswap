"""Freeze release assignments and compare public requests across partitions."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from itertools import combinations
from typing import Literal, cast

from pydantic import JsonValue

from toolswap.contracts import (
    SCHEMA_VERSION,
    Action,
    ContentHash,
    Count,
    Identifier,
    JsonObject,
    Reference,
    VersionedRecord,
)
from toolswap.determinism import canonical_json, content_hash
from toolswap.recovery.dataset_audit import AuditedRow, Finding
from toolswap.recovery.evidence import record_line
from toolswap.recovery.records import FaultPolicyInput
from toolswap.recovery.release_cases import EVALUATION_RECIPES, Cohort
from toolswap.recovery.smoke_cases import SMOKE_GROUPS, SmokeFamily

type Partition = Literal["train", "validation", "sealed_evaluation"]
EVALUATION_COHORTS: tuple[Cohort, ...] = ("sealed_test", "schema_shift", "hard_negative")
_MOCK_ID = re.compile(
    r"(?<![\w-])(?:mock-(?P<kind>account|case|part|message)-[a-z0-9-]+|"
    r"(?P<generated>work_order|notification|reservation)_[0-9a-f]{64})(?![\w-])"
)
_WORD = re.compile(r"[a-z0-9_]+")
_FILLER = frozenset({"a", "an", "and", "for", "is", "of", "please", "the", "to"})


class SplitRule(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    scenario: Reference
    template: Reference | None
    wording: Identifier
    cohort: Cohort


class SplitPolicy(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    rules: tuple[SplitRule, ...]
    sealed_transforms: tuple[Identifier, ...]
    sealed_tools: tuple[Reference, ...]


_SMOKE_WORDING = {
    "train.read_timeout": "account_verification",
    "train.read_rate_limit": "account_verification",
    "train.conflicting_read": "account_verification",
    "train.truncated_read": "account_verification",
    "train.deprecated_lookup": "account_verification",
    "train.note_rename": "replace_existing_note",
    "train.unknown_required_field": "replace_existing_note",
    "train.verified_replacement": "schedule_replacement",
    "train.confirm_retry": "schedule_replacement",
    "train.partial_reservation": "schedule_replacement",
    "service_ops.benchmark_empty": "list_closed_cases",
    "service_ops.benchmark_queued": "queued_update_status",
    "service_ops.benchmark_high_quantity": "approved_reservation",
    "service_ops.benchmark_unfamiliar_version": "account_verification_latest_revision",
}

SPLIT_POLICY = SplitPolicy(
    rules=(
        *(
            SplitRule(
                scenario=group.case.scenario,
                template=group.case.template,
                wording=_SMOKE_WORDING[group.case.id],
                cohort="hard_negative" if group.family == "hard_negative" else "train",
            )
            for group in SMOKE_GROUPS
        ),
        *(
            SplitRule(
                scenario=recipe.template.manifest.scenario,
                template=recipe.template.reference,
                wording=recipe.wording,
                cohort=recipe.cohort,
            )
            for recipe in EVALUATION_RECIPES
        ),
    ),
    sealed_transforms=("change_type", "stale", "unavailable"),
    sealed_tools=(Reference(id="cases.update", version="5.0.0"),),
)


def partition(cohort: Cohort) -> Partition:
    if cohort == "train" or cohort == "validation":
        return cohort
    return "sealed_evaluation"


class Assignment(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    unit_id: Identifier
    rule: SplitRule


class Duplicate(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    input_hash: ContentHash
    disposition: Literal["collapsed", "conflicting_labels"]
    records: tuple[Identifier, ...]


class NearDuplicate(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    records: tuple[Identifier, Identifier]
    units: tuple[Identifier, ...]


class CoverageCounts(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    cohorts: dict[Cohort, Count]
    families: dict[SmokeFamily, Count]
    actions: dict[Action, Count]
    training_families: dict[SmokeFamily, Count]
    training_actions: dict[Action, Count]


@dataclass(frozen=True)
class SplitRow:
    audited: AuditedRow
    cohort: Cohort

    @property
    def record_id(self) -> str:
        return self.audited.row.record_id


class SplitReport(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    policy_hash: ContentHash
    assignments: tuple[Assignment, ...]
    duplicates: tuple[Duplicate, ...]
    near_duplicates: tuple[NearDuplicate, ...]
    findings: tuple[Finding, ...]
    counts: CoverageCounts


def coverage_counts(rows: tuple[SplitRow, ...]) -> CoverageCounts:
    train = tuple(row for row in rows if row.cohort == "train")
    return CoverageCounts(
        cohorts=dict(Counter(row.cohort for row in rows)),
        families=dict(Counter(row.audited.family for row in rows)),
        actions=dict(Counter(row.audited.row.target.action for row in rows)),
        training_families=dict(Counter(row.audited.family for row in train)),
        training_actions=dict(Counter(row.audited.row.target.action for row in train)),
    )


def normalized_request(request: FaultPolicyInput) -> JsonObject:
    """Alpha-rename authored resource IDs and request keys in observation order."""
    observations = (*request.history, request.observation)
    keys = {
        key
        for observation in observations
        for key in (
            observation.call.request_key,
            observation.call.arguments.get("idempotency_key"),
            (observation.result or {}).get("idempotency_key"),
        )
        if isinstance(key, str) and key
    }
    authored_keys = "|".join(
        re.escape(key) for key in sorted(keys, key=lambda key: (-len(key), key))
    )
    pattern = _MOCK_ID
    if authored_keys:
        pattern = re.compile(rf"{_MOCK_ID.pattern}|(?<![\w-])(?P<request>{authored_keys})(?![\w-])")
    aliases: dict[str, str] = {}
    counts: Counter[str] = Counter()

    def alias(match: re.Match[str]) -> str:
        original = match[0]
        if original not in aliases:
            kind = match["kind"] or match["generated"] or "request_key"
            counts[kind] += 1
            aliases[original] = f"{{{kind}_{counts[kind]}}}"
        return aliases[original]

    def normalize(value: JsonValue) -> JsonValue:
        if isinstance(value, str):
            return pattern.sub(alias, value)
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize(value[key]) for key in sorted(value)}
        return value

    public = request.model_dump(mode="json")
    public["history"] = normalize(public["history"])
    public["observation"] = normalize(public["observation"])
    public["constraints"] = normalize(public["constraints"])
    public["task"] = " ".join(pattern.sub(alias, request.task).casefold().split())
    return public


def _same_context(rows: tuple[SplitRow, ...], findings: list[Finding]) -> tuple[NearDuplicate, ...]:
    by_context: dict[str, list[tuple[SplitRow, str, str]]] = defaultdict(list)
    for row in rows:
        normalized = normalized_request(row.audited.row.input)
        digest = content_hash(canonical_json(normalized))
        task = cast(str, normalized.pop("task"))
        context = content_hash(canonical_json(normalized))
        by_context[context].append((row, digest, task))

    near = []
    for group in by_context.values():
        for (left, left_hash, left_task), (right, right_hash, right_task) in combinations(group, 2):
            if partition(left.cohort) == partition(right.cohort):
                continue
            if left_hash == right_hash:
                findings.append(
                    Finding(
                        code="semantic_input_collision",
                        artifact=left.record_id,
                        record_id=right.record_id,
                    )
                )
                continue
            left_words = [word for word in _WORD.findall(left_task) if word not in _FILLER]
            right_words = [word for word in _WORD.findall(right_task) if word not in _FILLER]
            if SequenceMatcher(None, left_words, right_words, autojunk=False).ratio() >= 0.78:
                units = {item.unit_id for row in (left, right) for item in row.audited.sources}
                near.append(
                    NearDuplicate(
                        records=(left.record_id, right.record_id), units=tuple(sorted(units))
                    )
                )
    return tuple(sorted(near, key=lambda item: item.records))


def split_dataset(
    audited: tuple[AuditedRow, ...], policy: SplitPolicy = SPLIT_POLICY
) -> tuple[tuple[SplitRow, ...], SplitReport]:
    rules = {(rule.scenario, rule.template): rule for rule in policy.rules}
    assignments: dict[str, Assignment] = {}
    boundaries: dict[tuple[str, str], set[Partition]] = defaultdict(set)
    findings: list[Finding] = []
    by_input: dict[str, list[SplitRow]] = defaultdict(list)
    for item in sorted(audited, key=lambda value: (value.row.record_id, value.sources[0].unit_id)):
        record_id = item.row.record_id
        cohorts: set[Cohort] = set()
        for source in item.sources:
            rule = rules.get((source.scenario, source.template))
            if rule is None:
                findings.append(
                    Finding(code="unknown_split_rule", artifact=source.unit_id, record_id=record_id)
                )
                continue
            cohorts.add(rule.cohort)
            assignment = Assignment(unit_id=source.unit_id, rule=rule)
            if assignments.setdefault(source.unit_id, assignment) != assignment:
                findings.append(
                    Finding(code="variant_split", artifact=source.unit_id, record_id=record_id)
                )
            location = partition(rule.cohort)
            boundaries["scenario", rule.scenario.id].add(location)
            boundaries["wording", rule.wording].add(location)
            if rule.template is not None:
                boundaries["template", rule.template.id].add(location)
            if location != "sealed_evaluation":
                reserved = any(
                    fault.transform.id in policy.sealed_transforms for fault in source.faults
                )
                reserved_tool = any(binding.tool in policy.sealed_tools for binding in source.tools)
                if reserved or reserved_tool:
                    findings.append(
                        Finding(
                            code="reserved_evaluation_revision",
                            artifact=source.unit_id,
                            record_id=record_id,
                        )
                    )
        if len(cohorts) != 1:
            findings.append(
                Finding(code="record_split_mismatch", artifact=record_id, record_id=record_id)
            )
            continue
        input_hash = content_hash(canonical_json(item.row.input.model_dump(mode="json")))
        by_input[input_hash].append(SplitRow(item, cohorts.pop()))

    for (kind, identity), locations in sorted(boundaries.items()):
        if len(locations) > 1:
            findings.append(Finding(code=f"{kind}_split", artifact=identity))

    rows: list[SplitRow] = []
    duplicates = []
    for digest, group in sorted(by_input.items()):
        if len({partition(row.cohort) for row in group}) > 1:
            findings.extend(
                Finding(code="exact_input_collision", artifact=digest, record_id=row.record_id)
                for row in group
            )
            rows.extend(group)
            continue
        first = group[0]
        if len(group) > 1:
            compatible = len({row.audited.accepted_hash for row in group}) == 1
            duplicates.append(
                Duplicate(
                    input_hash=digest,
                    disposition="collapsed" if compatible else "conflicting_labels",
                    records=tuple(row.record_id for row in group),
                )
            )
            if not compatible:
                continue
            target_hash = content_hash(record_line(first.audited.row.target))
            sources = {
                (source.unit_id, source.ordinal): source.model_copy(
                    update={
                        "replay": next(
                            item.run
                            for item in source.accepted_replays
                            if item.target_hash == target_hash
                        )
                    }
                )
                for row in group
                for source in row.audited.sources
            }
            first = replace(
                first,
                audited=replace(
                    first.audited, sources=tuple(sources[key] for key in sorted(sources))
                ),
            )
        rows.append(first)
    ordered = tuple(sorted(rows, key=lambda row: row.record_id))
    near = _same_context(ordered, findings)
    return ordered, SplitReport(
        policy_hash=content_hash(canonical_json(policy.model_dump(mode="json"))),
        assignments=tuple(assignments[key] for key in sorted(assignments)),
        duplicates=tuple(duplicates),
        near_duplicates=near,
        findings=tuple(
            sorted(findings, key=lambda item: (item.code, item.artifact, item.record_id or ""))
        ),
        counts=coverage_counts(ordered),
    )
