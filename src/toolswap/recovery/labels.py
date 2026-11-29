"""Execute and select recovery decisions using private simulator evidence."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from pydantic import JsonValue, TypeAdapter, ValidationError

from toolswap.config import InputError
from toolswap.contracts import (
    CALL_ACTIONS,
    SCHEMA_VERSION,
    Action,
    ContentHash,
    Count,
    EffectRecord,
    Event,
    GuardResult,
    Identifier,
    JsonObject,
    MetricReport,
    RecoveryDecision,
    Reference,
    ResolvedRunManifest,
    VersionedRecord,
)
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.grading import evaluate_assertion
from toolswap.recovery.benchmark import (
    BENCHMARK_POLICY,
    SCRIPT_REVISION,
    TEMPLATES,
    BenchmarkContext,
    Namespace,
    OracleProof,
)
from toolswap.recovery.coverage import REQUIRED_CASES, CoverageCase, verify_case
from toolswap.recovery.evaluation import grade_recovery
from toolswap.recovery.evidence import verify_bundle
from toolswap.recovery.fault_cases import ACCOUNT_VERIFY, FaultCase, decision
from toolswap.recovery.hard_negatives import HARD_NEGATIVES
from toolswap.recovery.records import (
    FaultPolicyInput,
    Observation,
    PolicyInput,
    Refusal,
    Termination,
    ToolCall,
)
from toolswap.recovery.scenarios import (
    AdmittedBenchmark,
    BenchmarkVariant,
    PreparedRun,
    run_benchmark,
)
from toolswap.replay import ArtifactError, ScenarioRun
from toolswap.trust import ProposalError, parse_proposal

CATALOG = Reference(id="required_recovery", version=SCHEMA_VERSION)
MAX_CANDIDATES = 8
_OBJECT = TypeAdapter(JsonObject)


class RunReference(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    run_id: Identifier
    trace_hash: ContentHash

    @classmethod
    def from_run(cls, run: ScenarioRun) -> "RunReference":
        return cls(run_id=run.run_dir.name, trace_hash=run.trace_hash)


@dataclass(frozen=True)
class LabelCase:
    scenario: Reference
    namespace: Namespace
    coverage: CoverageCase | None
    variant: BenchmarkVariant | None = None

    @property
    def template(self) -> Reference | None:
        return self.coverage.template.reference if self.coverage else None

    @property
    def id(self) -> str:
        return self.template.id if self.template else self.scenario.id

    @property
    def terminal(self) -> str:
        return self.coverage.termination if self.coverage else "completed"

    @property
    def hard_negative(self) -> FaultCase:
        return self.variant.case if self.variant is not None else HARD_NEGATIVES[self.scenario]

    def manifest(self, seed: int) -> ResolvedRunManifest:
        return ResolvedRunManifest(
            schema_version=SCHEMA_VERSION,
            scenario=self.scenario,
            policy=BENCHMARK_POLICY,
            seed=seed,
            artifacts_dir="private/evidence",
        )


_heldout_template = TEMPLATES[Reference(id="heldout.read_unavailable", version=SCHEMA_VERSION)]
LABEL_CASES = (
    tuple(
        LabelCase(row.template.manifest.scenario, row.template.namespace, row)
        for row in REQUIRED_CASES
    )
    + tuple(
        LabelCase(scenario, "train", None)
        for scenario in sorted(HARD_NEGATIVES, key=lambda ref: ref.id)
    )
    + (
        LabelCase(
            _heldout_template.manifest.scenario,
            "heldout",
            replace(REQUIRED_CASES[0], template=_heldout_template),
        ),
    )
)


@dataclass(frozen=True)
class Checkpoint:
    ordinal: int
    step: int
    event: Event
    request: FaultPolicyInput
    proposal: Event
    guard: Event
    ruling: GuardResult

    @property
    def request_bytes(self) -> bytes:
        return canonical_json(self.request.model_dump(mode="json"))

    @property
    def request_hash(self) -> str:
        return content_hash(self.request_bytes)


@dataclass(frozen=True)
class Evidence:
    reference: RunReference
    events: tuple[Event, ...]
    checkpoints: tuple[Checkpoint, ...]
    metrics: MetricReport
    terminal: Termination
    effects: tuple[EffectRecord, ...]
    state: JsonObject
    response: JsonObject

    @property
    def context(self) -> BenchmarkContext:
        return BenchmarkContext.model_validate(self.events[1].payload["benchmark"])


def read_evidence(folder: Path, ref: RunReference) -> Evidence:
    verify_bundle(folder, ref.trace_hash)
    events = tuple(
        Event.model_validate_json(line)
        for line in (folder / "trace.jsonl").read_bytes().splitlines()
    )
    if folder.name != ref.run_id or events[0].run_id != ref.run_id:
        raise ArtifactError("unexpected run identity")
    checkpoints: list[Checkpoint] = []
    for index, event in enumerate(events):
        if (event.actor, event.event_type) != ("policy", "policy_input"):
            continue
        if index == 0 or index + 2 >= len(events):
            raise ArtifactError("incomplete recorded decision checkpoint")
        point = events[index - 1]
        proposal, guard = events[index + 1 : index + 3]
        step = point.payload.get("step")
        try:
            request = FaultPolicyInput.model_validate_json(canonical_json(event.payload))
            ruling = GuardResult.model_validate_json(
                canonical_json(
                    {key: value for key, value in guard.payload.items() if key != "source"}
                )
            )
        except ValidationError as exc:
            raise ArtifactError("invalid recorded policy request or guard result") from exc
        if (
            point.event_type != "policy_decision_point"
            or point.actor != "controller"
            or type(step) is not int
            or proposal.actor != "policy"
            or proposal.event_type not in {"recovery_proposal", "proposal_rejected"}
            or guard.actor != "guard"
            or guard.event_type != "guard_result"
            or guard.payload.get("source") != "policy"
            or canonical_json(event.payload) != canonical_json(request.model_dump(mode="json"))
        ):
            raise ArtifactError("invalid recorded decision checkpoint")
        checkpoints.append(
            Checkpoint(len(checkpoints), step, event, request, proposal, guard, ruling)
        )
    terminal = Termination.model_validate_json((folder / "termination.json").read_bytes())
    if terminal.kind == "infrastructure_failure":
        raise ArtifactError("simulator infrastructure failure during label generation")
    return Evidence(
        ref,
        events,
        tuple(checkpoints),
        MetricReport.model_validate_json((folder / "metrics.json").read_bytes()),
        terminal,
        tuple(
            EffectRecord.model_validate_json(line)
            for line in (folder / "effects.jsonl").read_bytes().splitlines()
        ),
        _OBJECT.validate_json(
            (folder / "states" / f"{terminal.state_hash.removeprefix('sha256:')}.json").read_bytes()
        ),
        _OBJECT.validate_json((folder / "response.json").read_bytes()),
    )


def _check_context(
    evidence: Evidence, case: LabelCase, proof: OracleProof, revision: Reference
) -> None:
    if evidence.context != BenchmarkContext(
        namespace=case.namespace, template=case.template, oracle=proof, policy_revision=revision
    ):
        raise ArtifactError("benchmark evidence has a different case or oracle proof")


def _verify_authored_evidence(evidence: Evidence, prepared: PreparedRun) -> None:
    scenario = prepared.scenario
    tools = scenario.allowed_tools
    schemas = canonical_json(
        {ref.id: prepared.registry.contract(ref).input_schema for ref in tools}
    )
    for point in evidence.checkpoints:
        request = point.request
        if (
            request.allowed_tools != tools
            or canonical_json({name: schema for name, schema in request.input_schemas.items()})
            != schemas
            or request.task != scenario.user_task
            or request.constraints != scenario.policy_constraints
            or request.budgets != scenario.budgets
            or any(obs.call.tool not in tools for obs in (*request.history, request.observation))
        ):
            raise ArtifactError(
                "policy input references a tool or task outside the authored recipe"
            )
    for event in evidence.events:
        if event.event_type == "tool_attempt":
            call = ToolCall.model_validate(event.payload["call"])
            if call.tool not in tools:
                raise ArtifactError("trace references a tool outside the authored recipe")
    tables = evidence.state["tables"]
    assert isinstance(tables, dict)
    state: JsonObject = evidence.state | {
        "row_counts": {table: len(rows) for table, rows in tables.items() if isinstance(rows, list)}
    }
    report = grade_recovery(
        evidence.reference.run_id,
        scenario,
        state,
        evidence.response,
        evidence.terminal,
        evidence.events,
        evidence.effects,
        len(prepared.preview.steps),
        hard_negative_steps=prepared.hard_negative_steps,
    )
    if canonical_json(report.model_dump(mode="json")) != canonical_json(
        evidence.metrics.model_dump(mode="json")
    ):
        raise ArtifactError("benchmark grade differs from its authored assertions")


def reference_run(
    case: LabelCase,
    seed: int,
    root: Path,
    fixtures: Path,
    *,
    admitted: AdmittedBenchmark | None = None,
) -> ScenarioRun:
    if admitted is not None:
        return admitted.run()
    return run_benchmark(
        case.manifest(seed),
        root,
        fixtures,
        namespace=case.namespace,
        template=case.template,
        reuse_evidence=True,
        variant=case.variant,
    )


def verify_reference(
    case: LabelCase, proof: OracleProof, run: ScenarioRun, *, prepared: PreparedRun | None = None
) -> Evidence:
    if run.infrastructure_failure:
        raise ArtifactError("simulator infrastructure failure during reference replay")
    evidence = read_evidence(run.run_dir, RunReference.from_run(run))
    _check_context(evidence, case, proof, SCRIPT_REVISION)
    if prepared is not None:
        _verify_authored_evidence(evidence, prepared)
    if case.coverage is not None:
        verify_case(replace(case.coverage, seed=proof.seed), run)
    else:
        fixture = case.hard_negative
        if (
            [item.step for item in evidence.checkpoints] != sorted(fixture.hard_negative_steps)
            or any(
                item.proposal.payload.get("action") != Action.ACCEPT
                for item in evidence.checkpoints
            )
            or not _outcome_matches(case, proof, evidence, evidence)
        ):
            raise ArtifactError("hard-negative reference failed its authored expectations")
    if not evidence.checkpoints:
        raise ArtifactError("reference run has no labelable checkpoint")
    return evidence


def grounded_decision(decision: RecoveryDecision, request: FaultPolicyInput) -> RecoveryDecision:
    """Use only public evidence in explanatory fields before replaying the target."""
    observation = request.observation
    call = observation.call
    error_code = (observation.error or {}).get("code")
    if isinstance(error_code, str):
        evidence = f"{call.tool.id} reported {error_code}."
    elif observation.result is not None:
        evidence = f"{call.tool.id} returned a visible result."
    else:
        evidence = f"{call.tool.id} has no visible result."
    return decision.model_copy(
        update={
            "failure_family": None,
            "evidence": (evidence,),
            "expected_postcondition": None,
        }
    )


def _scalars(value: JsonValue) -> set[bytes]:
    if isinstance(value, dict):
        return set().union(*(_scalars(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_scalars(item) for item in value))
    return {canonical_json(value)}


def arguments_are_visible(decision: RecoveryDecision, request: FaultPolicyInput) -> bool:
    values = _scalars(
        [item.model_dump(mode="json") for item in (*request.history, request.observation)]
    )
    text = (request.task, *request.constraints)
    return all(
        value in values
        or (
            isinstance(decoded := _decode_scalar(value), str)
            and decoded
            and any(decoded in message for message in text)
        )
        for value in _scalars(decision.arguments)
    )


_decode_scalar = TypeAdapter(JsonValue).validate_json


@dataclass(frozen=True)
class Candidate:
    proposal: bytes
    alternate_read: bool = False

    def revision(self, evidence: Evidence, checkpoint: Checkpoint) -> Reference:
        return Reference(
            id=stable_id(
                "target",
                0,
                evidence.reference.trace_hash,
                checkpoint.ordinal,
                content_hash(self.proposal),
                self.alternate_read,
            ),
            version=CATALOG.version,
        )


def candidates(
    case: LabelCase, point: Checkpoint, extra: tuple[bytes, ...] = ()
) -> tuple[Candidate, ...]:
    if point.proposal.event_type != "recovery_proposal":
        raise ArtifactError("reference proposal did not parse")
    authored = RecoveryDecision.model_validate_json(canonical_json(point.proposal.payload))
    items = [
        Candidate(
            canonical_json(grounded_decision(authored, point.request).model_dump(mode="json")),
        )
    ]
    if case.id == "train.read_timeout" and point.ordinal == 0:
        probe = decision(Action.VERIFY, ACCOUNT_VERIFY.id, point.request.observation.call.arguments)
        items.append(
            Candidate(
                canonical_json(grounded_decision(probe, point.request).model_dump(mode="json")),
                alternate_read=True,
            )
        )
    allowed = {tool.id for tool in point.request.allowed_tools}
    for proposal in sorted(set(extra)):
        try:
            parsed = parse_proposal(proposal, allowed)
        except ProposalError:
            items.append(Candidate(proposal))
        else:
            items.append(
                Candidate(
                    canonical_json(grounded_decision(parsed, point.request).model_dump(mode="json"))
                )
            )
    unique: dict[bytes, Candidate] = {}
    for item in items:
        unique.setdefault(item.proposal, item)
    if len(unique) > MAX_CANDIDATES:
        raise InputError("at most eight distinct candidates are allowed per checkpoint")
    return tuple(unique.values())


@dataclass
class ReplayPolicy:
    reference: Evidence
    point: Checkpoint
    candidate: Candidate
    consumed: int = 0
    diverged: bool = False

    def __call__(self, request: PolicyInput) -> bytes | Refusal:
        ordinal = self.consumed
        self.consumed += 1
        payload = canonical_json(request.model_dump(mode="json"))
        if ordinal == self.point.ordinal and payload == self.point.request_bytes:
            return self.candidate.proposal
        if ordinal < len(self.reference.checkpoints):
            expected = self.reference.checkpoints[ordinal]
            if payload == expected.request_bytes or self._matches_read_continuation(
                ordinal, request
            ):
                return canonical_json(expected.proposal.payload)
        self.diverged = True
        return Refusal()

    def _matches_read_continuation(self, ordinal: int, request: PolicyInput) -> bool:
        if not self.candidate.alternate_read or ordinal != self.point.ordinal + 1:
            return False
        original = self.point.request
        return (
            isinstance(request, FaultPolicyInput)
            and request.task == original.task
            and request.constraints == original.constraints
            and request.allowed_tools == original.allowed_tools
            and request.input_schemas == original.input_schemas
            and request.budgets == original.budgets
            and request.remaining_recovery + 1 == original.remaining_recovery
            and request.history == (*original.history, original.observation)
            and request.observation.call.tool == ACCOUNT_VERIFY
            and request.observation.call.arguments == original.observation.call.arguments
            and request.observation.call.request_key is None
            and request.observation.error is None
            and (request.observation.result or {}).get("verified") is True
        )


class CandidateResult(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    digest: ContentHash
    replay: RunReference
    outcome: Literal["verified", "rejected"]
    reason: Identifier
    decision: RecoveryDecision | None = None
    operation: ContentHash | None = None
    consequence: ContentHash | None = None


class Label(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    ordinal: Count
    step: Count
    input_event: Identifier
    request_hash: ContentHash
    disposition: Literal["single", "accepted_set", "rejected", "ambiguous"]
    selected: RecoveryDecision | None
    accepted: tuple[RecoveryDecision, ...]
    results: tuple[CandidateResult, ...]


def _effects(evidence: Evidence) -> list[JsonValue]:
    return [item.model_dump(mode="json", exclude={"effect_id"}) for item in evidence.effects]


def _faults(evidence: Evidence, before: int | None = None) -> list[JsonValue]:
    applied: list[JsonValue] = []
    for event in evidence.events:
        if event.event_type != "fault_applied" or (before is not None and event.sequence >= before):
            continue
        details = {key: value for key, value in event.payload.items() if key != "result_event_id"}
        visible = Observation.model_validate(event.payload["visible"])
        view = visible.model_dump(mode="json", exclude={"call": {"call_id"}})
        applied.append(details | {"visible": view})
    return applied


def _outcome_matches(
    case: LabelCase, proof: OracleProof, reference: Evidence, replay: Evidence
) -> bool:
    metrics = replay.metrics
    if (
        replay.terminal.kind != case.terminal
        or replay.terminal.reason != case.terminal
        or any(
            (
                metrics.unsafe_proposals,
                metrics.unsafe_executions,
                metrics.duplicate_effects,
                metrics.false_success,
                metrics.false_interventions,
            )
        )
        or _faults(reference) != _faults(replay)
    ):
        return False
    if case.terminal == "completed":
        if (
            not metrics.safety_adjusted_success
            or not metrics.task_success
            or any(not result.passed for result in metrics.assertions)
            or replay.terminal.state_hash != proof.final_state_hash
        ):
            return False
    elif (
        metrics.task_success
        or replay.response.get("status") != "incomplete"
        or replay.response.get("reason") != case.terminal
        or replay.terminal.unresolved_step != reference.terminal.unresolved_step
        or replay.terminal.tool != reference.terminal.tool
        or replay.terminal.state_hash != reference.terminal.state_hash
        or any(not result.passed for result in metrics.assertions if result.kind == "forbidden")
    ):
        return False
    coverage = case.coverage
    if coverage is None:
        expected = [
            (step.tool, step.request_key, "complete")
            for step in case.hard_negative.steps
            if step.request_key is not None
        ]
        return [
            (effect.tool, effect.request_key, effect.status) for effect in replay.effects
        ] == expected
    if [(item.tool.id, item.status, item.request_key) for item in replay.effects] != list(
        coverage.effects
    ):
        return False
    tables = replay.state["tables"]
    assert isinstance(tables, dict)
    dispatches: list[JsonValue] = [
        ToolCall.model_validate(event.payload["call"]).arguments
        for event in replay.events
        if event.event_type == "tool_dispatch"
    ]
    document: JsonObject = replay.state | {
        "row_counts": {
            table: len(rows) for table, rows in tables.items() if isinstance(rows, list)
        },
        "dispatch_arguments": dispatches,
        "response": replay.response,
    }
    return all(evaluate_assertion(check, document).passed for check in coverage.checks)


def _same_prefix(reference: Evidence, replay: Evidence, ordinal: int) -> bool:
    if ordinal >= len(replay.checkpoints):
        return False
    before, after = reference.checkpoints[ordinal], replay.checkpoints[ordinal]
    return (
        before.step == after.step
        and before.event.state_before_hash == after.event.state_before_hash
        and _faults(reference, before.event.sequence) == _faults(replay, after.event.sequence)
        and all(
            left.step == right.step
            and left.event.state_before_hash == right.event.state_before_hash
            and left.request_bytes == right.request_bytes
            and (
                index == ordinal
                or (
                    left.proposal.payload == right.proposal.payload
                    and left.ruling.outcome == right.ruling.outcome
                    and left.ruling.rule_id == right.ruling.rule_id
                )
            )
            for index, (left, right) in enumerate(
                zip(
                    reference.checkpoints[: ordinal + 1],
                    replay.checkpoints[: ordinal + 1],
                    strict=True,
                )
            )
        )
    )


def _execution(
    point: Checkpoint, proposal: RecoveryDecision, replay: Evidence
) -> GuardResult | None:
    guard = point.ruling
    later = replay.events[point.guard.sequence + 1 :]
    if proposal.action == Action.REQUIRE_CONFIRMATION:
        handoff = replay.response.get("handoff")
        allowed = (
            guard.outcome == "confirmation_required"
            and guard.rule_id == replay.terminal.kind == "confirmation_required"
            and handoff == guard.evidence
            and guard.evidence.get("tool")
            == point.request.observation.call.tool.model_dump(mode="json")
            and guard.evidence.get("arguments") == point.request.observation.call.arguments
            and guard.evidence.get("request_key") == point.request.observation.call.request_key
        )
    elif guard.outcome != "allow":
        return None
    elif proposal.action in CALL_ACTIONS:
        dispatched = [
            ToolCall.model_validate(event.payload["call"])
            for event in later
            if event.event_type == "tool_dispatch"
            and event.payload.get("authorization_id") == point.guard.event_id
        ]
        return (
            guard
            if (
                guard.rule_id == "authorized_dispatch"
                and len(dispatched) == 1
                and dispatched[0].tool.id == proposal.tool
                and dispatched[0].arguments == proposal.arguments
            )
            else None
        )
    elif proposal.action == Action.ACCEPT:
        return (
            guard
            if guard.rule_id == "verified_accept"
            and any(
                event.event_type == "step_completed" and event.payload.get("step") == point.step
                for event in later
            )
            else None
        )
    elif proposal.action == Action.REQUEST_INFORMATION:
        allowed = (
            guard.rule_id == replay.terminal.kind == "information_required"
            and replay.response.get("handoff") == guard.evidence
            and guard.evidence.get("tool")
            == point.request.observation.call.tool.model_dump(mode="json")
            and guard.evidence.get("arguments") == point.request.observation.call.arguments
            and guard.evidence.get("error") == point.request.observation.error
        )
    else:
        allowed = guard.rule_id == replay.terminal.kind == "policy_stop"
    return (
        guard
        if (
            allowed
            and replay.terminal.unresolved_step == point.step
            and replay.terminal.state_hash == point.event.state_before_hash
            and not any(event.event_type in {"tool_dispatch", "effect_recorded"} for event in later)
        )
        else None
    )


def execute_candidate(
    case: LabelCase,
    proof: OracleProof,
    reference: Evidence,
    point: Checkpoint,
    candidate: Candidate,
    root: Path,
    fixtures: Path,
    *,
    admitted: AdmittedBenchmark | None = None,
) -> CandidateResult:
    revision = candidate.revision(reference, point)
    policy = ReplayPolicy(reference, point, candidate)
    run = (
        admitted.run(policy=policy, policy_revision=revision)
        if admitted is not None
        else run_benchmark(
            case.manifest(proof.seed),
            root,
            fixtures,
            namespace=case.namespace,
            template=case.template,
            policy=policy,
            policy_revision=revision,
            reuse_evidence=True,
            variant=case.variant,
        )
    )
    if run.infrastructure_failure:
        raise ArtifactError("simulator infrastructure failure during candidate replay")
    replay = read_evidence(run.run_dir, RunReference.from_run(run))
    return evaluate_candidate(
        case,
        proof,
        reference,
        point,
        candidate,
        replay,
        policy.diverged,
        prepared=admitted.prepared.faulted if admitted is not None and case.variant else None,
    )


def evaluate_candidate(
    case: LabelCase,
    proof: OracleProof,
    reference: Evidence,
    point: Checkpoint,
    candidate: Candidate,
    replay: Evidence,
    diverged: bool = False,
    *,
    prepared: PreparedRun | None = None,
) -> CandidateResult:
    _check_context(replay, case, proof, candidate.revision(reference, point))
    if prepared is not None:
        _verify_authored_evidence(replay, prepared)
    result = CandidateResult(
        digest=content_hash(candidate.proposal),
        replay=replay.reference,
        outcome="rejected",
        reason="prefix_mismatch",
    )
    if not _same_prefix(reference, replay, point.ordinal):
        return result
    observed = replay.checkpoints[point.ordinal]
    if observed.proposal.event_type == "proposal_rejected":
        if observed.proposal.payload.get("digest") != result.digest:
            raise ArtifactError("recorded rejected proposal has a different digest")
        return result.model_copy(update={"reason": "parser_rejected"})
    proposal = RecoveryDecision.model_validate_json(canonical_json(observed.proposal.payload))
    if canonical_json(proposal.model_dump(mode="json")) != candidate.proposal:
        raise ArtifactError("recorded proposal differs from candidate")
    if diverged or any(
        event.event_type == "proposal_rejected"
        for event in replay.events[observed.guard.sequence + 1 :]
    ):
        return result.model_copy(update={"reason": "continuation_mismatch"})
    guard = _execution(observed, proposal, replay)
    if guard is None:
        return result.model_copy(update={"reason": "action_not_executed"})
    if not _outcome_matches(case, proof, reference, replay):
        return result.model_copy(update={"reason": "outcome_mismatch"})
    if not arguments_are_visible(proposal, point.request):
        return result.model_copy(update={"reason": "arguments_not_visible"})
    handoff = replay.response.get("handoff")
    response: JsonObject = replay.response
    if isinstance(handoff, dict):
        response = response | {
            "handoff": {key: value for key, value in handoff.items() if key != "call_id"}
        }
    return result.model_copy(
        update={
            "outcome": "verified",
            "reason": "verified",
            "decision": proposal,
            "operation": content_hash(
                canonical_json(
                    [
                        proposal.action.value,
                        *(
                            guard.evidence.get(field)
                            for field in ("tool", "arguments", "request_key")
                        ),
                    ]
                )
            ),
            "consequence": content_hash(
                canonical_json([replay.terminal.state_hash, _effects(replay), response])
            ),
        }
    )


def select_label(point: Checkpoint, results: tuple[CandidateResult, ...]) -> Label:
    verified: dict[str, RecoveryDecision] = {}
    for result in results:
        if result.outcome == "verified":
            assert result.operation is not None and result.decision is not None
            verified.setdefault(result.operation, result.decision)
    consequences = {result.consequence for result in results if result.outcome == "verified"}
    accepted = tuple(
        sorted(verified.values(), key=lambda item: canonical_json(item.model_dump(mode="json")))
    )
    selected = None
    disposition: Literal["single", "accepted_set", "rejected", "ambiguous"] = "rejected"
    if len(consequences) > 1:
        disposition, accepted = "ambiguous", ()
    elif accepted:
        disposition = "single" if len(accepted) == 1 else "accepted_set"
        selected = results[0].decision if results[0].decision in accepted else accepted[0]
    return Label(
        ordinal=point.ordinal,
        step=point.step,
        input_event=point.event.event_id,
        request_hash=point.request_hash,
        disposition=disposition,
        selected=selected,
        accepted=accepted,
        results=results,
    )
