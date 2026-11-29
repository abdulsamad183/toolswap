"""Seal and verify recovery artifacts without running the environment."""

from collections import Counter
from pathlib import Path
from typing import Final, Literal

from pydantic import TypeAdapter, ValidationError

from toolswap.config import InputError
from toolswap.contracts import (
    SCHEMA_VERSION,
    ContentHash,
    Count,
    EffectRecord,
    Event,
    Identifier,
    MetricReport,
    ResolvedRunManifest,
    StateReference,
    ToolContract,
    VersionedRecord,
)
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.benchmark import BENCHMARK_POLICY, CLEAN_ORACLE, BenchmarkContext
from toolswap.recovery.evaluation import (
    count_false_interventions,
    dispatch_is_authorized,
    verified_steps,
)
from toolswap.recovery.faults import (
    COMMITTED_TIMEOUT,
    CONTRACT_DRIFTS,
    DEPRECATED_CODE,
    DUPLICATE_RESPONSE,
    OBSERVATION_TRANSFORMS,
    PARTIAL_COMMIT,
    RUNTIME_ERRORS,
    WRITE_NOT_RUN,
    WRITE_TRANSFORMS,
    ResolvedFault,
    follows,
    transform_boundaries,
    validate_parameters,
)
from toolswap.recovery.records import Observation, Termination, ToolCall, Verification
from toolswap.replay import ArtifactError
from toolswap.state_snapshots import decode_snapshot

ARTIFACT_FORMAT: Final = "2.0.0"
SEALED_FILES = frozenset(
    {
        "effects.jsonl",
        "metrics.json",
        "resolved_config.json",
        "response.json",
        "state_refs.json",
        "termination.json",
        "trace.jsonl",
    }
)


class IntegrityManifest(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    artifact_format: Literal["2.0.0"] = ARTIFACT_FORMAT
    run_id: Identifier
    event_count: Count
    final_event_hash: ContentHash
    files: dict[str, ContentHash]


def record_line(record: VersionedRecord) -> bytes:
    return canonical_json(record.model_dump(mode="json")) + b"\n"


def seal_bundle(events: tuple[Event, ...], artifacts: dict[str, bytes]) -> bytes:
    final = events[-1]
    return record_line(
        IntegrityManifest(
            run_id=final.run_id,
            event_count=len(events),
            final_event_hash=final.integrity_hash,
            files={path: content_hash(data) for path, data in artifacts.items()},
        )
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ArtifactError(message)


def _read(folder: Path, relative: str) -> bytes:
    path = folder / relative
    _require(
        path.resolve() == path and not path.is_symlink() and path.is_file(),
        f"missing or unsafe artifact: {relative}",
    )
    return path.read_bytes()


def _record[T: VersionedRecord](cls: type[T], data: bytes) -> T:
    record = cls.model_validate_json(data)
    _require(record_line(record) == data, f"{cls.__name__} is not canonical JSON")
    return record


def _rows[T: VersionedRecord](cls: type[T], data: bytes) -> list[T]:
    return [_record(cls, line) for line in data.splitlines(keepends=True)]


def _check_chain(
    events: list[Event], seal: IntegrityManifest, manifest: ResolvedRunManifest
) -> set[str]:
    _require(len(events) == seal.event_count and bool(events), "event count differs from seal")
    previous_hash = None
    state = events[0].state_before_hash
    states: set[str] = set()
    for index, event in enumerate(events):
        before, after = event.state_before_hash, event.state_after_hash
        _require(
            event.run_id == seal.run_id
            and event.sequence == event.logical_time == index
            and event.event_id == stable_id("event", manifest.seed, seal.run_id, index)
            and event.previous_event_hash == previous_hash
            and content_hash(
                canonical_json(event.model_dump(mode="json", exclude={"integrity_hash"}))
            )
            == event.integrity_hash,
            f"broken event chain at sequence {index}",
        )
        if before is None or after is None or before != state:
            raise ArtifactError(f"broken state chain at sequence {index}")
        if before != after:
            _require(
                event.event_type in {"tool_result", "tool_interrupted"},
                f"unexpected state change at sequence {index}",
            )
        states.update((before, after))
        previous_hash, state = event.integrity_hash, after
    _require(previous_hash == seal.final_event_hash, "final event hash differs from seal")
    return states


def _check_call_links(
    events: list[Event], effects: list[EffectRecord], seed: int, infrastructure: bool
) -> None:
    by_id = {event.event_id: event for event in events}
    ledger = {effect.effect_id: effect for effect in effects}
    attempts: dict[str, Event] = {}
    dispatched: set[str] = set()
    results: set[str] = set()
    authorizations: set[str] = set()
    linked_effects: list[str] = []
    recorded_effects: list[str] = []
    for event in events:
        details = event.payload
        if event.event_type in {"tool_attempt", "tool_dispatch"}:
            call = ToolCall.model_validate(details.get("call"))
            ref = details.get("authorization_id")
            authorization = by_id.get(ref) if isinstance(ref, str) else None
            _require(
                dispatch_is_authorized(event, call, authorization), "missing call authorization"
            )
            if event.event_type == "tool_attempt":
                _require(
                    call.call_id == stable_id("call", seed, event.run_id, len(attempts)),
                    "invalid call identifier",
                )
                attempts[call.call_id] = event
            else:
                attempt = attempts.get(call.call_id)
                _require(
                    isinstance(ref, str)
                    and ref not in authorizations
                    and attempt is not None
                    and attempt.payload == details
                    and call.call_id not in dispatched
                    and call.call_id not in results
                    and attempt.state_after_hash == event.state_before_hash,
                    "dispatch differs from its authorized attempt",
                )
                assert isinstance(ref, str)
                authorizations.add(ref)
                dispatched.add(call.call_id)
        elif event.event_type in {"tool_result", "tool_interrupted"}:
            if event.event_type == "tool_result":
                call = Observation.model_validate(details.get("visible")).call
                entered = details.get("entered_environment")
            else:
                call = ToolCall.model_validate(details.get("call"))
                entered = True
                _require(infrastructure, "interrupted call requires an infrastructure outcome")
            attempt = attempts.get(call.call_id)
            _require(
                attempt is not None
                and attempt.payload["call"] == call.model_dump(mode="json")
                and call.call_id not in results
                and entered is (call.call_id in dispatched)
                and attempt.state_after_hash == event.state_before_hash,
                "result differs from its tool attempt",
            )
            results.add(call.call_id)
            effect_id = details.get("effect_id")
            if effect_id is None:
                _require(event.state_before_hash == event.state_after_hash, "unlinked state change")
                continue
            effect = ledger.get(effect_id) if isinstance(effect_id, str) else None
            if (
                effect is None
                or not entered
                or (effect.tool, effect.request_key) != (call.tool, call.request_key)
            ):
                raise ArtifactError("result references an unrelated ledger effect")
            if effect.effect_id in linked_effects:
                _require(
                    effect.status == "partial"
                    and event.state_before_hash == event.state_after_hash,
                    "ledger effect is linked to multiple writes",
                )
            else:
                _require(
                    (effect.state_before_hash, effect.state_after_hash)
                    == (event.state_before_hash, event.state_after_hash),
                    "ledger and write snapshots differ",
                )
                linked_effects.append(effect.effect_id)
        elif event.event_type == "effect_recorded":
            effect = EffectRecord.model_validate(details)
            _require(
                ledger.get(effect.effect_id) == effect
                and effect.effect_id in linked_effects
                and effect.state_after_hash == event.state_after_hash,
                "environment event differs from its ledger effect",
            )
            recorded_effects.append(effect.effect_id)
        elif event.event_type == "verification":
            check = Verification.model_validate_json(
                canonical_json({k: v for k, v in details.items() if k != "step"})
            )
            _require(
                check.call_id in results
                and (check.probe_call_id is None or check.probe_call_id in results)
                and check.state_hash == event.state_after_hash
                and (
                    "effect_id" not in check.evidence
                    or check.evidence["effect_id"] in linked_effects
                ),
                "verification references missing call or effect evidence",
            )
    _require(
        linked_effects == recorded_effects == [effect.effect_id for effect in effects],
        "effect ledger differs from the trace",
    )
    _require(infrastructure or results == attempts.keys(), "tool attempt has no result")


def _check_fault_detail(
    fault: ResolvedFault, event: Event, visible: Observation, effect: EffectRecord | None
) -> None:
    transform = fault.transform.id
    payload = event.payload
    original = payload["original"]
    code = (visible.error or {}).get("code")
    if isinstance(original, dict):
        _require(set(original) == {"result", "error"}, "invalid original tool outcome")
        _require(
            isinstance(original["result"], dict)
            and original["error"] is None
            or original["result"] is None
            and isinstance(original["error"], dict),
            "original tool outcome must contain a result or an error",
        )
        if effect is not None and effect.status == "complete":
            _require(original["result"] == effect.result, "original result differs from its effect")
    elif original is not None:
        raise ArtifactError("invalid original tool outcome")

    if transform in RUNTIME_ERRORS:
        _require(
            code == RUNTIME_ERRORS[transform].code and visible.result is None,
            "runtime error differs from the fault transform",
        )
    if transform in CONTRACT_DRIFTS:
        drift = CONTRACT_DRIFTS[transform]
        for contract_field, reference in (
            ("original_contract", drift.original),
            ("active_contract", drift.active),
        ):
            contract = ToolContract.model_validate_json(canonical_json(payload.get(contract_field)))
            _require(
                (contract.tool_id, contract.version) == (reference.id, reference.version),
                "contract evidence refers to the wrong tool revision",
            )
        wanted = DEPRECATED_CODE if transform == "deprecate_tool" else "invalid_arguments"
        _require(
            visible.call.tool == drift.active and code == wanted,
            "contract drift did not reject the expected call",
        )
    if transform in OBSERVATION_TRANSFORMS:
        if not isinstance(original, dict) or not isinstance(original["result"], dict):
            raise ArtifactError("observation fault requires an original result")
        raw = original["result"]
        if transform == "malformed":
            _require(
                code == "invalid_observation"
                and visible.result is None
                and payload.get("raw_response") == '{"result":',
                "invalid malformed response evidence",
            )
            return
        field = fault.parameters["field"]
        assert isinstance(field, str)
        _require(field in raw, "observation fault changes an unknown field")
        if transform == "truncated":
            _require(
                code == "invalid_observation"
                and visible.result is None
                and payload.get("modified_result") == {k: v for k, v in raw.items() if k != field},
                "truncated result disagrees with the original",
            )
        else:
            _require(
                code is None
                and payload.get("altered_field") == field
                and visible.result == raw | {field: fault.parameters["value"]}
                and canonical_json(raw) != canonical_json(visible.result),
                "modified result disagrees with the fault transform",
            )
    if transform in WRITE_TRANSFORMS:
        status = {WRITE_NOT_RUN: "not_run", PARTIAL_COMMIT: "partial"}.get(transform, "complete")
        _require(
            effect is not None and effect.status == status,
            "write fault disagrees with the ledger status",
        )
        assert effect is not None
        if transform == COMMITTED_TIMEOUT:
            _require(
                code == "timeout" and visible.result is None,
                "committed timeout exposes the write reply",
            )
        elif transform == DUPLICATE_RESPONSE:
            _require(
                code is None
                and visible.result == effect.result
                and payload.get("response_copies") == [effect.result, effect.result],
                "invalid duplicate response evidence",
            )
        else:
            code_expected = WRITE_NOT_RUN if transform == WRITE_NOT_RUN else "partial_effect"
            _require(
                code == code_expected and visible.result is None,
                "write fault failed to report its recorded outcome",
            )


def _check_fault_links(events: list[Event], effects: list[EffectRecord]) -> None:
    recorded = [
        event for event in events if event.event_type in {"fault_applied", "fault_not_reached"}
    ]
    start = events[1].payload
    if "fault_plan" not in start:
        _require(
            not recorded
            and not any(
                event.event_type == "tool_attempt" and "coordinate" in event.payload
                for event in events
            ),
            "fault evidence has no resolved plan",
        )
        return
    plan = TypeAdapter(tuple[ResolvedFault, ...]).validate_json(canonical_json(start["fault_plan"]))
    _require(len(plan) == len(recorded), "resolved fault plan differs from recorded outcomes")
    _require(
        len(plan) <= 2 and (len(plan) < 2 or follows(plan[0].target, plan[1].target)),
        "invalid resolved fault ordering",
    )
    allowed = start.get("eligible_fault_points")
    _require(isinstance(allowed, list), "fault plan has no eligible targets")
    assert isinstance(allowed, list)
    by_id = {event.event_id: event for event in events}
    attempts: dict[str, Event] = {}
    counts: Counter[tuple[int, str]] = Counter()
    step = -1
    for attempt in events:
        if attempt.event_type == "tool_attempt":
            call = ToolCall.model_validate(attempt.payload.get("call"))
            ref = attempt.payload.get("authorization_id")
            assert isinstance(ref, str)  # Checked by _check_call_links.
            authorization = by_id[ref]
            if authorization.event_type == "initial_authorization":
                value = authorization.payload.get("step")
                if type(value) is not int or value <= step:
                    raise ArtifactError("invalid step for fault-enabled attempt")
                step = value
                role = "initial"
            else:
                guard = authorization.payload.get("evidence")
                action = guard.get("action") if isinstance(guard, dict) else None
                if action not in ("VERIFY", "RETRY", "REPAIR_ARGUMENTS", "SWITCH_TOOL") or step < 0:
                    raise ArtifactError("invalid recovery action for fault-enabled attempt")
                assert isinstance(action, str)
                role = action.lower()
            counts[step, role] += 1
            _require(
                canonical_json(attempt.payload.get("coordinate"))
                == canonical_json([step, role, counts[step, role]]),
                "fault-enabled attempt has the wrong coordinate",
            )
            attempts[call.call_id] = attempt
    by_effect = {effect.effect_id: effect for effect in effects}
    missed = False
    last_result = 1
    for fault, event in zip(plan, recorded, strict=True):
        payload = event.payload
        validate_parameters(fault.transform.id, fault.parameters)
        _require(
            payload.get("fault") == fault.model_dump(mode="json")
            and fault.target.label in allowed
            and event.actor == "environment",
            "fault evidence differs from resolved placement",
        )
        _require(
            fault.transform.version == SCHEMA_VERSION
            and fault.target.boundary in transform_boundaries(fault.transform.id),
            "unknown or incompatible resolved fault transform",
        )
        if event.event_type == "fault_not_reached":
            _require(set(payload) == {"fault"}, "unreached fault contains applied evidence")
            missed = True
            continue
        ref = payload.get("result_event_id")
        result = by_id.get(ref) if isinstance(ref, str) else None
        if result is None or not last_result < result.sequence < event.sequence or missed:
            raise ArtifactError("fault has no preceding result in order")
        _require(result.event_type == "tool_result", "fault must reference a tool result")
        last_result = result.sequence
        visible = Observation.model_validate(result.payload.get("visible"))
        attempt = attempts[visible.call.call_id]
        entered = fault.target.boundary in {"after_result", "in_environment"}
        _require(
            attempt.payload.get("coordinate") == list(fault.target.call)
            and payload.get("before") == result.state_before_hash
            and payload.get("after") == result.state_after_hash == event.state_after_hash
            and payload.get("entered_environment") is result.payload.get("entered_environment")
            and payload.get("entered_environment") is entered
            and payload.get("effect_id") == result.payload.get("effect_id")
            and payload.get("visible") == result.payload.get("visible")
            and "original" in payload
            and (payload["original"] is not None) == entered,
            "fault evidence disagrees with its tool result",
        )
        effect_id = payload.get("effect_id")
        _check_fault_detail(
            fault, event, visible, by_effect.get(effect_id) if isinstance(effect_id, str) else None
        )


def _check_outcome(
    events: list[Event],
    artifacts: dict[str, bytes],
    effects: list[EffectRecord],
    manifest: ResolvedRunManifest,
) -> None:
    final = events[-1]
    terminal = _record(Termination, artifacts["termination.json"])
    state = _record(StateReference, artifacts["state_refs.json"])
    metrics = _record(MetricReport, artifacts["metrics.json"])
    kinds = [event.event_type for event in events]
    infrastructure = terminal.kind == "infrastructure_failure"
    _require(
        kinds[:3] == ["snapshot_loaded", "run_started", "user_task"]
        and len(events) >= 6
        and kinds.count("terminated") == 1
        and kinds[-3:] == ["final_response", "graded", "terminated"]
        and final.payload == terminal.model_dump(mode="json")
        and final.state_after_hash == terminal.state_hash == state.state_hash
        and terminal.last_evidence_event_id == events[-4].event_id
        and canonical_json(events[-3].payload) + b"\n" == artifacts["response.json"]
        and events[-2].payload == metrics.model_dump(mode="json")
        and metrics.run_id == final.run_id,
        "terminal, response, or evaluator evidence does not match trace",
    )
    _require(
        events[1].payload.get("manifest_hash") == content_hash(artifacts["resolved_config.json"]),
        "resolved manifest differs from the trace",
    )
    count = events[1].payload.get("step_count")
    _require(
        isinstance(count, int)
        and not isinstance(count, bool)
        and count >= 0
        and (terminal.kind != "completed" or verified_steps(events) == list(range(count))),
        "completed run is missing verified steps",
    )
    started = events[1].payload
    if manifest.policy == BENCHMARK_POLICY:
        benchmark = BenchmarkContext.model_validate(started.get("benchmark"))
        proof = benchmark.oracle
        _require(
            proof.scenario == manifest.scenario
            and proof.seed == manifest.seed
            and proof.initial_snapshot == events[0].state_before_hash
            and proof.run_id != final.run_id
            and "oracle_recipe_hash" not in started
            and (benchmark.template is not None) == bool(started.get("fault_plan")),
            "benchmark metadata disagrees with its clean oracle proof",
        )
    if manifest.policy == CLEAN_ORACLE:
        TypeAdapter(ContentHash).validate_python(started.get("oracle_recipe_hash"))
        _require(
            "fault_plan" not in started
            and "benchmark" not in started
            and all(event.actor != "policy" for event in events),
            "clean oracle must run without faults or policy proposals",
        )
    _check_call_links(events, effects, manifest.seed, infrastructure)
    _check_fault_links(events, effects)
    assert isinstance(count, int)
    checkpoints = events[1].payload.get("hard_negative_steps", [])
    if not isinstance(checkpoints, list) or not all(type(step) is int for step in checkpoints):
        raise ArtifactError("invalid hard-negative checkpoint declaration")
    hard_negatives = frozenset(step for step in checkpoints if type(step) is int)
    _require(
        len(hard_negatives) == len(checkpoints)
        and all(0 <= step < count for step in hard_negatives)
        and metrics.false_interventions == count_false_interventions(events, hard_negatives),
        "hard-negative checkpoint or intervention evidence differs",
    )


def verify_bundle(folder: Path, expected_trace_hash: str | None = None) -> str:
    """Return the hash of an intact recovery trace or raise an artifact error."""
    folder = folder.absolute()
    try:
        _require(folder.is_dir() and folder.resolve() == folder, "invalid run directory")
        seal = _record(IntegrityManifest, _read(folder, "integrity.json"))
        artifacts = {name: _read(folder, name) for name in sorted(SEALED_FILES)}
        trace_hash = content_hash(artifacts["trace.jsonl"])
        _require(expected_trace_hash in (None, trace_hash), "trace differs from expected hash")
        for name, data in artifacts.items():
            _require(seal.files.get(name) == content_hash(data), f"artifact digest differs: {name}")

        events = _rows(Event, artifacts["trace.jsonl"])
        manifest = _record(ResolvedRunManifest, artifacts["resolved_config.json"])
        states = _check_chain(events, seal, manifest)
        for state_hash in sorted(states):
            name = f"states/{state_hash.removeprefix('sha256:')}.json"
            data = _read(folder, name)
            _require(
                seal.files.get(name) == content_hash(data) == state_hash, f"state differs: {name}"
            )
            decode_snapshot(data)
            artifacts[name] = data
        paths = {
            path.relative_to(folder).as_posix()
            for path in folder.rglob("*")
            if path.is_symlink() or not path.is_dir()
        }
        _require(
            seal.files.keys() == artifacts.keys()
            and paths == artifacts.keys() | {"integrity.json"},
            "unexpected artifact inventory",
        )
        _check_outcome(events, artifacts, _rows(EffectRecord, artifacts["effects.jsonl"]), manifest)
    except (InputError, ValidationError, ValueError, RuntimeError) as exc:
        raise ArtifactError("invalid recovery evidence") from exc
    return trace_hash
