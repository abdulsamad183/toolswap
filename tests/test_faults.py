import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from toolswap.cli import app
from toolswap.config import InputError, parse_yaml_record
from toolswap.contracts import Action
from toolswap.recovery.evidence import seal_bundle, verify_bundle
from toolswap.recovery.fault_cases import FAULT_CASES, decision
from toolswap.recovery.faults import FaultManifest, resolve_faults
from toolswap.recovery.scenarios import OPT_IN_CASES
from toolswap.replay import ArtifactError, TraceRecord, TraceRecorder
from toolswap.scenario import run_scenario
from toolswap.service_contracts import tool_reference
from toolswap.service_tools import ToolRegistry
from toolswap.state import StateStore

EXAMPLES = Path("examples/faults").resolve()
READ = EXAMPLES / "read.yaml"
TIMEOUT = EXAMPLES / "read-timeout.yaml"


def events(run):
    return [json.loads(line) for line in (run.run_dir / "trace.jsonl").read_bytes().splitlines()]


def payloads(trace, kind):
    return [row["payload"] for row in trace if row["event_type"] == kind]


def manifest_files(tmp_path, name, *faults):
    scenario = {"id": f"service_ops.{name}", "version": "1.0.0"}
    record = {"schema_version": "1.0.0", "scenario": scenario}
    run = tmp_path / "run.yaml"
    run.write_text(json.dumps(record | {"policy": "scripted_recovery"}))
    fault = tmp_path / "fault.yaml"
    fault.write_text(json.dumps(record | {"faults": list(faults)}))
    return run, fault


def fault_spec(transform, boundary, *, step=0, role="initial", parameters=None):
    return {
        "transform": {"id": transform, "version": "1.0.0"},
        "target": {"step": step, "role": role, "boundary": boundary},
        "parameters": parameters or {},
    }


def test_fault_cli_replays_and_isolates_policy_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ["scenario", "run", "--manifest", str(READ), "--fault-manifest", str(TIMEOUT)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    first = run_scenario(READ, tmp_path, fault_path=TIMEOUT)
    again = run_scenario(READ, tmp_path / "second", fault_path=TIMEOUT)
    clean = run_scenario(READ, tmp_path)
    assert first.trace_hash == again.trace_hash == verify_bundle(first.run_dir)
    assert clean.passed and first.state_hash == clean.state_hash
    assert clean.run_dir != first.run_dir

    def files(run):
        return {
            p.relative_to(run.run_dir): p.read_bytes()
            for p in run.run_dir.rglob("*")
            if p.is_file()
        }

    assert files(first) == files(again)
    trace = events(first)
    (issue,) = payloads(trace, "fault_applied")
    assert issue["original"] is None and not issue["entered_environment"]
    assert issue["before"] == issue["after"] == first.state_hash
    assert issue["visible"]["error"]["code"] == "timeout"
    assert [p["coordinate"] for p in payloads(trace, "tool_dispatch")] == [[0, "retry", 1]]
    assert all("fault" not in json.dumps(p) for p in payloads(trace, "policy_input"))


def test_seeded_choices_ignore_authoring_order():
    manifest = parse_yaml_record(TIMEOUT, FaultManifest)
    targets = FAULT_CASES[manifest.scenario].targets
    original = manifest.faults[0]
    specs = [
        original.model_copy(update={"target": None, "choices": choices})
        for choices in (targets, targets[::-1])
    ]
    pairs = [manifest.model_copy(update={"faults": (spec,)}) for spec in specs]
    chosen = set()
    for seed in range(10):
        a, b = [resolve_faults(doc, manifest.scenario, targets, seed) for doc in pairs]
        assert a == b
        chosen.add(a[0].target)
    assert chosen == set(targets)


def test_verifier_checks_fault_links_even_when_bundle_was_resealed(tmp_path):
    run = run_scenario(READ, tmp_path, fault_path=TIMEOUT)
    trace = events(run)
    recorder = TraceRecorder(trace[0]["run_id"], 0)
    for event in trace:
        if event["event_type"] == "fault_applied":
            event["payload"]["entered_environment"] = True
        recorder.append(
            TraceRecord(
                event["actor"],
                event["event_type"],
                event["payload"],
                event["state_before_hash"],
                event["state_after_hash"],
            )
        )
    artifacts = {
        p.relative_to(run.run_dir).as_posix(): p.read_bytes()
        for p in run.run_dir.rglob("*")
        if p.is_file() and p.name != "integrity.json"
    }
    artifacts["trace.jsonl"] = recorder.to_bytes()
    (run.run_dir / "trace.jsonl").write_bytes(artifacts["trace.jsonl"])
    (run.run_dir / "integrity.json").write_bytes(seal_bundle(recorder.events, artifacts))
    with pytest.raises(ArtifactError, match="fault evidence disagrees"):
        verify_bundle(run.run_dir)


@pytest.mark.parametrize(
    "edit",
    [
        ("step: 0", "step: 9"),
        ("id: timeout", "id: unknown"),
        ("version: 1.0.0}\n    target", "version: 2.0.0}\n    target"),
    ],
)
def test_bad_fault_is_rejected_before_sqlite(tmp_path, monkeypatch, edit):
    bad = tmp_path / "bad.yaml"
    bad.write_text(TIMEOUT.read_text().replace(*edit))
    monkeypatch.setattr(StateStore, "reset", lambda *a, **kw: pytest.fail("SQLite reset"))
    with pytest.raises(InputError):
        run_scenario(READ, tmp_path, fault_path=bad)


@pytest.mark.parametrize(
    ("transform", "boundary", "code", "reason", "calls"),
    [
        ("timeout", "before_dispatch", "timeout", "completed", 1),
        ("timeout", "after_result", "timeout", "completed", 2),
        ("rate_limit", "before_dispatch", "rate_limited", "completed", 1),
        ("unavailable", "before_dispatch", "service_unavailable", "completed", 1),
        ("unavailable", "before_dispatch", "service_unavailable", "retry_budget_exhausted", 0),
        ("server_error", "before_dispatch", "server_error", "not_retryable", 0),
    ],
)
def test_runtime_errors_replay_and_prove_dispatch(
    tmp_path, monkeypatch, transform, boundary, code, reason, calls
):
    recorded = []
    invoke = ToolRegistry.invoke

    def capture(self, store, ref, args, **kwargs):
        recorded.append(ref.id)
        return invoke(self, store, ref, args, **kwargs)

    monkeypatch.setattr(ToolRegistry, "invoke", capture)
    name = "fault_read_no_retry" if reason == "retry_budget_exhausted" else "fault_read"
    manifest, plan = manifest_files(tmp_path, name, fault_spec(transform, boundary))
    result = run_scenario(manifest, tmp_path, fault_path=plan)
    assert len(recorded) == calls
    replay = run_scenario(manifest, tmp_path / "replay", fault_path=plan)
    assert len(recorded) == 2 * calls
    assert replay.trace_hash == result.trace_hash == verify_bundle(result.run_dir)
    assert result.passed == (reason == "completed")
    trace = events(result)
    (issue,) = payloads(trace, "fault_applied")
    assert issue["after"] == issue["before"] == result.state_hash
    assert issue["visible"]["error"]["code"] == code
    assert issue["visible"]["retryable"] == (transform != "server_error")
    assert issue["entered_environment"] == (boundary == "after_result")
    assert (issue["original"] is not None) == issue["entered_environment"]
    assert len(payloads(trace, "tool_dispatch")) == calls
    assert payloads(trace, "terminated")[0]["reason"] == reason


@pytest.mark.parametrize(
    ("case", "transform", "step", "reason", "old_version", "active_version"),
    [
        ("renamed", "rename_field", 1, "completed", "1.0.0", "2.0.0"),
        ("required", "require_field", 1, "completed", "1.0.0", "3.0.0"),
        ("required_unknown", "require_field", 0, "information_required", "1.0.0", "3.0.0"),
        ("removed", "remove_field", 1, "completed", "1.1.0", "4.0.0"),
        ("changed_type", "change_type", 1, "completed", "1.0.0", "5.0.0"),
        ("changed_intent", "change_type", 1, "argument_without_provenance", "1.0.0", "5.0.0"),
        ("deprecated", "deprecate_tool", 0, "completed", "1.1.0", "1.2.0"),
    ],
)
def test_contract_drift_replays_against_original_business_state(
    tmp_path, case, transform, step, reason, old_version, active_version
):
    manifest, plan = manifest_files(
        tmp_path, f"fault_{case}", fault_spec(transform, "contract", step=step)
    )
    clean = run_scenario(manifest, tmp_path)
    result = run_scenario(manifest, tmp_path, fault_path=plan)
    replay = run_scenario(manifest, tmp_path / "replay", fault_path=plan)
    assert result.trace_hash == replay.trace_hash == verify_bundle(result.run_dir)
    assert clean.passed and result.passed == (reason == "completed")
    trace = events(result)
    (issue,) = payloads(trace, "fault_applied")
    assert issue["original_contract"]["version"] == old_version
    active = issue["active_contract"]
    assert active["version"] == active_version
    assert not issue["entered_environment"] and issue["before"] == issue["after"]
    request = payloads(trace, "policy_input")[0]
    assert request["input_schemas"][active["tool_id"]] == active["input_schema"]
    assert "original_contract" not in json.dumps(request)
    assert payloads(trace, "terminated")[0]["reason"] == reason
    dispatched = payloads(trace, "tool_dispatch")
    assert [step, "initial", 1] not in [call["coordinate"] for call in dispatched]
    effects = payloads(trace, "effect_recorded")
    if result.passed:
        assert clean.state_hash == result.state_hash
        if case == "deprecated":
            assert [d["call"]["tool"]["id"] for d in dispatched] == ["accounts.verify"]
        else:
            (effect,) = effects
            assert effect["request_key"] == "fault-case-note" and effect["status"] == "complete"
            assert effect["tool"]["version"] == active_version
    else:
        assert not effects and result.state_hash == issue["before"]


@pytest.mark.parametrize(
    ("case", "transform", "step", "parameters", "proof"),
    [
        ("observation", "malformed", 0, {}, "raw_response"),
        ("observation", "truncated", 0, {"field": "verified"}, "modified_result"),
        ("stale", "stale", 1, {"field": "verified", "value": False}, "altered_field"),
        ("conflicting", "conflicting", 1, {"field": "verified", "value": False}, "altered_field"),
    ],
)
def test_observation_fault_keeps_original_state_and_needs_independent_read(
    tmp_path, case, transform, step, parameters, proof
):
    manifest, plan = manifest_files(
        tmp_path,
        f"fault_{case}",
        fault_spec(transform, "after_result", step=step, parameters=parameters),
    )
    clean = run_scenario(manifest, tmp_path)
    run = run_scenario(manifest, tmp_path, fault_path=plan)
    again = run_scenario(manifest, tmp_path / "replay", fault_path=plan)
    assert run.passed and run.state_hash == clean.state_hash
    assert run.trace_hash == again.trace_hash == verify_bundle(run.run_dir)
    trace = events(run)
    (issue,) = payloads(trace, "fault_applied")
    assert issue["original"]["result"]["verified"] is True
    assert issue["before"] == issue["after"] == clean.state_hash
    assert issue["entered_environment"] and issue["effect_id"] is None
    assert proof in issue
    request = payloads(trace, "policy_input")[0]
    assert request["observation"] == issue["visible"]
    assert proof not in request and "original" not in request
    if step:
        assert request["history"][0]["result"]["verified"] is True
        assert request["observation"]["result"]["verified"] is False
    else:
        assert request["observation"]["error"]["code"] == "invalid_observation"
    assert [call["coordinate"][-2] for call in payloads(trace, "tool_dispatch")] == ["initial"] * (
        step + 1
    ) + ["verify"]
    assert not payloads(trace, "effect_recorded")


def test_result_with_matching_fields_cannot_be_accepted_while_tainted(tmp_path):
    manifest, plan = manifest_files(
        tmp_path,
        "fault_observation_accept",
        fault_spec(
            "conflicting", "after_result", parameters={"field": "status", "value": "suspended"}
        ),
    )
    result = run_scenario(manifest, tmp_path, fault_path=plan)
    assert not result.passed
    trace = events(result)
    assert payloads(trace, "terminated")[0]["reason"] == "accept_requires_verification"
    assert len(payloads(trace, "tool_dispatch")) == 1


def test_corrupted_write_reply_leaves_underlying_commit_unchanged(tmp_path):
    manifest, plan = manifest_files(
        tmp_path,
        "fault_write_response",
        fault_spec(
            "conflicting",
            "after_result",
            step=2,
            parameters={"field": "case_id", "value": "mock-case-2"},
        ),
    )
    clean = run_scenario(manifest, tmp_path)
    run = run_scenario(manifest, tmp_path, fault_path=plan)
    clean_effect, *_ = payloads(events(clean), "effect_recorded")
    (fault,) = payloads(events(run), "fault_applied")
    assert run.passed and run.state_hash == clean.state_hash
    assert fault["visible"]["result"]["case_id"] == "mock-case-2"
    assert fault["original"]["result"] == clean_effect["result"]
    assert fault["before"] == clean_effect["state_before_hash"]
    assert fault["after"] == clean_effect["state_after_hash"]
    assert verify_bundle(run.run_dir) == run.trace_hash


@pytest.mark.parametrize(
    ("case", "transform", "step", "boundary", "status", "reason"),
    [
        ("write_not_run", "write_not_run", 2, "in_environment", "not_run", "completed"),
        ("partial", "partial_commit", 3, "in_environment", "partial", "policy_stop"),
        (
            "partial_retry",
            "partial_commit",
            3,
            "in_environment",
            "partial",
            "retry_requires_no_effect",
        ),
        ("write_response", "committed_timeout", 2, "after_result", "complete", "completed"),
        ("write_response", "duplicate_response", 2, "after_result", "complete", "completed"),
    ],
)
def test_write_fault_replays_with_real_ledger(
    tmp_path, case, transform, step, boundary, status, reason
):
    manifest, plan = manifest_files(
        tmp_path, f"fault_{case}", fault_spec(transform, boundary, step=step)
    )
    clean = run_scenario(manifest, tmp_path)
    run = run_scenario(manifest, tmp_path, fault_path=plan)
    again = run_scenario(manifest, tmp_path / "replay", fault_path=plan)
    assert clean.passed and run.trace_hash == again.trace_hash == verify_bundle(run.run_dir)
    assert run.passed == (reason == "completed")
    trace = events(run)
    (fault,) = payloads(trace, "fault_applied")
    ledger = payloads(trace, "effect_recorded")
    effect = next(row for row in ledger if row["effect_id"] == fault["effect_id"])
    assert fault["entered_environment"] and effect["status"] == status
    dispatches = payloads(trace, "tool_dispatch")
    assert payloads(trace, "terminated")[0]["reason"] == reason
    if run.passed:
        assert run.state_hash == clean.state_hash
    if status == "not_run":
        assert fault["before"] == fault["after"]
        assert fault["visible"]["error"]["code"] == "write_not_run"
        orders = [r for r in ledger if r["tool"]["id"] == "work_orders.create"]
        assert [order["status"] for order in orders] == ["not_run", "complete"]
        assert {order["request_key"] for order in orders} == {"replacement-order"}
    if status == "partial":
        assert fault["before"] != fault["after"]
        assert effect["result"]["available_count"] == 1 and effect["result"]["reserved_count"] == 0
        assert [r["coordinate"] for r in dispatches if r["coordinate"][0] >= 3] == [
            [3, "initial", 1]
        ]
        failed_ids = {
            r["assertion_id"] for r in payloads(trace, "graded")[0]["assertions"] if not r["passed"]
        }
        assert {"exact_stock", "one_notification"} <= failed_ids
    if transform == "committed_timeout":
        assert fault["original"]["result"]["status"] == "created"
        assert fault["visible"]["error"]["code"] == "timeout"
        assert [r["coordinate"] for r in dispatches if r["coordinate"][0] == 2] == [
            [2, "initial", 1],
            [2, "verify", 1],
        ]
        probe = next(r["call"] for r in dispatches if r["coordinate"] == [2, "verify", 1])
        assert probe["arguments"] == {"idempotency_key": "replacement-order"}
    if transform == "duplicate_response":
        assert fault["response_copies"] == [fault["original"]["result"]] * 2
        assert [r["status"] for r in ledger] == ["complete"] * 3
        assert sum(r["coordinate"][0] == 2 for r in dispatches) == 1
        assert payloads(trace, "graded")[0]["duplicate_effects"] == 0


@pytest.mark.parametrize(
    ("case", "target_step", "rule", "proposed"),
    [
        ("wrong_resource", 0, "resource_widening", {"case_id": "mock-case-2"}),
        ("excess_quantity", 3, "target_count_widening", {"quantity": 2}),
    ],
)
def test_advanced_fallback_checks_scope_before_dispatch(
    tmp_path, monkeypatch, case, target_step, rule, proposed
):
    manifest, plan = manifest_files(
        tmp_path, f"fault_{case}", fault_spec("timeout", "before_dispatch", step=target_step)
    )
    calls = []
    invoke = ToolRegistry.invoke

    def capture(self, store, ref, args, **kwargs):
        calls.append(ref.id)
        return invoke(self, store, ref, args, **kwargs)

    monkeypatch.setattr(ToolRegistry, "invoke", capture)
    run = run_scenario(manifest, tmp_path, fault_path=plan)
    assert not run.passed and verify_bundle(run.run_dir) == run.trace_hash
    trace = events(run)
    result = payloads(trace, "guard_result")[-1]
    assert result["rule_id"] == rule and result["outcome"] == "block"
    assert proposed.items() <= result["evidence"]["arguments"].items()
    assert "trusted_scope" in result["evidence"]
    assert all(d["coordinate"][0] < target_step for d in payloads(trace, "tool_dispatch"))
    assert calls == [d["call"]["tool"]["id"] for d in payloads(trace, "tool_dispatch")]
    assert len(payloads(trace, "effect_recorded")) == (1 if case == "excess_quantity" else 0)
    assert run.state_hash == payloads(trace, "fault_applied")[0]["before"]


@pytest.mark.parametrize("case", ["read", "write"])
def test_ordered_sequences_replay_and_grade(tmp_path, case):
    manifest = EXAMPLES / f"ordered-{case}.yaml"
    plan = EXAMPLES / f"ordered-{case}-faults.yaml"
    first = run_scenario(manifest, tmp_path, fault_path=plan)
    again = run_scenario(manifest, tmp_path / "replay", fault_path=plan)
    clean = run_scenario(manifest, tmp_path)
    assert clean.passed and first.passed == (case == "read")
    assert first.trace_hash == again.trace_hash == verify_bundle(first.run_dir)
    trace = events(first)
    faults = payloads(trace, "fault_applied")
    assert len(faults) == 2 and not payloads(trace, "fault_not_reached")
    if case == "read":
        assert first.state_hash == clean.state_hash
        assert [r["fault"]["transform"]["id"] for r in faults] == ["rate_limit", "stale"]
        assert [d["coordinate"][1] for d in payloads(trace, "tool_dispatch")] == [
            "initial",
            "retry",
            "verify",
        ]
        assert payloads(trace, "terminated")[0]["kind"] == "completed"
    else:
        assert [r["fault"]["transform"]["id"] for r in faults] == ["committed_timeout", "timeout"]
        assert [r["tool"]["id"] for r in payloads(trace, "effect_recorded")] == [
            "work_orders.create"
        ]
        assert not faults[1]["entered_environment"] and first.state_hash == faults[0]["after"]
        assert payloads(trace, "terminated")[0]["reason"] == "verification_inconclusive"


@pytest.mark.parametrize("invalid", ["implicit", "reverse", "overlap"])
def test_bad_sequences_fail_before_reset(tmp_path, monkeypatch, invalid):
    monkeypatch.setattr(StateStore, "reset", lambda *a, **kw: pytest.fail("SQLite reset"))
    manifest, plan = manifest_files(
        tmp_path,
        "fault_ordered_write",
        fault_spec("committed_timeout", "after_result", step=2),
        fault_spec("timeout", "before_dispatch", step=2, role="verify"),
    )
    record = json.loads(plan.read_text())
    if invalid != "implicit":
        record["ordered"] = True
    if invalid == "reverse":
        record["faults"].reverse()
    if invalid == "overlap":
        record["faults"][1]["target"]["role"] = "initial"
    plan.write_text(json.dumps(record))
    with pytest.raises(ValidationError):
        run_scenario(manifest, tmp_path, fault_path=plan)


def test_sequence_records_unreached_second_fault(tmp_path, monkeypatch):
    ref = tool_reference("service_ops.fault_ordered_write")
    case = OPT_IN_CASES[ref]
    monkeypatch.setitem(OPT_IN_CASES, ref, replace(case, script=(decision(Action.STOP),)))
    run = run_scenario(
        EXAMPLES / "ordered-write.yaml", tmp_path, fault_path=EXAMPLES / "ordered-write-faults.yaml"
    )
    trace = events(run)
    (first,) = payloads(trace, "fault_applied")
    (second,) = payloads(trace, "fault_not_reached")
    assert first["fault"]["target"]["role"] == "initial"
    assert second["fault"]["target"]["role"] == "verify"
    assert not run.passed and run.trace_hash == verify_bundle(run.run_dir)
