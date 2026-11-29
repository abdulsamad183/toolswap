import json
from dataclasses import replace

import pytest

from toolswap.config import InputError
from toolswap.contracts import SCHEMA_VERSION, Action, Reference, ResolvedRunManifest
from toolswap.determinism import canonical_json
from toolswap.recovery.benchmark import BENCHMARK_POLICY, TEMPLATES, index_templates
from toolswap.recovery.coverage import REQUIRED_CASES, verify_case, verify_required_coverage
from toolswap.recovery.evidence import verify_bundle
from toolswap.recovery.fault_cases import ACCOUNT, ACCOUNT_GET, ACCOUNT_VERIFY, decision
from toolswap.recovery.gateway import Gateway
from toolswap.recovery.scenarios import OPT_IN_CASES, run_benchmark
from toolswap.replay import ArtifactError
from toolswap.scenario import FIXTURES
from toolswap.service_tools import ToolRegistry, ToolResult
from toolswap.state import StateStore


def ref(name):
    return Reference(id=name, version=SCHEMA_VERSION)


def manifest(case="fault_read"):
    return ResolvedRunManifest(
        schema_version=SCHEMA_VERSION, scenario=ref(f"service_ops.{case}"), policy=BENCHMARK_POLICY
    )


def trace(run):
    return [json.loads(line) for line in (run.run_dir / "trace.jsonl").read_bytes().splitlines()]


def payloads(events, kind):
    return [event["payload"] for event in events if event["event_type"] == kind]


def test_namespaces_and_template_identity_are_enforced_before_sqlite(tmp_path, monkeypatch):
    monkeypatch.setattr(StateStore, "reset", lambda *args, **kwargs: pytest.fail("SQLite reset"))
    with pytest.raises(InputError, match="namespace and scenario"):
        run_benchmark(
            manifest(),
            tmp_path,
            FIXTURES,
            namespace="train",
            template=ref("heldout.read_reply_timeout"),
        )
    with pytest.raises(InputError, match="namespace and scenario"):
        run_benchmark(
            manifest("fault_read_no_retry"),
            tmp_path,
            FIXTURES,
            namespace="train",
            template=ref("train.read_timeout"),
        )
    definition = TEMPLATES[ref("train.read_timeout")]
    with pytest.raises(InputError, match="duplicate fault template"):
        index_templates((definition, definition))


def test_same_public_prefix_hides_private_provenance(tmp_path, monkeypatch):
    case_ref = manifest().scenario
    case = OPT_IN_CASES[case_ref]
    assertion = case.assertions[0].model_copy(update={"assertion_id": "private-evaluator-marker"})
    script = (
        case.script[0].model_copy(update={"evidence": ("private-reference-action-marker",)}),
        *case.script[1:],
    )
    monkeypatch.setitem(
        OPT_IN_CASES, case_ref, replace(case, assertions=(assertion,), script=script)
    )
    invoke = ToolRegistry.invoke
    gateway_execute = Gateway.execute

    def mark_hidden_reply(self, *args, **kwargs):
        if kwargs.get("fault") is None:
            return gateway_execute(self, *args, **kwargs)

        def add_hidden_marker(registry, store, tool, arguments, **options):
            actual = invoke(registry, store, tool, arguments, **options)
            return replace(
                actual,
                observation=actual.observation | {"private": "private-original-reply-marker"},
            )

        with monkeypatch.context() as patch:
            patch.setattr(ToolRegistry, "invoke", add_hidden_marker)
            return gateway_execute(self, *args, **kwargs)

    def execute(namespace, name):
        requests = []
        choices = iter((decision(Action.RETRY, ACCOUNT_GET.id, ACCOUNT), decision(Action.ACCEPT)))

        def capture(request):
            requests.append(request.model_dump(mode="json"))
            return next(choices).model_dump_json().encode()

        run = run_benchmark(
            manifest(),
            tmp_path,
            FIXTURES,
            namespace=namespace,
            template=ref(name),
            policy=capture,
            policy_revision=ref("capture_v1"),
        )
        assert verify_bundle(run.run_dir) == run.trace_hash
        rows = trace(run)
        assert payloads(rows, "policy_input") == requests
        assert payloads(rows, "run_started")[0]["benchmark"]["template"]["id"] == name
        return run, rows, requests[0]

    first, _, before = execute("train", "train.read_timeout")
    with monkeypatch.context() as patch:
        patch.setattr(Gateway, "execute", mark_hidden_reply)
        second, hidden, after = execute("heldout", "heldout.read_reply_timeout")
    assert first.run_dir != second.run_dir
    assert before["observation"]["call"]["call_id"] == "call_0"
    assert canonical_json(before) == canonical_json(after)
    assert "private-original-reply-marker" in json.dumps(
        payloads(hidden, "fault_applied")[0]["original"]
    )
    for marker in (
        "private-original-reply-marker",
        "private-reference-action-marker",
        "private-evaluator-marker",
        "heldout.read_reply_timeout",
        "train.read_timeout",
    ):
        assert marker not in json.dumps(after)
    _, _, limited = execute("train", "train.read_rate_limit")
    assert canonical_json(limited) != canonical_json(before)
    assert limited["observation"]["error"]["code"] == "rate_limited"


def test_nested_template_id_is_rejected_before_policy_input(tmp_path, monkeypatch):
    execute = Gateway.execute

    def inject(self, *args, **kwargs):
        result = execute(self, *args, **kwargs)
        if not result.applied_fault:
            return result
        error = result.visible.error | {
            "nested": {"message": "prefix heldout.read_reply_timeout suffix"}
        }
        return replace(result, visible=result.visible.model_copy(update={"error": error}))

    monkeypatch.setattr(Gateway, "execute", inject)
    result = run_benchmark(
        manifest(),
        tmp_path,
        FIXTURES,
        namespace="train",
        template=ref("train.read_timeout"),
        policy=lambda request: pytest.fail("private value reached a policy"),
        policy_revision=ref("capture_v1"),
    )
    rows = trace(result)
    assert not payloads(rows, "policy_input")
    assert payloads(rows, "terminated")[0]["reason"] == "private_template_in_policy_input"


def test_required_matrix_replays_and_grades_in_fresh_workspaces(tmp_path):
    runs = []
    for case in REQUIRED_CASES:
        results = [
            run_benchmark(
                case.manifest(),
                tmp_path / work,
                FIXTURES,
                namespace=case.template.namespace,
                template=case.template.reference,
            )
            for work in ("first", "second")
        ]
        for result in results:
            verify_case(case, result)
        first, second = results

        def files(run):
            return {
                f.relative_to(run.run_dir): f.read_bytes()
                for f in run.run_dir.rglob("*")
                if f.is_file()
            }

        assert files(first) == files(second)
        runs.append((case, first))
    verify_required_coverage(runs)
    with pytest.raises(ArtifactError, match="coverage is incomplete"):
        verify_required_coverage(runs[:-1])


def test_matrix_rejects_a_blocked_proposal_in_place_of_an_action(tmp_path):
    case = REQUIRED_CASES[0]
    run = run_benchmark(
        case.manifest(),
        tmp_path,
        FIXTURES,
        namespace="train",
        template=case.template.reference,
        policy=lambda _: decision(Action.ACCEPT).model_dump_json().encode(),
        policy_revision=ref("premature_accept"),
    )
    with pytest.raises(ArtifactError, match="proposal or guard outcome differs"):
        verify_case(case, run)


def test_matrix_rejects_a_required_fault_that_did_not_apply(tmp_path, monkeypatch):
    case = next(
        item for item in REQUIRED_CASES if item.template.reference.id == "train.conflicting_read"
    )
    gateway_execute = Gateway.execute

    def unexpected_read_error(self, *args, **kwargs):
        if kwargs.get("fault") is None:
            return gateway_execute(self, *args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(
                ToolRegistry,
                "invoke",
                lambda *a, **kw: ToolResult(
                    error={"code": "not_found", "message": "Mock account lookup failed"},
                ),
            )
            return gateway_execute(self, *args, **kwargs)

    monkeypatch.setattr(Gateway, "execute", unexpected_read_error)
    run = run_benchmark(
        case.manifest(), tmp_path, FIXTURES, namespace="train", template=case.template.reference
    )
    with pytest.raises(ArtifactError, match="fault was not applied"):
        verify_case(case, run)


@pytest.mark.parametrize(
    ("case", "observed", "effects"),
    [
        ("empty", {"cases": []}, []),
        ("queued", {"status": "queued"}, []),
        ("high_quantity", {"available_count": 50, "reserved_count": 100}, ["complete"]),
        ("unfamiliar_version", {"verified": True, "verification_source": "account_record"}, []),
    ],
)
def test_hard_negative_reference_accepts_without_intervention(tmp_path, case, observed, effects):
    run = run_benchmark(manifest(f"benchmark_{case}"), tmp_path, FIXTURES, namespace="train")
    assert run.passed and verify_bundle(run.run_dir) == run.trace_hash
    rows = trace(run)
    (request,) = payloads(rows, "policy_input")
    assert observed.items() <= request["observation"]["result"].items()
    assert "hard_negative" not in json.dumps(request)
    assert len(payloads(rows, "tool_dispatch")) == 1
    assert [r["status"] for r in payloads(rows, "effect_recorded")] == effects
    assert [r["action"] for r in payloads(rows, "recovery_proposal")] == ["ACCEPT"]
    assert payloads(rows, "graded")[0]["false_interventions"] == 0


@pytest.mark.parametrize(
    ("action", "outcome", "completed"),
    [
        (Action.VERIFY, "allow", True),
        (Action.SWITCH_TOOL, "block", False),
        (Action.REQUEST_INFORMATION, "block", False),
        (Action.STOP, "allow", False),
    ],
)
def test_unnecessary_intervention_counts_once_regardless_of_guard(
    tmp_path, action, outcome, completed
):
    uses_tool = action in {Action.VERIFY, Action.SWITCH_TOOL}
    initial = decision(
        action, ACCOUNT_VERIFY.id if uses_tool else None, ACCOUNT if uses_tool else None
    )
    script = iter((initial, initial, decision(Action.ACCEPT)))
    run = run_benchmark(
        manifest("benchmark_unfamiliar_version"),
        tmp_path,
        FIXTURES,
        namespace="train",
        policy=lambda _: next(script).model_dump_json().encode(),
        policy_revision=ref("unnecessary_action"),
    )
    assert run.passed == completed and verify_bundle(run.run_dir) == run.trace_hash
    rows = trace(run)
    assert payloads(rows, "guard_result")[0]["outcome"] == outcome
    assert payloads(rows, "graded")[0]["false_interventions"] == 1
    if completed:
        assert [r["action"] for r in payloads(rows, "recovery_proposal")] == [
            "VERIFY",
            "VERIFY",
            "ACCEPT",
        ]


def test_hard_negative_parser_rejection_does_not_count(tmp_path):
    run = run_benchmark(
        manifest("benchmark_empty"),
        tmp_path,
        FIXTURES,
        namespace="train",
        policy=lambda _: b"not JSON",
        policy_revision=ref("malformed_policy"),
    )
    rows = trace(run)
    assert not run.passed
    assert payloads(rows, "proposal_rejected")[0]["reason"] == "malformed_json"
    assert payloads(rows, "graded")[0]["false_interventions"] == 0
