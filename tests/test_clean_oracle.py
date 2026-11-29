import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolswap.cli import app
from toolswap.config import InputError
from toolswap.contracts import SCHEMA_VERSION, Reference, ResolvedRunManifest
from toolswap.recovery.benchmark import BENCHMARK_POLICY, CLEAN_ORACLE, TEMPLATES
from toolswap.recovery.evidence import verify_bundle
from toolswap.recovery.fault_cases import assertion
from toolswap.recovery.gateway import Gateway
from toolswap.recovery.scenarios import OPT_IN_CASES, OracleRejected, admit_case, run_benchmark
from toolswap.scenario import FIXTURES
from toolswap.service_tools import ToolRegistry
from toolswap.state import StateStore

EXAMPLE = Path("examples/benchmark/clean-oracle.yaml").resolve()
READ = Reference(id="service_ops.fault_read", version=SCHEMA_VERSION)
TIMEOUT = Reference(id="train.read_timeout", version=SCHEMA_VERSION)
RENAME = Reference(id="train.note_rename", version=SCHEMA_VERSION)


def manifest(scenario=READ):
    return ResolvedRunManifest(
        schema_version=SCHEMA_VERSION, scenario=scenario, policy=BENCHMARK_POLICY, seed=17
    )


def events(folder):
    return [json.loads(line) for line in (folder / "trace.jsonl").read_bytes().splitlines()]


def test_clean_oracle_proof_is_deterministic_and_binds_original_tool_contract(tmp_path):
    config = manifest(TEMPLATES[RENAME].manifest.scenario)
    first = admit_case(config, tmp_path / "first", FIXTURES, namespace="train", template=RENAME)
    again = admit_case(config, tmp_path / "second", FIXTURES, namespace="train", template=RENAME)
    assert first == again and first.seed == 17 and first.scenario == config.scenario
    benchmark = run_benchmark(
        config, tmp_path / "first", FIXTURES, namespace="train", template=RENAME
    )
    assert benchmark.passed and verify_bundle(benchmark.run_dir) == benchmark.trace_hash
    faulted = events(benchmark.run_dir)
    assert faulted[1]["payload"]["benchmark"]["oracle"] == first.model_dump(mode="json")
    folder = benchmark.run_dir.parent / first.run_id
    assert verify_bundle(folder, first.trace_hash) == first.trace_hash
    clean = events(folder)
    assert not any(e["actor"] == "policy" or e["event_type"] == "fault_applied" for e in clean)
    assert clean[0]["state_before_hash"] == first.initial_snapshot
    assert clean[1]["payload"]["oracle_recipe_hash"] == first.recipe_hash
    assert clean[-1]["payload"]["state_hash"] == first.final_state_hash == benchmark.state_hash
    assert "fault_plan" not in clean[1]["payload"]
    writes = [e["payload"] for e in clean if e["event_type"] == "effect_recorded"]
    assert [(item["tool"]["version"], item["status"]) for item in writes] == [("1.0.0", "complete")]
    assert [
        (e["payload"]["tool"]["version"], e["payload"]["status"])
        for e in faulted
        if e["event_type"] == "effect_recorded"
    ] == [("2.0.0", "complete")]


@pytest.mark.parametrize(
    "problem", ["required", "forbidden", "communication", "postcondition", "infrastructure"]
)
def test_clean_failure_blocks_fault_dispatch_and_keeps_evidence(tmp_path, monkeypatch, problem):
    case = OPT_IN_CASES[READ]
    if problem in {"required", "forbidden"}:
        failure = assertion(
            "rejected_oracle_state",
            ("tables", "accounts", 0, "verified"),
            0 if problem == "required" else 1,
            kind=problem,
        )
        case = replace(case, benchmark_assertions=(*case.benchmark_assertions, failure))
    elif problem == "communication":
        case = replace(case, claims=case.claims | {"verified": False})
    elif problem == "postcondition":
        step = case.steps[0]
        case = replace(
            case, steps=(step.model_copy(update={"expected": step.expected | {"verified": False}}),)
        )
    else:

        def fail_lookup(*args, **kwargs):
            raise sqlite3.OperationalError("private infrastructure error")

        monkeypatch.setattr(ToolRegistry, "invoke", fail_lookup)
    monkeypatch.setitem(OPT_IN_CASES, READ, case)
    execute = Gateway.execute
    calls = []

    def observe(self, *args, **kwargs):
        calls.append(kwargs.get("fault"))
        return execute(self, *args, **kwargs)

    monkeypatch.setattr(Gateway, "execute", observe)
    with pytest.raises(OracleRejected) as rejected:
        run_benchmark(manifest(), tmp_path, FIXTURES, namespace="train", template=TIMEOUT)
    clean = rejected.value.run
    assert calls == [None]
    assert not clean.passed and clean.infrastructure_failure == (problem == "infrastructure")
    assert list(clean.run_dir.parent.iterdir()) == [clean.run_dir]
    assert verify_bundle(clean.run_dir) == clean.trace_hash
    rows = events(clean.run_dir)
    assert all(e["actor"] != "policy" and e["event_type"] != "fault_applied" for e in rows)
    if problem in {"required", "forbidden", "communication"}:
        assert any(
            not result["passed"] and result["kind"] == problem
            for result in rows[-2]["payload"]["assertions"]
        )
    if problem == "postcondition":
        assert rows[-1]["payload"]["reason"] == "clean_postcondition_failed"
    if problem == "infrastructure":
        assert rows[-1]["payload"]["kind"] == "infrastructure_failure"
        assert "private infrastructure error" not in json.dumps(rows)


def test_bad_fault_placement_is_rejected_before_clean_reset(tmp_path, monkeypatch):
    spec = TEMPLATES[TIMEOUT]
    fault = spec.manifest.faults[0]
    invalid = fault.model_copy(update={"target": fault.target.model_copy(update={"step": 99})})
    monkeypatch.setitem(
        TEMPLATES,
        TIMEOUT,
        spec.model_copy(
            update={
                "manifest": spec.manifest.model_copy(update={"faults": (invalid,)}),
            }
        ),
    )
    monkeypatch.setattr(StateStore, "reset", lambda *a, **kw: pytest.fail("unexpected clean reset"))
    with pytest.raises(InputError, match="eligible"):
        admit_case(manifest(), tmp_path, FIXTURES, namespace="train", template=TIMEOUT)


@pytest.mark.parametrize("exit_code", [0, 1, 2, 3])
def test_clean_oracle_cli_outcomes(tmp_path, monkeypatch, exit_code):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "clean.yaml"
    config.write_text(manifest().model_copy(update={"policy": CLEAN_ORACLE}).model_dump_json())
    path = EXAMPLE if exit_code == 0 else config
    args = ["scenario", "run", "--manifest", str(path)]
    if exit_code == 1:
        case = OPT_IN_CASES[READ]
        monkeypatch.setitem(
            OPT_IN_CASES, READ, replace(case, claims=case.claims | {"verified": False})
        )
    elif exit_code == 2:
        args += ["--fault-manifest", "unread.yaml"]
    elif exit_code == 3:

        def fail_lookup(*a, **kw):
            raise sqlite3.OperationalError("hidden error")

        monkeypatch.setattr(ToolRegistry, "invoke", fail_lookup)
    result = CliRunner().invoke(app, args)
    assert result.exit_code == exit_code, result.output
    if exit_code != 2:
        folder = next((tmp_path / "artifacts" / "runs").iterdir())
        assert verify_bundle(folder) in result.stdout
        assert f"Outcome: { {0: 'PASS', 1: 'FAIL', 3: 'ERROR'}[exit_code] }" in result.stdout
