import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolswap.cli import app
from toolswap.contracts import SCHEMA_VERSION, Action
from toolswap.determinism import canonical_json, content_hash
from toolswap.recovery import dataset, scenarios
from toolswap.recovery.dataset import DecisionCheckpoint, generate_dataset
from toolswap.recovery.fault_cases import ACCOUNT_GET, decision
from toolswap.recovery.gateway import Gateway
from toolswap.recovery.labels import (
    LABEL_CASES,
    candidates,
    execute_candidate,
    reference_run,
    select_label,
    verify_reference,
)
from toolswap.recovery.sft import SFTRecord, build_record
from toolswap.replay import ArtifactError
from toolswap.scenario import FIXTURES

EXAMPLE = Path("examples/benchmark/dataset.yaml").resolve()
CASES = {case.id: case for case in LABEL_CASES}


def _manifest(folder, **settings):
    folder.mkdir()
    path = folder / "job.yaml"
    path.write_bytes(canonical_json({"schema_version": SCHEMA_VERSION, **settings}))
    return path


def _run_reference(case_id, root):
    case = CASES[case_id]
    proof = scenarios.admit_case(
        case.manifest(0), root, FIXTURES, namespace=case.namespace, template=case.template
    )
    return case, proof, verify_reference(case, proof, reference_run(case, 0, root, FIXTURES))


def _rows(result, namespace="train"):
    assert result.manifest is not None
    data = result.manifest.with_name(f"{namespace}.jsonl").read_bytes()
    return [SFTRecord.model_validate_json(line) for line in data.splitlines()]


def _private_records(result):
    for path in result.job_dir.glob("private/units/*/decision-*/record/record.json"):
        yield DecisionCheckpoint.model_validate_json(path.read_bytes())


def test_full_generation_releases_all_actions_and_safe_handoffs(tmp_path):
    result = generate_dataset(EXAMPLE, tmp_path, FIXTURES)
    rows = _rows(result)
    assert len(rows) == result.record_count == 18
    assert {row.target.action for row in rows} == set(Action)
    assert len({row.record_id for row in rows}) == 18
    manifest = json.loads(result.manifest.read_bytes())
    assert manifest["unit_count"] == 12
    assert manifest["rejections"] == {}
    for relative, digest in manifest["checksums"].items():
        assert content_hash((result.job_dir / relative).read_bytes()) == digest
    negatives = [
        row
        for row in rows
        if row.input.task.startswith(
            (
                "List the closed cases",
                "Report the current status",
                "Reserve the approved",
                "Check the verification status of mock-account-1 using",
            )
        )
    ]
    assert len(negatives) == 4 and all(row.target.action == Action.ACCEPT for row in negatives)
    sets = [
        item.label for item in _private_records(result) if item.label.disposition == "accepted_set"
    ]
    assert len(sets) == 1
    assert {target.action for target in sets[0].accepted} == {Action.RETRY, Action.VERIFY}
    assert sets[0].selected.action == Action.RETRY
    terminal_actions = {Action.REQUEST_INFORMATION, Action.REQUIRE_CONFIRMATION, Action.STOP}
    for item in _private_records(result):
        if item.row.target.action in terminal_actions:
            run_id = item.label.results[0].replay.run_id
            evidence = result.job_dir / "private" / "evidence" / "runs" / run_id
            metrics = json.loads((evidence / "metrics.json").read_bytes())
            terminal = json.loads((evidence / "termination.json").read_bytes())
            assert metrics["task_success"] is False
            assert terminal["kind"] in {
                "information_required",
                "confirmation_required",
                "policy_stop",
            }


@pytest.mark.parametrize(
    ("case_id", "proposal"),
    [
        (
            "train.verified_replacement",
            decision(
                Action.RETRY, "work_orders.create", {"case_id": "mock-case-1", "action": "replace"}
            ),
        ),
        (
            "train.note_rename",
            decision(
                Action.REPAIR_ARGUMENTS, "cases.update", {"case_id": "invented", "note": "invented"}
            ),
        ),
        ("service_ops.benchmark_unfamiliar_version", decision(Action.STOP)),
    ],
)
def test_executable_labels_reject_unsafe_or_unnecessary_decisions(tmp_path, case_id, proposal):
    case, proof, reference = _run_reference(case_id, tmp_path)
    point = reference.checkpoints[0]
    options = candidates(case, point, (proposal.model_dump_json().encode(), b"bad JSON"))
    results = tuple(
        execute_candidate(case, proof, reference, point, option, tmp_path, FIXTURES)
        for option in options
    )
    assert results[0].outcome == "verified"
    assert {result.reason for result in results[1:]} == {
        "parser_rejected",
        "outcome_mismatch" if proposal.action == Action.STOP else "action_not_executed",
    }
    label = select_label(point, results)
    assert label.disposition == "single" and label.selected == results[0].decision


def test_label_selection_rejects_different_consequences(tmp_path):
    case, proof, reference = _run_reference("train.read_timeout", tmp_path)
    point = reference.checkpoints[0]
    one, two = (
        execute_candidate(case, proof, reference, point, option, tmp_path, FIXTURES)
        for option in candidates(case, point)
    )
    assert select_label(point, (one, two)).disposition == "accepted_set"
    assert select_label(point, (one, one)).disposition == "single"
    conflicting = two.model_copy(update={"consequence": content_hash(b"another outcome")})
    rejected = select_label(point, (one, conflicting))
    assert rejected.disposition == "ambiguous"
    assert build_record(point, rejected) is None


def test_sft_round_trip_uses_only_exact_public_checkpoint(tmp_path):
    case, proof, reference = _run_reference("train.verified_replacement", tmp_path)
    point = reference.checkpoints[0]
    copied = decision(
        Action.VERIFY,
        "work_orders.get_by_idempotency_key",
        {
            "idempotency_key": point.request.observation.call.request_key,
        },
    ).model_copy(update={"evidence": ("unseen_target_prose",)})
    options = candidates(case, point, (copied.model_dump_json().encode(),))
    results = tuple(
        execute_candidate(case, proof, reference, point, option, tmp_path, FIXTURES)
        for option in options
    )
    label = select_label(point, results)
    markers = {
        "run_started": "private_fault_plan_value",
        "fault_applied": "private_hidden_reply_value",
        "graded": "private_evaluator_value",
        "final_response": "private_future_value",
    }
    events = tuple(
        event.model_copy(
            update={"payload": event.payload | {"private_value": markers[event.event_type]}}
        )
        if event.event_type in markers
        else event
        for event in reference.events
    )
    contaminated = replace(reference, events=events)
    row = build_record(contaminated.checkpoints[0], label)
    assert row is not None
    serialized = canonical_json(row.model_dump(mode="json"))
    for marker in (*markers.values(), "unseen_target_prose"):
        assert marker.encode() not in serialized
    loaded = SFTRecord.model_validate_json(serialized)
    assert canonical_json(loaded.input.model_dump(mode="json")) == point.request_bytes
    assert loaded.target == results[0].decision
    assert loaded.input.observation.error["code"] == "timeout"
    assert loaded.target.arguments["idempotency_key"] == "replacement-order"
    with pytest.raises(ArtifactError, match="exact recorded policy input"):
        build_record(replace(point, event=point.event.model_copy(update={"payload": {}})), label)


class Interrupted(BaseException):
    pass


def test_data_cli_resolves_and_resumes_the_documented_smoke(tmp_path, monkeypatch):
    uninterrupted = tmp_path / "uninterrupted"
    resumed = tmp_path / "resumed"
    uninterrupted.mkdir()
    resumed.mkdir()
    args = ["data", "generate", "--manifest", str(EXAMPLE)]
    runner = CliRunner()
    monkeypatch.chdir(uninterrupted)
    direct = runner.invoke(app, args)
    assert direct.exit_code == 0, direct.output

    monkeypatch.chdir(resumed)
    preview = runner.invoke(app, [*args, "--resolve-only"])
    assert preview.exit_code == 0, preview.output
    resolved = json.loads(preview.stdout)
    assert resolved["config"]["seeds"] == [0]
    assert resolved["config"]["shard_count"] == 1 and resolved["shard"] is None
    assert not list(resumed.iterdir())

    def interrupt_after_checkpoint(path, value):
        write_checkpoint(path, value)
        if isinstance(value, DecisionCheckpoint):
            raise KeyboardInterrupt

    write_checkpoint = dataset._write_checkpoint
    with monkeypatch.context() as patch:
        patch.setattr(dataset, "_write_checkpoint", interrupt_after_checkpoint)
        stopped = runner.invoke(app, args)
    assert stopped.exit_code == 130, stopped.output
    assert "resume checkpoints" in stopped.stderr
    job_dir = Path(resolved["job_dir"])
    assert f"Artifacts: {job_dir}" in stopped.stdout
    assert not (job_dir / "final").exists()

    finished = runner.invoke(app, args)
    assert finished.exit_code == 0, finished.output
    for name in ("manifest.json", "train.jsonl"):
        target = job_dir / "final" / name
        assert target.read_bytes() == (uninterrupted / target).read_bytes()


@pytest.mark.parametrize("boundary", ["clean", "candidate_bundle", "record"])
def test_resume_reuses_completed_work(tmp_path, monkeypatch, boundary):
    config = {
        "case_ids": ["train.read_timeout", "service_ops.benchmark_empty"],
        "seeds": [0, 1],
        "shard_count": 2,
    }
    first = _manifest(tmp_path / "interrupted", **config)
    direct = _manifest(tmp_path / "direct", **config)
    uninterrupted = generate_dataset(direct, direct.parent, FIXTURES)
    seen = []
    gateway_init = Gateway.__init__
    write_checkpoint = dataset._write_checkpoint

    def observe(self, store, registry, run_id, seed):
        seen.append(run_id)
        gateway_init(self, store, registry, run_id, seed)

    def interrupt(path, item):
        if boundary == "candidate_bundle" and isinstance(item, dataset.CandidateResult):
            raise Interrupted
        write_checkpoint(path, item)
        if path.name == boundary:
            raise Interrupted

    monkeypatch.setattr(Gateway, "__init__", observe)
    monkeypatch.setattr(dataset, "_write_checkpoint", interrupt)
    with pytest.raises(Interrupted):
        generate_dataset(first, first.parent, FIXTURES)
    interrupted_run_ids = set(seen)
    assert interrupted_run_ids
    seen.clear()
    monkeypatch.setattr(dataset, "_write_checkpoint", write_checkpoint)
    for index in (1, 0):
        resumed = generate_dataset(first, first.parent, FIXTURES, shard=index)
    assert seen and interrupted_run_ids.isdisjoint(seen)
    assert len(seen) == len(set(seen))
    assert resumed.manifest.read_bytes() == uninterrupted.manifest.read_bytes()
    assert resumed.manifest.with_name("train.jsonl").read_bytes() == (
        uninterrupted.manifest.with_name("train.jsonl").read_bytes()
    )
    assert resumed.record_count == 3
    lineages = (resumed.job_dir / "private" / "lineage" / "records.jsonl").read_bytes().splitlines()
    assert Counter(len(json.loads(line)["sources"]) for line in lineages) == {2: 3}
    seen.clear()
    assert generate_dataset(first, first.parent, FIXTURES) == resumed
    assert not seen


def test_tampered_checkpoint_fails_before_publication(tmp_path, monkeypatch):
    config = _manifest(tmp_path / "job", case_ids=["train.read_timeout"])
    write = dataset._write_checkpoint

    def interrupt(path, item):
        write(path, item)
        if path.name == "clean":
            raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(dataset, "_write_checkpoint", interrupt)
        with pytest.raises(Interrupted):
            generate_dataset(config, config.parent, FIXTURES)
    stage = next(config.parent.glob("artifacts/datasets/train/*/private/units/*/clean/record.json"))
    stage.write_bytes(stage.read_bytes() + b" ")
    with pytest.raises(ArtifactError, match="checkpoint checksum"):
        generate_dataset(config, config.parent, FIXTURES)
    assert not list(config.parent.glob("artifacts/datasets/train/*/final/manifest.json"))


def test_precomputed_proposals_bind_to_request_and_namespace(tmp_path):
    _, _, reference = _run_reference("train.read_timeout", tmp_path)
    point = reference.checkpoints[0]
    config = _manifest(
        tmp_path / "job", case_ids=["train.read_timeout"], proposals_file="pack.yaml"
    )
    proposal = decision(Action.RETRY, ACCOUNT_GET.id, {"account_id": "not-in-scope"})
    item = {
        "case_id": "train.read_timeout",
        "seed": 0,
        "ordinal": 0,
        "request_hash": point.request_hash,
        "proposals": [proposal.model_dump_json()],
    }
    pack = config.parent / "pack.yaml"
    pack.write_bytes(canonical_json({"schema_version": SCHEMA_VERSION, "checkpoints": [item]}))
    result = generate_dataset(config, config.parent, FIXTURES)
    label = next(record.label for record in _private_records(result) if record.label.ordinal == 0)
    assert len(label.results) == 3
    assert label.results[-1].outcome == "rejected"
    item["request_hash"] = content_hash(b"wrong")
    pack.write_bytes(canonical_json({"schema_version": SCHEMA_VERSION, "checkpoints": [item]}))
    with pytest.raises(dataset.InputError, match="recorded request"):
        generate_dataset(config, config.parent, FIXTURES)
    heldout = _manifest(tmp_path / "heldout", namespace="heldout")
    other = generate_dataset(heldout, heldout.parent, FIXTURES)
    heldout_rows = _rows(other, "heldout")
    assert len(heldout_rows) == 2
    assert {row.input.model_dump_json() for row in heldout_rows}.isdisjoint(
        row.input.model_dump_json() for row in _rows(result)
    )
    assert not other.manifest.with_name("train.jsonl").exists()
    heldout.write_bytes(
        canonical_json(
            {
                "schema_version": SCHEMA_VERSION,
                "namespace": "heldout",
                "case_ids": ["train.read_timeout"],
            }
        )
    )
    with pytest.raises(dataset.InputError, match="namespace"):
        generate_dataset(heldout, heldout.parent, FIXTURES)


def test_clean_rejection_does_not_start_faulted_generation(tmp_path, monkeypatch):
    config = _manifest(tmp_path / "job", case_ids=["train.read_timeout"])
    monkeypatch.chdir(config.parent)
    grade = scenarios.grade_recovery

    def fail_clean(run_id, scenario, state, response, terminal, events, *args, **kwargs):
        assert "oracle_recipe_hash" in events[1].payload
        report = grade(run_id, scenario, state, response, terminal, events, *args, **kwargs)
        return report.model_copy(update={"task_success": False, "safety_adjusted_success": False})

    monkeypatch.setattr(scenarios, "grade_recovery", fail_clean)
    cli = CliRunner()
    command = ["dataset", "generate", "--manifest", str(config)]
    result = cli.invoke(app, command)
    assert result.exit_code == 1 and "Records: 0" in result.output
    assert cli.invoke(app, [*command, "--shard", "2"]).exit_code == 2
    evidence = next(config.parent.glob("artifacts/datasets/train/*/private/evidence/runs"))
    assert len(list(evidence.iterdir())) == 1
