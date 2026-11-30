import json
import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolswap.cli import app
from toolswap.contracts import SCHEMA_VERSION, Action, Reference
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery import dataset, dataset_release
from toolswap.recovery.dataset_audit import AuditFailure, ReleaseConfig, SourcePin, audit_source
from toolswap.recovery.dataset_release import (
    ReleaseBlocked,
    audit_dataset,
    publish_release,
    verify_release,
)
from toolswap.recovery.dataset_review import check_reviews, scan_file
from toolswap.recovery.dataset_split import SPLIT_POLICY, normalized_request, split_dataset
from toolswap.recovery.evidence import record_line
from toolswap.recovery.fault_cases import decision
from toolswap.recovery.labels import (
    LABEL_CASES,
    Candidate,
    execute_candidate,
    grounded_decision,
    read_evidence,
)
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.smoke_gate import TOKENIZER_FILES, SmokeTokenizer, TokenizerIdentity
from toolswap.scenario import FIXTURES
from toolswap.state import StateStore

EVALUATION = Path("examples/benchmark/release-evaluation-v1.yaml").resolve()
SMOKE = Path("examples/benchmark/smoke-v1.yaml").resolve()
LOCK = Path("uv.lock").resolve()
EXPECTED = {
    "train": 320,
    "validation": 24,
    "sealed_test": 16,
    "schema_shift": 12,
    "hard_negative": 40,
}


class LocalTokenizer:
    eos_token_id = 0
    chat_template = "test"

    def apply_chat_template(self, conversation, **options):
        assert options["tokenize"] is True
        return [1]

    def encode(self, text, *, add_special_tokens):
        return list(text.encode())

    def decode(self, tokens, **options):
        return bytes(tokens).decode()


def _pin(workspace, result, kind):
    return SourcePin(
        kind=kind,
        run_dir=result.job_dir.relative_to(workspace).as_posix(),
        manifest_hash=content_hash(result.manifest.read_bytes()),
        generation_revision="0" * 40,
    )


@pytest.fixture(scope="module")
def evaluation(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("release-evaluation")
    result = dataset.generate_dataset(EVALUATION, workspace, FIXTURES)
    pin = _pin(workspace, result, "evaluation")
    return workspace, pin, audit_source(pin, workspace, FIXTURES)


@pytest.fixture(scope="module")
def full_candidate(evaluation):
    workspace, pin, _ = evaluation
    tokenizer = SmokeTokenizer(
        LocalTokenizer(),
        TokenizerIdentity(files=TOKENIZER_FILES, runtime_versions={}, eos_token_id=0),
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(dataset, "load_smoke_tokenizer", lambda _: tokenizer)
        result = dataset.generate_dataset(SMOKE, workspace, FIXTURES)
    shutil.copyfile(LOCK, workspace / "uv.lock")
    config = ReleaseConfig(sources=(_pin(workspace, result, "smoke"), pin))
    candidate = audit_dataset(config, workspace, FIXTURES)
    return workspace, candidate


def _record(row, *, request=None, target=None):
    request = request or row.input
    target = target or row.target
    return SFTRecord(
        record_id=stable_id(
            "sft",
            0,
            SCHEMA_VERSION,
            request.model_dump(mode="json"),
            target.model_dump(mode="json"),
        ),
        input=request,
        target=target,
    )


def _no_sqlite(monkeypatch):
    monkeypatch.setattr(
        StateStore, "reset", lambda *_: pytest.fail("offline verification opened SQLite")
    )


def test_evaluation_catalog_binds_dispatches_and_has_all_52_rows(evaluation, monkeypatch):
    workspace, pin, source = evaluation
    _no_sqlite(monkeypatch)
    checked = audit_source(pin, workspace, FIXTURES)
    assert checked.rows == source.rows
    rows, report = split_dataset(checked.rows)
    assert not report.findings
    assert report.counts.cohorts == {"validation": 24, "sealed_test": 16, "schema_shift": 12}
    assert len(report.assignments) == 22
    assert len(rows) == 52
    assert (rows, report) == split_dataset(tuple(reversed(checked.rows)))


def _rewrite_final(root, pin, files):
    path = root / "final/manifest.json"
    manifest = json.loads(path.read_bytes())
    for name, content in files.items():
        (root / name).write_bytes(content)
        manifest["checksums"][name] = content_hash(content)
    data = canonical_json(manifest) + b"\n"
    path.write_bytes(data)
    return pin.model_copy(update={"manifest_hash": content_hash(data)})


@pytest.mark.parametrize(
    ("damage", "code"),
    [
        ("checksum", "artifact_checksum_mismatch"),
        ("malformed", "invalid_row_schema"),
        ("id", "invalid_row_schema"),
        ("scenario", "unknown_scenario_variant"),
        ("tool", "unknown_tool_reference"),
        ("rejected_target", "non_executable_target"),
        ("rehashed_evidence", "invalid_sealed_replay"),
    ],
)
def test_audit_rejects_damaged_or_unearned_records(evaluation, tmp_path, monkeypatch, damage, code):
    _, pin, source = evaluation
    root = tmp_path / pin.run_dir
    shutil.copytree(source.root, root)
    rows_name = "final/heldout.jsonl"
    lineage_name = "private/lineage/records.jsonl"
    rows = (root / rows_name).read_bytes().splitlines(keepends=True)
    links = [json.loads(line) for line in (root / lineage_name).read_bytes().splitlines()]
    row = SFTRecord.model_validate_json(rows[0])
    link = next(item for item in links if item["record_id"] == row.record_id)
    if damage == "checksum":
        (root / rows_name).write_bytes(b"{}\n")
    elif damage == "scenario":
        link["sources"][0]["unit_id"] = "unit_unknown"
        pin = _rewrite_final(
            root, pin, {lineage_name: b"".join(canonical_json(item) + b"\n" for item in links)}
        )
    elif damage == "rehashed_evidence":
        item = source.rows[0].sources[0].replay
        evidence = root / "private/evidence/runs" / item.run_id
        response = evidence / "response.json"
        values = json.loads(response.read_bytes())
        values["status"] = "complete" if values["status"] == "incomplete" else "incomplete"
        data = canonical_json(values) + b"\n"
        response.write_bytes(data)
        seal = evidence / "integrity.json"
        checksum = json.loads(seal.read_bytes())
        checksum["files"]["response.json"] = content_hash(data)
        seal.write_bytes(canonical_json(checksum) + b"\n")
    else:
        if damage == "malformed":
            rows[0] = b"{broken JSON}\n"
        elif damage == "id":
            rows[0] = record_line(row.model_copy(update={"record_id": "sft_" + "1" * 64}))
        else:
            if damage == "tool":
                invented = Reference(id="cases.unknown", version=SCHEMA_VERSION)
                request = row.input.model_copy(
                    update={"allowed_tools": (*row.input.allowed_tools, invented)}
                )
                changed = _record(row, request=request)
            else:
                evidence = source.rows[0].sources[0]
                config = dataset.DatasetConfig(catalog=source.manifest.catalog, namespace="heldout")
                units, _ = dataset._resolve_units(config, tmp_path, FIXTURES)
                unit = next(unit for unit in units if unit.id == evidence.unit_id)
                reference = read_evidence(
                    dataset._evidence_path(root, evidence.reference), evidence.reference
                )
                point = reference.checkpoints[evidence.ordinal]
                call = row.input.observation.call
                target = grounded_decision(
                    decision(Action.RETRY, call.tool.id, call.arguments), row.input
                )
                proposal = Candidate(canonical_json(target.model_dump(mode="json")))
                rejected = execute_candidate(
                    unit.case, evidence.oracle, reference, point, proposal, root, FIXTURES
                )
                replay = read_evidence(
                    dataset._evidence_path(root, rejected.replay), rejected.replay
                )
                assert replay.checkpoints[evidence.ordinal].ruling.outcome == "block"
                assert rejected.outcome == "rejected"
                changed = _record(row, target=target)
            rows[0] = record_line(changed)
            link["record_id"] = changed.record_id
        pin = _rewrite_final(
            root,
            pin,
            {
                rows_name: b"".join(rows),
                lineage_name: b"".join(canonical_json(item) + b"\n" for item in links),
            },
        )
    _no_sqlite(monkeypatch)
    with pytest.raises(AuditFailure) as failure:
        audit_source(pin, tmp_path, FIXTURES)
    assert failure.value.finding.code == code


def test_known_heldout_demo_cannot_cross_train(evaluation, tmp_path):
    cases = {case.id: case for case in LABEL_CASES}
    sample = evaluation[2].rows[0]
    result = []
    rules = []
    for case_id, cohort in [
        ("train.read_timeout", "train"),
        ("heldout.read_unavailable", "sealed_test"),
    ]:
        case = cases[case_id]
        unit = dataset._prepare_unit(
            dataset.DatasetConfig(namespace=case.namespace), case, 0, (), FIXTURES
        )
        run = dataset._run_unit(unit, tmp_path, FIXTURES)
        row = run.decisions[1].row
        assert row.target.action is Action.ACCEPT
        evidence = sample.sources[0].model_copy(
            update={"unit_id": unit.id, "scenario": case.scenario, "template": case.template}
        )
        result.append(replace(sample, row=row, sources=(evidence,)))
        rules.append(
            SPLIT_POLICY.rules[0].model_copy(
                update={"scenario": case.scenario, "template": case.template, "cohort": cohort}
            )
        )
    policy = SPLIT_POLICY.model_copy(update={"rules": tuple(rules)})
    _, report = split_dataset(tuple(result), policy)
    assert "scenario_split" in {finding.code for finding in report.findings}
    # The demo retains the different visible errors in history.
    assert result[0].row.input.history != result[1].row.input.history
    exact_match = replace(result[1], row=result[0].row)
    _, report = split_dataset((result[0], exact_match), policy)
    assert "exact_input_collision" in {finding.code for finding in report.findings}


def test_normalized_ids_and_request_keys_keep_relationships_and_flag_paraphrases(evaluation):
    rows = evaluation[2].rows
    original = next(
        row for row in rows if row.row.input.observation.call.arguments.get("idempotency_key")
    )
    old_key = original.row.input.observation.call.arguments["idempotency_key"]
    request = original.row.input
    encoded = record_line(request)
    changed = encoded.replace(old_key.encode(), b"completion-email-renamed")
    for value in (b"mock-case-", b"mock-message-"):
        changed = changed.replace(value, value + b"renamed-")
    request_b = type(request).model_validate_json(changed)
    assert normalized_request(request) == normalized_request(request_b)
    limits = request_b.budgets.model_copy(update={"recovery_actions": 1})
    assert normalized_request(request) != normalized_request(
        request_b.model_copy(update={"budgets": limits})
    )
    rule = next(
        rule for rule in SPLIT_POLICY.rules if rule.template == original.sources[0].template
    )
    left = replace(
        original,
        row=_record(original.row, target=grounded_decision(decision(Action.ACCEPT), request)),
    )
    other = (
        rows[0]
        .sources[0]
        .model_copy(
            update={
                "unit_id": "unit_other",
                "scenario": Reference(id="distinct_scenario", version=SCHEMA_VERSION),
                "template": None,
            }
        )
    )
    train = rule.model_copy(
        update={
            "scenario": other.scenario,
            "template": None,
            "wording": "different_authored_task",
            "cohort": "train",
        }
    )
    policy = SPLIT_POLICY.model_copy(
        update={"rules": (rule, train), "sealed_transforms": (), "sealed_tools": ()}
    )
    candidate = replace(original, row=_record(left.row, request=request_b), sources=(other,))
    _, report = split_dataset((left, candidate), policy)
    assert {finding.code for finding in report.findings} == {"semantic_input_collision"}
    paraphrase = request_b.model_copy(update={"task": f"Please {request_b.task[:-1]} now."})
    candidate = replace(candidate, row=_record(left.row, request=paraphrase))
    _, report = split_dataset((candidate, left), policy)
    assert not report.findings
    assert len(report.near_duplicates) == 1


def test_variant_and_reserved_revisions_cannot_enter_training(evaluation):
    rows = evaluation[2].rows
    first = next(
        row
        for row in rows
        if any(binding.tool.version == "5.0.0" for binding in row.sources[0].tools)
    )
    link = first.sources[0]
    second = next(row for row in rows if row != first and row.sources[0].unit_id == link.unit_id)
    original = next(rule for rule in SPLIT_POLICY.rules if rule.template == link.template)
    train = SPLIT_POLICY.rules[0]
    moved = replace(
        second,
        sources=(
            second.sources[0].model_copy(
                update={"scenario": train.scenario, "template": train.template}
            ),
        ),
    )
    _, report = split_dataset((first, moved))
    assert {finding.code for finding in report.findings} == {
        "variant_split",
        "reserved_evaluation_revision",
    }
    assert original.cohort == "schema_shift"
    for omitted in ("faults", "tools"):
        moved = replace(moved, sources=(moved.sources[0].model_copy(update={omitted: ()}),))
        if omitted == "tools":
            moved = replace(
                moved, sources=(moved.sources[0].model_copy(update={"faults": link.faults}),)
            )
        assert "reserved_evaluation_revision" in {
            finding.code for finding in split_dataset((moved,))[1].findings
        }


def test_duplicate_requests_collapse_or_exclude_conflicts(evaluation):
    row = evaluation[2].rows[0]
    other = replace(row, sources=(row.sources[0].model_copy(update={"unit_id": "unit_another"}),))
    rows, report = split_dataset((other, row))
    assert len(rows) == 1 and report.duplicates[0].disposition == "collapsed"
    assert len(rows[0].audited.sources) == 2
    rows, report = split_dataset((row, replace(other, accepted_hash=content_hash(b"other label"))))
    assert not rows and report.duplicates[0].disposition == "conflicting_labels"


def test_privacy_scan_decodes_escapes_and_never_prints_flagged_values():
    payload = (
        rb'{"record_id":"sft_' + b"1" * 64 + rb'","input":{"task":"Use '
        rb"\u002fUsers\u002fperson\u002fprivate.json then C:\\Users\\person\\report. "
        rb'Email alex@company.invalid or 555-012-1234. password=bad_secret_value",'
        rb'"evaluator_evidence":"private marker","visible":"heldout.hidden_label"}}' + b"\n"
    )
    findings = scan_file("train/train.jsonl", payload, model_facing=True)
    assert {item.code for item in findings} == {
        "secret",
        "personal_data",
        "machine_path",
        "private_metadata",
    }
    assert all(item.record_id for item in findings)
    assert b"bad_secret_value" not in b"".join(record_line(item) for item in findings)
    assert not scan_file(
        "train/train.jsonl", b'{"email":"mock-1@example.invalid"}\n', model_facing=True
    )


def test_audit_cli_emits_stable_findings_for_wrong_pin(evaluation, tmp_path, monkeypatch):
    workspace, pin, _ = evaluation
    monkeypatch.chdir(workspace)
    fake_smoke = pin.model_copy(update={"kind": "smoke", "manifest_hash": content_hash(b"wrong")})
    manifest = tmp_path / "release.json"
    manifest.write_bytes(record_line(ReleaseConfig(sources=(fake_smoke,))))
    result = CliRunner().invoke(app, ["dataset", "audit", "--manifest", str(manifest)])
    assert result.exit_code == 3
    assert json.loads(result.stdout)["evidence_findings"][0]["code"] == "manifest_checksum_mismatch"


def _approved(log):
    return log.model_copy(
        update={
            "reviews": tuple(
                item.model_copy(
                    update={
                        "reviewer": "test_reviewer",
                        "reason": "Isolated test fixture.",
                        "verdict": "approve",
                    }
                )
                for item in log.reviews
            )
        }
    )


def test_ordered_review_gate_and_release_rebuild(full_candidate, tmp_path, monkeypatch):
    workspace, candidate = full_candidate
    _no_sqlite(monkeypatch)
    assert not candidate.report.findings
    assert candidate.report.records_checked == 412
    assert candidate.report.split.counts.cohorts == EXPECTED
    assert candidate.report.split.counts.training_families == dict.fromkeys(
        ("runtime", "contract", "observation", "write"), 80
    )
    bundle = candidate.reviews()
    assert bundle == candidate.reviews()
    assert Counter(packet.cohort for packet in bundle.packets) == {
        "train": 103,
        "validation": 7,
        "sealed_test": 6,
        "schema_shift": 4,
        "hard_negative": 19,
    }
    required = next(
        packet for packet in bundle.packets if any(point.effects for point in packet.checkpoints)
    )
    assert "write_or_scope_sensitive" in required.reasons
    assert len({point.replay.run_id for point in required.checkpoints}) == len(required.checkpoints)

    # Input fixtures contain the real authored replays. Test-only votes exercise publication.
    approved = _approved(bundle.review_log)
    stale = approved.model_copy(
        update={
            "reviews": (
                approved.reviews[0].model_copy(
                    update={"evidence_hash": content_hash(b"changed evidence")}
                ),
                *approved.reviews[1:],
            )
        }
    )
    assert {
        item.code for item in check_reviews(stale, candidate.report.digest, bundle.packets).findings
    } == {"stale_review", "missing_review"}
    with pytest.raises(ReleaseBlocked) as blocked:
        dataset_release._package(
            candidate,
            bundle.review_log,
            workspace,
            dataset_release.Environment(python="test", system="test", machine="test"),
        )
    assert {finding.code for finding in blocked.value.findings} == {"missing_review"}
    assert not (workspace / candidate.config.release_dir).exists()

    disagree = next(packet for packet in bundle.packets if packet.cohort == "schema_shift")
    vote = next(item for item in approved.reviews if item.unit_id == disagree.unit_id)
    votes = approved.model_copy(
        update={
            "reviews": (
                *approved.reviews,
                vote.model_copy(
                    update={"reviewer": "other_test_reviewer", "verdict": "disagreement"}
                ),
            )
        }
    )
    remaining, verdicts, _ = dataset_release._release_rows(candidate, votes)
    assert verdicts.excluded == (disagree.unit_id,)
    assert all(
        link.unit_id != disagree.unit_id for row in remaining for link in row.audited.sources
    )

    folder, manifest = publish_release(candidate.config, approved, workspace, FIXTURES)
    clone = tmp_path / "independent"
    clone.mkdir()
    shutil.copyfile(LOCK, clone / "uv.lock")
    for source in candidate.sources:
        shutil.copytree(source.root, clone / source.pin.run_dir)
    reordered = approved.model_copy(update={"reviews": tuple(reversed(approved.reviews))})
    rebuild, rebuilt = publish_release(candidate.config, reordered, clone, FIXTURES)
    monkeypatch.setattr(dataset_release, "code_revision", lambda: content_hash(b"new audit code"))
    assert manifest == rebuilt == verify_release(rebuild, clone, FIXTURES)
    for name in {*manifest.checksums, "dataset_manifest.json"}:
        assert (folder / name).read_bytes() == (rebuild / name).read_bytes()
    assert manifest.training_files == ("train/train.jsonl",)
    assert all(name.startswith("evaluator/") for name in manifest.sealed_evaluation_files)
    for path in ("validation/validation.jsonl", "private/split_policy.json"):
        frozen = rebuild / path
        data = frozen.read_bytes()
        frozen.write_bytes(b"changed frozen asset")
        with pytest.raises(AuditFailure) as invalid:
            verify_release(rebuild, clone, FIXTURES)
        assert invalid.value.finding.code == "release_checksum_mismatch"
        frozen.write_bytes(data)
    (rebuild / manifest.training_files[0]).write_bytes(b"different bytes")
    with pytest.raises(AuditFailure) as damage:
        verify_release(rebuild, clone, FIXTURES)
    assert damage.value.finding.code == "release_checksum_mismatch"
