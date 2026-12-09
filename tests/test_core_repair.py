from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from toolswap import cli
from toolswap.config import InputError
from toolswap.contracts import Action
from toolswap.determinism import content_hash
from toolswap.recovery import core_repair, core_repair_data
from toolswap.recovery.evidence import record_line
from toolswap.recovery.smoke_training import EncodedRow, ExportReceipt
from toolswap.replay import ArtifactError
from toolswap.scenario import FIXTURES

DIGEST = content_hash(b"core repair test")


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    root = tmp_path_factory.mktemp("repair-labels")
    first = core_repair_data.repair_examples(root, FIXTURES, publish=True)
    assert first == core_repair_data.repair_examples(root, FIXTURES, publish=False)
    return first


def test_repair_labels_cover_flat_retries_grounded_readbacks_and_delivery(examples):
    assert {kind: len(rows) for kind, rows in examples.by_family.items()} == {
        "runtime": 40,
        "contract": 60,
        "observation": 20,
    }
    assert len(examples.evidence) == 60
    runtime = tuple(examples.by_family["runtime"].values())
    retries = tuple(row for row in runtime if row.target.action == Action.RETRY)
    assert len(retries) == 20
    assert all(
        row.target.arguments == row.input.observation.call.arguments
        and row.input.observation.call.tool.id == row.target.tool == "inventory.get_availability"
        for row in retries
    )
    notes = tuple(examples.by_family["contract"].values())
    for start in range(0, 60, 3):
        repair, verify, accept = notes[start : start + 3]
        assert [row.target.action for row in (repair, verify, accept)] == [
            Action.REPAIR_ARGUMENTS,
            Action.VERIFY,
            Action.ACCEPT,
        ]
        assert repair.target.arguments["expected_status"] == "open"
        assert any(
            item.call.tool.id == "cases.get" and (item.result or {}).get("status") == "open"
            for item in repair.input.history
        )
        assert verify.target.tool == accept.input.observation.call.tool.id == "cases.get"
    for row in examples.by_family["observation"].values():
        assert row.input.observation.result["status"] == "delivered"
        assert row.target.action == Action.ACCEPT
        assert row.target.evidence == (
            "notifications.get_delivery_status returned a visible result.",
        )


def test_whole_variant_replacement_preserves_protected_rows(examples, monkeypatch):
    retry = next(iter(examples.by_family["runtime"].values()))
    added = next(iter(examples.by_family["observation"].values()))
    metadata = {
        task: ("runtime", "runtime-template") for task in ("a-protected", "b-replace", "c-keep")
    }

    def make(key, task):
        return retry.model_copy(
            update={"record_id": key, "input": retry.input.model_copy(update={"task": task})}
        )

    core = {
        "a1": make("a1", "a-protected"),
        "a2": make("a2", "a-protected"),
        "b": make("b", "b-replace"),
        "c": make("c", "c-keep"),
    }
    monkeypatch.setattr(core_repair_data, "CORE_COUNT", 4)
    monkeypatch.setattr(core_repair_data, "core_variation_groups", lambda _: metadata)
    protected = {"a1", "c"}
    out, replaced = core_repair_data.substitute(
        core, {"runtime": {added.record_id: added}}, FIXTURES, protected
    )
    assert replaced == {"b": added.record_id}
    assert all(out[key] == core[key] for key in ("a1", "a2", "c"))
    with pytest.raises(ArtifactError, match="no whole-variant"):
        core_repair_data.substitute(
            core, {"runtime": {added.record_id: added}}, FIXTURES, protected | {"b"}
        )


def test_changed_export_keeps_unreplaced_tokens_and_rejects_reordering(
    examples, monkeypatch, tmp_path
):
    one, removed = tuple(examples.by_family["runtime"].values())[:2]
    added = next(iter(examples.by_family["observation"].values()))

    def tokens(row, token):
        return EncodedRow(
            record_id=row.record_id,
            prompt_tokens=2,
            tokens=(token, 2, 3, 9),
            target_hash=content_hash(record_line(row.target)[:-1]),
        )

    first, second, new = tokens(one, 1), tokens(removed, 4), tokens(added, 5)
    source = core_repair.Training(
        {one.record_id: one, removed.record_id: removed},
        (first, second),
        ExportReceipt(rows_hash=DIGEST, eos_token=9),
        DIGEST,
    )
    job = SimpleNamespace(
        original=SimpleNamespace(smoke=SimpleNamespace(baseline=SimpleNamespace(model=tmp_path)))
    )
    monkeypatch.setattr(core_repair, "CORE_COUNT", 2)
    monkeypatch.setattr(
        core_repair,
        "load_smoke_tokenizer",
        lambda _: SimpleNamespace(identity=SimpleNamespace(eos_token_id=9)),
    )
    monkeypatch.setattr(core_repair, "encode_rows", lambda *_: (new,))
    expected = {one.record_id: one, added.record_id: added}
    directory = tmp_path / "export"
    mapping = {removed.record_id: added.record_id}
    result = core_repair._changed_export(job, directory, source, expected, mapping, publish=True)
    assert result.encoded == (first, new)
    assert result == core_repair._changed_export(
        job, directory, source, expected, mapping, publish=False
    )
    ordered_wrong = record_line(new) + record_line(first)
    (directory / "encoded.jsonl").write_bytes(ordered_wrong)
    (directory / "export.json").write_bytes(
        record_line(ExportReceipt(rows_hash=content_hash(ordered_wrong), eos_token=9))
    )
    with pytest.raises(ArtifactError, match="replacement order"):
        core_repair._changed_export(job, directory, source, expected, mapping, publish=False)


def test_checkpoint_path_never_calls_the_fitter(monkeypatch, tmp_path):
    job = SimpleNamespace(
        root=tmp_path,
        inputs=core_repair.RepairInputs(
            config=core_repair.RepairConfig(
                schema_version="1.0.0",
                study_dir="original",
                selection_hash=DIGEST,
                core_report_hash=DIGEST,
                checkpoint_hash=DIGEST,
            ),
            study_inputs_hash=DIGEST,
            sources={},
        ),
    )
    report = object()
    monkeypatch.setattr(core_repair, "_from_manifest", lambda *_: job)
    monkeypatch.setattr(
        core_repair,
        "_checkpoint",
        lambda _, *, publish: SimpleNamespace(report=report if publish else None),
    )
    monkeypatch.setattr(core_repair, "_targeted", lambda *_, **__: pytest.fail("started a fit"))
    assert (
        core_repair.run_repair(Path("manifest"), tmp_path, FIXTURES, fit_requested=False) == report
    )


def test_successful_checkpoint_prevents_targeted_refit(monkeypatch):
    monkeypatch.setattr(
        core_repair,
        "_checkpoint",
        lambda *_, **__: SimpleNamespace(report=SimpleNamespace(gate_failures=())),
    )
    monkeypatch.setattr(
        core_repair, "repair_examples", lambda *_, **__: pytest.fail("generated data")
    )
    with pytest.raises(InputError, match="checkpoint 2000 passed"):
        core_repair._targeted(SimpleNamespace(), publish=True)


def test_tuning_rejects_failed_or_unpinned_core(monkeypatch, tmp_path):
    contents = b"validated report"
    path = tmp_path / "checkpoint-2000/report/manifest.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(contents)
    calls = []

    def reopen(*_, **__):
        calls.append(True)
        return SimpleNamespace(
            report=SimpleNamespace(gate_failures=("core_recovery_did_not_improve",), selected=None)
        )

    job = SimpleNamespace(root=tmp_path)
    monkeypatch.setattr(core_repair, "_checkpoint", reopen)
    with pytest.raises(ArtifactError, match="checksum"):
        core_repair._promoted(job, "checkpoint-2000", DIGEST)
    assert not calls
    with pytest.raises(InputError, match="passing core report"):
        core_repair._promoted(job, "checkpoint-2000", content_hash(contents))
    assert calls == [True]


def test_core_repair_cli_requires_explicit_fit_and_both_tuning_pins(monkeypatch):
    requested = []
    report = SimpleNamespace(
        stage="checkpoint-2000", candidates={}, gate_failures=(), selected="ok"
    )

    def run(*_, fit_requested):
        requested.append(fit_requested)
        return report

    monkeypatch.setattr(cli, "run_repair", run)
    monkeypatch.setattr(cli, "record_line", lambda _: b"{}\n")
    runner = CliRunner()
    command = ["train", "repair-core", "--manifest", "core-repair-v1.yaml"]
    assert runner.invoke(cli.app, command).exit_code == 0
    assert runner.invoke(cli.app, [*command, "--fit"]).exit_code == 0
    assert requested == [False, True]
    incomplete = runner.invoke(
        cli.app,
        [
            "train",
            "tune-hard-negatives",
            "--manifest",
            "core-repair-v1.yaml",
            "--core-run-dir",
            "checkpoint-2000",
        ],
    )
    assert incomplete.exit_code == 2
    assert "provide both --core-run-dir and --expected-core-hash" in incomplete.output
