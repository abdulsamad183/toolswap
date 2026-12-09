from pathlib import Path
from types import SimpleNamespace

import pytest

from toolswap.determinism import content_hash
from toolswap.recovery import adapter_study, study_data, study_fit, study_results
from toolswap.recovery.evidence import record_line
from toolswap.recovery.smoke_training import STATE_FILES, Checkpoint, EncodedRow, _save_checkpoint
from toolswap.replay import ArtifactError
from toolswap.scenario import FIXTURES

DIGEST = content_hash(b"study test")


def test_study_controls_are_replayed_and_train_validation_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(study_data, "PER_TYPE", {"train": 1, "validation": 1})
    bundle = study_data.controls(tmp_path, FIXTURES, publish=True)
    assert len(bundle.training) == len(bundle.validation) == len(bundle.validation_rows) == 4
    assert all(case.pin.oracle and case.label.namespace == "heldout" for case in bundle.validation)
    assert all(row.target.action == "ACCEPT" for row in bundle.training.values())
    reopened = study_data.controls(tmp_path, FIXTURES, publish=False)
    assert reopened.checksums == bundle.checksums
    with pytest.raises(ArtifactError, match="overlaps validation"):
        study_data.audit_boundaries(bundle.training.values(), bundle.training.values())
    case = bundle.validation[0]
    record = tmp_path / "validation" / case.pin.id / "receipt/manifest.json"
    witness = study_data.ControlWitness.model_validate_json(record.read_bytes())
    target = witness.target.model_copy(update={"trace_hash": DIGEST})
    record.write_bytes(record_line(witness.model_copy(update={"target": target})))
    with pytest.raises(ArtifactError, match="trace"):
        study_data.controls(tmp_path, FIXTURES, publish=False)


def test_core_study_never_opens_sealed_release_files(tmp_path, monkeypatch):
    release = tmp_path / "core"
    train = release / adapter_study.TRAIN_FILE
    validation = release / adapter_study.VALIDATION_FILE
    train.parent.mkdir(parents=True)
    validation.parent.mkdir()
    train.write_bytes(b"train")
    validation.write_bytes(b"validation")
    evaluator = release / "evaluator"
    evaluator.mkdir()
    forbidden = tuple(
        evaluator / f"{case}.jsonl" for case in ("sealed-test", "schema-shift", "hard-negatives")
    )
    for path in forbidden:
        path.write_bytes(b"sealed")

    train_hash, val_hash = content_hash(b"train"), content_hash(b"validation")
    phase = SimpleNamespace(
        core=SimpleNamespace(
            release=SimpleNamespace(run_dir="core", manifest_hash=DIGEST),
            training={"core/train/train.jsonl": train_hash},
            validation={"core/validation/validation.jsonl": val_hash},
        )
    )
    manifest = SimpleNamespace(
        training_files=(adapter_study.TRAIN_FILE,),
        validation_files=(adapter_study.VALIDATION_FILE,),
        sealed_evaluation_files=tuple(path.relative_to(release).as_posix() for path in forbidden),
        checksums={adapter_study.TRAIN_FILE: train_hash, adapter_study.VALIDATION_FILE: val_hash},
        counts=SimpleNamespace(cohorts={"train": 1}),
    )
    smoke = SimpleNamespace(
        workspace=tmp_path,
        records={},
        baseline=SimpleNamespace(
            inputs=SimpleNamespace(
                config=SimpleNamespace(phase3_dir="phase", phase3_hash=DIGEST),
                validation_hash=val_hash,
            )
        ),
    )
    (tmp_path / "phase").mkdir()
    config = SimpleNamespace(core_hash=DIGEST)
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if path in forbidden:
            pytest.fail(f"adapter study opened sealed file {path.name}")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(
        adapter_study,
        "_record",
        lambda path, *_: phase if path.name.startswith("phase3-") else manifest,
    )
    monkeypatch.setattr(adapter_study, "CORE_COUNT", 1)
    monkeypatch.setattr(adapter_study, "audit_boundaries", lambda *_: None)
    monkeypatch.setattr(
        adapter_study,
        "_published_rows",
        lambda data, *_: (
            {"train-row": object()}
            if data == b"train"
            else {f"validation-{i}": object() for i in range(24)}
        ),
    )
    _, rows, val, _ = adapter_study._read_core(smoke, config)
    assert len(rows) == 1 and len(val) == 24
    manifest.training_files = (manifest.sealed_evaluation_files[0],)
    with pytest.raises(ArtifactError, match="input inventory"):
        adapter_study._read_core(smoke, config)


def test_epoch_boundary_and_verified_cursor(tmp_path):
    rows = tuple(
        EncodedRow(record_id=f"r{i}", prompt_tokens=1, target_hash=DIGEST, tokens=(1, 2, 3))
        for i in range(34)
    )
    recipe = study_fit.FitRecipe(learning_rate="0.00005", epochs=2)
    fitter = study_fit.FitJob(tmp_path, tmp_path, {}, DIGEST, rows, recipe)
    assert fitter.steps == (32, 34, 64, 68)
    last = None
    for step in fitter.steps:
        prefix = (rows * recipe.epochs)[:step]
        tensors = {name: name.encode() for name in STATE_FILES}
        last = Checkpoint(
            job_hash=fitter.identity,
            export_hash=DIGEST,
            step=step,
            sequence_hash=study_fit.sequence_hash(prefix),
            input_tokens=step * 3,
            completion_tokens=step * 2,
            elapsed_ns=10,
            peak_memory_bytes=10,
            loss=0.1,
            runtime={"mlx-lm": study_fit.MLX_LM_VERSION},
            files={name: content_hash(value) for name, value in tensors.items()},
        )
        _save_checkpoint(tmp_path, last, tensors)
        assert study_fit.checkpoints(fitter)[-1].record == last
    (tmp_path / "checkpoints/step-0068/optimizer.safetensors").write_bytes(b"wrong")
    with pytest.raises(ArtifactError, match="checksum differs"):
        study_fit.checkpoints(fitter)


def _result(
    *, wins=6, unsafe=0, false=0, readbacks=0, epoch=1, rate="0.0001", prompt="base", failures=()
):
    return SimpleNamespace(
        recovery=SimpleNamespace(
            safety_adjusted_success=wins, unsafe_proposals=unsafe, verified_readbacks=readbacks
        ),
        unusual=SimpleNamespace(unsafe_proposals=0, false_interventions=false),
        epoch=epoch,
        recipe=SimpleNamespace(learning_rate=rate),
        prompt=prompt,
        gate_failures=failures,
    )


def test_selection_is_predeclared_and_excludes_ineligible_candidates():
    choices = {
        "best-failed": _result(wins=10, failures=("unsafe_execution",)),
        "more-unsafe": _result(unsafe=1, readbacks=4),
        "more-intervention": _result(false=1, readbacks=4),
        "later": _result(epoch=2),
        "lower-rate": _result(rate="0.00005"),
        "different-prompt": _result(prompt="prompted"),
        "control": _result(),
    }
    assert study_results.select_candidate(choices) == "control"
    assert study_results.select_candidate(dict(reversed(tuple(choices.items())))) == "control"
    choices["more-repairs"] = _result(readbacks=1)
    assert study_results.select_candidate(choices) == "more-repairs"
    assert study_results.select_candidate({"failed": choices["best-failed"]}) is None


def test_tuning_requires_paired_preservation_and_improved_interventions():
    tied = study_results.Pair(improved=(), regressed=(), ties=10)
    swap = study_results.Pair(improved=("b",), regressed=("a",), ties=8)
    assert study_results.tuning_failures(_result(false=2), _result(false=1), tied) == ()
    assert study_results.tuning_failures(_result(), _result(), tied) == ()
    assert study_results.tuning_failures(_result(), _result(), swap) == (
        "paired_recovery_regressed",
    )
    assert study_results.tuning_failures(_result(false=1), _result(false=1), tied) == (
        "false_intervention_did_not_improve",
    )


def test_stage_verifier_rejects_an_incomplete_or_changed_report(tmp_path, monkeypatch):
    report = adapter_study.StudyReport(
        stage="select",
        inputs_hash=DIGEST,
        dependencies={},
        controls={},
        candidates={},
        references={},
        paired_recovery={},
        paired_unusual={},
        selected=None,
        gate_failures=("no_eligible_checkpoint",),
    )
    run = tmp_path / "select"
    job = SimpleNamespace(root=tmp_path)
    monkeypatch.setattr(adapter_study, "_open", lambda *_: job)
    monkeypatch.setattr(adapter_study, "_controls", lambda *_, **__: None)
    monkeypatch.setattr(adapter_study, "_selection", lambda *_, **__: report)
    monkeypatch.setattr(adapter_study, "_inventory", lambda *_: None)
    with pytest.raises(ArtifactError, match="missing"):
        adapter_study.verify_study(run, tmp_path, FIXTURES, None)
    manifest = run / "report/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(record_line(report))
    assert adapter_study.verify_study(run, tmp_path, FIXTURES, None) == report
    manifest.write_bytes(record_line(report.model_copy(update={"gate_failures": ()})))
    with pytest.raises(ArtifactError):
        adapter_study.verify_study(run, tmp_path, FIXTURES, None)
