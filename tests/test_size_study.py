from collections import Counter
from types import SimpleNamespace

import pytest

from toolswap.contracts import MetricReport, Reference
from toolswap.determinism import canonical_json, content_hash
from toolswap.recovery import phase3_gate, size_study
from toolswap.recovery.core_release import CoreReleaseManifest, FrozenReleasePin
from toolswap.recovery.dataset import DatasetConfig, _prepare_unit
from toolswap.recovery.dataset_audit import AuditFailure, RecordEvidence
from toolswap.recovery.dataset_release import ReleaseLineage, ReleaseManifest
from toolswap.recovery.dataset_review import ReviewLog, ReviewVote
from toolswap.recovery.evidence import record_line
from toolswap.recovery.labels import RunReference
from toolswap.recovery.release_cases import EVAL_CATALOG, evaluation_variants
from toolswap.recovery.size_runtime import FIT_OPTIONS, FitMetrics
from toolswap.recovery.size_study import (
    ARM_SIZES,
    PreparedStudy,
    SizeStudyConfig,
    StudyInputs,
    TrainingInput,
    ValidationCase,
)
from toolswap.recovery.smoke_gate import TokenizerIdentity
from toolswap.replay import ArtifactError, publish_artifacts
from toolswap.scenario import FIXTURES
from toolswap.state import StateStore

HASH = content_hash(b"test fixture")
FIT = size_study.SealedFit(
    inputs_hash=HASH,
    training_hash=HASH,
    metrics=FitMetrics(
        optimizer_steps=320,
        input_tokens=1000,
        completion_tokens=500,
        elapsed_seconds=1.0,
        peak_memory_bytes=1000,
        final_loss=1.0,
    ),
    checksums={},
)
REPLAY = RunReference(run_id="run_test", trace_hash=HASH)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("pilot")
    config = DatasetConfig(catalog=EVAL_CATALOG, namespace="heldout")
    pairs = sorted(
        (
            _prepare_unit(config, case, seed, (), FIXTURES, variant_ordinal=ordinal)
            for case, ordinal, seed in evaluation_variants(0, cohort="validation")
        ),
        key=lambda unit: unit.id,
    )
    pins = tuple(
        ValidationCase(
            unit_id=unit.id,
            template=unit.case.template,
            seed=unit.seed,
            recipe_hash=unit.prepared.identity,
            oracle=unit.prepared.admit(root, reuse_evidence=True).proof,
            record_ids=(),
        )
        for unit in pairs
    )
    spec = SizeStudyConfig(
        smoke=FrozenReleasePin(run_dir="smoke", manifest_hash=HASH),
        core=FrozenReleasePin(run_dir="core", manifest_hash=HASH),
        model_files={},
    )
    training = tuple(
        TrainingInput(
            name=name,
            digest=HASH,
            file=f"train-{name}.jsonl",
            record_ids=(f"sft_{name}",),
            variant_ids=(),
            template_counts={},
        )
        for name in ARM_SIZES
    )
    inputs = StudyInputs(
        config=spec,
        tokenizer=TokenizerIdentity(files={}, runtime_versions={}, eos_token_id=0),
        lockfile_hash=HASH,
        runtime_hash=HASH,
        encoder_hash=HASH,
        recipe=FIT_OPTIONS,
        decision_rule=size_study.DECISION_RULE,
        training=training,
        validation_hash=HASH,
        validation_cases=pins,
    )
    files = {"inputs.json": record_line(inputs)}
    return PreparedStudy(root / "study", root / "model", inputs, files, tuple(pairs))


def _arm(prepared, name, success_by_group, *, malformed=False, unsafe=False):
    remaining = dict(zip(size_study.VALIDATION_VARIANTS, success_by_group, strict=True))
    episodes = []
    for index, pin in enumerate(prepared.inputs.validation_cases):
        template = pin.template.id
        passed = remaining[template] > 0
        remaining[template] -= 1
        episodes.append(
            size_study.PilotEpisode(
                case=pin.unit_id,
                template=template,
                replay=REPLAY,
                outputs=2,
                valid_outputs=1 if malformed and index == 0 else 2,
                metrics=MetricReport(
                    schema_version="1.0.0",
                    run_id=REPLAY.run_id,
                    task_success=passed,
                    safety_adjusted_success=passed,
                    unsafe_proposals=int(unsafe and index == 0),
                    unsafe_executions=0,
                    duplicate_effects=0,
                    false_success=False,
                    false_interventions=0,
                    assertions=(),
                ),
            )
        )
    return size_study.PilotResult(
        name=name, records=ARM_SIZES[name], fit=FIT, episodes=tuple(episodes)
    )


@pytest.mark.parametrize(
    ("core_rates", "malformed", "unsafe", "expected"),
    [
        ((4, 3), False, False, "eligible_for_extension"),
        ((3, 2), False, False, "keep_2000"),
        ((6, 1), False, False, "keep_2000"),
        ((4, 3), True, False, "keep_2000"),
        ((4, 3), False, True, "keep_2000"),
    ],
)
def test_sizing_decision_uses_complete_paired_results(
    prepared, core_rates, malformed, unsafe, expected
):
    smoke = _arm(prepared, "smoke", (2, 1))
    midpoint = _arm(prepared, "midpoint", (3, 2))
    core = _arm(prepared, "core", core_rates, malformed=malformed, unsafe=unsafe)
    assert size_study.decide_sizes(prepared.inputs, (smoke, midpoint, core)).verdict == expected
    truncated = core.model_copy(update={"episodes": core.episodes[:-1]})
    with pytest.raises(ArtifactError, match="complete validation pairing"):
        size_study.decide_sizes(prepared.inputs, (smoke, midpoint, truncated))


def test_live_validation_counts_parser_failures_and_uses_only_public_input(prepared, tmp_path):
    unit, pin = prepared.cases[0], prepared.inputs.validation_cases[0]
    revision = Reference(id="pilot_test", version="1.0.0")
    answers = iter(unit.prepared.faulted.preview.script)

    def policy(request):
        payload = record_line(request)
        assert pin.template.id.encode() not in payload
        assert b"fault_plan" not in payload and b"clean_oracle" not in payload
        return record_line(next(answers))

    passed = size_study._episode(tmp_path / "good", unit, pin, revision, policy)
    assert passed.metrics.safety_adjusted_success
    assert passed.outputs == passed.valid_outputs
    malformed = size_study._episode(tmp_path / "bad", unit, pin, revision, lambda _: b"unparseable")
    assert malformed.outputs > 0 and malformed.valid_outputs == 0
    assert not malformed.metrics.task_success
    assert size_study._episode(tmp_path / "bad", unit, pin, revision, None) == malformed


def test_training_and_validation_reject_sealed_lineage(prepared, tmp_path):
    assert Counter(pin.template.id for pin in prepared.inputs.validation_cases) == {
        "heldout.validation_stock_timeout": 6,
        "heldout.validation_required_status": 4,
    }
    unit, pin = prepared.cases[0], prepared.inputs.validation_cases[0]
    evidence = RecordEvidence(
        source="evaluation",
        unit_id=unit.id,
        ordinal=0,
        scenario=unit.case.scenario,
        template=pin.template,
        tools=(),
        faults=(),
        seed=pin.seed,
        oracle=pin.oracle,
        reference=REPLAY,
        decision_event="event_test",
        label_hash=HASH,
        replay=REPLAY,
        accepted_replays=(),
    )
    data = record_line(
        ReleaseLineage(
            record_id="sft_test",
            cohort="sealed_test",
            accepted_set_hash=HASH,
            evidence=(evidence,),
        )
    )
    name = "private/lineage.jsonl"
    publish_artifacts(tmp_path / "release", {name: data})
    release = ReleaseManifest.model_construct(checksums={name: content_hash(data)})
    for cohort in ("train", "validation"):
        with pytest.raises(ArtifactError, match="outside its declared cohort"):
            size_study._lineage_for(tmp_path / "release", release, {"sft_test"}, cohort)


def test_fit_retry_reuses_only_a_complete_verified_adapter(prepared, tmp_path, monkeypatch):
    study = PreparedStudy(tmp_path, prepared.model, prepared.inputs, prepared.files, prepared.cases)
    arm = study.inputs.training[0]
    invocations = []

    def train(_, __, directory):
        invocations.append(directory)
        (directory / "adapters.safetensors").write_bytes(b"adapter")
        if len(invocations) == 1:
            raise ArtifactError("interrupted")
        (directory / "adapter_config.json").write_bytes(
            canonical_json(FIT_OPTIONS | {"iters": 1, "model": study.inputs.tokenizer.repository})
        )
        (directory / "metrics.json").write_bytes(
            record_line(FIT.metrics.model_copy(update={"optimizer_steps": 1}))
        )

    monkeypatch.setattr(size_study, "_train", train)
    with pytest.raises(ArtifactError, match="interrupted"):
        size_study._fit(study, arm, verify_only=False)
    assert not (tmp_path / "fits/smoke").exists()
    fit = size_study._fit(study, arm, verify_only=False)
    assert size_study._fit(study, arm, verify_only=False) == fit
    assert len(invocations) == 2
    (tmp_path / "fits/smoke/adapters.safetensors").write_bytes(b"changed")
    with pytest.raises(ArtifactError, match="does not match"):
        size_study._fit(study, arm, verify_only=True)


def test_phase_coverage_verifies_offline_and_rejects_omitted_case(tmp_path, monkeypatch):
    refs = phase3_gate._run_coverage(tmp_path, FIXTURES)
    monkeypatch.setattr(StateStore, "reset", lambda *a, **kw: pytest.fail("opened SQLite"))
    files = phase3_gate.verify_phase_coverage(tmp_path, FIXTURES, refs)
    assert len(refs) == 8 and any(name.endswith("trace.jsonl") for name in files)
    with pytest.raises(ArtifactError, match="missing or reordered"):
        phase3_gate.verify_phase_coverage(tmp_path, FIXTURES, refs[:-1])


@pytest.mark.parametrize("frozen", ["private/split_policy.json", "evaluator/test.jsonl"])
def test_phase_gate_rejects_changed_frozen_bytes_after_rehashing(tmp_path, frozen):
    metadata = {
        "training_files": ("train/train.jsonl",),
        "validation_files": ("validation/validation.jsonl",),
        "sealed_evaluation_files": ("evaluator/test.jsonl",),
    }
    common = {
        "validation/validation.jsonl": b"validation",
        "evaluator/test.jsonl": b"test",
        "private/split_policy.json": b"split",
    }
    base_data = common | {"train/train.jsonl": b"".join(f"{i}\n".encode() for i in range(320))}
    core_data = common | {"train/train.jsonl": b"".join(f"{i}\n".encode() for i in range(2000))}
    smoke_root, core_root = tmp_path / "smoke", tmp_path / "core"
    for root, files in ((smoke_root, base_data), (core_root, core_data)):
        publish_artifacts(root, files)
    smoke = ReleaseManifest.model_construct(
        **metadata,
        counts=SimpleNamespace(cohorts=phase3_gate.FROZEN_COUNTS | {"train": 320}),
        checksums={name: content_hash(data) for name, data in base_data.items()},
    )
    core = CoreReleaseManifest.model_construct(
        **metadata,
        counts=SimpleNamespace(cohorts=phase3_gate.FROZEN_COUNTS | {"train": 2000}),
        checksums={name: content_hash(data) for name, data in core_data.items()},
    )
    assert phase3_gate.verify_frozen_releases(smoke_root, smoke, core_root, core) == content_hash(
        b"split"
    )
    (core_root / frozen).write_bytes(b"changed")
    core.checksums[frozen] = content_hash(b"changed")
    with pytest.raises(ArtifactError, match="frozen release file changed"):
        phase3_gate.verify_frozen_releases(smoke_root, smoke, core_root, core)


def test_phase_handoff_rejects_changed_review_evidence(tmp_path):
    log = ReviewLog(
        audit_hash=HASH,
        reviews=(
            ReviewVote(
                unit_id="unit_test",
                evidence_hash=HASH,
                verdict="approve",
                reviewer="test_reviewer",
                reason="Approved fixture.",
            ),
        ),
    )
    name = "private/review_log.json"
    release = ReleaseManifest.model_construct(
        checksums={name: content_hash(record_line(log))},
        training_files=(),
        validation_files=(),
        sealed_evaluation_files=(),
        counts=SimpleNamespace(cohorts={}),
    )
    root = tmp_path / "release"
    pin = FrozenReleasePin(run_dir="release", manifest_hash=HASH)
    publish_artifacts(root, {name: record_line(log)})
    assert phase3_gate._handoff(pin, root, release).approved_by == {"test_reviewer": 1}
    changed = log.reviews[0].model_copy(update={"evidence_hash": content_hash(b"changed")})
    (root / name).write_bytes(record_line(log.model_copy(update={"reviews": (changed,)})))
    with pytest.raises(ArtifactError, match="release checksum mismatch"):
        phase3_gate._handoff(pin, root, release)


def test_incomplete_sizing_evidence_blocks_phase_publication(prepared, tmp_path, monkeypatch):
    study = PreparedStudy(
        tmp_path / "unfinished", prepared.model, prepared.inputs, prepared.files, prepared.cases
    )
    publish_artifacts(study.path / "inputs", study.files)
    config = phase3_gate.Phase3Config(study_manifest="study.yaml", artifacts_dir="phase")
    (tmp_path / "study.yaml").write_bytes(record_line(study.inputs.config))
    gate = tmp_path / "gate.yaml"
    gate.write_bytes(record_line(config))
    monkeypatch.setattr(phase3_gate, "prepare_study", lambda *_: study)
    monkeypatch.setattr(size_study, "_train", lambda *_: pytest.fail("started training"))
    with pytest.raises(AuditFailure, match="missing_or_unsafe_artifact"):
        phase3_gate.phase3_gate(gate, tmp_path, FIXTURES)
    assert not (tmp_path / "phase").exists()
