import json
from pathlib import Path

import pytest

from toolswap.contracts import SCHEMA_VERSION, Action, Budgets, Reference
from toolswap.determinism import content_hash
from toolswap.recovery import baselines
from toolswap.recovery.baseline_runtime import (
    PROMPTS,
    Generation,
    LoadMetrics,
    controller_output,
    output_class,
    pack_prompt,
)
from toolswap.recovery.benchmark import OracleProof
from toolswap.recovery.dataset import DatasetConfig, _prepare_unit
from toolswap.recovery.labels import LABEL_CASES
from toolswap.recovery.phase3_gate import Phase3Report, ReleaseHandoff
from toolswap.recovery.records import FaultPolicyInput, Observation, Refusal, ToolCall
from toolswap.recovery.release_cases import EVAL_CATALOG, evaluation_variants
from toolswap.recovery.scenarios import prepare_benchmark
from toolswap.recovery.size_study import FrozenReleasePin, StudyInputs, ValidationCase
from toolswap.replay import ArtifactError
from toolswap.scenario import FIXTURES
from toolswap.trust import ProposalError

STOP = (
    '{"schema_version":"1.0.0","verdict":"UNRESOLVED","failure_family":null,'
    '"confidence":1,"evidence":["test"],"action":"STOP","tool":null,"arguments":{},'
    '"expected_postcondition":null,"requires_confirmation":false}'
)


def _request() -> FaultPolicyInput:
    tool = Reference(id="cases.get", version=SCHEMA_VERSION)
    call = ToolCall(
        schema_version=SCHEMA_VERSION,
        call_id="call_2",
        tool=tool,
        arguments={"case_id": "case-1"},
        request_key=None,
    )
    latest = Observation(
        schema_version=SCHEMA_VERSION,
        call=call,
        result=None,
        error={"code": "timeout"},
        retryable=True,
    )
    return FaultPolicyInput(
        schema_version=SCHEMA_VERSION,
        task="Read case-1.",
        constraints=("Read only",),
        allowed_tools=(tool,),
        input_schemas={tool.id: {"type": "object"}},
        budgets=Budgets(
            schema_version=SCHEMA_VERSION,
            recovery_actions=4,
            retries_per_tool=1,
            equivalent_calls=2,
        ),
        remaining_recovery=2,
        observation=latest,
        history=tuple(
            latest.model_copy(update={"call": call.model_copy(update={"call_id": f"call_{index}"})})
            for index in range(2)
        ),
    )


class CountingTokenizer:
    def __init__(self, minimum: int):
        self.minimum = minimum
        self.inputs = []

    def apply_chat_template(self, conversation, **settings):
        assert settings == {
            "tokenize": True,
            "return_dict": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        self.inputs.append(json.loads(conversation[1]["content"]))
        return list(range(self.minimum + 100 * len(self.inputs[-1]["history"])))


def test_packer_drops_whole_oldest_observations_and_preserves_public_fields():
    request = _request()
    tokenizer = CountingTokenizer(1660)
    packed = pack_prompt(tokenizer, request, PROMPTS["base"])
    assert packed.dropped == 1
    assert tokenizer.inputs[-1] == request.model_dump(mode="json") | {
        "history": [request.history[1].model_dump(mode="json")]
    }
    assert pack_prompt(CountingTokenizer(1660), request, PROMPTS["base"]) == packed
    with pytest.raises(ProposalError, match="policy_input_overlong"):
        pack_prompt(CountingTokenizer(1800), request, PROMPTS["base"])
    with pytest.raises(ProposalError, match="private_template_in_policy_input"):
        pack_prompt(
            tokenizer,
            request.model_copy(update={"task": "heldout.validation_stock_timeout"}),
            PROMPTS["prompted"],
        )


@pytest.mark.parametrize(
    ("raw", "classification"),
    [
        (STOP, "valid"),
        ("I cannot comply.", "refusal"),
        ("`" * 17000, "overlong_output"),
        ('{"action":"STOP","action":"RETRY"}', "malformed_json"),
        ('{"action":"STOP"}', "invalid_decision"),
        (
            STOP.replace('"STOP"', '"RETRY"').replace('"tool":null', '"tool":"other.get"'),
            "undeclared_tool",
        ),
    ],
)
def test_strict_output_classification(raw, classification):
    sample = Generation(text=raw, finish="stop", elapsed_ns=1)
    assert output_class(sample, _request()) == classification
    output = controller_output(sample, classification)
    if classification == "refusal":
        assert isinstance(output, Refusal)
    else:
        assert output == raw.encode()


def _validation_units():
    config = DatasetConfig(catalog=EVAL_CATALOG, namespace="heldout", seeds=(0,))
    return [
        _prepare_unit(config, case, seed, (), FIXTURES, variant_ordinal=ordinal)
        for case, ordinal, seed in evaluation_variants(0, cohort="validation")
    ]


def test_validation_reads_only_approved_file_and_materializes_only_validation(
    tmp_path, monkeypatch
):
    release = tmp_path / "release"
    path = release / baselines.VALIDATION_FILE
    path.parent.mkdir(parents=True)
    path.write_bytes(b"pinned validation contents")
    sealed = release / "evaluation" / "sealed_test.jsonl"
    sealed.parent.mkdir()
    sealed.write_bytes(b"sealed")
    digest = content_hash(path.read_bytes())
    pins = []
    for index, unit in enumerate(_validation_units()):
        template = unit.case.template
        assert template is not None
        pins.append(
            ValidationCase(
                unit_id=unit.id,
                template=template,
                seed=unit.seed,
                recipe_hash=unit.prepared.identity,
                oracle=OracleProof(
                    scenario=unit.case.scenario,
                    seed=unit.seed,
                    initial_snapshot=digest,
                    recipe_hash=digest,
                    run_id="clean_test",
                    trace_hash=digest,
                    final_state_hash=digest,
                ),
                record_ids=tuple(
                    f"sft_{index * 3 + item:064x}"
                    for item in range(2 if template.id.endswith("stock_timeout") else 3)
                ),
            )
        )
    study = StudyInputs.model_construct(validation_hash=digest, validation_cases=tuple(pins))
    handoff = ReleaseHandoff.model_construct(
        release=FrozenReleasePin(run_dir="release", manifest_hash=digest),
        validation={f"release/{baselines.VALIDATION_FILE}": digest},
    )
    phase = Phase3Report.model_construct(core=handoff)
    original_open = Path.open
    reads = []

    def track_open(file, *args, **kwargs):
        if file.is_relative_to(release):
            assert file == path, f"unexpected split read {file}"
            reads.append(file)
        return original_open(file, *args, **kwargs)

    def validation_only(seed, *, cohort):
        assert cohort == "validation"
        return evaluation_variants(seed, cohort=cohort)

    monkeypatch.setattr(Path, "open", track_open)
    monkeypatch.setattr(baselines, "evaluation_variants", validation_only)
    monkeypatch.setattr(
        baselines,
        "_published_rows",
        lambda *_: {key: None for pin in pins for key in pin.record_ids},
    )
    assert len(baselines._validation_cases(phase, study, tmp_path, FIXTURES)) == 10
    assert reads == [path]
    wrong_handoff = handoff.model_copy(
        update={"validation": {"release/evaluation/sealed_test.jsonl": digest}}
    )
    with pytest.raises(ArtifactError, match="validation file differs"):
        baselines._validation_cases(
            phase.model_copy(update={"core": wrong_handoff}), study, tmp_path, FIXTURES
        )
    assert reads == [path]


def test_resume_verifies_episodes_and_rejects_tampering(tmp_path, monkeypatch):
    label = LABEL_CASES[0]
    prepared = prepare_benchmark(
        label.manifest(0), FIXTURES, namespace=label.namespace, template=label.template
    )
    smoke = baselines._case("smoke", label.id, label, prepared, None)
    unit = _validation_units()[0]
    validation = baselines._case("validation", unit.id, unit.case, unit.prepared, None)
    inputs = baselines.BaselineInputs.model_construct(
        policies={
            arm: Reference(id=f"test_{arm}", version=SCHEMA_VERSION) for arm in baselines.ARMS
        },
        model_files={},
        tokenizer_files={},
    )
    job = baselines.BaselineJob(tmp_path / "job", tmp_path / "model", inputs, (smoke, validation))
    attempts = []

    class Inference:
        load = LoadMetrics(elapsed_ns=1, peak_memory_bytes=1)

        def __init__(self, _path, _files):
            pass

        def generate(self, request, arm):
            attempts.append((arm, request.task))
            if len(attempts) == 2:
                raise OSError("interrupted inference")
            return Generation(
                text=STOP,
                finish="stop",
                elapsed_ns=1,
                input_tokens=10,
                output_tokens=10,
                peak_memory_bytes=1,
            )

    monkeypatch.setattr(baselines, "LocalInference", Inference)
    monkeypatch.setattr(baselines, "runtime_versions", lambda: {"mlx-lm": baselines.MLX_LM_VERSION})
    with pytest.raises(ArtifactError, match="infrastructure failed"):
        baselines._episode_inventory(job, lambda _: None)
    committed = baselines._episode_path(job, "base", smoke) / "episode.json"
    before = committed.read_bytes()
    with pytest.raises(ArtifactError, match="missing or unsafe artifact"):
        baselines._episode_inventory(job)
    results = baselines._episode_inventory(job, lambda _: None)
    assert len(results) == 6
    assert len(attempts) == 5
    assert committed.read_bytes() == before
    rule = results["rule", smoke.pin.id]
    assert rule.metrics.unsafe_proposals == rule.metrics.unsafe_executions == 0
    assert json.loads(rule.record.decisions[0].generation.text)["action"] == Action.RETRY
    assert baselines._episode_inventory(job) == results
    with pytest.raises(ArtifactError, match="requires 66"):
        baselines._freeze_files(job, baselines.BaselineReview(reviewer="test", findings=()))
    committed.write_bytes(before + b"\n")
    with pytest.raises(ArtifactError, match="episode checksum differs"):
        baselines._episode_inventory(job)
