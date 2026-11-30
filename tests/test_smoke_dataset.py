import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from toolswap.contracts import SCHEMA_VERSION, Action, Reference
from toolswap.determinism import content_hash, stable_id
from toolswap.recovery import dataset
from toolswap.recovery.core_pool import CorePoolManifest, PoolVariant
from toolswap.recovery.dataset_audit import RecordEvidence
from toolswap.recovery.evidence import record_line
from toolswap.recovery.labels import _verify_authored_evidence, read_evidence
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.size_runtime import EncodedDataset
from toolswap.recovery.size_study import MIDPOINT_QUOTAS, select_midpoint
from toolswap.recovery.smoke_cases import CORE_GROUPS, SMOKE_CATALOG, SMOKE_GROUPS, smoke_variants
from toolswap.recovery.smoke_gate import (
    SmokeCandidate,
    SmokeShortfall,
    SmokeTokenizer,
    TokenizerIdentity,
    select_smoke_rows,
)
from toolswap.replay import ArtifactError
from toolswap.scenario import FIXTURES
from toolswap.state import StateStore

MANIFEST = Path("examples/benchmark/smoke-v1.yaml").resolve()
CONFIG = dataset.DatasetConfig(catalog=SMOKE_CATALOG, shard_count=4)
FAMILY_COUNTS = {"runtime": 80, "contract": 80, "observation": 80, "write": 80, "hard_negative": 40}


class LocalTokenizer:
    eos_token_id = 0
    chat_template = "test"

    def __init__(self, oversized_task=None):
        self.oversized_task = oversized_task

    def apply_chat_template(self, conversation, **options):
        assert [message["role"] for message in conversation] == ["system", "user"]
        assert options == {
            "tokenize": True,
            "return_dict": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        if json.loads(conversation[-1]["content"])["task"] == self.oversized_task:
            return [1] * 2048
        return [1]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, tokens, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return bytes(tokens).decode()


def _tokenizer(oversized_task=None):
    return SmokeTokenizer(
        LocalTokenizer(oversized_task),
        TokenizerIdentity(files={}, runtime_versions={}, eos_token_id=0),
    )


def _unit(variant):
    return dataset._prepare_unit(
        CONFIG, variant.case, variant.seed, (), FIXTURES, variant_ordinal=variant.ordinal
    )


@pytest.fixture(scope="module")
def variants():
    return smoke_variants(FIXTURES, 0)


@pytest.fixture(scope="module")
def reference_rows(variants, tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke-reference")
    rows = {}
    for variant in variants:
        if variant.ordinal == 0:
            result = dataset._run_unit(_unit(variant), root, FIXTURES)
            assert (
                result.admission.proof.initial_snapshot == variant.case.variant.case.snapshot.digest
            )
            rows[variant.case.id] = (result.family, tuple(item.row for item in result.decisions))
    return rows


def test_smoke_catalog_and_replayed_checkpoints(variants, reference_rows):
    assert len(variants) == 278
    assert len({variant.case.variant.snapshot for variant in variants}) == 278
    assert len({variant.case.variant.case.task for variant in variants}) == 278
    assert sum(group.pool_size * len(group.quotas) for group in SMOKE_GROUPS) == 452
    counts = Counter()
    for group in SMOKE_GROUPS:
        family, rows = reference_rows[group.case.id]
        assert family == group.family
        assert tuple(row.target.action for row in rows) == group.actions
        counts[family] += sum(group.quotas)
    assert counts == FAMILY_COUNTS


def test_pilot_completion_mask_preserves_the_prompt_target_and_eos(reference_rows):
    _, (row, _) = reference_rows["train.read_timeout"]
    tokenizer = _tokenizer()
    encoded = tokenizer.encode(row)
    tokens, start = EncodedDataset.process(encoded)
    assert start == 1
    assert tokens[:start] == [1]
    assert bytes(tokens[start:-1]) == record_line(row.target).rstrip(b"\n")
    assert tokens[-1] == tokenizer.identity.eos_token_id
    assert tokenizer.measure(row) == encoded.counts
    assert _tokenizer(row.input.task).encode(row) == "oversized"


def test_midpoint_selects_whole_variants_in_pinned_pool_order(reference_rows):
    smoke, core, lineage, variants = {}, {}, {}, []
    expected_ids = set()
    family_rows = Counter()
    for group in CORE_GROUPS:
        name = group.smoke.case.id
        family, rows = reference_rows[name]
        template = Reference(id=name, version=SCHEMA_VERSION)
        for variant in range(group.target):
            unit = stable_id("unit", variant, name)
            source = "smoke" if variant < group.smoke.quotas[0] else "core"
            if source == "core":
                variants.append(
                    PoolVariant(unit_id=unit, case_id=name, ordinal=variant, records=())
                )
            for ordinal, row in enumerate(rows):
                request = row.input.model_copy(
                    update={"task": f"{row.input.task} Variant {variant}."}
                )
                identifier = stable_id(
                    "sft",
                    0,
                    SCHEMA_VERSION,
                    request.model_dump(mode="json"),
                    row.target.model_dump(mode="json"),
                )
                record = SFTRecord(record_id=identifier, input=request, target=row.target)
                core[identifier] = record
                lineage[identifier] = RecordEvidence.model_construct(
                    source=source,
                    unit_id=unit,
                    ordinal=ordinal,
                    template=template,
                )
                if source == "smoke":
                    smoke[identifier] = record
                if variant < MIDPOINT_QUOTAS[name]:
                    expected_ids.add(identifier)
                    family_rows[family] += 1
    pool = CorePoolManifest.model_construct(variants=tuple(reversed(variants)))
    selected = select_midpoint(smoke, core, lineage, pool)
    assert set(selected) == expected_ids
    assert smoke.keys() <= selected.keys() <= core.keys()
    assert len(selected) == 1000 and list(selected) == sorted(selected)
    assert family_rows == {
        family: 250 for family in ("runtime", "contract", "observation", "write")
    }
    key = next(record for record in selected if record not in smoke)
    lineage[key] = lineage[key].model_copy(update={"ordinal": 99})
    with pytest.raises(ArtifactError, match="variant is incomplete"):
        select_midpoint(smoke, core, lineage, pool)


def _quota_candidates(reference_rows):
    for group in SMOKE_GROUPS:
        family, rows = reference_rows[group.case.id]
        for ordinal, (source, quota) in enumerate(zip(rows, group.quotas, strict=True)):
            for index in range(quota + 1):
                request = source.input.model_copy(
                    update={"task": f"{source.input.task} Mock reference {index}."}
                )
                record_id = stable_id(
                    "sft",
                    0,
                    SCHEMA_VERSION,
                    request.model_dump(mode="json"),
                    source.target.model_dump(mode="json"),
                )
                yield SmokeCandidate(
                    SFTRecord(record_id=record_id, input=request, target=source.target),
                    group.case.id,
                    ordinal,
                    family,
                    index,
                )


def test_smoke_quotas_use_verified_actions_and_spares_for_oversized_rows(reference_rows):
    candidates = tuple(_quota_candidates(reference_rows))
    oversized = candidates[0]
    tokenizer = _tokenizer(oversized.row.input.task)
    accepted = select_smoke_rows(candidates, tokenizer)
    assert accepted == select_smoke_rows(reversed(candidates), tokenizer)
    assert accepted.families == FAMILY_COUNTS
    assert set(accepted.actions) == set(Action)
    assert len(accepted.record_ids) == accepted.tokens.checked_records == 360
    assert min(accepted.actions.values()) == 12
    assert oversized.row.record_id not in accepted.record_ids
    assert accepted.rejections == {"oversized": 2}
    spare = next(
        item
        for item in candidates
        if item.case_id == oversized.case_id and item.ordinal == 0 and item.variant_ordinal == 20
    )
    assert spare.row.record_id in accepted.record_ids
    insufficient = [item for item in candidates if item != spare]
    with pytest.raises(SmokeShortfall, match=r"train\.read_timeout decision 0 \(RETRY\): 19/20"):
        select_smoke_rows(insufficient, tokenizer)


def test_shortfall_preserves_checkpoints_without_publishing(variants, tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "smoke_variants", lambda *_: variants[:1])
    monkeypatch.setattr(dataset, "load_smoke_tokenizer", lambda _: _tokenizer())
    with pytest.raises(SmokeShortfall, match="smoke quota shortfall"):
        dataset.generate_dataset(MANIFEST, tmp_path, FIXTURES)
    root = next((tmp_path / "artifacts/datasets/train").iterdir())
    assert len(list((root / "private" / "shards").iterdir())) == 4
    assert not (root / "final").exists()


@pytest.mark.parametrize("damage", ["missing_trace", "tampered_bundle"])
def test_smoke_offline_checkpoint_fails_on_bad_evidence(variants, tmp_path, monkeypatch, damage):
    unit = _unit(variants[0])
    result = dataset._run_unit(unit, tmp_path, FIXTURES)
    monkeypatch.setattr(
        StateStore, "reset", lambda *_a, **_kw: pytest.fail("offline opened SQLite")
    )
    assert dataset._run_unit(unit, tmp_path, FIXTURES, required=True) == result
    replay = result.decisions[0].label.results[0].replay
    bundle = dataset._evidence_path(tmp_path, replay)
    if damage == "missing_trace":
        (bundle / "trace.jsonl").unlink()
    else:
        (bundle / "metrics.json").write_bytes(b"{}")
    with pytest.raises(ArtifactError):
        dataset._run_unit(unit, tmp_path, FIXTURES, required=True)


def test_smoke_evidence_rejects_unknown_tool_in_policy_input(variants, tmp_path):
    unit = _unit(variants[0])
    result = dataset._run_unit(unit, tmp_path, FIXTURES)
    evidence = read_evidence(dataset._evidence_path(tmp_path, result.reference), result.reference)
    point = evidence.checkpoints[0]
    unknown_tool = Reference(id="accounts.unknown", version=SCHEMA_VERSION)
    unknown_request = point.request.model_copy(
        update={"allowed_tools": (*point.request.allowed_tools, unknown_tool)}
    )
    unregistered = replace(
        evidence, checkpoints=(replace(point, request=unknown_request), *evidence.checkpoints[1:])
    )
    with pytest.raises(ArtifactError, match="outside the authored recipe"):
        _verify_authored_evidence(unregistered, unit.prepared.faulted)


def test_smoke_stage_requires_byte_identical_input_even_after_rehashing(variants, tmp_path):
    unit = _unit(variants[0])
    result = dataset._run_unit(unit, tmp_path, FIXTURES)
    decision = result.decisions[1]
    row = decision.row
    assert row.input.observation.result["verified"] is True
    observation = row.input.observation.model_copy(
        update={"result": row.input.observation.result | {"verified": 1}}
    )
    request = row.input.model_copy(update={"observation": observation})
    record_id = stable_id(
        "sft",
        0,
        SCHEMA_VERSION,
        request.model_dump(mode="json"),
        row.target.model_dump(mode="json"),
    )
    rewritten = decision.model_copy(
        update={"row": SFTRecord(record_id=record_id, input=request, target=row.target)}
    )
    checkpoint = tmp_path / "private" / "units" / unit.id / "decision-1" / "record"
    payload = record_line(rewritten)
    (checkpoint / "record.json").write_bytes(payload)
    (checkpoint / "sha256").write_bytes(content_hash(payload).encode() + b"\n")
    with pytest.raises(ArtifactError, match="saved SFT row disagrees with replay"):
        dataset._run_unit(unit, tmp_path, FIXTURES, required=True)
