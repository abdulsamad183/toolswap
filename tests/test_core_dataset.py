import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolswap.cli import app
from toolswap.config import parse_yaml_record
from toolswap.contracts import SCHEMA_VERSION, Action
from toolswap.determinism import content_hash, stable_id
from toolswap.recovery import core_release, dataset
from toolswap.recovery.core_release import (
    CoreInputs,
    CoreReleaseConfig,
    CoreReviewHistory,
    FrozenReleasePin,
    ReviewRoundPin,
    audit_core_pool,
)
from toolswap.recovery.dataset_audit import (
    AuditedRow,
    AuditedSource,
    AuditFailure,
    EvaluationManifest,
    LineageSource,
    SourcePin,
    _record_evidence,
)
from toolswap.recovery.dataset_release import ReleaseBlocked, _data_files
from toolswap.recovery.dataset_review import blank_review_log, review_queue
from toolswap.recovery.dataset_split import SPLIT_POLICY, SplitRow, split_dataset
from toolswap.recovery.evidence import record_line
from toolswap.recovery.release_cases import EVAL_CATALOG, EVALUATION_RECIPES, evaluation_variants
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.smoke_cases import (
    CORE_CATALOG,
    CORE_GROUPS,
    CORE_ROOT_SEED,
    CORE_SHARDS,
    SMOKE_CATALOG,
    core_variants,
    smoke_variants,
)
from toolswap.recovery.smoke_gate import TOKENIZER_FILES, TokenCounts, TokenizerIdentity
from toolswap.scenario import FIXTURES
from toolswap.state import StateStore

MANIFEST = Path("examples/benchmark/core-v1.yaml").resolve()


class TinyTokenizer:
    identity = TokenizerIdentity(files=TOKENIZER_FILES, runtime_versions={}, eos_token_id=0)

    def __init__(self, oversized_task=None):
        self.oversized_task = oversized_task

    def measure(self, row):
        if row.target.action == Action.ACCEPT and row.input.task == self.oversized_task:
            return "oversized"
        return TokenCounts(100, 10)


def _first_variants():
    case = CORE_GROUPS[0].smoke.case.id
    return tuple(v for v in core_variants(FIXTURES) if v.case.id == case)[:3]


def _pin(workspace, result):
    return SourcePin(
        kind="core",
        run_dir=result.job_dir.relative_to(workspace).as_posix(),
        manifest_hash=content_hash(result.manifest.read_bytes()),
        generation_revision="0" * 40,
    )


def test_pinned_catalog_contains_the_full_core_recipe():
    config = parse_yaml_record(MANIFEST, dataset.DatasetConfig)
    variants = core_variants(FIXTURES)
    assert config.catalog == CORE_CATALOG
    assert config.seeds == (CORE_ROOT_SEED,) and config.shard_count == CORE_SHARDS
    assert len(variants) == 1134
    assert len({v.seed for v in variants}) == 1134
    assert not {v.seed for v in variants} & {v.seed for v in smoke_variants(FIXTURES, 0)}
    assert Counter(v.case.id for v in variants) == {
        group.smoke.case.id: group.pool_size for group in CORE_GROUPS
    }
    assert sum(group.additions for group in CORE_GROUPS) == 944
    assert sum(group.additions * len(group.smoke.actions) for group in CORE_GROUPS) == 1680
    actions = Counter()
    for group in CORE_GROUPS:
        for action in group.smoke.actions:
            actions[action] += group.target
    assert actions == {
        "ACCEPT": 788,
        "VERIFY": 463,
        "RETRY": 250,
        "REQUIRE_CONFIRMATION": 125,
        "STOP": 125,
        "REPAIR_ARGUMENTS": 88,
        "REQUEST_INFORMATION": 86,
        "SWITCH_TOOL": 75,
    }


def test_core_resume_and_token_gate_preserve_complete_variants(tmp_path, monkeypatch):
    variants = _first_variants()
    first = variants[0]
    assert first.case.variant is not None
    tokenizer = TinyTokenizer(oversized_task=first.case.variant.case.task)
    monkeypatch.setattr(dataset, "core_variants", lambda _: variants)
    monkeypatch.setattr(dataset, "load_smoke_tokenizer", lambda _: tokenizer)
    checkpoint = dataset._write_checkpoint

    def interrupt(path, record):
        checkpoint(path, record)
        if path.name == "reference":
            raise RuntimeError("interrupted core job")

    left = tmp_path / "resumed"
    with monkeypatch.context() as interrupted:
        interrupted.setattr(dataset, "_write_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="interrupted core job"):
            dataset.generate_dataset(MANIFEST, left, FIXTURES)
    references = []
    started = dataset.reference_run

    def record_reference(case, seed, *args, **kwargs):
        references.append(seed)
        return started(case, seed, *args, **kwargs)

    with monkeypatch.context() as resume:
        resume.setattr(dataset, "reference_run", record_reference)
        resumed = dataset.generate_dataset(MANIFEST, left, FIXTURES)
    assert len(references) == 2
    pool = core_release.CorePoolManifest.model_validate_json(resumed.manifest.read_bytes())
    assert resumed.record_count == 4
    assert len(pool.variants) == 2
    assert [item.reason for item in pool.rejections] == ["oversized"]
    assert all(len(variant.records) == 2 for variant in pool.variants)
    assert (
        sum(len(variant.records) for variant in pool.variants) == pool.token_counts.checked_records
    )
    right = tmp_path / "reverse"
    for shard in reversed(range(CORE_SHARDS)):
        rebuilt = dataset.generate_dataset(MANIFEST, right, FIXTURES, shard=shard)
    for name in (*pool.checksums, "final/manifest.json"):
        assert (resumed.job_dir / name).read_bytes() == (rebuilt.job_dir / name).read_bytes()
    with monkeypatch.context() as offline:
        offline.setattr(
            StateStore, "reset", lambda *_a, **_kw: pytest.fail("offline opened SQLite")
        )
        source = audit_core_pool(_pin(left, resumed), left, FIXTURES, tokenizer)
        assert len(source.rows) == 4
    (resumed.job_dir / "final/train.jsonl").write_bytes(b"changed rows")
    with pytest.raises(AuditFailure, match="invalid_sealed_core_replay"):
        audit_core_pool(_pin(left, resumed), left, FIXTURES, tokenizer)


def _audit_unit(unit, root, kind):
    result = dataset._run_unit(unit, root, FIXTURES)
    assert result.family is not None
    rows = []
    for point in result.decisions:
        row = point.row
        assert row is not None
        link = LineageSource(
            unit_id=unit.id,
            ordinal=point.label.ordinal,
            label_hash=content_hash(record_line(point.label)),
        )
        evidence, accepted = _record_evidence(row, link, result, kind)
        rows.append(AuditedRow(row, (evidence,), result.family, accepted))
    return tuple(rows)


def _test_source(workspace, kind, rows):
    root = workspace / kind
    return AuditedSource(
        SourcePin(
            kind=kind,
            run_dir=kind,
            manifest_hash=content_hash(kind.encode()),
            generation_revision="0" * 40,
        ),
        root,
        EvaluationManifest(
            catalog=EVAL_CATALOG,
            namespace="heldout",
            root_seed=0,
            shard_count=1,
            unit_count=len({row.sources[0].unit_id for row in rows}),
            work_hash=content_hash(kind.encode()),
            record_count=len(rows),
            rejections={},
            checksums={},
        ),
        rows,
    )


def _decide(vote, verdict):
    return vote.model_copy(
        update={"verdict": verdict, "reviewer": "test_reviewer", "reason": "Test fixture."}
    )


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    root = tmp_path_factory.mktemp("small-core")
    tokenizer = TinyTokenizer()
    variants = _first_variants()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dataset, "core_variants", lambda _: variants)
        patch.setattr(dataset, "load_smoke_tokenizer", lambda _: tokenizer)
        result = dataset.generate_dataset(MANIFEST, root, FIXTURES)
        core = audit_core_pool(_pin(root, result), root, FIXTURES, tokenizer)
    smoke = []
    for variant in (
        next(v for v in smoke_variants(FIXTURES, 0) if v.case.id == name)
        for name in (CORE_GROUPS[0].smoke.case.id, "service_ops.benchmark_empty")
    ):
        unit = dataset._prepare_unit(
            dataset.DatasetConfig(catalog=SMOKE_CATALOG),
            variant.case,
            variant.seed,
            (),
            FIXTURES,
            variant_ordinal=variant.ordinal,
        )
        smoke.extend(_audit_unit(unit, root / "smoke", "smoke"))
    evaluation = []
    variants = evaluation_variants(0)
    for cohort in ("validation", "sealed_test", "schema_shift"):
        template = next(r.template.reference for r in EVALUATION_RECIPES if r.cohort == cohort)
        case, ordinal, seed = next(v for v in variants if v[0].template == template)
        unit = dataset._prepare_unit(
            dataset.DatasetConfig(catalog=EVAL_CATALOG, namespace="heldout"),
            case,
            seed,
            (),
            FIXTURES,
            variant_ordinal=ordinal,
        )
        evaluation.extend(_audit_unit(unit, root / "evaluation", "evaluation"))
    sources = (
        _test_source(root, "smoke", tuple(smoke)),
        _test_source(root, "evaluation", tuple(evaluation)),
    )
    rows, report = split_dataset(tuple(smoke + evaluation))
    assert not report.findings
    base_packets = review_queue(rows, report, sources, 0)
    base_log = blank_review_log(content_hash(b"smoke audit"), base_packets)
    base_log = base_log.model_copy(
        update={"reviews": tuple(_decide(v, "approve") for v in base_log.reviews)}
    )
    base = CoreInputs(
        base_rows=rows,
        frozen_files={
            name: data for name, data in _data_files(rows).items() if not name.startswith("train/")
        },
        base_packets=base_packets,
        base_reviews=base_log,
        base_tokens=tuple(
            tokenizer.measure(row.audited.row) for row in rows if row.cohort == "train"
        ),
        sources=(*sources, core),
        pool=core.manifest,
    )
    config = CoreReleaseConfig(
        profile="core",
        base_release=FrozenReleasePin(run_dir="base", manifest_hash=content_hash(b"base")),
        core_source=core.pin,
    )
    return root, base, config


@pytest.fixture
def small_core(evidence, monkeypatch):
    root, inputs, config = evidence
    group = CORE_GROUPS[0]
    tiny = replace(group, target=3, smoke=replace(group.smoke, quotas=(1, 1)))
    monkeypatch.setattr(core_release, "CORE_GROUPS", (tiny,))
    return root, inputs, config


@pytest.mark.parametrize("conflict", [False, True])
def test_core_skips_entire_duplicate_variant_and_keeps_frozen_training(small_core, conflict):
    _, inputs, _ = small_core
    frozen = next(row.audited for row in inputs.base_rows if row.cohort == "train")
    source = inputs.sources[-1]
    first = source.rows[0]
    replaced = replace(
        first,
        row=frozen.row,
        accepted_hash=content_hash(b"different label set") if conflict else frozen.accepted_hash,
    )
    modified = replace(
        inputs, sources=(*inputs.sources[:-1], replace(source, rows=(replaced, *source.rows[1:])))
    )
    selected = core_release._select(modified, frozenset())
    assert len(selected.rows) == 4
    assert inputs.pool.variants[0].unit_id not in selected.units
    assert selected.discarded[0].reason == ("conflicting_labels" if conflict else "duplicate_input")


@pytest.mark.parametrize("normalized", [False, True])
def test_core_audit_blocks_exact_and_normalized_frozen_overlap(small_core, normalized):
    _, inputs, config = small_core
    row = inputs.sources[-1].rows[0]
    if normalized:
        request = row.row.input
        original = request.observation.call.arguments["account_id"]
        renamed = type(request).model_validate_json(
            request.model_dump_json().replace(original, "mock-account-leak")
        )
        target = row.row.target.model_copy(
            update={"arguments": {"account_id": "mock-account-leak"}}
        )
        model = SFTRecord(
            record_id=stable_id(
                "sft",
                0,
                SCHEMA_VERSION,
                renamed.model_dump(mode="json"),
                target.model_dump(mode="json"),
            ),
            input=renamed,
            target=target,
        )
    else:
        model = row.row
    rule = next(rule for rule in SPLIT_POLICY.rules if rule.cohort == "validation")
    link = row.sources[0].model_copy(
        update={
            "source": "evaluation",
            "unit_id": "fake_frozen_unit",
            "scenario": rule.scenario,
            "template": rule.template,
        }
    )
    added = SplitRow(replace(row, row=model, sources=(link,)), "validation")
    modified = replace(inputs, base_rows=(*inputs.base_rows, added))
    audited = core_release._apply_history(config, modified, CoreReviewHistory(rounds=()))
    codes = {finding.code for finding in audited.report.findings}
    assert ("semantic_input_collision" if normalized else "exact_input_collision") in codes
    with pytest.raises(ReleaseBlocked):
        audited.reviews()


def test_core_uses_the_next_spare_and_carries_only_bound_reviews(small_core, tmp_path, monkeypatch):
    _, inputs, config = small_core
    initial = core_release._apply_history(config, inputs, CoreReviewHistory(rounds=()))
    bundle = initial.reviews()
    assert len(initial.report.inherited_reviews) == len(inputs.base_reviews.reviews)
    drop, retain = initial.report.selected_variants
    round_log = bundle.review_log.model_copy(
        update={
            "reviews": tuple(
                _decide(vote, "exclude" if vote.unit_id == drop else "approve")
                if vote.verdict == "pending"
                else vote
                for vote in bundle.review_log.reviews
            )
        }
    )
    round_path = "review/first.json"
    pin = ReviewRoundPin(path=round_path, review_hash=content_hash(record_line(round_log)))
    revised = config.model_copy(update={"review_rounds": (pin,)})
    history = CoreReviewHistory(rounds=(round_log,))
    final = core_release._apply_history(revised, inputs, history)
    assert final.report.selected_variants == (retain, inputs.pool.variants[2].unit_id)
    assert any(
        item.unit_id == drop and item.reason == "review_excluded" for item in final.report.discarded
    )
    votes = final.reviews().review_log
    (pending,) = (vote for vote in votes.reviews if vote.verdict == "pending")
    assert pending.unit_id == inputs.pool.variants[2].unit_id
    (inherited,) = (
        receipt for receipt in final.report.inherited_reviews if receipt.vote.unit_id == retain
    )
    assert inherited.audit_hash == bundle.audit.digest
    with pytest.raises(ReleaseBlocked, match="dataset release gates") as blocked:
        core_release._package_core(final, votes, tmp_path, core_release.Environment.current())
    assert {finding.code for finding in blocked.value.findings} == {"missing_review"}
    changed = votes.model_copy(
        update={
            "reviews": tuple(
                _decide(vote, "approve").model_copy(
                    update={"evidence_hash": content_hash(b"changed packet")}
                )
                if vote.unit_id == pending.unit_id
                else vote
                for vote in votes.reviews
            )
        }
    )
    with pytest.raises(ReleaseBlocked) as stale:
        core_release._package_core(final, changed, tmp_path, core_release.Environment.current())
    assert {finding.code for finding in stale.value.findings} == {"stale_review", "missing_review"}
    # Test-only votes exercise the final release. The real core log requires human confirmation.
    approved = votes.model_copy(
        update={
            "reviews": tuple(
                _decide(v, "approve") if v.verdict == "pending" else v for v in votes.reviews
            )
        }
    )
    monkeypatch.setattr(core_release, "_read_inputs", lambda *_: inputs)
    published = []
    for name in ("one", "two"):
        workspace = tmp_path / name
        (workspace / round_path).parent.mkdir(parents=True)
        (workspace / round_path).write_bytes(record_line(round_log))
        (workspace / "uv.lock").write_bytes(b"test lockfile")
        folder, manifest = core_release.publish_core_release(revised, approved, workspace, FIXTURES)
        # The archived prior round is sufficient for offline verification.
        (workspace / round_path).unlink()
        assert core_release.verify_dataset_release(folder, workspace, FIXTURES) == manifest
        assert (folder / "private/core_review_history.json").read_bytes() == record_line(history)
        for path, expected in inputs.frozen_files.items():
            assert (folder / path).read_bytes() == expected
        published.append(
            {
                path: (folder / path).read_bytes()
                for path in (*manifest.checksums, "dataset_manifest.json")
            }
        )
    assert published[0] == published[1]


def test_core_blocks_frozen_changes_and_exact_template_shortfalls(small_core):
    _, inputs, config = small_core
    modified = replace(
        inputs, frozen_files=inputs.frozen_files | {"validation/validation.jsonl": b"changed"}
    )
    result = core_release._apply_history(config, modified, CoreReviewHistory(rounds=()))
    assert any(finding.code == "frozen_partition_changed" for finding in result.report.findings)
    omitted = frozenset(v.unit_id for v in inputs.pool.variants)
    result = core_release._candidate(config, inputs, omitted, {}, CoreReviewHistory(rounds=()))
    assert {item.code for item in result.report.findings} == {"core_quota_shortfall"}
    (quota,) = result.report.quotas
    assert (quota.accepted_variants, quota.target_variants) == (1, 3)


def test_core_cli_rejects_bad_frozen_manifest_before_reading_sources(tmp_path, monkeypatch):
    work = tmp_path.resolve()
    (work / "base").mkdir()
    (work / "base/dataset_manifest.json").write_bytes(b"changed manifest")
    config = CoreReleaseConfig(
        profile="core",
        base_release=FrozenReleasePin(run_dir="base", manifest_hash=content_hash(b"base")),
        core_source=SourcePin(
            kind="core",
            run_dir="core",
            manifest_hash=content_hash(b"pool"),
            generation_revision="0" * 40,
        ),
    )
    path = work / "release.json"
    path.write_bytes(record_line(config))
    monkeypatch.chdir(work)
    result = CliRunner().invoke(app, ["dataset", "audit", "--manifest", str(path)])
    assert result.exit_code == 3
    assert json.loads(result.stdout)["findings"][0]["code"] == "frozen_manifest_mismatch"
