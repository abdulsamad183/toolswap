"""Build isolated unusual-result cohorts and the matched-size tuning export."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from toolswap.contracts import (
    SCHEMA_VERSION,
    Action,
    ContentHash,
    Reference,
    VersionedRecord,
)
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.baselines import BaselineCase, CasePin, _case, _record, _require
from toolswap.recovery.benchmark import CLEAN_ORACLE, SCRIPT_REVISION, BenchmarkContext
from toolswap.recovery.coverage import Family
from toolswap.recovery.dataset_audit import canonical_root
from toolswap.recovery.dataset_split import normalized_request
from toolswap.recovery.evidence import record_line
from toolswap.recovery.labels import (
    RunReference,
    candidates,
    evaluate_candidate,
    execute_candidate,
    read_evidence,
    select_label,
    verify_reference,
)
from toolswap.recovery.scenarios import PreparedBenchmark, _execute_run, _prepare_run
from toolswap.recovery.sft import SFTRecord, build_record
from toolswap.recovery.smoke_cases import CORE_GROUPS, SMOKE_GROUPS, _variants, core_variants
from toolswap.replay import ArtifactError, publish_artifacts, verify_artifacts

type Split = Literal["train", "validation"]
NEGATIVE_GROUPS = tuple(group for group in SMOKE_GROUPS if group.family == "hard_negative")
PER_TYPE: dict[Split, int] = {"train": 40, "validation": 5}
FAMILIES: tuple[Family, ...] = ("runtime", "contract", "observation", "write")
REPLACEMENTS = 40
CORE_COUNT = 2000
_WORDING = {
    "empty": (
        "Produce the closed-ticket roster for customer {account_id}.",
        "Which resolved service cases, if any, are on file under {account_id}?",
    ),
    "queued": (
        "For notification reference {idempotency_key}, log its present delivery stage.",
        "What does the outbound queue show now for message key {idempotency_key}?",
    ),
    "high_quantity": (
        "Hold {quantity} units of {sku} at {location} for the authorized fleet allocation.",
        "Book the approved {location} depot allocation of {quantity} units, item {sku}.",
    ),
    "unfamiliar_version": (
        "Read the current identity-verification flag for customer {account_id}.",
        "Has service account {account_id} cleared verification according to the current lookup?",
    ),
}


class ControlWitness(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    case: CasePin
    reference: RunReference
    target: RunReference
    row: SFTRecord


@dataclass(frozen=True)
class Controls:
    validation: tuple[BaselineCase, ...]
    training: dict[str, SFTRecord]
    validation_rows: dict[str, SFTRecord]
    checksums: dict[str, ContentHash]


def control_cases(fixtures: Path, split: Split) -> tuple[BaselineCase, ...]:
    groups = tuple(replace(group, pool_size=PER_TYPE[split]) for group in NEGATIVE_GROUPS)
    variants = _variants(fixtures, 201 if split == "train" else 202, groups, f"study_{split}")
    cases = []
    for item in variants:
        label = item.case
        assert label.variant is not None
        kind = label.scenario.id.removeprefix("service_ops.benchmark_")
        scenario = Reference(id=f"service_ops.study_{split}_{kind}", version=SCHEMA_VERSION)
        parent = label.variant.case
        wording = _WORDING[kind][0 if split == "train" else 1]
        task = wording.format(**parent.steps[0].arguments)
        variant = replace(label.variant, scenario=scenario, case=replace(parent, task=task))
        label = replace(
            label,
            scenario=scenario,
            variant=variant,
            namespace="train" if split == "train" else "heldout",
        )
        manifest = label.manifest(item.seed)
        faulted = _prepare_run(manifest, fixtures, variant=variant)
        clean = _prepare_run(
            manifest.model_copy(update={"policy": CLEAN_ORACLE}), fixtures, variant=variant
        )
        prepared = PreparedBenchmark(clean, faulted, label.namespace, label.template)
        key = stable_id("control", item.seed, scenario.id, item.ordinal)
        cases.append(
            _case("smoke" if split == "train" else "validation", key, label, prepared, None)
        )
    return tuple(cases)


def _witness(case: BaselineCase, path: Path, fixtures: Path, *, existing: bool) -> ControlWitness:
    prepared = case.prepared
    admitted = prepared.admit(path, reuse_evidence=existing, existing_only=existing)
    context = BenchmarkContext(
        namespace=prepared.namespace,
        template=prepared.template,
        policy_revision=SCRIPT_REVISION,
        oracle=admitted.proof,
    )
    run = _execute_run(
        prepared.faulted, path, benchmark=context, reuse_evidence=existing, existing_only=existing
    )
    reference = verify_reference(case.label, admitted.proof, run, prepared=prepared.faulted)
    (point,) = reference.checkpoints
    (candidate,) = candidates(case.label, point)
    receipt_path = path / "receipt"
    if existing:
        stored = _record(receipt_path / "manifest.json", ControlWitness)
        evidence = read_evidence(
            path / prepared.faulted.manifest.artifacts_dir / "runs" / stored.target.run_id,
            stored.target,
        )
        result = evaluate_candidate(
            case.label,
            admitted.proof,
            reference,
            point,
            candidate,
            evidence,
            prepared=prepared.faulted,
        )
    else:
        result = execute_candidate(
            case.label,
            admitted.proof,
            reference,
            point,
            candidate,
            path,
            fixtures,
            admitted=admitted,
        )
    row = build_record(point, select_label(point, (result,)))
    if row is None or row.target.action != Action.ACCEPT or result.outcome != "verified":
        raise ArtifactError("unusual observation did not replay to verified ACCEPT")
    witness = ControlWitness(
        case=case.pin.model_copy(update={"oracle": admitted.proof}),
        reference=reference.reference,
        target=result.replay,
        row=row,
    )
    if existing:
        verify_artifacts(receipt_path, {"manifest.json": record_line(witness)})
    else:
        publish_artifacts(receipt_path, {"manifest.json": record_line(witness)})
    return witness


def audit_boundaries(training: Iterable[SFTRecord], validation: Iterable[SFTRecord]) -> None:
    def keys(rows: Iterable[SFTRecord]) -> tuple[set[str], set[bytes]]:
        return (
            {row.record_id for row in rows},
            {canonical_json(normalized_request(row.input)) for row in rows},
        )

    left, right = keys(tuple(training)), keys(tuple(validation))
    _require(
        left[0].isdisjoint(right[0]) and left[1].isdisjoint(right[1]),
        "training overlaps validation",
    )


def controls(root: Path, fixtures: Path, *, publish: bool) -> Controls:
    checksums = {}
    validation_cases = []
    rows: dict[Split, dict[str, SFTRecord]] = {"train": {}, "validation": {}}
    for split in ("train", "validation"):
        cases = control_cases(fixtures, split)
        split_dir = canonical_root(root, split)
        if publish:
            split_dir.mkdir(parents=True, exist_ok=True)
        for case in cases:
            path = split_dir / case.pin.id
            if publish and not (path.exists() or path.is_symlink()):
                with TemporaryDirectory(prefix=".control-", dir=root) as scratch:
                    staged = Path(scratch) / "witness"
                    witness = _witness(case, staged, fixtures, existing=False)
                    staged.rename(path)
            else:
                _require(path.resolve() == path, "unsafe unusual-observation path")
                witness = _witness(case, path, fixtures, existing=True)
            checksums[f"{split}/{case.pin.id}"] = content_hash(record_line(witness))
            _require(witness.row.record_id not in rows[split], "duplicate study control")
            rows[split][witness.row.record_id] = witness.row
            if split == "validation":
                validation_cases.append(replace(case, pin=witness.case))
        _require(
            {path.name for path in split_dir.iterdir()} == {case.pin.id for case in cases},
            "unusual-observation roster differs",
        )
    audit_boundaries(rows["train"].values(), rows["validation"].values())
    return Controls(tuple(validation_cases), rows["train"], rows["validation"], checksums)


def core_variation_groups(fixtures: Path) -> dict[str, tuple[Family, str]]:
    """Index train-only recipe identities by exact public task, without opening lineage."""
    groups = tuple(group.smoke for group in CORE_GROUPS)
    metadata = {group.case.id: group.family for group in groups}
    tasks: dict[str, tuple[Family, str]] = {}
    # Include the smoke variants carried into core, excluding every sealed-split group.
    variants = (*_variants(fixtures, 0, groups, "smoke_variant"), *core_variants(fixtures))
    for item in variants:
        assert item.case.variant is not None
        family = metadata[item.case.id]
        assert family != "hard_negative"
        task = item.case.variant.case.task
        tag = (family, item.case.id)
        _require(tasks.setdefault(task, tag) == tag, "ambiguous core recipe task")
    return tasks


def tuning_rows(
    core: dict[str, SFTRecord], negatives: dict[str, SFTRecord], fixtures: Path
) -> tuple[dict[str, SFTRecord], tuple[str, ...]]:
    metadata = core_variation_groups(fixtures)
    groups: dict[str, list[str]] = defaultdict(list)
    for record_id, row in core.items():
        _require(row.input.task in metadata, "training task cannot be bound to a core variant")
        groups[row.input.task].append(record_id)
    removed: set[str] = set()
    for family in FAMILIES:
        options: dict[int, tuple[str, ...]] = {0: ()}
        for task, ids in sorted(groups.items()):
            if metadata[task][0] != family:
                continue
            for count, selection in sorted(options.items(), reverse=True):
                if count + len(ids) <= REPLACEMENTS:
                    options.setdefault(count + len(ids), (*selection, *ids))
        _require(REPLACEMENTS in options, f"no whole-variant replacement for {family}")
        removed.update(options[REPLACEMENTS])
    rest = {key: row for key, row in core.items() if key not in removed}
    _require(
        {metadata[row.input.task][1] for row in rest.values()}
        == {metadata[row.input.task][1] for row in core.values()}
        and {row.target.action for row in rest.values()}
        == {row.target.action for row in core.values()}
        and len(removed) == len(negatives) == REPLACEMENTS * len(FAMILIES)
        and core.keys().isdisjoint(negatives)
        and len(core) == CORE_COUNT,
        "tuning substitutions differ from the matched-size policy",
    )
    return rest | negatives, tuple(sorted(removed))
