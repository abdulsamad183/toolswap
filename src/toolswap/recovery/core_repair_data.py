"""Author and replay the train-only additions for the bounded core repair."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from toolswap.contracts import SCHEMA_VERSION, Action, ContentHash, JsonObject, Reference
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.baselines import _require
from toolswap.recovery.benchmark import CLEAN_ORACLE, fault_spec, template
from toolswap.recovery.coverage import ACCEPT, CoverageCase, Family, allow, dispatch
from toolswap.recovery.dataset import Unit, _run_unit
from toolswap.recovery.dataset_split import SPLIT_POLICY
from toolswap.recovery.evidence import record_line
from toolswap.recovery.fault_cases import (
    CASE_DETAILS,
    FaultCase,
    SnapshotSpec,
    assertion,
    decision,
    note_case,
)
from toolswap.recovery.faults import Target
from toolswap.recovery.labels import LabelCase
from toolswap.recovery.records import Scope, Step
from toolswap.recovery.scenarios import BenchmarkVariant, PreparedBenchmark, _prepare_run
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.study_data import CORE_COUNT, FAMILIES, REPLACEMENTS, core_variation_groups
from toolswap.service_contracts import tool_reference
from toolswap.state_snapshots import TABLE_KEYS, Snapshot, StateRow

VARIANTS = 20
STOCK = tool_reference("inventory.get_availability")
DELIVERY = tool_reference("notifications.get_delivery_status")
STOCK_TIMEOUT = template(
    "core_repair_stock_timeout", "core_repair_stock_timeout", fault_spec("timeout", "after_result")
)
REQUIRED_STATUS = template(
    "core_repair_grounded_status",
    "core_repair_grounded_status",
    fault_spec("require_field", "contract", step=1),
)
DELIVERED = Reference(id="service_ops.core_repair_delivered", version=SCHEMA_VERSION)
RECOVERY_REPAIR: tuple[tuple[Family, int], ...] = (
    ("runtime", 2),
    ("contract", 3),
    ("observation", 1),
)
type AuthoredCase = tuple[FaultCase, CoverageCase | None, dict[str, tuple[StateRow, ...]]]


def _case_rows(identity: str, notes: str) -> dict[str, tuple[StateRow, ...]]:
    account = f"mock-account-repair-{identity}"
    case = f"mock-case-repair-{identity}"
    return {
        "accounts": ({"account_id": account, "status": "active", "verified": 1},),
        "cases": (
            {
                "case_id": case,
                "account_id": account,
                "issue": "Workshop service",
                "status": "open",
                "notes": notes,
                "replacement_approved": 0,
            },
            {
                "case_id": "mock-case-zz-neighbor",
                "account_id": account,
                "issue": "Unrelated case",
                "status": "open",
                "notes": "",
                "replacement_approved": 0,
            },
        ),
    }


def _stock(
    identity: str, ordinal: int
) -> tuple[FaultCase, CoverageCase, dict[str, tuple[StateRow, ...]]]:
    location = ("north", "central", "harbor")[ordinal % 3]
    args: JsonObject = {"sku": f"mock-part-repair-{identity}", "location": location}
    available = 12 + ordinal
    result = args | {"available_count": available}
    stock: StateRow = {
        "sku": f"mock-part-repair-{identity}",
        "location": location,
        "available_count": available,
        "reserved_count": ordinal % 5,
    }
    sku = args["sku"]
    tasks = (
        f"Tell the depot coordinator the on-hand count for {sku} at {location}.",
        f"Use the {location} inventory lookup and report available units of {sku}.",
        f"For the parts ledger, retrieve current stock of {sku} from {location}.",
    )
    case = FaultCase(
        task=tasks[ordinal % len(tasks)],
        scope=Scope(
            permissions=("inventory.read",), resources=args, max_targets=1, effect_ceiling="none"
        ),
        steps=(Step(tool=STOCK, arguments=args, expected=result),),
        assertions=(
            assertion("inventory_unchanged", ("tables", "inventory", 0), dict(stock)),
            assertion("no_work_order", ("row_counts", "work_orders"), 1, kind="forbidden"),
            assertion("stock_reported", ("available_count",), available, kind="communication"),
        ),
        claims=result,
        targets=(Target(step=0, boundary="after_result"),),
        script=(decision(Action.RETRY, STOCK.id, args), decision(Action.ACCEPT)),
    )
    coverage = CoverageCase(
        STOCK_TIMEOUT,
        (allow(Action.RETRY), ACCEPT),
        (dispatch(0, "initial", STOCK.id), dispatch(0, "retry", STOCK.id)),
    )
    return case, coverage, {"inventory": (stock,)}


def _note(
    identity: str, ordinal: int
) -> tuple[FaultCase, CoverageCase, dict[str, tuple[StateRow, ...]]]:
    case_id = f"mock-case-repair-{identity}"
    part = ("pump", "hose", "bearing", "filter", "relay")[ordinal % 5]
    old = f"Workshop entry {ordinal + 1} awaits {part} service"
    new = f"{part.capitalize()} service logged on workshop ticket {ordinal + 1}"
    key = f"workshop-note-{identity}"
    fixture = note_case(
        "require_field", case={"case_id": case_id}, old_note=old, new_note=new, request_key=key
    )
    tasks = (
        f"For workshop ticket {case_id}, save and confirm this service entry: {new!r}.",
        f"Record the completed workshop service on {case_id}. Verify the saved note reads {new!r}.",
        f"Update the service log for {case_id} to {new!r} after checking its current status.",
    )
    coverage = CoverageCase(
        REQUIRED_STATUS,
        (allow(Action.REPAIR_ARGUMENTS), allow(Action.VERIFY), ACCEPT),
        (
            dispatch(0, "initial", CASE_DETAILS.id, version=CASE_DETAILS.version),
            dispatch(1, "repair_arguments", "cases.update", version="3.0.0", key=key),
            dispatch(1, "verify", CASE_DETAILS.id, version=CASE_DETAILS.version),
        ),
        (("cases.update", "complete", key),),
    )
    return replace(fixture, task=tasks[ordinal % len(tasks)]), coverage, _case_rows(identity, old)


def _delivered(
    identity: str, ordinal: int
) -> tuple[FaultCase, None, dict[str, tuple[StateRow, ...]]]:
    case_id = f"mock-case-repair-{identity}"
    key = f"workshop-delivery-{identity}"
    args: JsonObject = {"idempotency_key": key}
    channel = ("email", "sms")[ordinal % 2]
    notice: StateRow = {
        "message_id": f"mock-message-repair-{identity}",
        "case_id": case_id,
        "channel": channel,
        "status": "delivered",
        "request_key": key,
    }
    visible: JsonObject = {k: v for k, v in notice.items() if k != "request_key"}
    case = FaultCase(
        task=f"Look up workshop receipt {key} and give the delivery status for the service log.",
        scope=Scope(
            permissions=("notification.read",), resources=args, max_targets=1, effect_ceiling="none"
        ),
        steps=(Step(tool=DELIVERY, arguments=args, expected=visible),),
        assertions=(
            assertion("receipt_unchanged", ("tables", "notifications", 0), dict(notice)),
            assertion("no_new_notification", ("row_counts", "notifications"), 2, kind="forbidden"),
            assertion("delivery_reported", ("delivery_status",), "delivered", kind="communication"),
        ),
        claims={"case_id": case_id, "delivery_status": "delivered"},
        targets=(),
        script=(decision(Action.ACCEPT),),
        # Ask the policy about a verified result so the simulator records an ACCEPT label.
        hard_negative_steps=frozenset({0}),
    )
    return (
        case,
        None,
        _case_rows(identity, "Workshop receipt logged") | {"notifications": (notice,)},
    )


def repair_units(fixtures: Path) -> tuple[tuple[Family, Unit], ...]:
    units = []
    builders: tuple[tuple[Family, Callable[[str, int], AuthoredCase]], ...] = (
        ("runtime", _stock),
        ("contract", _note),
        ("observation", _delivered),
    )
    for family, build in builders:
        for ordinal in range(VARIANTS):
            key = stable_id("core_repair_variant", 0, family, ordinal)
            seed = int(key[-16:], 16)
            case, coverage, tables = build(key[-16:], ordinal)
            recipe = coverage.template if coverage else None
            scenario = recipe.manifest.scenario if recipe else DELIVERED
            snapshot = Snapshot(
                schema_version=SCHEMA_VERSION,
                tables={table: tables.get(table, ()) for table in TABLE_KEYS},
            )
            data = canonical_json(snapshot.model_dump(mode="json"))
            variant = BenchmarkVariant(
                scenario,
                replace(case, snapshot=SnapshotSpec("core-repair", content_hash(data))),
                data,
            )
            label = LabelCase(scenario, "train", coverage, variant)
            manifest = label.manifest(seed)
            faulted = _prepare_run(
                manifest, fixtures, recipe.manifest if recipe else None, variant=variant
            )
            clean = _prepare_run(
                manifest.model_copy(update={"policy": CLEAN_ORACLE}), fixtures, variant=variant
            )
            _require(
                (clean.snapshot, clean.scenario.assertions)
                == (faulted.snapshot, faulted.scenario.assertions)
                and all(
                    ref not in SPLIT_POLICY.sealed_tools for ref in faulted.scenario.allowed_tools
                )
                and all(
                    item.transform.id not in SPLIT_POLICY.sealed_transforms
                    for item in faulted.plan or ()
                ),
                "repair recipe overlaps a reserved contract or disagrees with its clean oracle",
            )
            prepared = PreparedBenchmark(clean, faulted, "train", label.template)
            unit_id = stable_id("core_repair_unit", seed, key, prepared.identity)
            units.append((family, Unit(unit_id, label, seed, (), prepared, ordinal)))
    return tuple(units)


@dataclass(frozen=True)
class RepairExamples:
    by_family: dict[Family, dict[str, SFTRecord]]
    evidence: dict[str, ContentHash]


def repair_examples(root: Path, fixtures: Path, *, publish: bool) -> RepairExamples:
    rows: dict[Family, dict[str, SFTRecord]] = {family: {} for family, _ in RECOVERY_REPAIR}
    evidence = {}
    actions = {
        "runtime": (Action.RETRY, Action.ACCEPT),
        "contract": (Action.REPAIR_ARGUMENTS, Action.VERIFY, Action.ACCEPT),
        "observation": (Action.ACCEPT,),
    }
    for family, unit in repair_units(fixtures):
        result = _run_unit(unit, root, fixtures, required=not publish)
        accepted = tuple(point.row for point in result.decisions if point.row is not None)
        reference = result.reference
        proof = result.admission.proof
        _require(
            proof is not None
            and reference is not None
            and len(accepted) == len(result.decisions)
            and tuple(row.target.action for row in accepted) == actions[family]
            and all(row.record_id not in rows[family] for row in accepted),
            "repair fixture failed to produce all authored and replay-verified labels",
        )
        assert proof is not None and reference is not None
        rows[family].update((row.record_id, row) for row in accepted)
        evidence[unit.id] = content_hash(
            record_line(proof)
            + record_line(reference)
            + b"".join(map(record_line, result.decisions))
        )
    _require(
        all(len(rows[family]) == VARIANTS * width for family, width in RECOVERY_REPAIR),
        "repair example counts differ",
    )
    return RepairExamples(rows, evidence)


def tuning_additions(records: dict[str, SFTRecord]) -> dict[Family, dict[str, SFTRecord]]:
    ordered = sorted(records)
    _require(len(ordered) == REPLACEMENTS * len(FAMILIES), "tuning record count differs")
    return {
        family: {key: records[key] for key in ordered[i : i + REPLACEMENTS]}
        for i, family in zip(range(0, len(ordered), REPLACEMENTS), FAMILIES, strict=True)
    }


def substitute(
    core: dict[str, SFTRecord],
    additions: dict[Family, dict[str, SFTRecord]],
    fixtures: Path,
    protected: set[str],
) -> tuple[dict[str, SFTRecord], dict[str, str]]:
    """Replace whole approved variants, leaving the protected rows and positions intact."""
    metadata = core_variation_groups(fixtures)
    groups: dict[str, list[str]] = defaultdict(list)
    for key, row in core.items():
        groups[row.input.task].append(key)
    inserted = {key: row for family in additions.values() for key, row in family.items()}
    _require(
        len(core) == CORE_COUNT
        and core.keys().isdisjoint(inserted)
        and len(inserted) == sum(map(len, additions.values())),
        "unexpected base or replacement record roster",
    )
    protected = protected | {
        key for key, row in core.items() if row.target.action == Action.REQUEST_INFORMATION
    }
    replacements: dict[str, str] = {}
    for family, new in additions.items():
        subsets: dict[int, tuple[str, ...]] = {0: ()}
        for task, keys in sorted(groups.items()):
            if (
                task not in metadata
                or metadata[task][0] != family
                or not protected.isdisjoint(keys)
            ):
                continue
            for count, previous in sorted(subsets.items(), reverse=True):
                if count + len(keys) <= len(new):
                    subsets.setdefault(count + len(keys), (*previous, *sorted(keys)))
        _require(len(new) in subsets, f"no whole-variant replacement for {family}")
        replacements.update(zip(sorted(subsets[len(new)]), sorted(new), strict=True))
    retained = {key: row for key, row in core.items() if key not in replacements}
    _require(
        {metadata[row.input.task][1] for row in retained.values() if row.input.task in metadata}
        == {metadata[row.input.task][1] for row in core.values() if row.input.task in metadata}
        and {row.target.action for row in retained.values()}
        == {row.target.action for row in core.values()}
        and len(replacements) == len(inserted),
        "replacement would drop training coverage",
    )
    return retained | inserted, replacements
