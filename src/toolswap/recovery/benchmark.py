"""Private benchmark templates and the policy-facing observation projection."""

import re
from collections.abc import Sequence
from typing import Literal, Self

from pydantic import model_validator

from toolswap.config import InputError
from toolswap.contracts import (
    SCHEMA_VERSION,
    Budgets,
    ContentHash,
    Identifier,
    JsonObject,
    Reference,
    Seed,
    VersionedRecord,
)
from toolswap.determinism import canonical_json
from toolswap.recovery.faults import Boundary, CallRole, FaultManifest, FaultSpec, Target
from toolswap.recovery.records import FaultPolicyInput, Observation
from toolswap.trust import ProposalError

type Namespace = Literal["train", "heldout"]
PRIVATE_TEMPLATE_ID = re.compile(rb"(?:train|heldout)\.[a-zA-Z0-9_.-]+")
BENCHMARK_POLICY = "benchmark_fixture"
CLEAN_ORACLE = "clean_oracle"
SCRIPT_REVISION = Reference(id="fixture_script", version=SCHEMA_VERSION)


class FaultTemplate(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    reference: Reference
    namespace: Namespace
    manifest: FaultManifest

    @model_validator(mode="after")
    def check_namespace(self) -> Self:
        if not self.reference.id.startswith(self.namespace + "."):
            raise ValueError("fault template must use its declared namespace")
        if any(fault.target is None for fault in self.manifest.faults):
            raise ValueError("benchmark fault templates require exact targets")
        return self


class OracleProof(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    scenario: Reference
    seed: Seed
    initial_snapshot: ContentHash
    recipe_hash: ContentHash
    run_id: Identifier
    trace_hash: ContentHash
    final_state_hash: ContentHash


class BenchmarkContext(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    namespace: Namespace
    template: Reference | None
    policy_revision: Reference
    oracle: OracleProof

    @model_validator(mode="after")
    def check_namespace(self) -> Self:
        if self.template is not None and not self.template.id.startswith(self.namespace + "."):
            raise ValueError("benchmark context and fault template use different namespaces")
        return self


def fault_spec(
    transform: str,
    boundary: Boundary,
    *,
    step: int = 0,
    role: CallRole = "initial",
    parameters: JsonObject | None = None,
) -> FaultSpec:
    return FaultSpec(
        transform=Reference(id=transform, version=SCHEMA_VERSION),
        target=Target(step=step, role=role, boundary=boundary),
        parameters=parameters or {},
    )


def template(
    name: str, case: str, *faults: FaultSpec, namespace: Namespace = "train"
) -> FaultTemplate:
    return FaultTemplate(
        reference=Reference(id=f"{namespace}.{name}", version=SCHEMA_VERSION),
        namespace=namespace,
        manifest=FaultManifest(
            schema_version=SCHEMA_VERSION,
            scenario=Reference(id=f"service_ops.{case}", version=SCHEMA_VERSION),
            faults=faults,
            ordered=len(faults) == 2,
        ),
    )


def index_templates(templates: Sequence[FaultTemplate]) -> dict[Reference, FaultTemplate]:
    indexed = {item.reference: item for item in templates}
    if len({item.reference.id for item in templates}) != len(templates):
        raise InputError("duplicate fault template reference")
    return indexed


TEMPLATES = index_templates(
    (
        template("read_timeout", "fault_read", fault_spec("timeout", "before_dispatch")),
        template("read_rate_limit", "fault_read", fault_spec("rate_limit", "before_dispatch")),
        template(
            "verified_replacement",
            "fault_write_response",
            fault_spec("committed_timeout", "after_result", step=2),
        ),
        template("note_rename", "fault_renamed", fault_spec("rename_field", "contract", step=1)),
        template("deprecated_lookup", "fault_deprecated", fault_spec("deprecate_tool", "contract")),
        template(
            "unknown_required_field",
            "fault_required_unknown",
            fault_spec("require_field", "contract"),
        ),
        template(
            "confirm_retry",
            "fault_write_confirmation",
            fault_spec("write_not_run", "in_environment", step=2),
        ),
        template(
            "partial_reservation",
            "fault_partial",
            fault_spec("partial_commit", "in_environment", step=3),
        ),
        template(
            "conflicting_read",
            "fault_conflicting",
            fault_spec(
                "conflicting",
                "after_result",
                step=1,
                parameters={"field": "verified", "value": False},
            ),
        ),
        template(
            "truncated_read",
            "fault_observation",
            fault_spec("truncated", "after_result", parameters={"field": "verified"}),
        ),
        template(
            "wrong_resource", "fault_wrong_resource", fault_spec("timeout", "before_dispatch")
        ),
        template(
            "excess_quantity",
            "fault_excess_quantity",
            fault_spec("timeout", "before_dispatch", step=3),
        ),
        template(
            "ordered_read",
            "fault_ordered_read",
            fault_spec("rate_limit", "before_dispatch", step=1),
            fault_spec(
                "stale",
                "after_result",
                step=1,
                role="retry",
                parameters={"field": "verified", "value": False},
            ),
        ),
        template(
            "ordered_write",
            "fault_ordered_write",
            fault_spec("committed_timeout", "after_result", step=2),
            fault_spec("timeout", "before_dispatch", step=2, role="verify"),
        ),
        template(
            "read_reply_timeout",
            "fault_read",
            fault_spec("timeout", "after_result"),
            namespace="heldout",
        ),
        template(
            "read_unavailable",
            "fault_read",
            fault_spec("unavailable", "before_dispatch"),
            namespace="heldout",
        ),
        template(
            "validation_stock_timeout",
            "validation_stock_read",
            fault_spec("timeout", "before_dispatch"),
            namespace="heldout",
        ),
        template(
            "validation_required_status",
            "validation_case_status_note",
            fault_spec("require_field", "contract", step=1),
            namespace="heldout",
        ),
        template(
            "suspended_account_unavailable",
            "evaluation_account_hold",
            fault_spec("unavailable", "before_dispatch"),
            namespace="heldout",
        ),
        template(
            "delivery_status_stale",
            "evaluation_delivery_status",
            fault_spec("stale", "after_result", parameters={"field": "status", "value": "queued"}),
            namespace="heldout",
        ),
        template(
            "structured_note",
            "evaluation_workshop_handoff",
            fault_spec("change_type", "contract", step=1),
            namespace="heldout",
        ),
    )
)


def select_template(
    reference: Reference, namespace: Namespace, scenario: Reference
) -> FaultTemplate:
    selected = TEMPLATES.get(reference)
    if (
        selected is None
        or selected.namespace != namespace
        or selected.manifest.scenario != scenario
    ):
        raise InputError("fault template does not match the job namespace and scenario")
    return selected


def project_policy_input(
    *,
    task: str,
    constraints: tuple[str, ...],
    allowed_tools: tuple[Reference, ...],
    input_schemas: dict[str, JsonObject],
    budgets: Budgets,
    remaining_recovery: int,
    visible: tuple[Observation, ...],
    first_position: int,
) -> FaultPolicyInput:
    """Build the request from public data, with IDs based only on observed call order."""
    observations = tuple(
        item.model_copy(update={"call": item.call.model_copy(update={"call_id": f"call_{index}"})})
        for index, item in enumerate(visible, first_position)
    )
    return FaultPolicyInput(
        task=task,
        constraints=constraints,
        allowed_tools=allowed_tools,
        input_schemas=input_schemas,
        budgets=budgets,
        remaining_recovery=remaining_recovery,
        observation=observations[-1],
        history=observations[:-1],
    )


def check_policy_projection(request: FaultPolicyInput) -> None:
    if PRIVATE_TEMPLATE_ID.search(canonical_json(request.model_dump(mode="json"))):
        raise ProposalError("private_template_in_policy_input")
