"""Resolve scenario-approved fault targets before execution and consume them once."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import Field, model_validator

from toolswap.config import InputError
from toolswap.contracts import SCHEMA_VERSION, Count, JsonObject, Reference, VersionedRecord
from toolswap.determinism import seeded_random

type CallRole = Literal["initial", "verify", "retry", "repair_arguments", "switch_tool"]
type Boundary = Literal["before_dispatch", "after_result", "contract", "in_environment"]


class Target(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    step: Count
    role: CallRole = "initial"
    attempt: Annotated[int, Field(ge=1)] = 1
    boundary: Boundary

    @model_validator(mode="after")
    def check_initial_attempt(self) -> "Target":
        if self.role == "initial" and self.attempt != 1:
            raise ValueError("an initial call has only one attempt")
        return self

    @property
    def call(self) -> tuple[int, CallRole, int]:
        return self.step, self.role, self.attempt

    @property
    def label(self) -> str:
        return f"step.{self.step}.{self.role}.{self.attempt}.{self.boundary}"


class FaultSpec(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    transform: Reference
    target: Target | None = None
    choices: tuple[Target, ...] = ()
    parameters: JsonObject = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_selector(self) -> "FaultSpec":
        if (self.target is not None) == bool(self.choices):
            raise ValueError("specify one exact target or a list of eligible choices")
        return self


class FaultManifest(VersionedRecord):
    scenario: Reference
    faults: Annotated[tuple[FaultSpec, ...], Field(min_length=1, max_length=2)]
    ordered: bool = False

    @model_validator(mode="after")
    def check_ordered_targets(self) -> "FaultManifest":
        if (len(self.faults) == 2) != self.ordered:
            raise ValueError("exactly two faults require ordered: true")
        if self.ordered:
            first, second = (fault.target for fault in self.faults)
            if first is None or second is None or not follows(first, second):
                raise ValueError("ordered faults require two exact targets in execution order")
        return self


class ResolvedFault(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    transform: Reference
    target: Target
    parameters: JsonObject


def follows(first: Target, second: Target) -> bool:
    if first.step != second.step:
        return first.step < second.step
    if first.role == second.role:
        return first.attempt < second.attempt
    return first.role == "initial"


@dataclass(frozen=True)
class RuntimeErrorSpec:
    boundaries: frozenset[Boundary]
    code: str
    message: str


RUNTIME_ERRORS = {
    "timeout": RuntimeErrorSpec(
        frozenset({"before_dispatch", "after_result"}), "timeout", "Tool response timed out"
    ),
    "rate_limit": RuntimeErrorSpec(
        frozenset({"before_dispatch"}), "rate_limited", "Tool rate limit reached"
    ),
    "unavailable": RuntimeErrorSpec(
        frozenset({"before_dispatch"}), "service_unavailable", "Tool service is unavailable"
    ),
    "server_error": RuntimeErrorSpec(
        frozenset({"before_dispatch"}), "server_error", "Tool reported a server error"
    ),
}


@dataclass(frozen=True)
class ContractDrift:
    tool_id: str
    original_version: str
    active_version: str

    @property
    def original(self) -> Reference:
        return Reference(id=self.tool_id, version=self.original_version)

    @property
    def active(self) -> Reference:
        return Reference(id=self.tool_id, version=self.active_version)


CONTRACT_DRIFTS = {
    "rename_field": ContractDrift("cases.update", "1.0.0", "2.0.0"),
    "require_field": ContractDrift("cases.update", "1.0.0", "3.0.0"),
    "remove_field": ContractDrift("cases.update", "1.1.0", "4.0.0"),
    "change_type": ContractDrift("cases.update", "1.0.0", "5.0.0"),
    "deprecate_tool": ContractDrift("accounts.get", "1.1.0", "1.2.0"),
}
DEPRECATED_CODE = "tool_deprecated"
OBSERVATION_TRANSFORMS = frozenset({"malformed", "truncated", "stale", "conflicting"})
WRITE_NOT_RUN = "write_not_run"
PARTIAL_COMMIT = "partial_commit"
COMMITTED_TIMEOUT = "committed_timeout"
DUPLICATE_RESPONSE = "duplicate_response"
WRITE_TRANSFORMS = {WRITE_NOT_RUN, PARTIAL_COMMIT, COMMITTED_TIMEOUT, DUPLICATE_RESPONSE}


def transform_boundaries(transform: str) -> frozenset[Boundary]:
    if transform in RUNTIME_ERRORS:
        return RUNTIME_ERRORS[transform].boundaries
    if transform in CONTRACT_DRIFTS:
        return frozenset({"contract"})
    if transform in OBSERVATION_TRANSFORMS:
        return frozenset({"after_result"})
    if transform in {WRITE_NOT_RUN, PARTIAL_COMMIT}:
        return frozenset({"in_environment"})
    if transform in {COMMITTED_TIMEOUT, DUPLICATE_RESPONSE}:
        return frozenset({"after_result"})
    return frozenset()


def validate_parameters(transform: str, parameters: JsonObject) -> None:
    fields = (
        {"field", "value"}
        if transform in {"stale", "conflicting"}
        else ({"field"} if transform == "truncated" else set())
    )
    if fields != parameters.keys() or (
        "field" in fields and (not isinstance(parameters["field"], str) or not parameters["field"])
    ):
        raise InputError(f"invalid parameters for {transform}")


def resolve_faults(
    manifest: FaultManifest,
    scenario: Reference,
    targets: tuple[Target, ...],
    seed: int,
    *,
    validate_choice: Callable[[ResolvedFault], None] | None = None,
) -> tuple[ResolvedFault, ...]:
    if manifest.scenario != scenario:
        raise InputError("fault manifest does not match the scenario reference")
    eligible = {target.label for target in targets}
    resolved: list[ResolvedFault] = []
    for index, spec in enumerate(manifest.faults):
        boundaries = transform_boundaries(spec.transform.id)
        if not boundaries or spec.transform.version != SCHEMA_VERSION:
            raise InputError(
                f"unknown fault transform {spec.transform.id}@{spec.transform.version}"
            )
        validate_parameters(spec.transform.id, spec.parameters)
        candidates = (spec.target,) if spec.target is not None else spec.choices
        labels = {target.label for target in candidates}
        if len(labels) != len(candidates) or not labels <= eligible:
            raise InputError("fault targets must be eligible and unique")
        if any(target.boundary not in boundaries for target in candidates):
            raise InputError(f"incompatible boundary for {spec.transform.id}")
        if "contract" in boundaries and any(target.role != "initial" for target in candidates):
            raise InputError("contract drift targets the initial call")
        if spec.choices and validate_choice is not None:
            for candidate in candidates:
                validate_choice(
                    ResolvedFault(
                        transform=spec.transform, target=candidate, parameters=spec.parameters
                    )
                )
        choices = sorted(candidates, key=lambda target: (target.call, target.boundary))
        target = seeded_random(seed, f"{scenario.id}@{scenario.version}.fault.{index}").choice(
            choices
        )
        resolved.append(
            ResolvedFault(transform=spec.transform, target=target, parameters=spec.parameters)
        )
    return tuple(resolved)


@dataclass
class FaultSchedule:
    plan: tuple[ResolvedFault, ...]
    applied: int = field(default=0, init=False)
    attempts: Counter[tuple[int, CallRole]] = field(default_factory=Counter, init=False)

    def next_for(self, step: int, role: CallRole) -> ResolvedFault | None:
        self.attempts[step, role] += 1
        if self.applied < len(self.plan):
            fault = self.plan[self.applied]
            if fault.target.call == (step, role, self.attempts[step, role]):
                return fault
        return None

    def remaining(self) -> tuple[ResolvedFault, ...]:
        return self.plan[self.applied :]
