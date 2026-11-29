"""Contract-checked dispatch and separation of visible results from effect evidence."""

from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Literal

from jsonschema import Draft202012Validator

from toolswap.contracts import JsonObject, Reference
from toolswap.determinism import stable_id
from toolswap.recovery.faults import (
    COMMITTED_TIMEOUT,
    CONTRACT_DRIFTS,
    DEPRECATED_CODE,
    DUPLICATE_RESPONSE,
    OBSERVATION_TRANSFORMS,
    PARTIAL_COMMIT,
    RUNTIME_ERRORS,
    WRITE_NOT_RUN,
    ResolvedFault,
)
from toolswap.recovery.records import Observation, ToolCall
from toolswap.service_tools import ToolError, ToolRegistry, ToolResult, WriteFault
from toolswap.state import StateStore

type Timeout = Literal["before", "after"]
WRITE_FAULT_MODES: dict[str, WriteFault] = {WRITE_NOT_RUN: "not_run", PARTIAL_COMMIT: "partial"}


@dataclass(frozen=True)
class Dispatch:
    visible: Observation
    actual: ToolResult | None
    before: str
    after: str
    timeout: Timeout | None
    elapsed_ns: int
    applied_fault: bool = False
    fault_details: JsonObject = field(default_factory=dict)
    tainted_observation: bool = False


def _alter_observation(
    fault: ResolvedFault, original: JsonObject, schema: JsonObject
) -> tuple[JsonObject | None, JsonObject | None, JsonObject] | None:
    transform = fault.transform.id
    if transform == "malformed":
        return (
            None,
            {"code": "invalid_observation", "message": "Tool response could not be decoded"},
            {"raw_response": '{"result":'},
        )
    field_name = fault.parameters["field"]
    assert isinstance(field_name, str)
    if field_name not in original:
        return None
    modified = original.copy()
    if transform == "truncated":
        del modified[field_name]
        if not Draft202012Validator(schema).is_valid(modified):
            return (
                None,
                {"code": "invalid_observation", "message": "Tool response failed validation"},
                {"modified_result": modified},
            )
        return None
    modified[field_name] = fault.parameters["value"]
    if modified == original or not Draft202012Validator(schema).is_valid(modified):
        return None
    return modified, None, {"altered_field": field_name}


class Gateway:
    def __init__(self, store: StateStore, registry: ToolRegistry, run_id: str, seed: int):
        self.store = store
        self.registry = registry
        self.run_id = run_id
        self.seed = seed
        self.sequence = 0

    def execute(
        self,
        tool: Reference,
        arguments: JsonObject,
        *,
        request_key: str | None = None,
        timeout: Timeout | None = None,
        record_call: Callable[[str, ToolCall, str], None] | None = None,
        fault: ResolvedFault | None = None,
    ) -> Dispatch:
        contract = self.registry.contract(tool)
        call = ToolCall(
            call_id=stable_id("call", self.seed, self.run_id, self.sequence),
            tool=tool,
            arguments=arguments,
            request_key=request_key,
        )
        self.sequence += 1
        before = self.store.current_state().state_hash
        if record_call is not None:
            record_call("tool_attempt", call, before)
        actual = None
        observation = None
        error: JsonObject | None = None
        applied_fault = False
        tainted = False
        details: JsonObject = {}
        transform = fault.transform.id if fault is not None else ""
        injected = RUNTIME_ERRORS.get(transform)
        drift = CONTRACT_DRIFTS.get(transform)
        started = perf_counter_ns()
        try:
            self.registry.validate_call(tool, arguments, request_key=request_key)
        except ToolError as exc:
            error = {"code": exc.code, "message": str(exc)}
            timeout = None
            applied_fault = drift is not None and exc.code == "invalid_arguments"
        else:
            before_dispatch = fault is not None and fault.target.boundary == "before_dispatch"
            if transform == "deprecate_tool":
                applied_fault = True
                error = {"code": DEPRECATED_CODE, "message": "Tool operation is deprecated"}
            elif timeout != "before" and not before_dispatch:
                if record_call is not None:
                    record_call("tool_dispatch", call, before)
                mode = WRITE_FAULT_MODES.get(transform)
                if mode is None:
                    actual = self.registry.invoke(
                        self.store, tool, arguments, request_key=request_key
                    )
                else:
                    actual = self.registry.invoke(
                        self.store, tool, arguments, request_key=request_key, write_fault=mode
                    )
                    applied_fault = actual.effect is not None and actual.effect.status == mode
                observation, error = actual.observation, actual.error
            if timeout == "before" or (timeout == "after" and error is None):
                observation = None
                error = {"code": "timeout", "message": "Tool response timed out"}
            else:
                timeout = None
            if fault is not None and injected is not None and error is None:
                applied_fault = True
                observation = None
                error = {"code": injected.code, "message": injected.message}
                if injected.code == "timeout":
                    timeout = "before" if before_dispatch else "after"
            if (
                fault is not None
                and transform in OBSERVATION_TRANSFORMS
                and observation is not None
            ):
                altered = _alter_observation(fault, observation, contract.output_schema)
                if altered is not None:
                    observation, error, details = altered
                    applied_fault = tainted = True
            if (
                actual is not None
                and actual.effect is not None
                and actual.effect.status == "complete"
                and observation is not None
            ):
                if transform == COMMITTED_TIMEOUT:
                    applied_fault = True
                    timeout = "after"
                    observation = None
                    error = {"code": "timeout", "message": "Tool response timed out"}
                elif transform == DUPLICATE_RESPONSE:
                    applied_fault = True
                    details["response_copies"] = [observation, observation]
        elapsed_ns = perf_counter_ns() - started
        retryable = error is not None and any(
            error["code"] == failure.code and failure.retryable
            for failure in contract.failure_modes
        )
        if applied_fault and drift is not None:
            details["original_contract"] = self.registry.contract(drift.original).model_dump(
                mode="json"
            )
            details["active_contract"] = contract.model_dump(mode="json")
        return Dispatch(
            Observation(call=call, result=observation, error=error, retryable=retryable),
            actual,
            before,
            self.store.current_state().state_hash,
            timeout,
            elapsed_ns,
            applied_fault,
            details,
            tainted,
        )
