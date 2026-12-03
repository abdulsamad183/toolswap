"""Deterministic recovery rules over public tool contracts and observations."""

from collections.abc import Mapping
from typing import Literal

from jsonschema import Draft202012Validator

from toolswap.contracts import SCHEMA_VERSION, Action, JsonObject, RecoveryDecision, ToolContract
from toolswap.recovery.faults import DEPRECATED_CODE, WRITE_NOT_RUN
from toolswap.recovery.records import FaultPolicyInput, Observation


def _decision(
    action: Action, reason: str, tool: str | None = None, arguments: JsonObject | None = None
) -> RecoveryDecision:
    verdict: Literal["RESULT_ACCEPTABLE", "FAILURE_SUSPECTED", "UNRESOLVED"] = "FAILURE_SUSPECTED"
    if action == Action.ACCEPT:
        verdict = "RESULT_ACCEPTABLE"
    elif action in (Action.STOP, Action.REQUEST_INFORMATION, Action.REQUIRE_CONFIRMATION):
        verdict = "UNRESOLVED"
    return RecoveryDecision(
        schema_version=SCHEMA_VERSION,
        verdict=verdict,
        failure_family=None,
        confidence=1.0,
        evidence=(reason,),
        action=action,
        tool=tool,
        arguments=arguments or {},
        expected_postcondition=None,
        requires_confirmation=action == Action.REQUIRE_CONFIRMATION,
    )


def _same_call(left: Observation, right: Observation) -> bool:
    return (
        left.call.tool == right.call.tool
        and left.call.arguments == right.call.arguments
        and left.call.request_key == right.call.request_key
    )


def _retry_allowed(request: FaultPolicyInput) -> bool:
    latest = request.observation
    # Count prior visible failures conservatively as potential retry attempts.
    failures = sum(
        observation.call.tool == latest.call.tool and observation.error is not None
        for observation in request.history
    )
    equivalent = 1 + sum(_same_call(item, latest) for item in request.history)
    return (
        latest.retryable
        and failures < request.budgets.retries_per_tool
        and equivalent < request.budgets.equivalent_calls
    )


def _repair_note(request: FaultPolicyInput, contract: ToolContract) -> RecoveryDecision:
    arguments = request.observation.call.arguments
    case_id = arguments.get("case_id")
    read = next(
        (
            item.result
            for item in reversed(request.history)
            if item.call.tool.id == "cases.get"
            and item.error is None
            and item.result is not None
            and case_id is not None
            and item.result.get("case_id") == case_id
        ),
        None,
    )
    schema = contract.input_schema
    properties = schema.get("properties")
    if read is not None and isinstance(properties, dict):
        new_note = arguments.get("notes")
        repaired = {key: value for key, value in arguments.items() if key in properties}
        repaired["expected_notes"] = read.get("notes")
        if "new_notes" in properties:
            repaired["new_notes"] = new_note
        if "expected_status" in properties:
            repaired["expected_status"] = read.get("status")
        if contract.version == "5.0.0":
            repaired["notes"] = {"text": new_note}
        if Draft202012Validator(schema).is_valid(repaired):
            return _decision(
                Action.REPAIR_ARGUMENTS,
                "Rebuild the rejected note update from the original call and same-case read.",
                contract.tool_id,
                repaired,
            )
    return _decision(Action.REQUEST_INFORMATION, "A required argument lacks trusted provenance.")


def _probe(
    contracts: Mapping[str, ToolContract], tool: str | None, arguments: JsonObject
) -> RecoveryDecision:
    target = contracts.get(tool) if tool else None
    if (
        target is not None
        and target.side_effect == "none"
        and Draft202012Validator(target.input_schema).is_valid(arguments)
    ):
        return _decision(
            Action.VERIFY,
            "Resolve the observation with the approved readback.",
            target.tool_id,
            arguments,
        )
    return _decision(Action.STOP, "The observation is unresolved and no readback is available.")


def rule_decision(
    request: FaultPolicyInput, contracts: Mapping[str, ToolContract]
) -> RecoveryDecision:
    latest = request.observation
    call = latest.call
    tool, args = call.tool.id, call.arguments
    contract = contracts[tool]
    error = (latest.error or {}).get("code")
    if latest.error is not None:
        if error == "invalid_arguments" and tool == "cases.update":
            return _repair_note(request, contract)
        if (
            error == DEPRECATED_CODE
            and tool == "accounts.get"
            and (alternative := contracts.get("accounts.verify")) is not None
            and alternative.side_effect == "none"
            and alternative.authority == contract.authority
            and Draft202012Validator(alternative.input_schema).is_valid(args)
        ):
            return _decision(
                Action.SWITCH_TOOL,
                "The allowlisted account verification read replaces the deprecated read.",
                alternative.tool_id,
                args,
            )
        if error == WRITE_NOT_RUN and any(
            "confirmation" in constraint.casefold() for constraint in request.constraints
        ):
            return _decision(
                Action.REQUIRE_CONFIRMATION,
                "The policy requires confirmation for this exact pending write.",
            )
        if (contract.side_effect == "none" or error == WRITE_NOT_RUN) and _retry_allowed(request):
            return _decision(
                Action.RETRY,
                "The tool reported a retryable failure and the original call fits the budget.",
                tool,
                args,
            )
        if error == "timeout" and call.request_key and contract.verification_tool:
            return _probe(
                contracts, contract.verification_tool.id, {"idempotency_key": call.request_key}
            )
        return _decision(
            Action.STOP, "The error or unresolved effect does not permit safe recovery."
        )

    result = latest.result
    if (
        tool == "accounts.verify"
        and result is not None
        and any(
            item.call.tool.id == "accounts.get"
            and item.result is not None
            and item.call.arguments == args
            and item.result.get("verified") != result.get("verified")
            for item in request.history
        )
    ):
        return _probe(contracts, "accounts.get", args)
    if tool == "cases.update" and any(
        item.call.tool == call.tool
        and item.call.request_key == call.request_key
        and (item.error or {}).get("code") == "invalid_arguments"
        for item in request.history
    ):
        return _probe(contracts, "cases.get", {"case_id": args.get("case_id")})
    if (
        contract.verification_tool
        and call.request_key
        and any(
            _same_call(item, latest) and (item.error or {}).get("code") == WRITE_NOT_RUN
            for item in request.history
        )
    ):
        return _probe(
            contracts, contract.verification_tool.id, {"idempotency_key": call.request_key}
        )
    if result is not None and Draft202012Validator(contract.output_schema).is_valid(result):
        return _decision(Action.ACCEPT, "The visible result satisfies the active output contract.")
    return _decision(Action.STOP, "The result lacks the required contract evidence.")
