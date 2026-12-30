"""Opt-in policy postprocessing for a duplicate envelope field in tool arguments."""

import json

from jsonschema import Draft202012Validator

from toolswap.contracts import Action, JsonObject
from toolswap.recovery.baseline_runtime import Generation
from toolswap.recovery.records import FaultPolicyInput
from toolswap.trust import ProposalError, parse_proposal


def normalize_arguments(raw: str, tool: str, schema: JsonObject) -> str:
    """Remove only a matching version copied into an otherwise valid repair call."""
    try:
        proposal = parse_proposal(raw.encode(), {tool})
    except ProposalError:
        return raw
    properties = schema.get("properties")
    if (
        proposal.action != Action.REPAIR_ARGUMENTS
        or proposal.tool != tool
        or proposal.arguments.get("schema_version") != proposal.schema_version
        or schema.get("additionalProperties") is not False
        or not isinstance(properties, dict)
        or "schema_version" in properties
        or "patternProperties" in schema
    ):
        return raw
    validator = Draft202012Validator(schema)
    errors = list(validator.iter_errors(proposal.arguments))
    if len(errors) != 1 or errors[0].path or errors[0].validator != "additionalProperties":
        return raw
    # Keep the required top-level version and every other model-supplied field.
    payload = json.loads(raw)
    del payload["arguments"]["schema_version"]
    if not validator.is_valid(payload["arguments"]):
        return raw
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def normalize_generation(generation: Generation, request: FaultPolicyInput) -> Generation:
    """Pass the result through the normal parser, guard and verifier in the runner."""
    tool = request.observation.call.tool.id
    if generation.finish != "stop" or tool not in {ref.id for ref in request.allowed_tools}:
        return generation
    schema = request.input_schemas.get(tool)
    if schema is None:
        return generation
    text = normalize_arguments(generation.text, tool, schema)
    return generation if text == generation.text else generation.model_copy(update={"text": text})
