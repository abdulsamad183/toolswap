"""Structured SFT rows built from a verified, policy-visible checkpoint."""

from typing import Literal, Self

from pydantic import model_validator

from toolswap.contracts import SCHEMA_VERSION, Identifier, RecoveryDecision, VersionedRecord
from toolswap.determinism import canonical_json, stable_id
from toolswap.recovery.benchmark import PRIVATE_TEMPLATE_ID, check_policy_projection
from toolswap.recovery.labels import Checkpoint, Label, arguments_are_visible, grounded_decision
from toolswap.recovery.records import FaultPolicyInput
from toolswap.replay import ArtifactError
from toolswap.trust import ProposalError


def _record_id(request: FaultPolicyInput, target: RecoveryDecision) -> str:
    return stable_id(
        "sft", 0, SCHEMA_VERSION, request.model_dump(mode="json"), target.model_dump(mode="json")
    )


class SFTRecord(VersionedRecord):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    record_id: Identifier
    input: FaultPolicyInput
    target: RecoveryDecision

    @model_validator(mode="after")
    def validate_record(self) -> Self:
        try:
            check_policy_projection(self.input)
        except ProposalError as exc:
            raise ValueError(str(exc)) from exc
        if PRIVATE_TEMPLATE_ID.search(canonical_json(self.target.model_dump(mode="json"))):
            raise ValueError("private_template_in_target")
        if (
            self.record_id != _record_id(self.input, self.target)
            or self.target != grounded_decision(self.target, self.input)
            or not arguments_are_visible(self.target, self.input)
            or self.target.tool not in {None, *(tool.id for tool in self.input.allowed_tools)}
        ):
            raise ValueError("SFT row differs from its public input or verified target")
        return self


def build_record(point: Checkpoint, label: Label) -> SFTRecord | None:
    if (
        label.input_event != point.event.event_id
        or label.ordinal != point.ordinal
        or label.step != point.step
        or label.request_hash != point.request_hash
        or canonical_json(point.event.payload) != point.request_bytes
    ):
        raise ArtifactError("label does not bind the exact recorded policy input")
    if label.selected is None:
        return None
    if label.selected not in label.accepted or not any(
        candidate.outcome == "verified" and candidate.decision == label.selected
        for candidate in label.results
    ):
        raise ArtifactError("SFT target lacks verified replay evidence")
    return SFTRecord(
        record_id=_record_id(point.request, label.selected),
        input=point.request,
        target=label.selected,
    )
