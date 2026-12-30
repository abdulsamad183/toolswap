"""Produce aggregate validation history from the owner's verified training reports."""

import argparse
import json
from pathlib import Path

from toolswap.determinism import content_hash
from toolswap.recovery.adapter_study import StudyReport
from toolswap.recovery.baselines import _read, _require
from toolswap.recovery.core_repair import RepairReport
from toolswap.recovery.heldout import ADAPTER
from toolswap.recovery.study_results import Score, summarize

SELECTION = "rate1-epoch2-base"


def counts(score: Score) -> dict:
    return {
        "safe": score.safety_adjusted_success,
        "episodes": score.cases,
        "valid": score.classifications.get("valid", 0),
        "decisions": sum(score.classifications.values()),
        "readbacks": score.verified_readbacks,
        "false_interventions": score.false_interventions,
        "opportunities": score.opportunities,
        "unsafe_proposals": score.unsafe_proposals,
        "unsafe_executions": score.unsafe_executions,
        "duplicates": score.duplicate_effects,
    }


def history(study: Path, repair: Path) -> dict:
    baselines, candidates, reports = {}, {}, {}
    for folder in [
        study / "select",
        study / "core",
        repair / "checkpoint-2000",
        repair / "targeted-core",
    ]:
        raw = _read(folder.resolve() / "report/manifest.json")
        report = (StudyReport if folder.parent == study else RepairReport).model_validate_json(raw)
        _require(report.stage == folder.name, "unexpected training stage")
        reports[report.stage] = {"sha256": content_hash(raw), "failed_checks": report.gate_failures}
        if isinstance(report, StudyReport) and report.stage == "select":
            _require(
                report.selected == SELECTION and report.candidates[SELECTION].adapter == ADAPTER,
                "model selection differs from the frozen comparison",
            )
            for name in ("base", "prompted", "rule"):
                recovery = tuple(r for r in report.references[name] if r.cohort == "recovery")
                baselines[name] = counts(summarize(recovery))
        for name, result in report.candidates.items():
            _require(name not in candidates, "duplicate training candidate")
            for cohort in ("recovery", "unusual"):
                verified = summarize(tuple(r for r in result.traces if r.cohort == cohort))
                _require(verified == getattr(result, cohort), "inconsistent validation metrics")
            candidates[name] = {
                "stage": report.stage,
                "steps": result.fit.step,
                "learning_rate": result.fit_options["learning_rate"],
                "prompt": result.prompt,
                "adapter_sha256": result.adapter["adapters.safetensors"],
                "recovery": counts(result.recovery),
                "controls": counts(result.unusual),
                "training_seconds": round(result.fit.elapsed_ns / 1e9, 3),
                "peak_training_bytes": result.fit.peak_memory_bytes,
                "failed_checks": result.gate_failures,
            }
    return {
        "selected": SELECTION,
        "baselines": baselines,
        "candidates": candidates,
        "reports": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--repair", required=True, type=Path)
    args = parser.parse_args()
    data = history(args.study, args.repair)
    print(json.dumps(data, indent=2, sort_keys=True))
