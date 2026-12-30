"""For the study owner, reconcile the frozen public protocol with the private data release."""

import argparse
from collections import Counter
from pathlib import Path

from toolswap.config import parse_yaml_record
from toolswap.recovery.baselines import _read, _require
from toolswap.recovery.core_release import CoreReleaseManifest
from toolswap.recovery.dataset_audit import _published_rows
from toolswap.recovery.dataset_release import ReleaseLineage
from toolswap.recovery.heldout import SPLITS, protocol, roster
from toolswap.recovery.scenarios import _recipe_hash
from toolswap.recovery.sft import SFTRecord
from toolswap.recovery.size_study import SizeStudyConfig
from toolswap.replay import verify_artifacts


def audit(root: Path) -> None:
    trials = roster(development=False)
    verify_artifacts(root / "inputs", {"protocol.json": protocol(trials)})
    pin = parse_yaml_record(Path("examples/benchmark/size-study-v1.yaml"), SizeStudyConfig).core
    folder = Path(pin.run_dir).resolve()
    manifest = CoreReleaseManifest.model_validate_json(
        _read(folder / "dataset_manifest.json", pin.manifest_hash)
    )
    path = "private/lineage.jsonl"
    lineage = _published_rows(_read(folder / path, manifest.checksums[path]), ReleaseLineage, path)
    for split, name, count in [
        ("sealed_test", "evaluator/sealed-test.jsonl", 2),
        ("schema_shift", "evaluator/schema-shift.jsonl", 3),
    ]:
        _require(manifest.checksums[name] == SPLITS[split], "split digest differs")
        records = _published_rows(_read(folder / name, SPLITS[split]), SFTRecord, name)
        units = {t.case.pin.id: t for t in trials if t.split == split}
        witnesses: Counter[str] = Counter()
        for key in records:
            row = lineage[key]
            _require(row.cohort == split and len(row.evidence) == 1, "ambiguous record source")
            evidence = row.evidence[0]
            trial = units[evidence.unit_id]
            _require(
                evidence.seed == trial.case.pin.seed
                and evidence.template == trial.case.label.template
                and evidence.scenario == trial.case.label.scenario
                and evidence.oracle.recipe_hash == _recipe_hash(trial.case.prepared.clean),
                "release recipe differs",
            )
            witnesses[evidence.unit_id] += 1
        _require(witnesses == dict.fromkeys(units, count), "unexpected number of decision records")
        print(f"{split} verified {len(records)} decision records across {len(units)} episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/heldout-v1"))
    audit(parser.parse_args().run_dir.resolve())
