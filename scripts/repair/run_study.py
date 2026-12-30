"""Post-hoc policy experiment. Run from the ToolSwap root with original studies intact."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import compare_repair as prior
from normalize_repair import normalize_generation

from toolswap.determinism import content_hash
from toolswap.recovery import heldout as study
from toolswap.recovery.baseline_runtime import (
    AdapterPin,
    Generation,
    LocalInference,
    runtime_versions,
)
from toolswap.recovery.baselines import _check_episode, _execute_episode, _read, _require
from toolswap.recovery.dataset import _locked
from toolswap.recovery.evidence import record_line
from toolswap.recovery.labels import read_evidence
from toolswap.replay import publish_artifacts, verify_artifacts

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "repair-followup-v1/results"
RAW_PIN = "sha256:b77c131e22d21db805306daa89519a36e146a54922e65ba2f98d0bcee5292ebe"
OUT = ROOT / "results"


class NormalizedPolicy(LocalInference):
    def generate(self, request, arm):
        raw = super().generate(request, arm)
        self.raw.append(raw)
        return normalize_generation(raw, request)


def protocol(plan):
    cfg = json.loads(plan)
    cfg["comparison"].update(
        design="Post-hoc duplicate version normalization on the same published cases",
        raw_reference_sums=RAW_PIN,
        raw_reference_protocol=content_hash(plan),
        raw_model="targeted-core",
        change="Only remove schema-forbidden duplicate version on an otherwise valid repair",
        code={
            name: content_hash(_read(ROOT / name))
            for name in ("run_study.py", "compare_repair.py", "normalize_repair.py")
        },
    )
    return prior.pretty(cfg)


def references(trials, ref, plan):
    _require(content_hash(_read(PREVIOUS / "SHA256SUMS")) == RAW_PIN, "raw reference changed")
    orig = study.replay(trials, ref, _read(prior.PARENT / "episodes.jsonl"))
    verify_artifacts(prior.PARENT, study.export(trials, ref, orig))
    raw = prior.replay(trials, plan, _read(PREVIOUS / "episodes.jsonl"))
    verify_artifacts(PREVIOUS, prior.export(trials, orig, raw, plan))
    print("Verified 48 published and 12 raw repair episodes", flush=True)
    return orig, raw


def measure(trials, plan, adapter):
    revision = study.revision(plan, "lora")
    model = None
    for t in trials:
        dst = ROOT / "episodes" / t.name
        if dst.exists() or adapter is None:
            _check_episode(dst, t.case, "base", revision)
            continue
        if model is None:
            base = study.TOKENIZER_DIRECTORY.resolve()
            prep = json.loads(_read(base / "preparation.json"))
            _require(
                prep["repository"] == "Qwen/Qwen3-4B"
                and prep["model_revision"] == prep["tokenizer_revision"] == study.TOKENIZER_REVISION
                and prep["quantization"] == study.QUANTIZATION,
                "base preparation changed",
            )
            model = NormalizedPolicy(
                base, study.model_pins(), AdapterPin(adapter.resolve(), prior.REPAIR)
            )
        print(t.name, flush=True)
        model.raw = []
        _execute_episode(dst, t.case, "base", revision, model, runtime_versions())
        publish_artifacts(
            ROOT / "raw" / t.name,
            {"generations.jsonl": b"".join(record_line(g) for g in model.raw)},
        )
    for base in (ROOT / "episodes", ROOT / "raw"):
        _require(
            {p.name for p in base.iterdir()} == {t.name for t in trials}, "case inventory changed"
        )
    return [
        (
            _read(ROOT / "episodes" / t.name / "episode.json"),
            _read(ROOT / "raw" / t.name / "generations.jsonl"),
        )
        for t in trials
    ]


def validate(trials, plan, data):
    grid, changed, raw_rows = {}, {}, []
    with TemporaryDirectory() as d:
        for (episode, raw), t in zip(data, trials, strict=True):
            folder = Path(d).resolve() / t.name
            checked = study.replay_one(folder, t, "lora", plan, episode)
            run = checked.record.replay
            events = read_evidence(
                folder / t.case.prepared.faulted.manifest.artifacts_dir / "runs" / run.run_id, run
            )
            changed[t.name] = []
            for i, (line, point, sample) in enumerate(
                zip(
                    raw.splitlines(keepends=True),
                    events.checkpoints,
                    checked.record.decisions,
                    strict=True,
                )
            ):
                gen = Generation.model_validate_json(line)
                _require(record_line(gen) == line, "noncanonical generation")
                result = normalize_generation(gen, point.request)
                _require(result == sample.generation, "normalized generation differs")
                if result != gen:
                    changed[t.name].append(i)
            grid["lora", t.name] = checked
            raw_rows.append(
                {"case": t.name, "generations": [json.loads(x) for x in raw.splitlines()]}
            )
    return grid, changed, raw_rows


def package(trials, plan, data, orig, raw):
    grid, changed, raw_rows = validate(trials, plan, data)
    files = prior.export(trials, orig, grid, plan)
    report = json.loads(files["summary.json"])
    report["better_than_original"] = report.pop("better")
    deltas = []
    for group in ("read", "write"):
        block = report[group]
        block["normalized"] = block.pop("repair")
        block["normalized_vs_original"] = block.pop("repair_vs_original")
        block["raw_repair"] = json.loads(_read(PREVIOUS / "summary.json"))[group]["repair"]
        keys = [("lora", t.name) for t in trials if t.group == group]
        diffs = [
            int(grid[k].metrics.safety_adjusted_success)
            - int(raw[k].metrics.safety_adjusted_success)
            for k in keys
        ]
        block["normalized_vs_raw"] = study.paired(diffs)
        deltas.append(sum(diffs))
    report["better_than_raw"] = (
        min(deltas) >= 0
        and max(deltas) > 0
        and all(report[g]["normalized"][k] == 0 for g in ("read", "write") for k in prior.GATES)
    )
    report["changed_decisions"] = sum(map(len, changed.values()))
    rows = [json.loads(line) for line in files["cases.jsonl"].splitlines()]
    for row in rows:
        row["policy"] = "targeted-core-normalized"
        row["raw_safe"] = raw["lora", row["case"]].metrics.safety_adjusted_success
        row["normalized_indices"] = changed[row["case"]]
    for name, lines in [("cases", rows), ("raw", raw_rows)]:
        files[name + ".jsonl"] = b"".join(
            (json.dumps(x, sort_keys=True) + "\n").encode() for x in lines
        )
    files["summary.json"] = prior.pretty(report)
    del files["SHA256SUMS"]
    files["SHA256SUMS"] = "".join(
        f"{content_hash(v)[7:]}  {k}\n" for k, v in sorted(files.items())
    ).encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "run", "verify", "replay"])
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    trials = study.roster(False)
    ref, old = prior.inputs(trials)
    plan = protocol(old)
    inputs = {"protocol.json": plan}
    if args.command == "freeze":
        publish_artifacts(ROOT / "inputs", inputs)
        print(content_hash(plan))
        return
    verify_artifacts(ROOT / "inputs", inputs)
    orig, raw = references(trials, ref, old)
    with _locked(ROOT / "study.lock"):
        if args.command == "replay":
            records = [json.loads(line) for line in _read(OUT / "raw.jsonl").splitlines()]
            episodes = _read(OUT / "episodes.jsonl").splitlines(keepends=True)
            data = []
            for t, row, line in zip(trials, records, episodes, strict=True):
                _require(t.name == row["case"], "raw record out of order")
                data.append(
                    (
                        line,
                        b"".join(
                            record_line(Generation.model_validate(g)) for g in row["generations"]
                        ),
                    )
                )
        else:
            adapter = args.adapter if args.command == "run" and not OUT.exists() else None
            data = measure(trials, plan, adapter)
        files = package(trials, plan, data, orig, raw)
        if args.command == "run":
            publish_artifacts(OUT, files)
        verify_artifacts(OUT, files)
        print("Verified normalized episodes", len(data))


if __name__ == "__main__":
    main()
