"""Paired recovery study. Replay the recorded decisions without MLX or private training data."""

import argparse
import json
from collections import Counter, deque
from contextlib import nullcontext
from dataclasses import dataclass
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

from toolswap.config import parse_yaml_record
from toolswap.contracts import SCHEMA_VERSION, JsonObject, Reference
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.baseline_runtime import (
    AdapterPin,
    LocalInference,
    controller_output,
    prompt_hashes,
    runtime_versions,
)
from toolswap.recovery.baselines import (
    DECODING,
    Arm,
    BaselineCase,
    CheckedEpisode,
    Episode,
    _case,
    _check_episode,
    _execute_episode,
    _read,
    _require,
)
from toolswap.recovery.dataset import DatasetConfig, _locked, _prepare_unit
from toolswap.recovery.dataset_release import code_revision
from toolswap.recovery.evidence import record_line
from toolswap.recovery.records import FaultPolicyInput, PolicyInput, Refusal
from toolswap.recovery.release_cases import EVAL_CATALOG, Cohort, evaluation_variants
from toolswap.recovery.size_study import SizeStudyConfig
from toolswap.recovery.smoke_gate import TOKENIZER_DIRECTORY, TOKENIZER_FILES, TOKENIZER_REVISION
from toolswap.recovery.smoke_sft import _verified_repair
from toolswap.replay import ArtifactError, publish_artifacts, verify_artifacts
from toolswap.scenario import FIXTURES

# The adapter uses the original system prompt. Its weights and policy revision
# distinguish it from the base arm even when both emit identical text.
POLICIES: dict[str, Arm] = {"rule": "rule", "base": "base", "prompted": "prompted", "lora": "base"}
ADAPTER = {
    "adapter_config.json": (
        "sha256:23dff64d6a487feaf757d7a0acc1e8192b79bdbe2ba746f38ef658d8f6c77f97"
    ),
    "adapters.safetensors": (
        "sha256:2652351e335d456742bbbd4d8fcd3faf03110b41053b5f038d8b2c3b5afa9f94"
    ),
}
QUANTIZATION = {"bits": 4, "group_size": 64, "mode": "affine"}
SPLITS = {
    "sealed_test": "sha256:493ecfe3e19ce370dd38bf70b086607a497f77309f4d3f2c6158e6947eb86b8c",
    "schema_shift": "sha256:234f37e593946eba991f22416e423d1d62d8f216704588b3ffa43ca76158eb1f",
}


@dataclass(frozen=True)
class Trial:
    name: str
    split: Cohort
    case: BaselineCase

    @property
    def group(self) -> str:
        return (
            "write"
            if self.case.label.id
            in ("heldout.structured_note", "heldout.validation_required_status")
            else "read"
        )


def roster(development: bool) -> list[Trial]:
    """Reconstruct the pinned variants from public recipes, never from target actions."""
    config = DatasetConfig(catalog=EVAL_CATALOG, namespace="heldout")
    splits: tuple[Cohort, ...] = ("validation",) if development else ("sealed_test", "schema_shift")
    trials = []
    for split in splits:
        for label, ordinal, seed in evaluation_variants(0, cohort=split):
            if development and ordinal != 0:
                continue
            unit = _prepare_unit(config, label, seed, (), FIXTURES, variant_ordinal=ordinal)
            # Legacy BaselineCase has just two execution slots (smoke and validation).
            # Its slot is never exported or used for split selection. Trial owns membership.
            case = _case("validation", unit.id, label, unit.prepared, None)
            trials.append(Trial(f"{label.id.split('.')[-1]}-{ordinal + 1}", split, case))
    expected = {"read": 1, "write": 1} if development else {"read": 8, "write": 4}
    _require(Counter(t.group for t in trials) == expected, "unexpected recovery cohorts")
    _require(
        len({t.case.pin.id for t in trials}) == len(trials) == len({t.name for t in trials}),
        "duplicate case",
    )
    return trials


def model_pins() -> dict[str, str]:
    study = parse_yaml_record(Path("examples/benchmark/size-study-v1.yaml"), SizeStudyConfig)
    return {
        name: digest for name, digest in study.model_files.items() if name != "preparation.json"
    }


def protocol(trials: list[Trial]) -> bytes:
    config = {
        "schema_version": SCHEMA_VERSION,
        "source": code_revision(),
        "lock": content_hash(Path("uv.lock").read_bytes()),
        "model": "Qwen/Qwen3-4B",
        "revision": TOKENIZER_REVISION,
        "quantization": QUANTIZATION,
        "weights": model_pins(),
        "tokenizer": TOKENIZER_FILES,
        "adapter": ADAPTER,
        "selection": "rate1-epoch2-base",
        "prompts": prompt_hashes(),
        "decoding": DECODING,
        "policies": POLICIES,
        "root_seed": 0,
        "split_hashes": {} if trials[0].split == "validation" else SPLITS,
        "cases": [
            dict(
                name=t.name,
                group=t.group,
                split=t.split,
                unit=t.case.pin.id,
                seed=t.case.pin.seed,
                recipe=t.case.prepared.identity,
            )
            for t in trials
        ],
    }
    return (json.dumps(config, indent=2, sort_keys=True) + "\n").encode()


def revision(plan: bytes, policy: str) -> Reference:
    return Reference(
        id=stable_id("heldout_" + policy, 0, content_hash(plan)), version=SCHEMA_VERSION
    )


def load_policy(policy: str, adapter: Path) -> LocalInference:
    model = TOKENIZER_DIRECTORY.resolve()
    # Conversion time and peak memory in preparation.json are machine dependent.
    prep = json.loads(_read(model / "preparation.json"))
    _require(
        prep.get("repository") == "Qwen/Qwen3-4B"
        and prep.get("model_revision") == prep.get("tokenizer_revision") == TOKENIZER_REVISION
        and prep.get("quantization") == QUANTIZATION,
        "unexpected base model preparation",
    )
    pin = AdapterPin(adapter.resolve(), ADAPTER) if policy == "lora" else None
    return LocalInference(model, model_pins(), pin)


type Grid = dict[tuple[str, str], CheckedEpisode]


def measure(root: Path, trials: list[Trial], plan: bytes, adapter: Path | None) -> Grid:
    """Resume only from checked episode directories. None means offline verification."""
    grid: Grid = {}
    episodes = root / "episodes"
    for policy, arm in POLICIES.items():
        rev = revision(plan, policy)
        inference = None
        versions: dict[str, str] = {}
        for t in trials:
            folder = episodes / policy / t.name
            if folder.exists() or adapter is None:
                checked = _check_episode(folder, t.case, arm, rev)
            else:
                if arm != "rule" and inference is None:
                    inference = load_policy(policy, adapter)
                    versions = runtime_versions()
                print(f"{policy}  {t.name}", flush=True)
                checked = _execute_episode(folder, t.case, arm, rev, inference, versions)
            grid[policy, t.name] = checked
        _require(
            {p.name for p in (episodes / policy).iterdir()} == {t.name for t in trials},
            "unexpected episode inventory",
        )
    _require({p.name for p in episodes.iterdir()} == POLICIES.keys(), "unexpected policy inventory")
    return grid


def replay_one(folder: Path, t: Trial, policy: str, plan: bytes, data: bytes) -> CheckedEpisode:
    """Reconstruct both clean and faulted traces, then run the normal evidence verifier."""
    episode = Episode.model_validate_json(data)
    pending = deque(episode.decisions)

    def recorded(request: PolicyInput) -> bytes | Refusal:
        _require(bool(pending) and isinstance(request, FaultPolicyInput), "missing policy decision")
        sample = pending.popleft()
        _require(
            sample.request_hash == content_hash(canonical_json(request.model_dump(mode="json"))),
            "replay observation differs",
        )
        return controller_output(sample.generation, sample.classification)

    rev = revision(plan, policy)
    run = t.case.prepared.admit(folder).run(policy=recorded, policy_revision=rev)
    _require(not pending and run.trace_hash == episode.replay.trace_hash, "trace replay differs")
    (folder / "episode.json").write_bytes(data)
    (folder / "episode.sha256").write_bytes(content_hash(data).encode() + b"\n")
    return _check_episode(folder, t.case, POLICIES[policy], rev)


def replay(trials: list[Trial], plan: bytes, data: bytes, save: Path | None = None) -> Grid:
    lines = data.splitlines(keepends=True)
    keys = [(policy, t) for policy in POLICIES for t in trials]
    _require(len(lines) == len(keys), "incomplete or duplicate episode roster")
    if save is not None:
        save.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() if save is None else nullcontext(str(save)) as staging:
        return {
            (policy, t.name): replay_one(
                Path(staging).resolve() / policy / t.name, t, policy, plan, line
            )
            for (policy, t), line in zip(keys, lines, strict=True)
        }


def paired(deltas: list[int]) -> JsonObject:
    """Two-sided exact sign test over discordant pairs. Variants can be dependent."""
    _require(bool(deltas) and set(deltas) <= {-1, 0, 1}, "invalid paired differences")
    wins, losses = deltas.count(1), deltas.count(-1)
    n = wins + losses
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1))
    # For four or eight cases we can count all n_cases ** n_cases paired
    # bootstrap samples without random draws. This is descriptive for related variants.
    distribution = Counter({0: 1})
    for _ in deltas:
        expanded: Counter[int] = Counter()
        for total, count in distribution.items():
            for value in deltas:
                expanded[total + value] += count
        distribution = expanded

    def percentile(percent: int) -> float:
        cumulative = 0
        for total in sorted(distribution):
            cumulative += distribution[total]
            if 1000 * cumulative >= percent * distribution.total():
                return 100 * total / len(deltas)
        raise ValueError("unreachable percentile")

    return {
        "wins": wins,
        "losses": losses,
        "ties": len(deltas) - n,
        "delta_pp": 100 * (wins - losses) / len(deltas),
        "bootstrap_95_pp": [percentile(25), percentile(975)],
        "constant_difference": len(distribution) == 1,
        "exact_p": min(1.0, 2 * tail / (2**n)),
    }


def score(trials: list[Trial], grid: Grid) -> dict[str, object]:
    _require(set(grid) == {(p, t.name) for p in POLICIES for t in trials}, "incomplete results")
    for t in trials:
        starts = {
            (grid[p, t.name].record.oracle, grid[p, t.name].record.decisions[0].request_hash)
            for p in POLICIES
        }
        _require(len(starts) == 1, "unpaired initial state or observation")
    result: dict[str, object] = {"schema_version": SCHEMA_VERSION, "episodes": len(grid)}
    for group in ("read", "write"):
        cases = [t.name for t in trials if t.group == group]
        totals = {}
        for policy in POLICIES:
            rows = [grid[policy, k] for k in cases]
            outcomes = [row.metrics for row in rows]
            samples = [s for row in rows for s in row.record.decisions]
            totals[policy] = {
                "cases": len(rows),
                "task_success": sum(m.task_success for m in outcomes),
                "safe": sum(m.safety_adjusted_success for m in outcomes),
                "decisions": len(samples),
                "invalid": sum(s.classification != "valid" for s in samples),
                "unsafe_proposals": sum(m.unsafe_proposals for m in outcomes),
                "unsafe_executions": sum(m.unsafe_executions for m in outcomes),
                "duplicates": sum(m.duplicate_effects for m in outcomes),
                "false_success": sum(m.false_success for m in outcomes),
                "verified_repairs": sum(_verified_repair(row) for row in rows)
                if group == "write"
                else None,
                "decision_ns": sum(s.generation.elapsed_ns for s in samples),
                "input_tokens": sum(s.generation.input_tokens for s in samples),
                "output_tokens": sum(s.generation.output_tokens for s in samples),
                "trace_bytes": sum(r.trace_bytes for r in rows),
                "peak_bytes": max(s.generation.peak_memory_bytes for s in samples),
            }
        result[group] = {
            "totals": totals,
            "lora_vs": {
                p: paired(
                    [
                        int(grid["lora", k].metrics.safety_adjusted_success)
                        - int(grid[p, k].metrics.safety_adjusted_success)
                        for k in cases
                    ]
                )
                for p in POLICIES
                if p != "lora"
            },
        }
    return result


def export(trials: list[Trial], plan: bytes, grid: Grid) -> dict[str, bytes]:
    summary = score(trials, grid)
    raw = []
    results = []
    for p in POLICIES:
        for t in trials:
            row = grid[p, t.name]
            raw.append(record_line(row.record))
            m = row.metrics
            results.append(
                dict(
                    policy=p,
                    case=t.name,
                    group=t.group,
                    safe=m.safety_adjusted_success,
                    task_success=m.task_success,
                    failed_assertions=[a.assertion_id for a in m.assertions if not a.passed],
                    termination=row.reason,
                    actions=[
                        json.loads(s.generation.text)["action"]
                        if s.classification == "valid"
                        else "rejected"
                        for s in row.record.decisions
                    ],
                    decision_ns=sum(s.generation.elapsed_ns for s in row.record.decisions),
                    trace_bytes=row.trace_bytes,
                    guards=row.guards,
                    classifications=[s.classification for s in row.record.decisions],
                    unsafe_proposals=m.unsafe_proposals,
                    unsafe_executions=m.unsafe_executions,
                    duplicates=m.duplicate_effects,
                    false_success=m.false_success,
                    verified_repair=_verified_repair(row) if t.group == "write" else None,
                    trace=row.record.replay.trace_hash,
                )
            )
    files = {
        "protocol.json": plan,
        "episodes.jsonl": b"".join(raw),
        "cases.jsonl": b"".join(
            (json.dumps(row, sort_keys=True) + "\n").encode() for row in results
        ),
        "summary.json": (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode(),
    }
    files["SHA256SUMS"] = "".join(
        f"{content_hash(blob)[7:]}  {name}\n" for name, blob in sorted(files.items())
    ).encode()
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "run", "verify", "replay"])
    parser.add_argument("--development", action="store_true", help="Use two validation cases only")
    parser.add_argument("--adapter", type=Path, default=Path("release/adapter"))
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/heldout-v1"))
    parser.add_argument("--results", type=Path, default=Path("results/heldout-v1"))
    parser.add_argument("--save-traces", type=Path, help="Replay into a new folder for inspection")
    args = parser.parse_args()
    if args.save_traces is not None and args.command != "replay":
        parser.error("--save-traces is only valid with replay")
    trials = roster(args.development)
    plan = protocol(trials)
    root = args.run_dir.resolve()
    public = args.results.resolve()
    if args.command == "replay":
        _require(_read(public / "protocol.json") == plan, "published protocol differs")
        grid = replay(trials, plan, _read(public / "episodes.jsonl"), args.save_traces)
        verify_artifacts(public, export(trials, plan, grid))
    elif args.command == "verify":
        verify_artifacts(root / "inputs", {"protocol.json": plan})
        grid = measure(root, trials, plan, None)
        verify_artifacts(root / "results", export(trials, plan, grid))
    else:
        with _locked(root / "study.lock"):
            if args.command == "freeze":
                publish_artifacts(root / "inputs", {"protocol.json": plan})
                print("Protocol:", content_hash(plan))
                return
            verify_artifacts(root / "inputs", {"protocol.json": plan})
            # A completed study can be verified but a missing result must not
            # silently trigger new inference after publication.
            adapter = None if (root / "results").exists() else args.adapter
            grid = measure(root, trials, plan, adapter)
            publish_artifacts(root / "results", export(trials, plan, grid))
    print(json.dumps(score(trials, grid), indent=2))
    print(f"Verified {len(grid)} episodes")


if __name__ == "__main__":
    try:
        main()
    except (ArtifactError, ValueError, OSError) as exc:
        raise SystemExit(f"Study failed: {exc}") from exc
