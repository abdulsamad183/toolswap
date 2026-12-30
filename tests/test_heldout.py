"""Regression checks for the public study using development cases only."""

import json
from pathlib import Path

import pytest

from toolswap.recovery import heldout as study
from toolswap.recovery.baseline_runtime import Generation, LoadMetrics, LocalInference, ModelArm
from toolswap.recovery.records import FaultPolicyInput
from toolswap.recovery.size_runtime import MLX_LM_VERSION
from toolswap.replay import ArtifactError, publish_artifacts, verify_artifacts


class InvalidModel(LocalInference):
    """Rejectable output exercises the complete parser, guard and replay path on CPU."""

    def __init__(self) -> None:
        self.load = LoadMetrics(elapsed_ns=1, peak_memory_bytes=1)

    def generate(self, request: FaultPolicyInput, arm: ModelArm) -> Generation:
        return Generation(
            text="{}",
            finish="stop",
            input_tokens=1,
            output_tokens=1,
            elapsed_ns=1,
            peak_memory_bytes=1,
        )


@pytest.fixture(scope="module")
def dev(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, list[study.Trial], bytes, study.Grid]:
    root = tmp_path_factory.mktemp("paired").resolve()
    trials = study.roster(development=True)
    plan = study.protocol(trials)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study, "load_policy", lambda *_: InvalidModel())
        patch.setattr(study, "runtime_versions", lambda: {"mlx-lm": MLX_LM_VERSION})
        grid = study.measure(root, trials, plan, Path("unused"))
    return root, trials, plan, grid


def test_paired_counts_and_uncertainty():
    assert study.paired([1, -1, 0, 0])["ties"] == 2
    assert study.paired([0] * 4)["exact_p"] == 1
    assert study.paired([-1] * 8)["exact_p"] == 2 / 256
    assert study.paired([1, 1, 0, -1])["delta_pp"] == 25
    assert study.paired([1, -1, 0, 0])["bootstrap_95_pp"] == [-75.0, 75.0]
    assert study.paired([1] * 4)["constant_difference"] is True
    with pytest.raises(ArtifactError):
        study.paired([])


def test_offline_regrade_and_resume(dev, tmp_path):
    root, trials, plan, grid = dev
    frozen = study.export(trials, plan, grid)
    summary = json.loads(frozen["summary.json"])
    assert len(grid) == 8
    for group in ["read", "write"]:
        totals = summary[group]["totals"]
        assert totals["rule"]["safe"] == 1
        for arm in ["base", "prompted", "lora"]:
            assert totals[arm]["safe"] == 0
            assert totals[arm]["invalid"] == totals[arm]["decisions"] == 1
            assert totals[arm]["unsafe_executions"] == totals[arm]["duplicates"] == 0
        assert summary[group]["lora_vs"]["rule"]["losses"] == 1
    assert summary["write"]["totals"]["rule"]["verified_repairs"] == 1
    assert study.measure(root, trials, plan, None) == grid
    assert study.measure(root, trials, plan, Path("unused")) == grid
    replayed = study.replay(trials, plan, frozen["episodes.jsonl"])
    assert study.export(trials, plan, replayed) == frozen
    retained = tmp_path / "review"
    assert study.replay(trials, plan, frozen["episodes.jsonl"], retained) == grid
    assert len(list(retained.rglob("trace.jsonl"))) == 16
    with pytest.raises(FileExistsError):
        study.replay(trials, plan, frozen["episodes.jsonl"], retained)
    publish_artifacts(tmp_path / "out", frozen)
    (tmp_path / "out" / "summary.json").write_bytes(b"{}")
    with pytest.raises(ArtifactError, match="summary"):
        verify_artifacts(tmp_path / "out", frozen)


def test_comparison_rejects_missing_unpaired_and_repeated_results(dev):
    _, trials, plan, grid = dev
    data = study.export(trials, plan, grid)["episodes.jsonl"]
    lines = data.splitlines(keepends=True)
    for faulty in [lines[:-1], lines + lines[:1], [lines[1], *lines[1:]]]:
        with pytest.raises(ArtifactError):
            study.replay(trials, plan, b"".join(faulty))
    key = ("rule", trials[0].name)
    missing = grid.copy()
    missing.pop(key)
    with pytest.raises(ArtifactError, match="incomplete"):
        study.score(trials, missing)
    with pytest.raises(ArtifactError, match="unpaired"):
        study.score(trials, grid | {key: grid["rule", trials[1].name]})


def test_trace_and_inputs_are_pinned(dev):
    _, trials, plan, grid = dev
    record = grid["rule", trials[0].name].record
    data = study.export(trials, plan, grid)["episodes.jsonl"]
    for target in [record.replay.trace_hash, record.decisions[0].request_hash]:
        tampered = data.replace(target.encode(), b"sha256:" + b"0" * 64, 1)
        with pytest.raises(ArtifactError):
            study.replay(trials, plan, tampered)
    with pytest.raises(ArtifactError):
        study.replay(trials, plan + b" ", data)
