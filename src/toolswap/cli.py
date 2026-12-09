"""Commands for the local ToolSwap CLI."""

import re
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from toolswap.config import InputError, parse_yaml_record, resolve_config, validation_summary
from toolswap.contracts import JsonObject, ToolContract
from toolswap.determinism import canonical_json, content_hash
from toolswap.recovery.adapter_study import StudyReport, run_study, verify_study
from toolswap.recovery.baselines import (
    BaselineFreeze,
    freeze_baselines,
    run_baselines,
    verify_baselines,
)
from toolswap.recovery.core_release import (
    CoreReleaseConfig,
    audit_core_dataset,
    parse_release_config,
    publish_core_release,
    verify_dataset_release,
)
from toolswap.recovery.core_repair import (
    REPAIR_STAGES,
    RepairReport,
    run_repair,
    run_repair_tuning,
    verify_repair,
)
from toolswap.recovery.dataset import prepare_generation, run_generation, verify_smoke_dataset
from toolswap.recovery.dataset_audit import AuditFailure, Finding
from toolswap.recovery.dataset_release import (
    ReleaseBlocked,
    audit_dataset,
    publish_release,
)
from toolswap.recovery.dataset_review import ReviewLog
from toolswap.recovery.evidence import record_line, verify_bundle
from toolswap.recovery.phase3_gate import phase3_gate
from toolswap.recovery.size_study import run_size_study
from toolswap.recovery.smoke_gate import TOKENIZER_DIRECTORY, SmokeShortfall
from toolswap.recovery.smoke_sft import (
    DEFAULT_ARTIFACTS,
    SmokeConfig,
    SmokeReport,
    run_smoke,
    verify_smoke,
)
from toolswap.recovery.smoke_sft import prepare as prepare_smoke
from toolswap.recovery.study_results import STAGES, Stage
from toolswap.replay import ArtifactError
from toolswap.scenario import FIXTURES, run_scenario, validate_environment

app = typer.Typer(
    help="Local reliability benchmark for stateful tool failures.", add_completion=False
)
config_app = typer.Typer(help="Resolve run configuration.")
contract_app = typer.Typer(help="Validate versioned tool contracts.")
env_app = typer.Typer(help="Check local scenario inputs before execution.")
scenario_app = typer.Typer(help="Run a local mock scenario.")
trace_app = typer.Typer(help="Inspect local recovery evidence.")
data_app = typer.Typer(help="Generate and resume benchmark data.")
dataset_app = typer.Typer(help="Generate, audit, and release synthetic recovery records.")
baseline_app = typer.Typer(help="Measure and freeze paired recovery baselines.")
train_app = typer.Typer(help="Train, compare, and verify local recovery adapters.")
app.add_typer(config_app, name="config")
app.add_typer(contract_app, name="contract")
app.add_typer(env_app, name="env")
app.add_typer(scenario_app, name="scenario")
app.add_typer(trace_app, name="trace")
app.add_typer(data_app, name="data")
app.add_typer(dataset_app, name="dataset")
app.add_typer(baseline_app, name="baseline")
app.add_typer(train_app, name="train")


def _failure(
    error: InputError | ValidationError | OSError, *, manifest: Path | None = None
) -> typer.Exit:
    if isinstance(error, OSError):
        reason = error.strerror or type(error).__name__
        typer.echo(f"Could not read or resolve input ({reason}).", err=True)
        if manifest is not None:
            typer.echo(f"Check that {manifest} and its referenced paths are accessible.", err=True)
        return typer.Exit(3)
    message = validation_summary(error) if isinstance(error, ValidationError) else str(error)
    typer.echo(message, err=True)
    return typer.Exit(2)


@config_app.command("resolve")
def config_resolve(path: Path) -> None:
    """Print the canonical JSON for a YAML run configuration."""
    try:
        manifest = resolve_config(path, Path.cwd())
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    typer.echo(canonical_json(manifest.model_dump(mode="json")).decode("utf-8"))


@contract_app.command("validate")
def contract_validate(path: Path) -> None:
    """Check a YAML tool contract and print its version."""
    try:
        contract = parse_yaml_record(path, ToolContract)
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    typer.echo(f"{contract.tool_id}@{contract.version}")


@env_app.command("validate")
def env_validate(
    manifest: Annotated[Path, typer.Option("--manifest")],
    fault_manifest: Annotated[Path | None, typer.Option("--fault-manifest")] = None,
) -> None:
    """Validate a bundled scenario and optional fault plan without executing."""
    root = Path.cwd()
    try:
        storage = validate_environment(manifest, root, fault_path=fault_manifest)
    except ArtifactError as exc:
        typer.echo(f"Artifact integrity error: {exc}", err=True)
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc, manifest=manifest) from None
    typer.echo(f"Validation: PASS\nRun storage: {storage.relative_to(root.resolve())}")


@scenario_app.command("run")
def scenario_run(
    manifest: Annotated[Path, typer.Option("--manifest")],
    fault_manifest: Annotated[Path | None, typer.Option("--fault-manifest")] = None,
) -> None:
    """Run a bundled scenario and write replay evidence."""
    root = Path.cwd()
    try:
        result = run_scenario(manifest, root, fault_path=fault_manifest)
    except ArtifactError as exc:
        typer.echo(f"Artifact integrity error: {exc}", err=True)
        raise typer.Exit(3) from None
    except sqlite3.Error as exc:
        typer.echo(f"SQLite infrastructure failure ({type(exc).__name__}).", err=True)
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    outcome = "ERROR" if result.infrastructure_failure else "PASS" if result.passed else "FAIL"
    typer.echo(f"Outcome: {outcome}")
    typer.echo(f"Artifacts: {result.run_dir.relative_to(root.resolve())}")
    typer.echo(f"State hash: {result.state_hash}")
    typer.echo(f"Trace hash: {result.trace_hash}")
    if result.infrastructure_failure:
        raise typer.Exit(3)
    if not result.passed:
        raise typer.Exit(1)


@trace_app.command("verify")
def trace_verify(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    expected_trace_hash: Annotated[str | None, typer.Option("--expected-trace-hash")] = None,
) -> None:
    """Validate a sealed recovery bundle offline."""
    if expected_trace_hash is not None and not re.fullmatch(
        r"sha256:[0-9a-f]{64}", expected_trace_hash
    ):
        typer.echo("Expected a sha256: digest with 64 lowercase hexadecimal digits.", err=True)
        raise typer.Exit(2)
    try:
        digest = verify_bundle(run_dir, expected_trace_hash)
    except OSError as exc:
        reason = str(exc) if isinstance(exc, ArtifactError) else type(exc).__name__
        typer.echo(f"Artifact integrity error: {reason}", err=True)
        raise typer.Exit(3) from None
    typer.echo(f"Integrity: PASS\nTrace hash: {digest}")


@data_app.command("generate")
@dataset_app.command("generate")
def dataset_generate(
    manifest: Annotated[Path, typer.Option("--manifest")],
    shard: Annotated[int | None, typer.Option("--shard")] = None,
    tokenizer_dir: Annotated[Path | None, typer.Option("--tokenizer-dir")] = None,
    resolve_only: Annotated[
        bool,
        typer.Option("--resolve-only", help="Print effective config without writing artifacts."),
    ] = False,
) -> None:
    """Generate or resume a local dataset job."""
    root = Path.cwd().resolve()
    try:
        job = prepare_generation(manifest, root, FIXTURES, shard=shard, tokenizer_dir=tokenizer_dir)
        if resolve_only:
            resolved: JsonObject = {
                "config": job.config.model_dump(mode="json"),
                "job_dir": job.root.relative_to(root).as_posix(),
                "work_hash": job.work_hash,
                "shard": job.shard,
                "unit_count": len(job.units),
                "tokenizer_dir": str(job.tokenizer_dir) if job.tokenizer_dir else None,
            }
            typer.echo(canonical_json(resolved).decode("utf-8"))
            return
        typer.echo(f"Artifacts: {job.root.relative_to(root)}")
        result = run_generation(job, FIXTURES)
    except KeyboardInterrupt:
        typer.echo(
            "Generation interrupted. Rerun the same command to resume checkpoints.", err=True
        )
        raise typer.Exit(130) from None
    except SmokeShortfall as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    except ArtifactError as exc:
        typer.echo(f"Dataset evidence error: {exc}", err=True)
        typer.echo("Restore the verified evidence or select a fresh artifacts_dir.", err=True)
        raise typer.Exit(3) from None
    except sqlite3.Error as exc:
        typer.echo(f"SQLite infrastructure failure ({type(exc).__name__}).", err=True)
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc, manifest=manifest) from None
    if result.manifest is None:
        typer.echo("Shard complete. Waiting for remaining shards.")
        return
    typer.echo(f"Manifest: {result.manifest.relative_to(root)}")
    typer.echo(f"Records: {result.record_count}")
    if not result.record_count:
        raise typer.Exit(1)


@dataset_app.command("verify-smoke")
def dataset_verify_smoke(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    tokenizer_dir: Annotated[Path | None, typer.Option("--tokenizer-dir")] = None,
) -> None:
    """Verify smoke records, tokenizer results, and lineage from sealed artifacts."""
    try:
        result = verify_smoke_dataset(
            run_dir.resolve(), FIXTURES, tokenizer_dir or Path.cwd() / TOKENIZER_DIRECTORY
        )
    except SmokeShortfall as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    except ArtifactError as exc:
        typer.echo(f"Dataset evidence error: {exc}", err=True)
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    typer.echo(f"Integrity: PASS\nRecords: {result.record_count}")


@dataset_app.command("audit")
def dataset_audit(
    manifest: Annotated[Path, typer.Option("--manifest")],
    review_queue: Annotated[bool, typer.Option("--review-queue")] = False,
    tokenizer_dir: Annotated[Path | None, typer.Option("--tokenizer-dir")] = None,
) -> None:
    """Audit pinned evidence offline and optionally include the human review queue."""
    try:
        config = parse_release_config(manifest)
        workspace = Path.cwd().resolve()
        candidate = (
            audit_core_dataset(config, workspace, FIXTURES, tokenizer_dir=tokenizer_dir)
            if isinstance(config, CoreReleaseConfig)
            else audit_dataset(config, workspace, FIXTURES)
        )
        record = (
            candidate.reviews()
            if review_queue and not candidate.report.findings
            else candidate.report
        )
    except AuditFailure as exc:
        raise _release_failure((exc.finding,), 3) from None
    except ReleaseBlocked as exc:
        raise _release_failure(exc.findings, 1) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    typer.echo(record_line(record).decode(), nl=False)
    if candidate.report.findings:
        raise typer.Exit(3 if candidate.report.evidence_findings else 1)


def _release_failure(findings: tuple[Finding, ...], code: int) -> typer.Exit:
    typer.echo(
        canonical_json(
            {"findings": [finding.model_dump(mode="json") for finding in findings]}
        ).decode()
    )
    return typer.Exit(code)


@dataset_app.command("release")
def dataset_release(
    manifest: Annotated[Path, typer.Option("--manifest")],
    review_log: Annotated[Path, typer.Option("--review-log")],
    tokenizer_dir: Annotated[Path | None, typer.Option("--tokenizer-dir")] = None,
) -> None:
    """Publish a versioned local release after evidence and reviews pass."""
    workspace = Path.cwd().resolve()
    try:
        config = parse_release_config(manifest)
        reviews = ReviewLog.model_validate_json(review_log.read_bytes())
        folder, published = (
            publish_core_release(config, reviews, workspace, FIXTURES, tokenizer_dir=tokenizer_dir)
            if isinstance(config, CoreReleaseConfig)
            else publish_release(config, reviews, workspace, FIXTURES)
        )
    except AuditFailure as exc:
        raise _release_failure((exc.finding,), 3) from None
    except ReleaseBlocked as exc:
        raise _release_failure(exc.findings, 1) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    typer.echo(f"Release: {folder.relative_to(workspace)}")
    typer.echo(f"Split content hash: {published.split_content_hash}")


@dataset_app.command("verify-release")
def dataset_verify_release(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    tokenizer_dir: Annotated[Path | None, typer.Option("--tokenizer-dir")] = None,
) -> None:
    """Verify the file inventory, split assignments, and sealed lineage offline."""
    try:
        validated = verify_dataset_release(
            run_dir, Path.cwd(), FIXTURES, tokenizer_dir=tokenizer_dir
        )
    except AuditFailure as exc:
        raise _release_failure((exc.finding,), 3) from None
    except ReleaseBlocked as exc:
        raise _release_failure(exc.findings, 3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    typer.echo(f"Integrity: PASS\nRelease: {validated.release_id}")
    typer.echo(f"Split content hash: {validated.split_content_hash}")


@dataset_app.command("compare-sizes")
def dataset_compare_sizes(
    manifest: Annotated[Path, typer.Option("--manifest")],
    verify_only: Annotated[bool, typer.Option("--verify-only")] = False,
) -> None:
    """Train and validate three dataset sizes or verify their sealed comparison."""
    workspace = Path.cwd().resolve()
    try:
        directory, decision = run_size_study(manifest, workspace, FIXTURES, verify_only=verify_only)
    except AuditFailure as exc:
        raise _release_failure((exc.finding,), 3) from None
    except ReleaseBlocked as exc:
        raise _release_failure(exc.findings, 1) from None
    except ArtifactError as exc:
        typer.echo(f"Size study error: {exc}", err=True)
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    typer.echo(f"Study: {directory.relative_to(workspace)}")
    typer.echo(f"Decision: {decision.verdict}")


@dataset_app.command("phase3-gate")
def dataset_phase3_gate(
    manifest: Annotated[Path, typer.Option("--manifest")],
    verify_only: Annotated[bool, typer.Option("--verify-only")] = False,
) -> None:
    """Seal or verify the Step 3 dataset handoff."""
    workspace = Path.cwd().resolve()
    try:
        directory, report = phase3_gate(manifest, workspace, FIXTURES, verify_only=verify_only)
    except AuditFailure as exc:
        raise _release_failure((exc.finding,), 3) from None
    except ReleaseBlocked as exc:
        raise _release_failure(exc.findings, 1) from None
    except SmokeShortfall as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    except ArtifactError as exc:
        typer.echo(f"Phase 3 evidence error: {exc}", err=True)
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    typer.echo(f"Phase 3 gate: {directory.relative_to(workspace)}")
    typer.echo(
        f"Verified coverage: {len(report.fault_families)} families, "
        f"{len(report.recovery_actions)} actions"
    )


@baseline_app.command("run")
def baseline_run(manifest: Annotated[Path, typer.Option("--manifest")]) -> None:
    """Run the pinned smoke and validation episodes, resuming verified evidence."""
    try:
        directory = run_baselines(manifest, Path.cwd().resolve(), FIXTURES, typer.echo)
    except ArtifactError as exc:
        typer.echo(f"Baseline evidence error: {exc}", err=True)
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    typer.echo(f"Baselines: {directory}")


def _print_freeze(frozen: BaselineFreeze) -> None:
    typer.echo(f"Freeze: {frozen.freeze_id}")
    typer.echo(f"Freeze hash: {content_hash(record_line(frozen))}")


@baseline_app.command("freeze")
def baseline_freeze(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    review: Annotated[Path, typer.Option("--review")],
) -> None:
    """Publish a freeze after reviewing prompted and rule traces."""
    try:
        frozen = freeze_baselines(run_dir, review, Path.cwd().resolve(), FIXTURES)
    except ArtifactError as exc:
        typer.echo(f"Baseline evidence error: {exc}", err=True)
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    _print_freeze(frozen)


@baseline_app.command("verify")
def baseline_verify(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    expected_hash: Annotated[str | None, typer.Option("--expected-hash")] = None,
) -> None:
    """Recompute a paired baseline freeze offline."""
    try:
        frozen = verify_baselines(run_dir, Path.cwd().resolve(), FIXTURES, expected_hash)
    except ArtifactError as exc:
        typer.echo(f"Baseline evidence error: {exc}", err=True)
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    typer.echo("Integrity: PASS")
    _print_freeze(frozen)


def _print_smoke(report: SmokeReport) -> None:
    typer.echo(f"Report SHA-256: {content_hash(record_line(report))}")
    typer.echo(
        f"Validation: {report.validation_success}/{len(report.validation)} complete, "
        f"{report.valid_outputs}/{report.outputs} valid decisions, "
        f"{report.repair_cases_verified}/4 verified note repairs"
    )
    if report.gate_failures:
        typer.echo(f"Smoke gate: FAIL ({', '.join(report.gate_failures)})")
        raise typer.Exit(1)
    typer.echo("Smoke gate: PASS")


@train_app.command("sft")
@train_app.command("smoke")
def train_smoke(
    manifest: Annotated[Path, typer.Option("--manifest")],
    artifacts_dir: Annotated[str, typer.Option("--artifacts-dir")] = DEFAULT_ARTIFACTS,
    resolve_only: Annotated[
        bool,
        typer.Option("--resolve-only", help="Print verified inputs without starting a worker."),
    ] = False,
) -> None:
    """Train or resume the approved 320-row smoke job."""
    try:
        root = Path.cwd().resolve()
        if resolve_only:
            job = prepare_smoke(
                parse_yaml_record(manifest, SmokeConfig), root, FIXTURES, artifacts_dir
            )
            resolved: JsonObject = {
                "inputs": job.inputs.model_dump(mode="json"),
                "inputs_hash": job.inputs_hash,
                "job_dir": job.root.relative_to(root).as_posix(),
            }
            typer.echo(canonical_json(resolved).decode("utf-8"))
            return
        _, report = run_smoke(manifest, root, FIXTURES, artifacts_dir, typer.echo)
    except KeyboardInterrupt:
        typer.echo("Training interrupted. Rerun the command to resume durable progress.", err=True)
        raise typer.Exit(130) from None
    except ArtifactError as exc:
        typer.echo(f"Smoke training evidence error: {exc}", err=True)
        if "worker exited with status" in str(exc):
            typer.echo(
                "Review the worker output and use the locked MLX extra on Apple Silicon. "
                "Rerun the same command to resume verified checkpoints.",
                err=True,
            )
        else:
            typer.echo(
                "Check the pinned model, release, and baseline paths in the runbook.", err=True
            )
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc, manifest=manifest) from None
    _print_smoke(report)


@train_app.command("verify")
def train_verify(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    expected_hash: Annotated[str | None, typer.Option("--expected-hash")] = None,
) -> None:
    """Verify the trainer evidence and recompute the paired report offline."""
    report: StudyReport | RepairReport | SmokeReport
    workspace = Path.cwd().resolve()
    try:
        if run_dir.name in REPAIR_STAGES:
            report = verify_repair(run_dir, workspace, FIXTURES, expected_hash)
        elif run_dir.name in STAGES:
            report = verify_study(run_dir, workspace, FIXTURES, expected_hash)
        else:
            report = verify_smoke(run_dir, workspace, FIXTURES, expected_hash)
    except ArtifactError as exc:
        typer.echo(f"Training evidence error: {exc}", err=True)
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    typer.echo("Integrity: PASS")
    if isinstance(report, SmokeReport):
        _print_smoke(report)
    else:
        _print_study(report)


def _print_study(report: StudyReport | RepairReport) -> None:
    typer.echo(f"Report SHA-256: {content_hash(record_line(report))}")
    for name, candidate in report.candidates.items():
        recovery, unusual = candidate.recovery, candidate.unusual
        typer.echo(
            f"{name}: {recovery.safety_adjusted_success}/{recovery.cases} recovery, "
            f"{recovery.verified_readbacks}/4 readbacks, "
            f"{unusual.false_interventions}/{unusual.opportunities} false interventions"
        )
        if candidate.gate_failures:
            typer.echo(f"  Candidate gates: {', '.join(candidate.gate_failures)}")
    if report.gate_failures:
        typer.echo(f"{report.stage} gate: FAIL ({', '.join(report.gate_failures)})")
        raise typer.Exit(1)
    typer.echo(f"{report.stage} gate: PASS ({report.selected})")


def _run_training(run: Callable[[], StudyReport | RepairReport]) -> None:
    try:
        report = run()
    except KeyboardInterrupt:
        typer.echo("Training interrupted. Rerun to resume durable progress.", err=True)
        raise typer.Exit(130) from None
    except ArtifactError as exc:
        typer.echo(f"Adapter study evidence error: {exc}", err=True)
        raise typer.Exit(3) from None
    except (InputError, ValidationError, OSError) as exc:
        raise _failure(exc) from None
    _print_study(report)


def _run_study(stage: Stage, manifest: Path) -> None:
    _run_training(lambda: run_study(manifest, stage, Path.cwd().resolve(), FIXTURES)[1])


@train_app.command("select")
def train_select(manifest: Annotated[Path, typer.Option("--manifest")]) -> None:
    """Select an eligible checkpoint and recovery prompt using validation evidence."""
    _run_study("select", manifest)


@train_app.command("core")
def train_core(manifest: Annotated[Path, typer.Option("--manifest")]) -> None:
    """Train, resume, and validate the approved 2,000-record core fit."""
    _run_study("core", manifest)


@train_app.command("tune-hard-negatives")
def train_tune(
    manifest: Annotated[Path, typer.Option("--manifest")],
    core_run_dir: Annotated[Path | None, typer.Option("--core-run-dir")] = None,
    expected_core_hash: Annotated[str | None, typer.Option("--expected-core-hash")] = None,
) -> None:
    """Measure a matched-size fit with unusual valid observations."""
    if core_run_dir is None and expected_core_hash is None:
        _run_study("tune", manifest)
    elif core_run_dir is None or expected_core_hash is None:
        raise _failure(InputError("provide both --core-run-dir and --expected-core-hash"))
    else:
        _run_training(
            lambda: run_repair_tuning(
                manifest, Path.cwd().resolve(), FIXTURES, core_run_dir, expected_core_hash
            )
        )


@train_app.command("repair-core")
def train_repair_core(
    manifest: Annotated[Path, typer.Option("--manifest")],
    fit_requested: Annotated[
        bool, typer.Option("--fit", help="Fit once after checkpoint 2000 fails validation.")
    ] = False,
) -> None:
    """Evaluate checkpoint 2000, or explicitly train the targeted core repair."""
    _run_training(
        lambda: run_repair(manifest, Path.cwd().resolve(), FIXTURES, fit_requested=fit_requested)
    )


def main() -> None:
    app()
