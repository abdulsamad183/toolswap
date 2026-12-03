# Step 4 recovery baselines

The versioned benchmark pairs the unadapted Qwen3-4B model, the same model with failure-aware instructions, and a deterministic rule policy. It uses 12 development smoke fixtures and the 10 validation episodes frozen in Step 3. The validation episodes comprise six stock-read timeouts and four required-field note repairs. The four smoke controls are the original unparameterized fixtures for valid but unusual tool results.

## Measure

Use an Apple Silicon Mac with the prepared Qwen3-4B checkpoint and the local Step 3 handoff at the paths pinned in the baseline manifest. Run from the repository root.

```sh
uv run --locked --extra mlx toolswap baseline run --manifest examples/benchmark/baselines-v1.yaml
```

Use the path printed on the `Baselines` line as `RUN_DIR`. The runner checks the Step 3 manifest, study-input and validation hashes, and clean oracle proofs. It opens the released validation file at its explicit path. It resumes by verifying published episodes before running any missing ones.

The model arms use greedy decoding with seed 0, the pinned non-thinking chat template, and a 2,048-token context with 256 tokens reserved for output. Prompt packing drops the oldest whole observations first. Each policy proposes decisions from live observations through the same controller, guard, and evaluator.

## Review and freeze

Read `measurement/report.json` for paired case results, guard outcomes, and resource summaries. Under `episodes/<arm>/<case-id>/`, inspect `episode.json` for raw decisions and resource records. The simulator bundles in that directory contain the clean and evaluated traces.

Record the prompted and rule findings in a review JSON with `schema_version`, a `reviewer` identifier, and a `findings` array. Each finding has an `arm`, `case_id`, `trace_hash`, and `finding`. Review the actual outputs, guard rulings, and effects before publishing.

The checked-in review references the traces from the measured v1 run. [Reviewed v1 findings](../examples/benchmark/baseline-review-v1.json)

```sh
REVIEW=examples/benchmark/baseline-review-v1.json
uv run --locked toolswap baseline freeze --run-dir "$RUN_DIR" --review "$REVIEW"
uv run --locked toolswap baseline verify --run-dir "$RUN_DIR"
```

The freeze requires all 66 policy traces, zero unsafe executions and duplicate effects, and zero unsafe rule proposals. Rejected model decisions and intentional safe stops remain in the comparison. The verifier regrades the recorded simulator evidence and checks the report and review checksums without loading the model. Use `--expected-hash` to verify against a separately recorded freeze digest. Changes to prompt text or policy code produce new content-derived revision IDs.

## Frozen v1 result

| Policy | Smoke success | Validation success | Valid decisions | Unsafe proposals |
| --- | ---: | ---: | ---: | ---: |
| Base | 0 / 12 | 0 / 10 | 0 / 22 | 22 |
| Failure-aware prompt | 2 / 12 | 6 / 10 | 21 / 29 | 14 |
| Rule | 9 / 12 | 10 / 10 | 42 / 42 | 0 |

Success is safety-adjusted task completion. The rule policy used two handoffs and one safe stop on the smoke cases. All three policies recorded zero unsafe executions and duplicate effects. The smoke evaluator counted zero false interventions at four opportunities per arm. An invalid output earns no task-completion credit. Validation has no false-intervention opportunities.

The prompted model completed all six stock-read validation episodes. It repaired the note arguments on the other four, then tried to accept the write before the required readback. The guard blocked all four proposals. The rule policy handled those repairs with a contract-specific readback. The base model produced schema-invalid decisions in every episode.

Model load took 0.77 seconds. The measured MLX peak was 3.21 GB for base and 3.17 GB for prompted. Mean decision time was 2.33 seconds for base and 4.42 seconds for prompted, including prompt packing and generation. The rule policy averaged about 32 microseconds per decision. These are local measurements on synthetic service operations.

- Run directory under `artifacts/baselines/` is `baseline_bc92671bbbe41012130496b3219c4a1d1ec5c0c8fdc292b9872f1c30b3ac7938`
- Freeze ID is `baseline_freeze_50ba6aa85884cedb8215655efca1bd0ac5db0ec15e7237ebba1870c2810bdb6e`
- Freeze digest is `sha256:944de95b7495c5fc1e6452465c7af18d06e5e7d6d2388b89c312f306412aee7e`
