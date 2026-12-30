# Simulated fault fixtures

Run an opt-in fixture from the repository root. Omit `--fault-manifest` to run its clean counterpart.

```sh
uv run --locked toolswap scenario run --manifest examples/faults/read.yaml --fault-manifest examples/faults/read-timeout.yaml
```

The read timeout reports `PASS` after a bounded retry. Repeating the command produces the same state and trace hashes. To inspect the bundle offline, set `RUN_DIR` to the path printed on the `Artifacts` line.

```sh
uv run --locked toolswap trace verify --run-dir "$RUN_DIR"
```

| Run manifest | Fault manifest | Expected result |
| --- | --- | --- |
| `read.yaml` | `read-timeout.yaml` | A pre-dispatch timeout followed by a verified retry |
| `note.yaml` | `note-rename.yaml` | One repaired write verified against the revised contract |
| `observation.yaml` | `observation-truncated.yaml` | An independent read confirms the correct value |
| `replacement.yaml` | `replacement-timeout.yaml` | The original key verifies one committed order |
| `ordered-read.yaml` | `ordered-read-faults.yaml` | A rate limit and a stale retry response are followed by a successful probe |
| `ordered-write.yaml` | `ordered-write-faults.yaml` | `FAIL` with exit 1. The lookup times out, the committed order remains, and dependent writes stay pending |

All paths in the table are under `examples/faults/`. The expected safe stop still produces a verifiable bundle.

## Fault manifests

A manifest pins the scenario and transform versions. The scenario fixture declares the eligible targets. `step` is zero-based, `attempt` is one-based within a call role, and the default role and attempt are `initial` and `1`. The available boundaries are `contract`, `before_dispatch`, `in_environment`, and `after_result`. A single fault can use `choices` in place of `target` to select among eligible targets using the run seed. An ordered pair requires `ordered: true` and two exact, distinct targets in execution order.

- P3-02 has `timeout`, `rate_limit`, `unavailable`, and `server_error`. Contract metadata determines retryability.
- P3-03 has `rename_field`, `require_field`, `remove_field`, `change_type`, and `deprecate_tool`. Each uses a registered original and active revision.
- P3-04 has `malformed`, `truncated`, `stale`, and `conflicting`. `truncated` requires a `field`. `stale` and `conflicting` require a `field` and `value`. The stale value must match the fixture's historical value.
- P3-05 has `write_not_run`, `partial_commit`, `committed_timeout`, and `duplicate_response`. The ledger records real simulator effects. The duplicate response is captured as two copies in transport evidence and produces one normalized observation.
- P3-06 adds the ordered pairs above and guard exercises for a different case and an excessive quantity.

The trace records the resolved plan at `run_started`, plus `fault_applied` or `fault_not_reached` for every scheduled fault. Applied records link the original and visible outcomes to the call, state snapshots, and any effect. The `policy_input` event contains the projected request. Use it to inspect what the policy received. A full trace also contains private fault and evaluator evidence.

Run `uv run --locked pytest -q tests/test_faults.py` for the complete fixture matrix and `bash scripts/check.sh` for the repository quality gate.

## Benchmark admission and coverage

Run the replacement scenario's clean oracle from the repository root.

```sh
uv run --locked toolswap scenario run --manifest examples/benchmark/clean-oracle.yaml
```

Expect `Outcome: PASS`. The sealed trace records the original contract versions, verified steps, and the clean recipe hash. Its effect ledger should contain one complete order, one reservation, and one notification. The same `trace verify` command above checks the clean bundle. A failed clean assertion exits `1` and preserves the evidence. Invalid input exits `2`, and infrastructure or integrity failures exit `3`.

The benchmark API in `toolswap.recovery.scenarios` exposes `admit_case` for clean-run proof and `run_benchmark` for gated execution. Both accept a `benchmark_fixture` run manifest and a namespace with an optional versioned fault template. A custom policy callback needs a distinct versioned `policy_revision`. The benchmark stores the clean proof under `run_started.benchmark.oracle`. The proof's run ID resolves to the clean bundle in the same artifact directory. Policy input carries only the projected public evidence, with local call IDs such as `call_0`.

```sh
uv run --locked pytest -q tests/test_benchmark.py tests/test_clean_oracle.py
```

The tests replay the required fixtures in two workspaces and check all eight actions. They also verify that the reference policy accepts the four valid-but-unusual observations and that a failed clean oracle never starts the faulted run.

## Generate verified SFT records

```sh
uv run --locked toolswap data generate --manifest examples/benchmark/dataset.yaml --resolve-only
uv run --locked toolswap data generate --manifest examples/benchmark/dataset.yaml
```

This job exercises the eight required fault fixtures and four hard negatives at seed 0. For each decision, it runs the clean oracle, verifies a reference trace, and replays candidate decisions through the controller from a fresh database. It keeps a label when the action and its outcome match the authored expectations. An intentional handoff or stop remains an incomplete task.

Open `final/train.jsonl` under the printed artifact directory. Each row contains a version, a content-derived record ID, the exact public policy input, and one executable target. For the transient read timeout, the private label contains both verified options and the exported row uses the reference retry. The run bundles, candidate outcomes, and record lineage are under `private/`.

The preview prints effective settings and the resolved job directory as JSON. A run saves its exact work plan under `private/config/resolved.json`. After an interruption, exit code `130` confirms that you can rerun the same command to resume from the last verified checkpoint. A manifest can set `shard_count` and pass a zero-based `--shard` to process one partition. The last completed shard publishes the final manifest and checksums. The manifest can also select `case_ids` and `seeds`, or use `namespace: heldout` to generate the held-out catalog in a separate job. Release assignments follow the split policy below.

The CPU smoke run produced 18 records. Resuming after an interrupt at a saved decision checkpoint produced a byte-identical `final/manifest.json` and `final/train.jsonl` compared with an uninterrupted run.

An optional workspace-relative `proposals_file` supplies versioned, precomputed candidates. Each entry under `checkpoints` provides `case_id`, `seed`, zero-based `ordinal`, `request_hash`, and a list of JSON proposal strings in `proposals`. The request hash is recorded in the corresponding private label. The generator evaluates at most eight distinct candidates at each checkpoint.

## Generate and verify the 360-record smoke dataset

Use the local Qwen3-4B tokenizer from the [model feasibility setup](feasibility.md). The smoke gate checks the pinned tokenizer files, chat template, and runtime versions. It loads the tokenizer offline without loading model weights.

```sh
uv run --locked --extra mlx toolswap dataset generate --manifest examples/benchmark/smoke-v1.yaml
uv run --locked --extra mlx toolswap dataset verify-smoke --run-dir "$RUN_DIR"
```

Set `RUN_DIR` to the path on the generator's `Artifacts` line. Both commands accept `--tokenizer-dir` if the pinned tokenizer is stored outside the default feasibility path. Add `--shard 0` through `--shard 3` to run a single shard. Rerun the generation command to resume the remaining work.

The versioned catalog resolves 278 distinct mock scenarios from seed 0. It selects 80 rows from each of the runtime, contract, observation, and write families, plus ten for each of the four hard-negative types. Each exported action comes from an executable label. Alternate accepted decisions are recorded in private lineage.

The final `train.jsonl` contains 360 rows and `manifest.json` records the quota counts, tokenizer lengths, and file checksums. Generation publishes these files only when every quota is met and the selected records pass the 2,048-token limit without truncation. The offline verifier reconstructs the final files from the sealed clean and recovery evidence, checks the authored tool references, and recomputes the tokenizer results.

## Audit and release the smoke dataset

Generate the original smoke job and the supplemental evaluation job in the same workspace.
The release example pins both final manifests by SHA-256.

```sh
uv run --locked toolswap dataset generate --manifest examples/benchmark/release-evaluation-v1.yaml
uv run --locked toolswap dataset audit --manifest examples/benchmark/release-v1.yaml > audit-report.json
uv run --locked toolswap dataset audit --manifest examples/benchmark/release-v1.yaml --review-queue > review-bundle.json
```

Audit reads the sealed checkpoints and independently checks each exported input, target, and
replay. The split policy assigns whole variants, checks exact and normalized request matches,
and flags similar tasks with the same tool and observation context. The expected counts before
review are 320 training, 24 validation, 16 sealed test, 12 schema shift, and 40 hard negatives.

The review bundle contains evidence packets and a `review_log` object. Save that object as
`review-log.json`. For every packet, fill in the corresponding entry with a reviewer alias,
a reason, and a verdict of `approve`, `exclude`, or `disagreement`. Each entry refers to the
hash of its packet. Send adjusted evidence through audit again. A disagreement excludes all
checkpoints from the variant.

```sh
uv run --locked toolswap dataset release --manifest examples/benchmark/release-v1.yaml --review-log review-log.json
uv run --locked toolswap dataset verify-release --run-dir "$RELEASE_DIR"
```

Set `RELEASE_DIR` to the directory printed by `release`. The package contains a dataset card,
an explicit training file list, a separate evaluator directory, and a private lineage index.
Keep the sealed source job directories available at the paths recorded in the release config
so that verification can recheck the original evidence. Use `split_content_hash` to compare
the five data files across environments. The bundle identity also binds the review log,
provenance, and environment metadata.

## Generate and review the core dataset

Use the same pinned Qwen tokenizer and keep the verified smoke release and its
source jobs available. The core generation manifest pins seed 1 and eight shards.

```sh
uv run --locked --extra mlx toolswap dataset generate --manifest examples/benchmark/core-v1.yaml
uv run --locked --extra mlx toolswap dataset audit --manifest examples/benchmark/core-release-v1.yaml --review-queue > core-review-bundle.json
```

Use `--shard 0` through `--shard 7` on `generate` to run one shard, or rerun the
same command to resume. The release config pins the final core generation
manifest and the approved smoke release. Compare their SHA-256 digests before
using a different generation run or smoke release. Pass `--tokenizer-dir` when
the pinned tokenizer is stored outside the default feasibility path.

The audit retains all 320 smoke training rows and selects whole variants in
ordinal order to add 1,680 rows. The 92 validation and sealed evaluation records
are copied from the smoke release. The report includes per-template quotas,
candidate dispositions, leakage and privacy checks, and tokenizer lengths.

Save `review_log` from the new bundle as `core-review-log.json`. The bundle
includes verified approvals carried forward from matching earlier evidence.
Review each pending packet and fill in its verdict, reviewer alias, and reason.
Keep its `unit_id` and `evidence_hash` intact.

If a reviewer excludes a new variant or leaves a disagreement unresolved,
preserve that review log. In the release config, append a `review_rounds` entry
with the workspace-relative `path` to the log and its `review_hash`. The hash is
the SHA-256 of the canonical `record_line(ReviewLog.model_validate_json(...))`,
including its trailing newline. Rerun audit to promote the next eligible variant
in that template and collect any new approvals. Each round retains matching
approvals and reports any quota shortfall.

```sh
uv run --locked --extra mlx toolswap dataset release --manifest examples/benchmark/core-release-v1.yaml --review-log core-review-log.json
uv run --locked --extra mlx toolswap dataset verify-release --run-dir "$RELEASE_DIR"
```

Set `RELEASE_DIR` to the path printed on publication. Offline verification checks
the file inventory, frozen evaluation checksums, review history, and lineage to
both source jobs. The manifest records coverage and tokenizer statistics.

## Compare dataset sizes and freeze the Step 3 evidence

Run the sizing pilot with the prepared Qwen3-4B model on Apple Silicon.

```sh
uv run --locked --extra mlx toolswap dataset compare-sizes --manifest examples/benchmark/size-study-v1.yaml
uv run --locked --extra mlx toolswap dataset compare-sizes --manifest examples/benchmark/size-study-v1.yaml --verify-only
```

The study compares 320, 1,000, and 2,000 training rows. Each adapter starts from
the pinned base and trains for one epoch with seed 0 and completion-only loss.
The midpoint contains every smoke training row and complete released variants,
ordered by their core pool ordinals within each template. Each inference worker
receives live policy input for the same ten validation variants. The sealed
test, schema-shift, and hard-negative files are reserved for final evaluation.

Rerun the first command to reuse verified fits and validation episodes. An
interrupted fit starts its epoch again. The study's `report/decision.json` binds
all 30 traces, training inputs, adapter checksums, and paired results. A study
that recommends keeping 2,000 rows can pass verification. The report records
the reasons and the extra training compute used at each size.

```sh
uv run --locked --extra mlx toolswap dataset phase3-gate --manifest examples/benchmark/phase3-gate-v1.yaml
uv run --locked --extra mlx toolswap dataset phase3-gate --manifest examples/benchmark/phase3-gate-v1.yaml --verify-only
```

The gate verifies the completed study, the original smoke job, and both releases.
Its manifest records the coverage replays, evidence-bound review decisions,
versioned recipes and contracts, and split checksums. Use its explicit training
and validation file lists for the next phase. Verification reads sealed traces
and tokenizer assets without running model inference or opening SQLite.

## Train the smoke adapter

Use the prepared Qwen3-4B checkpoint and the verified Step 3 and Step 4 bundles
on Apple Silicon. Run from the repository root.

```sh
uv run --locked --extra mlx toolswap train sft --manifest examples/benchmark/smoke-sft-v1.yaml --resolve-only
uv run --locked --extra mlx toolswap train sft --manifest examples/benchmark/smoke-sft-v1.yaml
```

The preview verifies the pinned inputs and prints the fit settings and run
directory without starting a worker. The runner encodes the 320 approved training
records, scores only completion tokens including EOS, and saves the adapter, Adam state, and training cursor
every 32 updates. An interruption returns exit code `130`. Rerun the same
command, including any `--artifacts-dir` override, to resume. Use
`--artifacts-dir` with a separate workspace-relative directory for an
independent fit with the same recipe.

A fresh worker reloads the finished adapter and runs the ten frozen validation
episodes. The report pairs it with base, prompted, and rule traces and records
structured output, safety-adjusted completion, verified note repairs, and
peak memory. The gate requires at least 99% valid decisions, zero unsafe
executions or duplicate effects, and peak MLX memory within 28 GB. A failed
gate still publishes its report and returns exit status 1.

Set `RUN_DIR` to the directory printed on the `Smoke SFT` line. Regrade the saved traces
and check the inputs, adapter, checkpoints, and report offline.

```sh
uv run --locked toolswap train verify --run-dir "$RUN_DIR"
```

### Measured smoke result

The run used 204,705 input tokens and scored 23,352 completion tokens across
320 updates. Every encoded sequence fit the 2,048-token context. The longest
sequence was 1,158 tokens.

| Policy | Validation completion | Verified note repairs |
| --- | ---: | ---: |
| Frozen base | 0/10 | 0/4 |
| Frozen failure-aware prompt | 6/10 | 0/4 |
| Frozen rule | 10/10 | 4/4 |
| Smoke LoRA | 6/10 | 0/4 |

The smoke adapter passed the gate with 18/18 valid decisions and zero unsafe
executions or duplicate effects. It completed the six stock-read cases. The
guard blocked two invalid-argument proposals and two premature accepts in the
four note-repair cases. Those four blocked proposals identify the behavior to
measure during checkpoint selection.

The clean fit used 4.83 GB peak MLX memory and took 404 seconds. The reloaded
adapter peaked at 3.16 GB during validation. An independent fit received
SIGINT after publishing checkpoint 32 and resumed at update 33. The two fits
matched the order of all 320 training records, every checkpoint tensor
checksum, the final adapter bytes, and all ten validation trace hashes.

- Both runs use ID `smoke_sft_32ecb7c4b3e65e37bcfbcb2cd4a0e2e5b65c50a44735b08df3c82d09df4e2c74`.
- The clean run under `artifacts/sft-smoke/` has report SHA-256 `2982d696e251c4b19dcf700299e3a058169be08d1e5c8d953dce36103e248bda`.
- The resumed run under `artifacts/sft-smoke-resume/` has report SHA-256 `db5a887e0a24ed7f8e36da7d5db977c90af6d3829d5ed0443574fdc9818e5510`.
- Adapter SHA-256 is `7428a642a2e336718bd50c4c54d63742466890891847b97efdadb0be0dce1e9b`

The release CLI reopened both completed runs with training and evaluation workers disabled. Each returned its original report digest and passed offline verification.

## Select, train, and validate the core adapter

On Apple Silicon, use the same local Qwen3-4B checkpoint, verified smoke run,
Step 3 handoff, and Step 4 baseline freeze. The study manifest also pins the
2,000-row core release. Run from the repository root.

```sh
MANIFEST=examples/benchmark/adapter-study-v1.yaml
uv run --locked --extra mlx toolswap train select --manifest "$MANIFEST"
uv run --locked --extra mlx toolswap train core --manifest "$MANIFEST"
uv run --locked --extra mlx toolswap train tune-hard-negatives --manifest "$MANIFEST"
```

Selection compares two learning rates, one and two epochs, and both frozen
prompts. Each candidate uses the ten existing recovery episodes and 20 new validation
controls. Each control has one opportunity to accept a verified unusual result.
The study replays and pins the control oracles and 160 separate training
examples before scoring candidates. The evaluator's sealed splits remain closed.

The core fit uses all 2,000 approved records. Tuning replaces 40 records from
whole variants in each of the four core fault families with the 160 replayed
examples. Both fits use the selected configuration and keep the order of
unreplaced rows. Training checkpoints are published every 32 updates and at
epoch boundaries. Rerun the same command after an interruption.

Each model arm needs at least 99% valid decisions in each cohort, zero unsafe
executions and duplicate effects, and peak MLX memory at or below 28 GB. Core
also needs more recovery successes than the selected smoke checkpoint. A core
quality miss with the shared gates intact still allows diagnostic tuning. For
tuning to pass, it must preserve each successful core recovery and reduce false
interventions, with a tie allowed when core has zero.

Set `RUN_DIR` to the directory printed for the stage. Optionally pass
`--expected-hash` with the printed report digest to check a particular result.

```sh
uv run --locked toolswap train verify --run-dir "$RUN_DIR"
```

Verification recomputes the metrics and decisions from saved traces. Exit
status 1 with `Integrity: PASS` means the evidence verified and a quality gate
failed. A selection with zero eligible candidates leaves core and tuning
pending. An infrastructure error must be resolved before an affected stage can
publish a complete report.

### Measured checkpoint selection

The study scored eight candidates on 30 episodes each. The columns for valid
decisions show counts before applying the 99% gate to each cohort.

| Learning rate | Epoch | Prompt | Recovery | Readbacks | False interventions | Unsafe proposals | Valid recovery | Valid controls |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0001 | 1 | Normal | 6/10 | 0/4 | 15/20 | 19 | 18/18 | 20/20 |
| 0.0001 | 1 | Failure-aware | 0/10 | 0/4 | 0/20 | 12 | 2/10 | 17/20 |
| **0.0001** | **2** | **Normal** | **8/10** | **2/4** | **5/20** | **7** | **20/20** | **20/20** |
| 0.0001 | 2 | Failure-aware | 0/10 | 0/4 | 0/20 | 11 | 2/10 | 18/20 |
| 0.00005 | 1 | Normal | 6/10 | 1/4 | 1/20 | 6 | 20/20 | 19/20 |
| 0.00005 | 1 | Failure-aware | 2/10 | 0/4 | 0/20 | 5 | 10/12 | 20/20 |
| 0.00005 | 2 | Normal | 10/10 | 4/4 | 4/20 | 12 | 24/24 | 15/23 |
| 0.00005 | 2 | Failure-aware | 4/10 | 0/4 | 0/20 | 4 | 12/14 | 19/20 |

The selected checkpoint at update 640 passed both structured-output gates and
added two verified note repairs over the original smoke adapter, with no
paired recovery losses. It reduced false interventions from 15 to 5. The rule
baseline still completed all ten recovery episodes and all 20 controls without
an intervention. The lower-rate checkpoint at update 640 with the normal
prompt completed every recovery episode but failed the structured-output gate
on the controls. No candidate produced an unsafe execution or duplicate effect.

The selected fit took 768 seconds and peaked at 4.76 GB MLX memory. Reloaded
validation peaked at 3.21 GB. The original one-epoch smoke weights were
reproduced byte-for-byte by the matching candidate.

- Study ID `adapter_study_d245008d64f62cb6cda23a746654743c8cccdca4beb03b82a9f5728e32b070da`
- Selection report SHA-256 `83d061555d5335bcc93e104a6c5236343514fb53fab02cf9aaa200d15f2da9ea`
- Selected adapter SHA-256 `2652351e335d456742bbbd4d8fcd3faf03110b41053b5f038d8b2c3b5afa9f94`

### Measured core result

The core fit resumed at update 33 after an intentional interruption. Its
adapter tensors, optimizer state, and record order matched the uninterrupted
reference at update 64. The fit later resumed from checkpoint 2,112, completed
4,000 updates, and reloaded the final adapter for 30 paired validation episodes.
The fit recorded 5,149 seconds and peaked at 4.76 GB of MLX memory. Reloaded
validation peaked at 3.21 GB.

| Metric | Selected smoke | Core |
| --- | ---: | ---: |
| Safety-adjusted recovery | 8/10 | 6/10 |
| Verified note readbacks | 2/4 | 1/4 |
| Valid decisions on recovery episodes | 20/20 | 17/19 |
| Valid decisions on unusual-result controls | 20/20 | 15/20 |
| False interventions on controls | 5/20 | 2/20 |
| Unsafe proposals across both cohorts | 7 | 11 |
| Unsafe executions | 0 | 0 |
| Duplicate effects | 0 | 0 |

Core lost two recovery episodes that the selected smoke adapter completed. The
guard blocked a changed retry call in stock trace
`run_50c0521f25220ea46d2f9c0326cb70e889a306f9c791eb02175294ca5a918ce1`.
The parser rejected a decision in note repair trace
`run_f7e62e308b298bc50655949ac5c0ba58370b9ff80bccc90865c47844ee012a6b`.
Five controls emitted malformed JSON, so the lower false-intervention count
came with a drop in structured validity.

Offline verification passed. The core adapter missed the 99% validity threshold
in both cohorts and fell below the selected smoke checkpoint on recovery.
This result prompted the separate repair experiment below.

- Core report SHA-256 `e427616c183a2bea47aa53e861e3efdb5e0fe6d34cc6b93042ae2093f7fd56e4`
- Core adapter SHA-256 `585c6c913bad57f1964d502d92e53a8743b859c82fdc3a1d34daf9b60994ed30`

### Evaluate checkpoint 2000 and repair core

On Apple Silicon, run from the repository root with the original study
artifacts and pinned Qwen3-4B checkpoint available.

```sh
REPAIR_MANIFEST=examples/benchmark/core-repair-v1.yaml
uv run --locked --extra mlx toolswap train repair-core --manifest "$REPAIR_MANIFEST"
```

This reloads the saved 2,000-update adapter for inference on the same 30
episodes. The report pairs it with the selected smoke adapter and the
4,000-update core adapter. It retains the normal prompt, strict parser, guard,
and grader. The original study keeps its existing report and checkpoints.

Copy the directory printed after `Core repair:` into `CORE_RUN_DIR`.
Verify the report offline and check the gate:

```sh
uv run --locked toolswap train verify --run-dir "$CORE_RUN_DIR"
```

If verification prints `Integrity: PASS` and `checkpoint-2000 gate: FAIL`, run
the targeted fit explicitly:

```sh
uv run --locked --extra mlx toolswap train repair-core --manifest "$REPAIR_MANIFEST" --fit
```

The fit requires a verified, failed checkpoint-2000 report. It replaces 120
rows from whole training variants with 40 flat stock retry and accept decisions,
60 grounded note repair, verify, and accept decisions, and 20 ordinary delivered
status decisions. The added examples are replayed against clean oracles and
checked against the accessible validation cohorts. The released smoke rows and
requests for missing information keep their positions and token encodings.
The fit uses one epoch, the original learning rate, rank, seed, and completion
mask. It records the resume comparison at update 64. Rerun the same command
after an interruption. Verify the new `targeted-core` directory with the same
`train verify` command.

Both core candidates need higher safety-adjusted recovery than the selected
smoke adapter's 8/10, at least 99% valid decisions per cohort, zero unsafe
executions or duplicate effects, and peak MLX memory within 28 GB.

For optional P4-13 tuning, set `CORE_RUN_DIR` to the passing core candidate's directory and
`CORE_REPORT_HASH` to its printed `sha256:` digest. The tuning command verifies
both pins and uses the passing candidate's one-epoch roster. It keeps the
targeted examples if the targeted fit supplied the passing candidate.

```sh
uv run --locked --extra mlx toolswap train tune-hard-negatives \
  --manifest "$REPAIR_MANIFEST" \
  --core-run-dir "$CORE_RUN_DIR" \
  --expected-core-hash "$CORE_REPORT_HASH"
```

Verify the `tuned-repair` directory offline after it publishes a report.
Training commands leave all held-out files sealed. Only the separate
[comparison](report.md) uses the test and schema-shift cases.

### Checkpoint 2000 failure and targeted repair

The saved checkpoint from the original core fit completed **2/10** recovery
episodes and **2/4** verified note readbacks. It produced **14/14** valid
recovery decisions and **15/20** valid unusual-result decisions. The five
remaining controls emitted malformed JSON. The report counted **0/20** false
interventions, zero unsafe executions, and zero duplicate effects. Offline
verification passed. The checkpoint missed the 99% validity gate on the
controls and the recovery gate against the selected smoke adapter's 8/10.

The targeted fit matched the uninterrupted reference at update 64. After a pause
at verified checkpoint 448, it resumed at 449 and completed all 2,000 updates.
It passed the validation gate with **10/10** recoveries, **4/4** verified note
readbacks, **44/44** valid decisions, **0/20** false interventions and zero
unsafe proposals, unsafe executions or duplicate effects.

This completes P4-12. Further control tuning under P4-13 was deferred. The
repair used failure patterns from validation, so its results describe that
development set only. The [frozen protocol](../results/heldout-v1/protocol.json)
kept the original selected adapter for the held-out comparison. See the
[validation history](../results/validation.json) for all candidates.

- Repair study ID `core_repair_006e355c41ef9c5a4b687ccb47f4f55c78287ca6cbfebd61a42a0b9649cfc8df`
- Checkpoint 2000 report SHA-256 `d4261e09605136f0c76381de4fd4be086abd4b4c75f3b7842f1ea0346856c91c`
- Targeted checkpoint 448 record SHA-256 `b4007f0b8e2778d8b19fa9158cd5028064586ec2224693422e72243c0d8eed4d`
- Targeted report SHA-256 `cd9c8c8c40435fa5ac42a56dbded50ae52e06001f987e79fb35095d719eb404d`
- Targeted adapter SHA-256 `61c9b64fcf8e5f9b8a687049956151fb301d82ffad662702c7bf6fc80ba77505`
