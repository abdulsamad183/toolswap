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
