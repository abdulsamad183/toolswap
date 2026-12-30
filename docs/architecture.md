# How ToolSwap decides whether a recovery worked

Consider a service agent updating the notes on a support case. The server rejects the old request format. A policy can propose a repair, but who checks that it still names the right case, preserves the intended edit and runs once?

## One episode

1. The [case generator](../src/toolswap/recovery/release_cases.py) reconstructs a service request, initial state, pinned tool versions and a fault from the case seed. The runner establishes the clean outcome, then exercises the fault in a fresh local SQLite environment. Each policy receives the same starting conditions.
2. The [gateway](../src/toolswap/recovery/gateway.py) provides the visible reply. The [policy input](../src/toolswap/recovery/records.py) includes permitted tools, observations, relevant history and budgets. The [model runtime](../src/toolswap/recovery/baseline_runtime.py) packs the input into the context window. Expected actions, fault definitions, private state and grading assertions stay with the runner.
3. The model or [rules](../src/toolswap/recovery/baseline_rules.py) propose a decision. The [controller](../src/toolswap/recovery/controller.py) parses it. The [guard](../src/toolswap/recovery/guard.py) checks the contract, scope, budgets and evidence before dispatch. A plausible explanation in model output confers no authority.
4. The [verifier](../src/toolswap/recovery/verifier.py) checks evidence for the operation. A repaired write may require a readback before the controller can accept it. An unresolved outcome can terminate the episode without repeating the write.
5. The [grader](../src/toolswap/recovery/evaluation.py) checks the final response, state, ordered verified steps, dispatch authorizations and effect ledger. A safe completion must pass the task and have zero unsafe executions and duplicate effects.

## What to inspect

| Question | Evidence in the regenerated run | Tests |
|---|---|---|
| Did the policy see only the public input? | Visible observations and policy input in `trace.jsonl` | [Input packing and strict parsing](../tests/test_baselines.py) |
| Could a rejected proposal change the database? | `guard_result` and linked `tool_dispatch` events, plus the state snapshots | [Scope, write retries and invalid arguments](../tests/test_recovery_controller.py) |
| Did the write take effect exactly once? | `effects.jsonl` and the matching state change, followed by verification | [Verified steps and execution evidence](../tests/test_recovery_evaluation.py) |
| Could a model claim success despite a failed assertion? | `response.json`, `termination.json` and `metrics.json` | [Claims versus assertions](../tests/test_recovery_evaluation.py) |
| Did a record change or disappear? | `integrity.json`, the protocol, and the paired case index | [Evidence checks](../tests/test_recovery_evidence.py) and [paired replay](../tests/test_heldout.py) |

The [replay command](reproduce.md) feeds the published decisions back through the simulator and checks the results against the recorded evidence. It also recomputes the rules. Reproducing model generation requires the pinned base model and MLX. Hash checks demonstrate consistency with the published revision. They cannot establish that the synthetic environment represents real services.

See the [worked examples](recovery.md) for timeouts and the [study report](report.md) for the four-policy comparison.
