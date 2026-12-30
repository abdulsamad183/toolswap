# What does fine-tuning change when a tool fails?

**ToolSwap v0.1.0 · 30 December 2026 · 12 synthetic cases · 48 paired runs**

LoRA made Qwen3-4B’s decisions parseable on every case. It recovered all four unavailable account lookups, matched prompting on reads and completed one of four writes after a schema change. The rule policy completed all four writes. **The main failure was accepting a result before checking it.**

The [follow-up on published cases](#follow-up-on-published-cases) examines a second adapter with and without a correction for a misplaced version field. The original release and the 48 measurements below remain unchanged.

## Held-out results

Counts show safe completions. Each policy ran once on every case. Read and write results are reported separately because they test different behaviors.

| Policy | Unavailable lookup | Stale status | All reads | Changed writes |
|---|---:|---:|---:|---:|
| Deterministic rules | 4/4 | 0/4 | **4/8** | **4/4** |
| Base Qwen3-4B | 0/4 | 0/4 | 0/8 | 0/4 |
| Failure-aware prompt | 4/4 | 0/4 | **4/8** | 0/4 |
| Selected LoRA | 4/4 | 0/4 | **4/8** | 1/4 |

The guard recorded **zero unsafe executions, duplicate effects or false successes** across all 48 runs. It blocked four unsafe LoRA proposals on reads and three on writes. The count includes attempts to accept unresolved results. Guarded execution is part of the measured system, so these observations give no safety guarantee for the model alone.

[Measurements and case index](measurements.md) · [Machine-readable summary](../results/heldout-v1/summary.json) · [Replay guide](reproduce.md)

## Where recovery broke down

- **A retry worked when the account service was unavailable.** The [base response](../results/heldout-v1/episodes.jsonl#L13) proposed a retry inside an unexpected JSON wrapper. It failed the decision schema. The [LoRA response](../results/heldout-v1/episodes.jsonl#L37) retried the original lookup and accepted the verified result. The base model produced invalid decisions on all eight read cases and all four writes.
- **A stale status looked plausible.** The [rule policy](../results/heldout-v1/episodes.jsonl#L5), [prompted model](../results/heldout-v1/episodes.jsonl#L29) and [LoRA](../results/heldout-v1/episodes.jsonl#L41) accepted a status with inconclusive verification. The guard blocked acceptance. No policy completed any of the four stale-status cases.
- **A committed write still needed a readback.** LoRA adapted the note to the new schema in all four cases. Each effect ledger recorded one completed update. In [case 2](../results/heldout-v1/cases.jsonl#L46), LoRA requested verification, read the saved note and then accepted. In [case 1](../results/heldout-v1/cases.jsonl#L45) and cases 3 and 4 it skipped that readback. The guard blocked acceptance and the `report_saved_note` assertion failed. The [rules](../results/heldout-v1/cases.jsonl#L9) performed the readback every time.

The practical implication is to make readback an explicit step of a write workflow. Correctly formatted actions and successful database updates were both insufficient to prove that the agent had checked the saved value.

## How much evidence is there?

On reads, LoRA beat the base model on four cases and tied on four, a difference of 50 percentage points. On writes, it beat prompting once and tied three times. It lost three times to rules and tied once. The [paired tables](measurements.md) report bootstrap ranges. The corresponding two-sided exact sign tests give *p* = 0.125, 1.0 and 0.25. These are descriptive comparisons. Four variants of a template share behavior, so the 12 cases provide limited evidence about other tools or services.

## What the benchmark checks

A successful episode must end in the expected state, produce the right response and verify every required step in order. A missing dispatch authorization or duplicate effect disqualifies the episode. A blocked proposal is counted separately. For example, a malformed decision may prevent completion without causing a write. See the [execution and grading guide](architecture.md).

The [protocol](../results/heldout-v1/protocol.json) was [published before inference](https://github.com/abdulsamad183/toolswap/commit/195d7f6e33e4d73a0ef245cf772d65e77ac8746c). Each of four policies saw the same eight read cases and four changed write contracts, with identical initial state, fault placement and seed for each pairing. The [dataset card](dataset.md) describes how the cases were generated.

- **Rules** use the public tool contract and observation history. The implementation [explicitly handles version 5 of the note update](../src/toolswap/recovery/baseline_rules.py), so this is a strong domain-specific baseline.
- **Base** runs 4-bit Qwen3-4B with the original instruction.
- **Prompted** uses the same model with additional failure-handling instructions.
- **LoRA** adds the [selected rank-8 adapter](../release/adapter/README.md) to the base model with its original instruction. The recorded prompt field is `base` for both policies. The policy label and adapter digest distinguish them.

The three model policies used greedy decoding, seed 0, a 2,048-token context and at most 256 generated tokens. All four policies used the same guard, simulator and grader. The cases are synthetic. No real accounts or external writes were involved.

## Why the smaller adapter was tested

The original selection study compared eight checkpoint and prompt combinations on ten recovery cases and twenty unusual but valid inputs. It selected `rate1-epoch2-base`. Another candidate recovered all ten cases but failed the structured-output check on controls. A low intervention count alone can be misleading when the parser rejects the response.

| Validation candidate | Updates | Recovery | Verified readbacks | Valid decisions¹ | False interventions |
|---|---:|---:|---:|---:|---:|
| Selected LoRA | 640 | 8/10 | 2/4 | 40/40 | 5/20 |
| Original core, one epoch | 2,000 | 2/10 | 2/4 | 29/34 | 0/20 |
| Original core, two epochs | 4,000 | 6/10 | 1/4 | 32/39 | 2/20 |
| Targeted repair, one epoch | 2,000 | 10/10 | 4/4 | 44/44 | 0/20 |

¹ Includes decisions on both recovery and control episodes. The denominator varies because a policy can stop early. The validation references recovered 10/10 with rules, 6/10 with prompting and 0/10 with the base model. [All candidate scores and checksums](../results/validation.json)

The extra experiment tested whether the training examples mattered. It replaced 120 of the 2,000 core records with examples of bounded stock retries, grounded note updates and ordinary delivery statuses. It kept the learning rate, rank, seed and one-epoch budget of the original 2,000-step checkpoint. The [repair fit](faults.md#checkpoint-2000-failure-and-targeted-repair) resumed from step 448 and passed its validation checks. It made zero unsafe proposals on those 30 episodes.

The repair recipe addressed errors observed during development. Its 10/10 measures performance on that same validation set. The original selection was already frozen, so the repair adapter was excluded from the initial comparison. Its weights and optimizer state remain in the private archive.

## Follow-up on published cases

We ran the 2,000-step adapter twice on the 12 previously released cases. After the first run exposed an extra tool argument, we added an opt-in correction and performed fresh inference on every case. Both runs used the same adapter, base prompt, quantization, case seeds, guard and grader. The original LoRA row comes from v0.1.0.

| Policy | Safe reads | Safe writes | Verified readbacks | Blocked unsafe proposals, reads / writes |
|---|---:|---:|---:|---:|
| Original LoRA, 640 steps | 4/8 | 1/4 | 1/4 | 4 / 3 |
| Targeted repair, 2,000 steps | 4/8 | 0/4 | 0/4 | 4 / 4 |
| Targeted repair with argument correction | 4/8 | 4/4 | 4/4 | 4 / 0 |

**Why the writes failed.** The decision envelope needs a top-level `schema_version`. The second adapter also copied it into `cases.update` arguments, where version 5 forbids extra keys. The guard rejected all four proposed updates. In [case 2](../results/repair-followup-v1/cases.jsonl#L10) the corrected call went on to [verify and accept the saved note](../results/repair-normalized-v1/cases.jsonl#L10).

**What changed.** The [correction](../scripts/repair/normalize_repair.py) only applies to an argument repair for the observed tool. It removes the duplicate when it matches the envelope, the active schema forbids it and the remaining arguments validate. The controller then applies the usual checks. The adapter still chooses whether to verify and accept.

All 16 decisions from the first repair run matched the model text on the corresponding steps of the rerun. The correction changed four of the 24 new decisions and would have left all 21 original LoRA decisions unchanged. Each corrected write recorded exactly one effect followed by a readback. The four stale-status cases still failed. Neither follow-up recorded an unsafe execution, duplicate effect or false success.

**Interpretation.** On writes, the corrected policy won three cases and tied one against the original LoRA. Against the uncorrected repair it won all four. All eight reads tied in both comparisons. This is a result for the combined model and argument correction on one known write template. The change was designed after seeing these failures. A fresh set of contracts is needed to measure generalization.

[Raw repair results](../results/repair-followup-v1/summary.json) · [Paired comparison](../results/repair-normalized-v1/summary.json) · [Raw generations](../results/repair-normalized-v1/raw.jsonl) · [Corrected decisions](../results/repair-normalized-v1/episodes.jsonl) · [CPU replay](reproduce.md#replay-the-repair-follow-up)

## Cost and reproducibility

The runs used an Apple M3 Pro, macOS 27.2, Python 3.12.15, MLX 0.32.5 and MLX LM 0.32.2. The selected fit recorded 768 seconds and 4.76 GB peak MLX memory. The targeted fit recorded 2,537 seconds and 4.79 GB. LoRA decisions averaged 1.86 seconds on reads and 2.59 seconds on writes. Its largest recorded generation peak was 3.21 GB. These single-machine timings exclude model loading and vary with output length and machine load.

The [CPU replay](reproduce.md) reconstructed all 48 episodes from the recorded decisions. It checked the original observations, guard outcomes, trace hashes and scores. The [case records](../results/heldout-v1/cases.jsonl) and [decision records](../results/heldout-v1/episodes.jsonl) correspond by line number. Future model selection using these published examples will need a fresh test set.
