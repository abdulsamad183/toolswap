# ToolSwap dataset card

ToolSwap generates synthetic service requests and runs them against a local SQLite simulator. A training record pairs the policy's visible input with one accepted recovery decision. One episode can contain several decisions, so the record count is larger than the number of cases.

## Data used in the study

| Split | Records | Episodes | Use |
|---|---:|---:|---|
| Small training set | 320 | — | Training the selected adapter |
| Core training set | 2,000 | — | Separate larger fit, including the small training set |
| Recovery validation | 24 | 10 | Selecting prompts and checkpoints |
| Read recovery test | 16 | 8 | Four failed account lookups and four stale delivery statuses |
| Write recovery test | 12 | 4 | Structured note updates after a contract change |
| Reserved controls | 40 | — | Excluded from this study |

The adapter selection study also used 20 development controls from a separate [generator](../src/toolswap/recovery/study_data.py). These are the only controls used to report unnecessary interventions. The additional repair experiment replaced 120 training records using the [targeted training recipe](../src/toolswap/recovery/core_repair_data.py). It did not change the selected adapter.

## How records are checked

Each case must pass its clean execution before a fault is introduced. ToolSwap checks proposed labels against the parser, guard, simulator and grader. The release process groups variants, checks for exact and normalized overlap and records review decisions. The model sees the projected request. Hidden state, expected actions and grading assertions stay with the evaluator.

The public [case generator](../src/toolswap/recovery/release_cases.py) uses root seed 0. It constructs test cases without a download or access to the private label store. Before inference, the release owner checked the unit IDs, seeds, scenarios, templates, recipe hashes and record counts against the archived release with [the roster audit](../scripts/check_heldout_release.py).

## Provenance and limits

- [Dataset manifests and model pins](../examples/benchmark/size-study-v1.yaml) identify both releases. The selected training file has SHA-256 `70f29099dfed25a06fcaf15c4e4dbf508ef3af107dc03cbee47b304275436564`.
- The [frozen protocol](../results/heldout-v1/protocol.json) identifies every test unit and both evaluator file digests. The [generation guide](faults.md) covers training data, checksums and audit evidence.
- The public recipes, synthetic cases and results are part of ToolSwap under the [repository license](../LICENSE). Raw training histories and private audit files stay in the owner's archive.

The 12 cases are variants of just three templates. They cover a narrow synthetic domain. Public cases should be treated as regression fixtures after this release. A later model chosen with these outcomes needs a fresh test set.
