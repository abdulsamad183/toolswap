# ToolSwap LoRA for Qwen3-4B

This adapter proposes a single structured recovery decision for a simulated service operation. It uses a public tool observation, the allowed contracts, recent history and a bounded retry budget. ToolSwap parses and checks each proposed action before it can reach the simulator.

## Load the adapter

Keep `adapter_config.json` and `adapters.safetensors` together. The [reproduction guide](https://github.com/abdulsamad183/toolswap/blob/v0.1.0/docs/reproduce.md) shows how to prepare the base model, check the files and run the comparison on Apple Silicon. The public package includes the selected LoRA weights and configuration. Download the base model separately.

| Component | Value |
|---|---|
| Base model and tokenizer | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) at `1cfa9a7208912126459214e8b04321603b3df60c` |
| Runtime | Python 3.12, MLX 0.32.5, MLX LM 0.32.2 |
| Quantization | 4-bit affine, group size 64 |
| Adapter | Rank 8, scale 20, no dropout, query and value projections in four layers |
| Fit | 320 synthetic training records, two epochs, 640 updates, completion-only loss |
| Optimizer | Adam, learning rate 0.0001, batch size 1, seed 0 |
| Inference | Original system prompt, greedy decoding, thinking off, context 2,048 tokens, up to 256 output tokens |
| Selection | `rate1-epoch2-base` from eight prompt and checkpoint combinations |
| File integrity | `SHA256SUMS` covers the weights, configuration, license and model card |

## Selection and limits

The selected adapter completed 8 of 10 validation recoveries and produced 40 valid decisions out of 40 across the recovery and control cases. A candidate that recovered all ten cases failed the validity check on unusual but legitimate inputs. The selected adapter intervened unnecessarily on 5 of 20 such inputs.

Validation guided model selection. See the [separate held-out results](https://github.com/abdulsamad183/toolswap/blob/v0.1.0/docs/report.md) for the comparison with prompting and deterministic rules.

The benchmark uses synthetic records, a small set of operations and a fixed guard. The adapter can still propose unsafe actions. This study does not establish reliability on real customer accounts, production writes, arbitrary tools or other runtimes.

## Attribution

This is a ToolSwap fine-tuning of Qwen3-4B by the Qwen team. The adapter changes attention projections through low-rank updates. The [Apache 2.0 license](LICENSE) accompanies the release.
