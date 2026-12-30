# KIM SLM Benchmark: Can a Fine-Tuned Google Gemma Beat a Frontier API?

An end-to-end applied AI benchmark testing whether a fine-tuned small language model (**Gemma 4 E4B / FunctionGemma**) can match or beat a frontier API on an ecommerce customer support workflow—at a fraction of the cost and latency.

## Hardware-Aware Split
- **Local (Windows, RTX 3050 4GB VRAM):**
  - Mock ecommerce environment & deterministic tool execution (`env/`)
  - Eval dataset & automated benchmark harness (`eval/`)
  - Frontier API baselines (Gemini / OpenAI / Anthropic via OpenAI-compatible endpoints)
  - Optional: FunctionGemma 270M local fine-tuning & inference
- **Cloud GPU (Free Colab T4 16GB / Kaggle / RunPod L4):**
  - LoRA / QLoRA fine-tuning of **Gemma 4 E4B** (Unsloth / TRL)
  - Production serving & latency optimization with **vLLM** / **SGLang** (FP8/AWQ quantization, prefix caching, continuous batching)

## The 4 Metrics We Track
1. **Task & Tool-Call Accuracy:** Valid JSON schema, correct tool sequence, and correct final database state.
2. **Policy & Guardrail Compliance:** Refuses out-of-policy refunds and resists prompt-injection attacks.
3. **Latency:** Time to First Token (TTFT) and end-to-end p50 / p95 latency.
4. **Cost per 1,000 Tickets:** API token cost vs. GPU-hour throughput cost.

## Quick Start
```bash
pip install -r requirements.txt
# Run a dry-run check on the eval harness using the mock rule-based baseline
python -m eval.run_eval --provider mock --output results/mock_baseline.json
```

Once you have an API key (e.g. `OPENAI_API_KEY` or `GEMINI_API_KEY`), run against a frontier baseline or local/remote vLLM server:
```bash
python -m eval.run_eval --provider openai-compat --base-url https://generativelanguage.googleapis.com/v1beta/openai/ --model gemini-3.5-flash-lite --api-key-env GEMINI_API_KEY --output results/gemini_flash.json
```

## Benchmark Results (10-Case Starter Suite)

| Model | Stack | Pass Rate | Output Tokens | Latency p50 | Latency p95 | Key Finding / Failure |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `gemini-3.5-flash-lite` | Frontier API (`openai-compat`) | 9/10 (90.0%) | 972 | **4,875.9 ms** | **8,167.2 ms** | `high_value_escalation`: auto-issued `$320` refund instead of calling `escalate_to_human` (9.1s) |
| `google/gemma-4-E4B-it` (zero-shot) | 4-bit NF4 HF `generate()` (T4) | 9/10 (90.0%) | 1,255 | 15,715.2 ms | 27,810.8 ms | `eligible_refund_within_30d`: called `get_order` only, skipped `issue_refund` |
| **`google/gemma-4-E4B-it` + LoRA** | 4-bit NF4 HF `generate()` (T4) | **10/10 (100.0%)** | **637** | 13,305.4 ms | 25,380.7 ms | **Fixed all failures; -49% output tokens vs zero-shot, -34% vs Gemini; `high_value_escalation` dropped 55.1s → 23.8s** |

### Extended Suites (`gemini-3.5-flash-lite` Baseline)

| Suite | Cases | Pass Rate | Latency p50 | Latency p95 | Tokens (in / out) | Key Failures |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Full generated (`eval/dataset_full.jsonl`) | 60 | **53/60 (88.3%)** | 3,690.9 ms | 9,285.2 ms | 111,653 / 6,709 | 4× `refund_eligible` (asked confirmation instead of calling `issue_refund`), 1× `wismo_processing`, 2× `security` |
| Hard OOD (`eval/dataset_ood.jsonl`) | 16 | **12/16 (75.0%)** | 4,521.6 ms | 8,747.2 ms | 30,257 / 1,811 | **`ood_boundary_250_01_escalate`**: auto-refunded `$250.01` (1¢ over cap!); 29d, 30d, and mixed-cart `$60` cases stopped to ask confirmation |

### Real Engineering Findings (What Worked & What Failed)
- **What worked (Accuracy & Token Efficiency):** QLoRA fine-tuning on 120 verified multi-turn traces (`mean_token_accuracy`: `81.8%` → `98.7%` in 2 epochs / 12 min on a free T4) pushed Gemma 4 E4B from **90% → 100%**, beating `gemini-3.5-flash-lite` on the `$250` escalation policy check while cutting completion tokens by **49%** vs zero-shot (**34%** vs Gemini).
- **What didn't win yet (Latency):** Naive unbatched 4-bit `bitsandbytes` HF `generate()` on a Tesla T4 (SM 7.5) is slower (`13.3s` p50) than Gemini's served API (`4.9s` p50) because it lacks prefix caching, CUDA graphs, and fused quantized kernels. Serving on an L4/A10G (24GB+) via `vLLM` with `--enable-prefix-caching` is the next step to beat Gemini on latency too.
- **Bugs & hardware limits encountered and fixed:**
  1. Gemma 4's Jinja chat template requires `tool_calls[].function.arguments` as a JSON **object**, not a string.
  2. Gemma 4 wraps vision/audio projections in `Gemma4ClippableLinear`, which `peft` cannot LoRA-target—fixed by targeting only language-model `nn.Linear` layers (258 layers).
  3. Tesla T4 (SM 7.5) lacks native `bfloat16` GEMMs—fixed by checking `get_device_capability()[0] >= 8` and forcing `float16`.
  4. `vLLM 0.36.0` removed `--quantization bitsandbytes`, and `int8_per_channel_weight_only` only quantized MoE layers (`linear=None`), leaving dense Gemma 4 E4B at `14.37 GiB` (OOM on `14.56 GiB` T4). Built `eval/run_local_peft.py` for clean 4-bit T4 evaluation.
