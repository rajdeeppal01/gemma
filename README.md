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

| Model | Provider | Pass Rate | Latency p50 | Latency p95 | Tokens (10 tickets) | Key Failure |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `gemini-3.5-flash-lite` | API (`openai-compat`) | **9/10 (90.0%)** | **4,875.9 ms** | **8,167.2 ms** | 18,542 in / 972 out | `high_value_escalation`: called `issue_refund` on $320 order instead of `escalate_to_human` (9.1s) |
| `gemma-4-E4B-it` (fine-tuned) | `vLLM` (pending) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _Run `notebooks/gemma4_kim_colab.ipynb`_ |
