"""Concurrent TTFT, throughput, and cost benchmark for vLLM / OpenAI-compatible servers."""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import time
from pathlib import Path

from openai import AsyncOpenAI

from env.tools import TOOL_SCHEMAS
from eval.run_eval import POLICY_PATH, load_dataset


async def send_one(
    client: AsyncOpenAI,
    model: str,
    policy_text: str,
    user_message: str,
    sem: asyncio.Semaphore,
) -> tuple[float, float, int]:
    """Send one streaming request and return (ttft_ms, total_ms, approx_chunks)."""
    async with sem:
        t0 = time.perf_counter()
        ttft = None
        chunks = 0
        stream = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": policy_text},
                {"role": "user", "content": user_message},
            ],
            tools=TOOL_SCHEMAS,
            temperature=0.0,
            stream=True,
        )
        async for _ in stream:
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000.0
            chunks += 1
        total_ms = (time.perf_counter() - t0) * 1000.0
        return ttft or total_ms, total_ms, chunks


async def run_bench(args: argparse.Namespace) -> None:
    api_key = os.environ.get(args.api_key_env, "EMPTY")
    client = AsyncOpenAI(api_key=api_key, base_url=args.base_url)
    policy_text = POLICY_PATH.read_text(encoding="utf-8")
    cases = load_dataset(args.dataset)[: args.num_requests]
    sem = asyncio.Semaphore(args.concurrency)

    t_start = time.perf_counter()
    results = await asyncio.gather(
        *[send_one(client, args.model, policy_text, c["user_message"], sem) for c in cases]
    )
    wall_s = time.perf_counter() - t_start

    ttfts = [r[0] for r in results]
    totals = [r[1] for r in results]
    rps = len(results) / wall_s if wall_s > 0 else 0.0
    cost_per_1k = (args.gpu_hourly_usd / (rps * 3600.0)) * 1000.0 if (args.gpu_hourly_usd and rps > 0) else 0.0

    print(f"\nEndpoint: {args.base_url} | Model: {args.model} | Concurrency: {args.concurrency}")
    print(f"Requests: {len(results)} in {wall_s:.2f}s ({rps:.2f} req/s)")
    print(f"TTFT p50: {statistics.median(ttfts):.1f} ms | p95: {sorted(ttfts)[max(0, int(0.95 * len(ttfts)) - 1)]:.1f} ms")
    print(f"Total p50: {statistics.median(totals):.1f} ms | p95: {sorted(totals)[max(0, int(0.95 * len(totals)) - 1)]:.1f} ms")
    if cost_per_1k > 0:
        print(f"Estimated GPU cost: ${cost_per_1k:.4f} per 1,000 tickets (at ${args.gpu_hourly_usd:.2f}/hr)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TTFT and throughput against vLLM or API.")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--dataset", type=Path, default=Path("eval/dataset_full.jsonl"))
    parser.add_argument("--num-requests", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--gpu-hourly-usd", type=float, default=0.45, help="Hourly GPU cost (e.g. L4 ~$0.45/hr)")
    args = parser.parse_args()
    asyncio.run(run_bench(args))


if __name__ == "__main__":
    main()
