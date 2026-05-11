"""
Benchmark runner: async load generation against Ollama's streaming API.

Design rationale:
- Ollama's /api/generate streams NDJSON chunks. We read the stream line-by-line
  so we can record TTFT the moment the first token arrives, without waiting for
  the full generation to finish.
- asyncio.gather runs N coroutines concurrently, modelling N simultaneous users.
  This is the async equivalent of k6 VUs or JMeter threads.
- We separate warm-up requests (excluded from results) from measurement requests
  so JIT effects and model KV-cache warm-up don't skew the reported p99.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Any

import aiohttp
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from benchmarks.metrics import RequestResult, AggregatedMetrics, aggregate


async def _single_request(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: str,
    concurrency_level: int,
    timeout: aiohttp.ClientTimeout,
) -> RequestResult:
    """
    Fire one streaming inference request and record timing.

    The Ollama streaming protocol:
      POST /api/generate  {"model": "...", "prompt": "...", "stream": true}
      Response: NDJSON lines, each a JSON object.
        - Intermediate chunks: {"model":..., "response":"<token>", "done":false}
        - Final chunk:         {"model":..., "response":"", "done":true,
                                "prompt_eval_count":<n>, "eval_count":<n>,
                                "eval_duration":<ns>}
    """
    result = RequestResult(prompt=prompt, concurrency_level=concurrency_level)
    url = f"{base_url}/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": True}

    request_start = time.perf_counter()

    try:
        async with session.post(url, json=payload, timeout=timeout) as response:
            response.raise_for_status()
            first_token_seen = False

            async for raw_line in response.content:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue

                chunk: dict[str, Any] = json.loads(line)

                # Capture TTFT on the very first non-empty token
                if not first_token_seen and chunk.get("response"):
                    result.ttft_ms = (time.perf_counter() - request_start) * 1000
                    first_token_seen = True

                if chunk.get("done"):
                    result.total_latency_ms = (
                        time.perf_counter() - request_start
                    ) * 1000
                    result.prompt_tokens = chunk.get("prompt_eval_count", 0)
                    result.completion_tokens = chunk.get("eval_count", 0)
                    result.compute_throughput()
                    break

    except asyncio.TimeoutError:
        result.error = "timeout"
    except aiohttp.ClientResponseError as e:
        result.error = f"http_{e.status}"
    except Exception as e:  # noqa: BLE001
        result.error = str(e)

    return result


async def _run_concurrency_level(
    base_url: str,
    model: str,
    prompts: list[str],
    concurrency: int,
    total_requests: int,
    timeout_seconds: int,
    progress: Progress,
    task_id: Any,
) -> tuple[list[RequestResult], float]:
    """
    Send `total_requests` requests with `concurrency` simultaneous coroutines.

    Returns (results, wall_clock_duration_ms).
    """
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    connector = aiohttp.TCPConnector(limit=concurrency + 5)

    results: list[RequestResult] = []

    async with aiohttp.ClientSession(connector=connector) as session:
        semaphore = asyncio.Semaphore(concurrency)

        async def bounded_request(prompt: str) -> RequestResult:
            async with semaphore:
                res = await _single_request(
                    session, base_url, model, prompt, concurrency, timeout
                )
                progress.advance(task_id)
                return res

        wall_start = time.perf_counter()
        results = await asyncio.gather(
            *[bounded_request(random.choice(prompts)) for _ in range(total_requests)]
        )
        wall_duration_ms = (time.perf_counter() - wall_start) * 1000

    return list(results), wall_duration_ms


async def _warmup(
    base_url: str,
    model: str,
    prompts: list[str],
    warmup_count: int,
    timeout_seconds: int,
) -> None:
    """
    Send warmup_count sequential requests that are excluded from results.

    Warming up ensures the model is loaded into memory and any one-time
    initialisation costs (tokeniser loading, KV-cache allocation) don't
    inflate the first measurement window — same rationale as JMeter's
    ramp-up period.
    """
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    async with aiohttp.ClientSession() as session:
        for i in range(warmup_count):
            await _single_request(
                session, base_url, model, random.choice(prompts), 0, timeout
            )


async def run_benchmark(config: dict) -> list[AggregatedMetrics]:
    """
    Main entry point: sweep all configured concurrency levels and return
    one AggregatedMetrics object per level.
    """
    ollama = config["ollama"]
    bench = config["benchmark"]
    prompts = config["prompts"]

    base_url = ollama["base_url"]
    model = ollama["model"]
    timeout = ollama["timeout_seconds"]
    concurrency_levels: list[int] = bench["concurrency_levels"]
    requests_per_level: int = bench["requests_per_level"]
    warmup_count: int = bench["warmup_requests"]

    print(f"\n  Model : {model}")
    print(f"  Host  : {base_url}")
    print(f"  Levels: {concurrency_levels}")
    print(f"  Req/level: {requests_per_level}\n")

    # Warm up once before the sweep begins
    print("  Running warm-up requests...")
    await _warmup(base_url, model, prompts, warmup_count, timeout)
    print("  Warm-up complete.\n")

    all_metrics: list[AggregatedMetrics] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
    ) as progress:
        for concurrency in concurrency_levels:
            total = requests_per_level
            task_id = progress.add_task(
                f"concurrency={concurrency:>2}  ({total} requests)", total=total
            )

            results, wall_ms = await _run_concurrency_level(
                base_url=base_url,
                model=model,
                prompts=prompts,
                concurrency=concurrency,
                total_requests=total,
                timeout_seconds=timeout,
                progress=progress,
                task_id=task_id,
            )

            metrics = aggregate(results, concurrency, wall_ms)
            all_metrics.append(metrics)

    return all_metrics
