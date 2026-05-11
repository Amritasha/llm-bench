"""
Metrics computation: pure functions, no I/O.

Each RequestResult holds the raw timing data captured during a single inference
call. AggregatedMetrics summarises a batch of results into the statistics that
actually matter for SLO reporting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class RequestResult:
    """Raw timing data captured for a single inference request."""

    prompt: str
    concurrency_level: int

    # Timing in milliseconds
    ttft_ms: Optional[float] = None          # time from request send to first token
    total_latency_ms: Optional[float] = None # time from request send to last token

    # Token counts reported by Ollama in the final stream chunk
    prompt_tokens: int = 0
    completion_tokens: int = 0

    # Derived — calculated after result is complete
    tokens_per_second: float = 0.0

    error: Optional[str] = None

    @property
    def succeeded(self) -> bool:
        return self.error is None and self.total_latency_ms is not None

    def compute_throughput(self) -> None:
        """Compute tokens/s from Ollama's own token count and elapsed time."""
        if self.total_latency_ms and self.completion_tokens > 0:
            self.tokens_per_second = (
                self.completion_tokens / (self.total_latency_ms / 1000.0)
            )


@dataclass
class PercentileStats:
    p50: float
    p75: float
    p95: float
    p99: float
    mean: float
    min: float
    max: float
    std_dev: float


@dataclass
class AggregatedMetrics:
    """Summary statistics for one concurrency level."""

    concurrency_level: int
    total_requests: int
    successful_requests: int
    failed_requests: int

    latency: PercentileStats
    ttft: PercentileStats
    throughput: PercentileStats  # tokens/s distribution

    error_rate: float            # 0.0–1.0
    requests_per_second: float   # wall-clock throughput of the benchmark run
    total_duration_ms: float


def compute_percentile_stats(values: list[float]) -> PercentileStats:
    """
    Compute distribution statistics from a list of float measurements.

    Uses numpy's linear interpolation (same method as Grafana's histogram_quantile
    approximation for small sample sets).
    """
    if not values:
        nan = float("nan")
        return PercentileStats(nan, nan, nan, nan, nan, nan, nan, nan)

    arr = np.array(values, dtype=np.float64)
    return PercentileStats(
        p50=float(np.percentile(arr, 50)),
        p75=float(np.percentile(arr, 75)),
        p95=float(np.percentile(arr, 95)),
        p99=float(np.percentile(arr, 99)),
        mean=float(np.mean(arr)),
        min=float(np.min(arr)),
        max=float(np.max(arr)),
        std_dev=float(np.std(arr)),
    )


def aggregate(
    results: list[RequestResult],
    concurrency_level: int,
    wall_clock_duration_ms: float,
) -> AggregatedMetrics:
    """
    Aggregate a flat list of RequestResults into AggregatedMetrics.

    wall_clock_duration_ms is the elapsed time of the entire concurrent batch,
    not the sum of individual latencies — this gives the correct RPS figure.
    """
    succeeded = [r for r in results if r.succeeded]
    failed = [r for r in results if not r.succeeded]

    latency_values = [r.total_latency_ms for r in succeeded]
    ttft_values = [r.ttft_ms for r in succeeded if r.ttft_ms is not None]
    tps_values = [r.tokens_per_second for r in succeeded if r.tokens_per_second > 0]

    rps = (len(succeeded) / (wall_clock_duration_ms / 1000.0)) if wall_clock_duration_ms > 0 else 0.0

    return AggregatedMetrics(
        concurrency_level=concurrency_level,
        total_requests=len(results),
        successful_requests=len(succeeded),
        failed_requests=len(failed),
        latency=compute_percentile_stats(latency_values),
        ttft=compute_percentile_stats(ttft_values),
        throughput=compute_percentile_stats(tps_values),
        error_rate=len(failed) / len(results) if results else 0.0,
        requests_per_second=rps,
        total_duration_ms=wall_clock_duration_ms,
    )


def check_slo(metrics: AggregatedMetrics, slo_config: dict) -> list[str]:
    """
    Return a list of SLO violation messages. Empty list = all green.

    Supports per-concurrency-level SLO overrides under slo.per_level.<n> in
    the config — same concept as k6's per-scenario thresholds. Falls back to
    the global thresholds when no override is defined for the current level.
    """
    violations = []
    c = metrics.concurrency_level

    # Merge global defaults with any per-level override
    per_level = slo_config.get("per_level", {})
    level_cfg = per_level.get(c, per_level.get(str(c), {}))

    p95_threshold = level_cfg.get("p95_latency_ms", slo_config.get("p95_latency_ms", math.inf))
    p99_threshold = level_cfg.get("p99_latency_ms", slo_config.get("p99_latency_ms", math.inf))
    min_tps = level_cfg.get("min_throughput_tps", slo_config.get("min_throughput_tps", 0))

    if not math.isnan(metrics.latency.p95) and metrics.latency.p95 > p95_threshold:
        violations.append(
            f"[concurrency={c}] "
            f"p95 latency {metrics.latency.p95:.0f}ms > threshold {p95_threshold}ms"
        )

    if not math.isnan(metrics.latency.p99) and metrics.latency.p99 > p99_threshold:
        violations.append(
            f"[concurrency={c}] "
            f"p99 latency {metrics.latency.p99:.0f}ms > threshold {p99_threshold}ms"
        )

    if not math.isnan(metrics.throughput.mean) and metrics.throughput.mean < min_tps:
        violations.append(
            f"[concurrency={c}] "
            f"mean throughput {metrics.throughput.mean:.1f} tps < floor {min_tps} tps"
        )

    return violations
