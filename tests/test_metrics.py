"""
Unit tests for benchmarks/metrics.py.

These tests require no running services — they validate the pure computation
layer in isolation, following the same principle as testing a k6 custom metric
extension without a load generator.
"""

import math
import pytest

from benchmarks.metrics import (
    RequestResult,
    compute_percentile_stats,
    aggregate,
    check_slo,
)


class TestComputePercentileStats:
    def test_basic_percentiles(self):
        values = list(range(1, 101))  # 1..100
        stats = compute_percentile_stats(values)
        assert stats.p50 == pytest.approx(50.5, abs=1)
        assert stats.p95 == pytest.approx(95.5, abs=1)
        assert stats.p99 == pytest.approx(99.01, abs=1)
        assert stats.min == 1.0
        assert stats.max == 100.0

    def test_empty_list_returns_nan(self):
        stats = compute_percentile_stats([])
        assert math.isnan(stats.p50)
        assert math.isnan(stats.p99)

    def test_single_value(self):
        stats = compute_percentile_stats([42.0])
        assert stats.p50 == 42.0
        assert stats.p99 == 42.0
        assert stats.std_dev == 0.0


class TestRequestResult:
    def test_succeeded_when_no_error(self):
        r = RequestResult(prompt="hi", concurrency_level=1)
        r.total_latency_ms = 100.0
        assert r.succeeded is True

    def test_failed_when_error_set(self):
        r = RequestResult(prompt="hi", concurrency_level=1, error="timeout")
        assert r.succeeded is False

    def test_compute_throughput(self):
        r = RequestResult(prompt="hi", concurrency_level=1)
        r.total_latency_ms = 2000.0   # 2 seconds
        r.completion_tokens = 50
        r.compute_throughput()
        assert r.tokens_per_second == pytest.approx(25.0)

    def test_compute_throughput_zero_tokens(self):
        r = RequestResult(prompt="hi", concurrency_level=1)
        r.total_latency_ms = 1000.0
        r.completion_tokens = 0
        r.compute_throughput()
        assert r.tokens_per_second == 0.0


class TestAggregate:
    def _make_result(self, latency_ms: float, ttft_ms: float, tps: float) -> RequestResult:
        r = RequestResult(prompt="test", concurrency_level=1)
        r.total_latency_ms = latency_ms
        r.ttft_ms = ttft_ms
        r.completion_tokens = int(tps * (latency_ms / 1000))
        r.tokens_per_second = tps
        return r

    def test_error_rate(self):
        good = self._make_result(100, 10, 20)
        bad = RequestResult(prompt="test", concurrency_level=1, error="timeout")
        m = aggregate([good, bad], concurrency_level=1, wall_clock_duration_ms=200)
        assert m.error_rate == pytest.approx(0.5)
        assert m.failed_requests == 1
        assert m.successful_requests == 1

    def test_rps_calculation(self):
        results = [self._make_result(500, 50, 20) for _ in range(10)]
        # 10 requests in 1 second wall clock = 10 RPS
        m = aggregate(results, concurrency_level=5, wall_clock_duration_ms=1000)
        assert m.requests_per_second == pytest.approx(10.0)


class TestCheckSlo:
    def _make_metrics(self, p95_ms: float, p99_ms: float, mean_tps: float):
        results = []
        for _ in range(20):
            r = RequestResult(prompt="test", concurrency_level=1)
            r.total_latency_ms = p95_ms  # force all values equal for predictability
            r.ttft_ms = 100.0
            r.tokens_per_second = mean_tps
            r.completion_tokens = 10
            results.append(r)
        return aggregate(results, 1, wall_clock_duration_ms=5000)

    def test_no_violations_when_within_slo(self):
        m = self._make_metrics(p95_ms=5000, p99_ms=5000, mean_tps=10)
        violations = check_slo(m, {"p95_latency_ms": 10000, "p99_latency_ms": 20000, "min_throughput_tps": 5})
        assert violations == []

    def test_p95_violation_detected(self):
        m = self._make_metrics(p95_ms=15000, p99_ms=15000, mean_tps=10)
        violations = check_slo(m, {"p95_latency_ms": 10000})
        assert any("p95" in v for v in violations)

    def test_throughput_violation_detected(self):
        m = self._make_metrics(p95_ms=5000, p99_ms=5000, mean_tps=1)
        violations = check_slo(m, {"min_throughput_tps": 5})
        assert any("throughput" in v for v in violations)
