"""
Report generation: JSON and HTML outputs.

The JSON schema is intentionally flat so it can be ingested by:
  - A Prometheus pushgateway (one metric per key)
  - A Grafana JSON datasource plugin
  - A CI threshold checker (main.py)
  - Any downstream analytics pipeline

The HTML report uses Chart.js (CDN, no build step) to render:
  - A line chart of p50/p95/p99 latency vs concurrency
  - A bar chart of token throughput vs concurrency
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, BaseLoader

from benchmarks.metrics import AggregatedMetrics


# ---------------------------------------------------------------------------
# JSON Report
# ---------------------------------------------------------------------------

def _stats_to_dict(stats) -> dict:
    return {
        "p50_ms": round(stats.p50, 2),
        "p75_ms": round(stats.p75, 2),
        "p95_ms": round(stats.p95, 2),
        "p99_ms": round(stats.p99, 2),
        "mean_ms": round(stats.mean, 2),
        "min_ms": round(stats.min, 2),
        "max_ms": round(stats.max, 2),
        "std_dev_ms": round(stats.std_dev, 2),
    }


def build_json_report(
    metrics_list: list[AggregatedMetrics],
    config: dict,
    slo_violations: list[str],
) -> dict:
    levels = []
    for m in metrics_list:
        tps = m.throughput
        level = {
            "concurrency": m.concurrency_level,
            "total_requests": m.total_requests,
            "successful_requests": m.successful_requests,
            "failed_requests": m.failed_requests,
            "error_rate": round(m.error_rate, 4),
            "requests_per_second": round(m.requests_per_second, 3),
            "total_duration_ms": round(m.total_duration_ms, 2),
            "latency": _stats_to_dict(m.latency),
            "ttft": {k.replace("_ms", "_ms"): v for k, v in _stats_to_dict(m.ttft).items()},
            "throughput_tps": {
                "p50": round(tps.p50, 2),
                "p95": round(tps.p95, 2),
                "p99": round(tps.p99, 2),
                "mean": round(tps.mean, 2),
                "min": round(tps.min, 2),
                "max": round(tps.max, 2),
            },
        }
        levels.append(level)

    return {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": config["ollama"]["model"],
            "ollama_url": config["ollama"]["base_url"],
            "requests_per_level": config["benchmark"]["requests_per_level"],
        },
        "slo_violations": slo_violations,
        "passed_slo": len(slo_violations) == 0,
        "levels": levels,
    }


def write_json_report(report: dict, output_dir: str) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = path / f"benchmark_{timestamp}.json"
    file_path.write_text(json.dumps(report, indent=2))
    # Also overwrite a stable "latest" file for CI to reference
    (path / "benchmark_latest.json").write_text(json.dumps(report, indent=2))
    return file_path


# ---------------------------------------------------------------------------
# HTML Report
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>LLM Inference Benchmark Report</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.2/dist/chart.umd.min.js"></script>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f1117; color: #e2e8f0; margin: 0; padding: 24px; }
    h1 { color: #7c3aed; margin-bottom: 4px; }
    .subtitle { color: #64748b; font-size: 0.9rem; margin-bottom: 32px; }
    .meta { display: flex; gap: 24px; margin-bottom: 32px; flex-wrap: wrap; }
    .meta-card { background: #1e2130; border-radius: 8px; padding: 16px 20px; min-width: 160px; }
    .meta-card .label { font-size: 0.75rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
    .meta-card .value { font-size: 1.25rem; font-weight: 600; color: #a78bfa; margin-top: 4px; }
    .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-bottom: 32px; }
    .chart-box { background: #1e2130; border-radius: 8px; padding: 20px; }
    .chart-box h2 { font-size: 1rem; margin: 0 0 16px; color: #94a3b8; }
    canvas { max-height: 300px; }
    table { width: 100%; border-collapse: collapse; background: #1e2130; border-radius: 8px; overflow: hidden; }
    th { background: #2d3148; color: #94a3b8; font-size: 0.75rem; text-transform: uppercase; padding: 10px 16px; text-align: right; }
    th:first-child { text-align: left; }
    td { padding: 10px 16px; font-size: 0.85rem; text-align: right; border-top: 1px solid #2d3148; }
    td:first-child { text-align: left; font-weight: 600; color: #a78bfa; }
    .slo-pass { color: #34d399; font-weight: 600; }
    .slo-fail { color: #f87171; font-weight: 600; }
    .violation { background: #1f1010; border-left: 3px solid #f87171; padding: 8px 12px; margin: 6px 0; border-radius: 0 4px 4px 0; font-size: 0.85rem; }
    @media (max-width: 700px) { .charts { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <h1>LLM Inference Benchmark</h1>
  <p class="subtitle">Model: <strong>{{ meta.model }}</strong> &nbsp;|&nbsp; {{ meta.timestamp }} &nbsp;|&nbsp; {{ meta.requests_per_level }} req/level</p>

  <div class="meta">
    <div class="meta-card">
      <div class="label">SLO Status</div>
      <div class="value {% if passed_slo %}slo-pass{% else %}slo-fail{% endif %}">
        {% if passed_slo %}PASS{% else %}FAIL{% endif %}
      </div>
    </div>
    {% for level in levels %}
    <div class="meta-card">
      <div class="label">p95 @ c={{ level.concurrency }}</div>
      <div class="value">{{ (level.latency.p95_ms / 1000) | round(1) }}s</div>
    </div>
    {% endfor %}
  </div>

  {% if slo_violations %}
  <div style="margin-bottom: 24px;">
    <strong style="color:#f87171;">SLO Violations</strong>
    {% for v in slo_violations %}<div class="violation">{{ v }}</div>{% endfor %}
  </div>
  {% endif %}

  <div class="charts">
    <div class="chart-box">
      <h2>Latency Percentiles vs Concurrency (ms)</h2>
      <canvas id="latencyChart"></canvas>
    </div>
    <div class="chart-box">
      <h2>TTFT vs Concurrency (ms)</h2>
      <canvas id="ttftChart"></canvas>
    </div>
    <div class="chart-box">
      <h2>Token Throughput vs Concurrency (tokens/s)</h2>
      <canvas id="throughputChart"></canvas>
    </div>
    <div class="chart-box">
      <h2>Requests Per Second vs Concurrency</h2>
      <canvas id="rpsChart"></canvas>
    </div>
  </div>

  <table>
    <thead>
      <tr>
        <th>Concurrency</th>
        <th>p50 Lat (ms)</th>
        <th>p95 Lat (ms)</th>
        <th>p99 Lat (ms)</th>
        <th>p50 TTFT (ms)</th>
        <th>p95 TTFT (ms)</th>
        <th>Throughput (tps)</th>
        <th>RPS</th>
        <th>Error Rate</th>
      </tr>
    </thead>
    <tbody>
      {% for level in levels %}
      <tr>
        <td>{{ level.concurrency }}</td>
        <td>{{ level.latency.p50_ms | round(0) | int }}</td>
        <td>{{ level.latency.p95_ms | round(0) | int }}</td>
        <td>{{ level.latency.p99_ms | round(0) | int }}</td>
        <td>{{ level.ttft.p50_ms | round(0) | int }}</td>
        <td>{{ level.ttft.p95_ms | round(0) | int }}</td>
        <td>{{ level.throughput_tps.mean | round(1) }}</td>
        <td>{{ level.requests_per_second | round(2) }}</td>
        <td>{{ (level.error_rate * 100) | round(1) }}%</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <script>
    const labels = {{ concurrency_labels | tojson }};
    const palette = { p50: '#7c3aed', p95: '#f59e0b', p99: '#f87171', mean: '#34d399' };

    function makeChart(id, datasets, yLabel) {
      new Chart(document.getElementById(id), {
        type: 'line',
        data: { labels, datasets },
        options: {
          responsive: true,
          plugins: { legend: { labels: { color: '#94a3b8' } } },
          scales: {
            x: { ticks: { color: '#64748b' }, grid: { color: '#2d3148' } },
            y: { ticks: { color: '#64748b' }, grid: { color: '#2d3148' },
                 title: { display: true, text: yLabel, color: '#64748b' } }
          }
        }
      });
    }

    makeChart('latencyChart', [
      { label: 'p50', data: {{ p50_latency | tojson }}, borderColor: palette.p50, tension: 0.3, fill: false },
      { label: 'p95', data: {{ p95_latency | tojson }}, borderColor: palette.p95, tension: 0.3, fill: false },
      { label: 'p99', data: {{ p99_latency | tojson }}, borderColor: palette.p99, tension: 0.3, fill: false },
    ], 'ms');

    makeChart('ttftChart', [
      { label: 'p50 TTFT', data: {{ p50_ttft | tojson }}, borderColor: palette.p50, tension: 0.3, fill: false },
      { label: 'p95 TTFT', data: {{ p95_ttft | tojson }}, borderColor: palette.p95, tension: 0.3, fill: false },
    ], 'ms');

    makeChart('throughputChart', [
      { label: 'mean tps', data: {{ mean_tps | tojson }}, borderColor: palette.mean, tension: 0.3, fill: false },
    ], 'tokens/s');

    makeChart('rpsChart', [
      { label: 'RPS', data: {{ rps | tojson }}, borderColor: palette.p50, tension: 0.3, fill: false },
    ], 'req/s');
  </script>
</body>
</html>
"""


def build_html_report(report: dict) -> str:
    env = Environment(loader=BaseLoader())
    template = env.from_string(_HTML_TEMPLATE)

    levels = report["levels"]
    ctx = {
        "meta": report["meta"],
        "passed_slo": report["passed_slo"],
        "slo_violations": report["slo_violations"],
        "levels": levels,
        "concurrency_labels": [str(l["concurrency"]) for l in levels],
        "p50_latency": [l["latency"]["p50_ms"] for l in levels],
        "p95_latency": [l["latency"]["p95_ms"] for l in levels],
        "p99_latency": [l["latency"]["p99_ms"] for l in levels],
        "p50_ttft": [l["ttft"]["p50_ms"] for l in levels],
        "p95_ttft": [l["ttft"]["p95_ms"] for l in levels],
        "mean_tps": [l["throughput_tps"]["mean"] for l in levels],
        "rps": [l["requests_per_second"] for l in levels],
    }
    return template.render(**ctx)


def write_html_report(report: dict, output_dir: str) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    html = build_html_report(report)
    file_path = path / f"report_{timestamp}.html"
    file_path.write_text(html, encoding="utf-8")
    (path / "report_latest.html").write_text(html, encoding="utf-8")
    return file_path
