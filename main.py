"""
LLM Inference Benchmarking Tool — CLI entry point.

Usage:
    python main.py                          # use default config
    python main.py --config my_config.yaml # custom config
    python main.py --concurrency 1 5 10    # override concurrency levels
    python main.py --ci                    # exit non-zero if SLOs breached (for CI)
"""

import asyncio
import sys
from pathlib import Path

import click
import yaml
from rich.console import Console
from rich.table import Table
from rich import box

from benchmarks.runner import run_benchmark
from benchmarks.metrics import check_slo
from benchmarks.reporter import build_json_report, write_json_report, write_html_report

console = Console()


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def print_summary_table(metrics_list, slo_violations: list[str]) -> None:
    table = Table(
        title="Benchmark Results",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Concurrency", justify="right")
    table.add_column("p50 Lat", justify="right")
    table.add_column("p95 Lat", justify="right")
    table.add_column("p99 Lat", justify="right")
    table.add_column("p50 TTFT", justify="right")
    table.add_column("Throughput", justify="right")
    table.add_column("RPS", justify="right")
    table.add_column("Errors", justify="right")

    violation_keys = {v.split("]")[0].lstrip("[") for v in slo_violations}

    for m in metrics_list:
        key = f"concurrency={m.concurrency_level}"
        style = "red" if key in violation_keys else ""

        def ms(val):
            if val != val:  # NaN
                return "N/A"
            return f"{val:,.0f}ms"

        table.add_row(
            str(m.concurrency_level),
            ms(m.latency.p50),
            ms(m.latency.p95),
            ms(m.latency.p99),
            ms(m.ttft.p50),
            f"{m.throughput.mean:.1f} tps",
            f"{m.requests_per_second:.2f}",
            f"{m.error_rate * 100:.1f}%",
            style=style,
        )

    console.print()
    console.print(table)


@click.command()
@click.option(
    "--config",
    default="config/benchmark_config.yaml",
    show_default=True,
    help="Path to YAML config file.",
)
@click.option(
    "--concurrency",
    multiple=True,
    type=int,
    help="Override concurrency levels (repeatable: --concurrency 1 --concurrency 5).",
)
@click.option(
    "--ci",
    is_flag=True,
    default=False,
    help="Exit with code 1 if any SLO is violated (for use in CI pipelines).",
)
@click.option(
    "--output-dir",
    default=None,
    help="Override output directory for reports.",
)
def main(config: str, concurrency: tuple, ci: bool, output_dir: str | None) -> None:
    cfg = load_config(config)

    if concurrency:
        cfg["benchmark"]["concurrency_levels"] = list(concurrency)

    if output_dir:
        cfg["reporting"]["output_dir"] = output_dir

    console.rule("[bold magenta]LLM Inference Benchmarking Tool[/bold magenta]")

    metrics_list = asyncio.run(run_benchmark(cfg))

    slo_violations: list[str] = []
    for m in metrics_list:
        slo_violations.extend(check_slo(m, cfg.get("slo", {})))

    print_summary_table(metrics_list, slo_violations)

    # Build and write reports
    report = build_json_report(metrics_list, cfg, slo_violations)
    out_dir = cfg["reporting"]["output_dir"]

    if cfg["reporting"].get("json_report", True):
        json_path = write_json_report(report, out_dir)
        console.print(f"\n  JSON report : [cyan]{json_path}[/cyan]")

    if cfg["reporting"].get("html_report", True):
        html_path = write_html_report(report, out_dir)
        console.print(f"  HTML report : [cyan]{html_path}[/cyan]")

    if slo_violations:
        console.print("\n[bold red]SLO VIOLATIONS:[/bold red]")
        for v in slo_violations:
            console.print(f"  [red]✗[/red] {v}")
        if ci:
            sys.exit(1)
    else:
        console.print("\n[bold green]  All SLOs passed.[/bold green]")

    console.print()


if __name__ == "__main__":
    main()
