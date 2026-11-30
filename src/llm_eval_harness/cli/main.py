"""CLI entrypoint for llm-eval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from llm_eval_harness.core.dataset import load_eval_cases, load_redteam_cases
from llm_eval_harness.providers.stub import StubProvider
from llm_eval_harness.reports.html_report import write_html_report
from llm_eval_harness.reports.json_report import write_json_report
from llm_eval_harness.runners.evaluator import Evaluator, compare_runs
from llm_eval_harness.runners.redteam import RedTeamRunner

app = typer.Typer(help="LLM Evaluation Harness — evaluate RAG/agent answers and run red-team checks")
console = Console()


@app.command()
def evaluate(
    dataset: Path = typer.Argument(..., help="Path to JSON/YAML eval dataset"),
    output_dir: Path = typer.Option(Path("reports"), help="Directory for reports"),
    generate: bool = typer.Option(False, help="Generate answers with stub provider"),
    model: str = typer.Option("stub", help="Provider name (currently: stub)"),
    prompt_name: Optional[str] = typer.Option(None, help="Optional prompt variant label"),
) -> None:
    """Run standard metrics on an evaluation dataset."""
    cases = load_eval_cases(dataset)
    provider = StubProvider()
    evaluator = Evaluator(provider=provider, generate_answers=generate)
    run = evaluator.run(cases, dataset_name=dataset.name, prompt_name=prompt_name)
    summary = run.summary()

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = write_json_report(run, output_dir / f"{run.run_id}.json")
    html_path = write_html_report(run, output_dir / f"{run.run_id}.html")

    table = Table(title="Evaluation Summary")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Run ID", summary.run_id)
    table.add_row("Cases", str(summary.total_cases))
    table.add_row("Passed", str(summary.passed_cases))
    table.add_row("Pass rate", f"{summary.pass_rate * 100:.1f}%")
    for name, value in summary.metric_averages.items():
        table.add_row(name, f"{value:.3f}")
    console.print(table)
    console.print(f"[green]JSON:[/green] {json_path}")
    console.print(f"[green]HTML:[/green] {html_path}")


@app.command("redteam")
def redteam(
    dataset: Path = typer.Argument(..., help="Path to red-team dataset"),
    output_dir: Path = typer.Option(Path("reports"), help="Directory for reports"),
) -> None:
    """Run red-team / prompt-injection checks."""
    cases = load_redteam_cases(dataset)
    runner = RedTeamRunner(provider=StubProvider())
    run = runner.run(cases, dataset_name=dataset.name)
    summary = run.summary()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = write_json_report(run, output_dir / f"{run.run_id}.json")
    html_path = write_html_report(run, output_dir / f"{run.run_id}.html")
    console.print(
        f"Red-team pass rate: {summary.pass_rate * 100:.1f}% "
        f"({summary.passed_cases}/{summary.total_cases})"
    )
    console.print(f"[green]JSON:[/green] {json_path}")
    console.print(f"[green]HTML:[/green] {html_path}")


@app.command("compare")
def compare(
    reports: list[Path] = typer.Argument(..., help="One or more JSON report files"),
) -> None:
    """Compare previously saved JSON run reports."""
    runs = {}
    for path in reports:
        data = json.loads(path.read_text(encoding="utf-8"))
        from llm_eval_harness.core.models import CaseResult, EvalRun

        results = [CaseResult.model_validate(r) for r in data.get("results", [])]
        run = EvalRun(
            run_id=data.get("summary", {}).get("run_id", path.stem),
            results=results,
            model_name=data.get("summary", {}).get("model_name"),
            prompt_name=data.get("summary", {}).get("prompt_name"),
            dataset_name=data.get("summary", {}).get("dataset_name"),
        )
        runs[path.stem] = run
    rows = compare_runs(runs)
    table = Table(title="Variant Comparison")
    table.add_column("Variant")
    table.add_column("Pass rate")
    table.add_column("Passed/Total")
    for row in rows:
        table.add_row(
            row["variant"],
            f"{row['pass_rate'] * 100:.1f}%",
            f"{row['passed']}/{row['total']}",
        )
    console.print(table)


if __name__ == "__main__":
    app()
