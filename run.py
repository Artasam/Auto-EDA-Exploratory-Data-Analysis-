#!/usr/bin/env python3
"""
AutoEDA Pro — CLI Runner
Run the full pipeline from the command line.

Usage:
    python run.py --file data/example_dataset.csv
    python run.py --file data.csv --target churn --query "Explain this dataset"
    python run.py --generate-example          # generate + analyze example data
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text
from rich import box

console = Console()


def print_banner():
    banner = """
  ╔═══════════════════════════════════════════════════════╗
  ║           🧠  AutoEDA Pro  v1.0.0                     ║
  ║     Autonomous Data Analysis System                   ║
  ║     Powered by Groq LLMs + Multi-Agent Pipeline       ║
  ╚═══════════════════════════════════════════════════════╝"""
    console.print(banner, style="bold cyan")


def run_pipeline(args):
    from core.pipeline_runner import AutoEDAPipeline

    file_path = args.file
    target = args.target
    query = args.query

    console.print(f"\n📂 Loading: [bold]{file_path}[/bold]")

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    file_name = Path(file_path).name

    pipeline = AutoEDAPipeline(config_path=args.config)

    start = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    ) as progress:
        task = progress.add_task("🔄 Running AutoEDA Pipeline...", total=None)

        result = pipeline.run(
            file_bytes=file_bytes,
            file_name=file_name,
            target_column=target,
            natural_language_query=query,
        )
        progress.update(task, description="✅ Pipeline complete!")

    duration = time.time() - start

    # ---- Print Summary ----
    console.print()
    summary = result.get("summary", {})
    status = result.get("status", "unknown")

    status_style = "green" if status == "completed" else ("yellow" if status == "partial" else "red")
    console.print(Panel(
        f"[bold]Status:[/bold] [{status_style}]{status.upper()}[/{status_style}]  |  "
        f"[bold]Duration:[/bold] {round(duration, 1)}s  |  "
        f"[bold]Run ID:[/bold] {result.get('run_id')}",
        title="Pipeline Result",
        border_style="cyan",
    ))

    # Dataset metrics
    table = Table(box=box.ROUNDED, border_style="dim", title="📊 Dataset Metrics")
    table.add_column("Metric", style="bold")
    table.add_column("Value", style="cyan")

    raw = summary.get("raw_shape", [0, 0])
    clean = summary.get("cleaned_shape", [0, 0])
    table.add_row("Raw Shape", f"{raw[0]:,} rows × {raw[1]} cols" if raw else "N/A")
    table.add_row("Cleaned Shape", f"{clean[0]:,} rows × {clean[1]} cols" if clean else "N/A")
    table.add_row("Quality Score", f"{summary.get('data_quality_score', 0):.3f}")
    table.add_row("Target Column", summary.get("target_column") or "Not detected")
    table.add_row("Plots Generated", str(summary.get("plots_generated", 0)))
    table.add_row("Transformations", str(summary.get("total_transformations", 0)))
    console.print(table)

    # Agents table
    agent_table = Table(box=box.SIMPLE, title="🤖 Agent Results")
    agent_table.add_column("Agent")
    agent_table.add_column("Status")
    agent_table.add_column("Duration")

    for agent_name, agent_result in result.get("summary", {}).items():
        pass

    for name, ar in (result.get("summary", {}).get("agents_run", []) or []):
        pass

    # Agent results from state (via result dict)
    agents_run = summary.get("agents_run", [])
    console.print(f"\n🤖 [bold]Agents completed:[/bold] {', '.join(agents_run)}")

    # Insights
    insights = result.get("insights", {})
    human_summary = insights.get("human_summary", "")
    if human_summary:
        console.print()
        console.print(Panel(
            human_summary,
            title="🧠 AI-Generated Insights",
            border_style="green",
        ))

    # Baseline model
    bl = insights.get("baseline_model", {})
    if bl and "mean_score" in bl:
        console.print(
            f"\n📈 [bold]Baseline {bl.get('task','').title()} Model:[/bold] "
            f"{bl.get('model')} | "
            f"{bl.get('scoring')} = [green]{bl.get('mean_score', 0):.4f}[/green] "
            f"± {bl.get('std_score', 0):.4f}"
        )

    # Validation
    vr = result.get("validation", {})
    if vr:
        flags = vr.get("flags", [])
        qs = vr.get("quality_scores", {})
        delta = qs.get("delta", 0)
        delta_str = f"[green]+{delta:.3f}[/green]" if delta >= 0 else f"[red]{delta:.3f}[/red]"
        console.print(f"\n✅ [bold]Validation:[/bold] Quality {delta_str} | Missing reduced {vr.get('missing_values', {}).get('pct_reduction', 0):.1f}%")
        for flag in flags:
            style = "red" if "CRITICAL" in flag else "yellow"
            console.print(f"  [{style}]⚠ {flag}[/{style}]")

    # Output files
    console.print()
    report_paths = result.get("report_paths", {})
    if report_paths.get("html"):
        console.print(f"📄 [bold]HTML Report:[/bold] {report_paths['html']}")
    if report_paths.get("txt"):
        console.print(f"📝 [bold]Text Report:[/bold] {report_paths['txt']}")
    if Path("data/cleaned_v1.csv").exists():
        console.print(f"💾 [bold]Cleaned Data:[/bold] data/cleaned_v1.csv")
    if Path("reports/insights.json").exists():
        console.print(f"📊 [bold]Insights JSON:[/bold] reports/insights.json")

    plots = result.get("plot_paths", [])
    if plots:
        console.print(f"🖼  [bold]Plots ({len(plots)}):[/bold] artifacts/plots/")

    # Errors
    errors = summary.get("errors", [])
    if errors:
        console.print()
        for err in errors:
            console.print(f"[red]❌ {err}[/red]")

    console.print()


def main():
    print_banner()
    parser = argparse.ArgumentParser(
        description="AutoEDA Pro — Autonomous Data Analysis System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--file", "-f", type=str, help="Path to dataset (CSV/Excel/JSON)")
    parser.add_argument("--target", "-t", type=str, default=None, help="Target column name")
    parser.add_argument("--query", "-q", type=str, default=None, help="Natural language query")
    parser.add_argument("--config", "-c", type=str, default=None, help="Config file path")
    parser.add_argument("--generate-example", action="store_true", help="Generate example dataset and run")
    parser.add_argument("--api", action="store_true", help="Start FastAPI server")
    parser.add_argument("--ui", action="store_true", help="Start Streamlit UI")

    args = parser.parse_args()

    if args.api:
        import uvicorn
        console.print("[cyan]Starting AutoEDA Pro API server...[/cyan]")
        uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
        return

    if args.ui:
        import subprocess
        console.print("[cyan]Starting AutoEDA Pro Streamlit UI...[/cyan]")
        subprocess.run(["streamlit", "run", "ui/streamlit_app.py"])
        return

    if args.generate_example:
        console.print("[cyan]Generating example dataset...[/cyan]")
        sys.path.insert(0, "data")
        from data.generate_example import generate_messy_customer_dataset
        generate_messy_customer_dataset(n=2000, output_path="data/example_dataset.csv")
        args.file = "data/example_dataset.csv"
        args.target = "churn"
        if not args.query:
            args.query = "Explain this customer churn dataset and identify key risk factors"

    if not args.file:
        parser.print_help()
        console.print("\n[yellow]Tip: Use --generate-example to run a demo[/yellow]")
        sys.exit(1)

    if not Path(args.file).exists():
        console.print(f"[red]File not found: {args.file}[/red]")
        sys.exit(1)

    run_pipeline(args)


if __name__ == "__main__":
    main()
