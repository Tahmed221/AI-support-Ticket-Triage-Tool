"""Command-line entry point for the AI Support Ticket Triage Tool.

Usage:
    python main.py --generate       Generate 40 sample tickets → data/tickets.csv
    python main.py --report         Run triage and print a Rich table to the terminal
    streamlit run src/dashboard.py  Launch the web dashboard in a browser
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "tickets.csv"


def cmd_generate() -> None:
    """Generate sample ticket data and write it to data/tickets.csv."""
    from src.generate_data import generate_and_save

    generate_and_save()


def cmd_report() -> None:
    """Run triage on data/tickets.csv and print a colour-coded Rich table."""
    import io
    from rich.console import Console
    from rich.table import Table
    from rich import box

    from src.data_loader import load_tickets
    from src.classifier import RuleBasedClassifier, MLClassifier
    from src.sla import get_sla_target, is_within_sla

    # Force UTF-8 so Rich can render box-drawing characters on Windows
    console = Console(file=io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8"))

    if not DATA_PATH.exists():
        console.print(
            "[bold red]No ticket data found.[/bold red]  "
            "Run [bold]python main.py --generate[/bold] first."
        )
        sys.exit(1)

    tickets = load_tickets(DATA_PATH)

    rule_clf = RuleBasedClassifier()
    ml_clf = MLClassifier()
    ml_accuracy = ml_clf.train(tickets)
    rule_accuracy = rule_clf.evaluate(tickets)

    # ── Ticket table ──────────────────────────────────────────────────────────
    table = Table(
        title="AI Support Ticket Triage — Rule-based Classification",
        box=box.ROUNDED,
        show_lines=True,
    )
    table.add_column("ID", style="bold cyan", no_wrap=True)
    table.add_column("Subject", max_width=45)
    table.add_column("Category", style="magenta")
    table.add_column("Priority", justify="center")
    table.add_column("SLA Target", style="dim")
    table.add_column("SLA", justify="center")

    PRIORITY_COLOURS = {"P1": "bold red", "P2": "yellow", "P3": "green", "P4": "dim"}

    for t in tickets:
        cat, pri = rule_clf.classify(t)
        sla_label = get_sla_target(pri)
        within_sla = is_within_sla(t.timestamp, pri)
        sla_str = "[green]OK[/green]" if within_sla else "[red]![/red]"
        pri_str = f"[{PRIORITY_COLOURS.get(pri, '')}]{pri}[/{PRIORITY_COLOURS.get(pri, '')}]"

        table.add_row(
            t.ticket_id,
            t.subject[:60] + ("…" if len(t.subject) > 60 else ""),
            cat,
            pri_str,
            sla_label,
            sla_str,
        )

    console.print(table)

    # ── Accuracy summary ─────────────────────────────────────────────────────
    acc_table = Table(title="Classifier Accuracy (vs ground-truth labels)", box=box.SIMPLE)
    acc_table.add_column("Classifier")
    acc_table.add_column("Category Accuracy", justify="right")
    acc_table.add_row("Rule-based (keyword matching)", f"{rule_accuracy:.0%}")
    acc_table.add_row(
        "ML: TF-IDF + Logistic Regression (5-fold CV)", f"{ml_accuracy:.0%}"
    )
    console.print(acc_table)

    # ── Summary stats ────────────────────────────────────────────────────────
    total = len(tickets)
    p1_count = sum(1 for t in tickets if rule_clf.classify(t)[1] == "P1")
    within_count = sum(
        1 for t in tickets if is_within_sla(t.timestamp, rule_clf.classify(t)[1])
    )
    console.print(
        f"\n[bold]Summary:[/bold] {total} tickets | "
        f"[red]{p1_count} P1 critical[/red] | "
        f"SLA compliance {within_count}/{total} "
        f"({100 * within_count // total}%)\n"
    )
    console.print(
        "[dim]Tip: run [bold]streamlit run src/dashboard.py[/bold] "
        "for the interactive web dashboard.[/dim]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI Support Ticket Triage Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --generate\n"
            "  python main.py --report\n"
            "  streamlit run src/dashboard.py"
        ),
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate 40 sample tickets and save to data/tickets.csv",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Run triage and print a Rich table to the terminal",
    )
    args = parser.parse_args()

    if args.generate:
        cmd_generate()
    elif args.report:
        cmd_report()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
