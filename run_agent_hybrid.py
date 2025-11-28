# run_agent_hybrid.py
from __future__ import annotations

import json
from typing import Dict, Any

import click
from rich.progress import track
from rich.console import Console

from agent.graph_hybrid import build_graph, AgentState


console = Console()


@click.command()
@click.option("--batch", "batch_path", required=True, type=click.Path(exists=True))
@click.option("--out", "out_path", required=True, type=click.Path())
def main(batch_path: str, out_path: str):
    """
    Run the Retail Analytics Copilot over a batch of questions.

    CLI contract (do not change):
        python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl
    """
    graph = build_graph()

    # Load all questions first
    with open(batch_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    total = len(lines)
    outputs = []

    console.print(f"[bold]Loaded {total} questions from {batch_path}[/bold]")

    # Progress bar always starts at 0% for this run
    for idx in track(range(total), description="Running hybrid agent", total=total):
        ln = lines[idx]
        item = json.loads(ln)
        qid = item["id"]
        question = item["question"]
        format_hint = item["format_hint"]

        # High-level hint before running the graph
        console.print(
            f"[cyan]Question {idx + 1}/{total}[/cyan] "
            f"[dim](id={qid}, format={format_hint})[/dim]"
        )
        console.print(f"[dim]→ {question}[/dim]")

        state: AgentState = {
            "id": qid,
            "question": question,
            "format_hint": format_hint,
            "repair_attempts": 0,
            "trace": [],
        }

        # Use qid as thread_id for stateful checkpointer
        result = graph.invoke(state, config={"configurable": {"thread_id": qid}})

        final_answer = result.get("final_answer")
        sql = result.get("sql", "")
        explanation = result.get("explanation", "")
        citations = result.get("citations", [])
        confidence = float(result.get("confidence", 0.7))
        route = result.get("route", "unknown")
        sql_error = result.get("sql_error", "")

        # Ensure final_answer matches format_hint type at serialization
        serialized_answer = final_answer
        if format_hint == "int" and not isinstance(final_answer, int):
            try:
                serialized_answer = int(final_answer)
            except Exception:
                serialized_answer = 0
        elif format_hint == "float" and not isinstance(final_answer, float):
            try:
                serialized_answer = float(final_answer)
            except Exception:
                serialized_answer = 0.0

        out_item: Dict[str, Any] = {
            "id": qid,
            "final_answer": serialized_answer,
            "sql": sql or "",
            "confidence": confidence,
            "explanation": explanation[:512],
            "citations": citations,
        }
        outputs.append(out_item)

        # Instant output of the answer in the terminal
        console.print(
            f"[yellow]Answer for [bold]{qid}[/bold]:[/yellow] "
            f"{serialized_answer} [dim](confidence={confidence:.2f}, route={route})[/dim]"
        )

        # High-level hint after finishing the question
        status_msg = (
            f"[green]Done[/green] id={qid} "
            f"[dim](route={route}, sql_error={'none' if not sql_error else 'yes'})[/dim]"
        )
        console.print(status_msg)
        console.print()  # blank line for readability

    # Write all outputs
    with open(out_path, "w", encoding="utf-8") as f:
        for o in outputs:
            f.write(json.dumps(o) + "\n")

    console.print(f"[bold green]All done.[/bold green] "
                  f"Wrote results to [underline]{out_path}[/underline]")


if __name__ == "__main__":
    main()
