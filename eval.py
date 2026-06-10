import json
from pathlib import Path
from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer
from store import VectorStore
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from config import EMBED_MODEL, GOLDEN_SET_PATH

console = Console()


@dataclass
class EvalResult:
    question: str
    expected_source: str
    expected_keywords: list[str]
    hit: bool = False
    reciprocal_rank: float = 0.0
    best_score: float = 0.0
    retrieved_sources: list[str] = field(default_factory=list)


def load_golden_set(path: Path) -> list[dict]:
    if not path.exists():
        console.print(f"[red]Golden set not found at {path}[/red]")
        console.print("Run: [bold]uv run python eval.py init[/bold] to create a template")
        raise SystemExit(1)
    return json.loads(path.read_text())


def check_hit(chunks: list[dict], expected_source: str, expected_keywords: list[str]) -> tuple[bool, float]:
    """Check if any retrieved chunk is from the right source and contains expected keywords."""
    for rank, chunk in enumerate(chunks, 1):
        source_match = expected_source.lower() in chunk["metadata"]["source"].lower()
        keyword_match = any(
            kw.lower() in chunk["text"].lower()
            for kw in expected_keywords
        )
        if source_match and keyword_match:
            return True, 1.0 / rank
    return False, 0.0


def run_eval(top_k: int = 5) -> list[EvalResult]:
    golden = load_golden_set(GOLDEN_SET_PATH)
    model = SentenceTransformer(EMBED_MODEL)
    store = VectorStore()

    if store.count() == 0:
        console.print("[red]Vector store is empty. Run ingest first.[/red]")
        raise SystemExit(1)

    results = []

    for item in golden:
        query_vector = model.encode(item["question"], normalize_embeddings=True).tolist()
        chunks = store.query(query_vector, top_k=top_k)

        hit, rr = check_hit(chunks, item["expected_source"], item["expected_keywords"])
        best_score = chunks[0]["score"] if chunks else 0.0
        retrieved_sources = [c["metadata"]["source"] for c in chunks]

        results.append(EvalResult(
            question=item["question"],
            expected_source=item["expected_source"],
            expected_keywords=item["expected_keywords"],
            hit=hit,
            reciprocal_rank=rr,
            best_score=best_score,
            retrieved_sources=retrieved_sources,
        ))

    return results


def print_report(results: list[EvalResult]):
    hit_rate = sum(r.hit for r in results) / len(results)
    mrr = sum(r.reciprocal_rank for r in results) / len(results)
    avg_score = sum(r.best_score for r in results) / len(results)

    # Summary panel
    summary = (
        f"[bold]Queries evaluated:[/bold] {len(results)}\n"
        f"[bold]Hit Rate:[/bold]          [{'green' if hit_rate >= 0.7 else 'red'}]{hit_rate:.2%}[/]\n"
        f"[bold]MRR:[/bold]               [{'green' if mrr >= 0.6 else 'red'}]{mrr:.3f}[/]\n"
        f"[bold]Avg Similarity:[/bold]    {avg_score:.3f}"
    )
    console.print(Panel(summary, title="[bold]Retrieval Eval Report[/bold]", border_style="yellow"))

    # Per-query table
    table = Table(box=box.SIMPLE, header_style="bold")
    table.add_column("Question", width=35)
    table.add_column("Hit", width=4)
    table.add_column("RR", width=5)
    table.add_column("Score", width=5)
    table.add_column("Retrieved From", width=25)

    for r in results:
        table.add_row(
            r.question[:33] + ".." if len(r.question) > 33 else r.question,
            "[green]✓[/green]" if r.hit else "[red]✗[/red]",
            f"{r.reciprocal_rank:.2f}",
            f"{r.best_score:.3f}",
            ", ".join(set(r.retrieved_sources))[:25],
        )

    console.print(table)


def create_template():
    """Write a golden set template the user can fill in."""
    template = [
        {
            "question": "What is the main topic of this document?",
            "expected_source": "your_filename.txt",
            "expected_keywords": ["keyword1", "keyword2"]
        },
        {
            "question": "Add your second question here",
            "expected_source": "your_filename.txt",
            "expected_keywords": ["keyword3", "keyword4"]
        }
    ]
    GOLDEN_SET_PATH.write_text(json.dumps(template, indent=2))
    console.print(f"[green]Template written to {GOLDEN_SET_PATH}[/green]")
    console.print("Edit it with real questions and keywords from your documents, then run:")
    console.print("[bold]uv run python eval.py[/bold]")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "init":
        create_template()
    else:
        results = run_eval()
        print_report(results)