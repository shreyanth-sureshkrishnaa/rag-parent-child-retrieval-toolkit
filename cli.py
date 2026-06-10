import typer
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich import box

app = typer.Typer(help="RAG Evaluation and Retrieval Toolkit")
console = Console()


@app.command()
def download():
    """Download the reference academic papers for evaluation."""
    from download_docs import download_papers
    download_papers()


@app.command()
def ingest(folder: str = typer.Argument("./docs", help="Folder containing .txt, .md, or .pdf files")):
    """Ingest documents from a folder into the vector store."""
    from ingest import ingest_folder
    ingest_folder(folder)



@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of chunks to retrieve"),
    show_chunks: bool = typer.Option(False, "--chunks", "-c", help="Show retrieved chunks"),
):
    """Ask a question against your ingested documents."""
    from query import query

    with console.status("[bold]Retrieving and generating...[/bold]"):
        result = query(question, top_k=top_k)

    console.print(Panel(
        Markdown(result["answer"]),
        title="[bold green]Answer[/bold green]",
        border_style="green",
    ))

    if show_chunks:
        table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
        table.add_column("Score", style="cyan", width=6)
        table.add_column("Source", style="yellow", width=20)
        table.add_column("Chunk", style="white")

        for chunk in result["chunks"]:
            table.add_row(
                f"{chunk['score']:.3f}",
                chunk["metadata"]["source"],
                chunk["text"][:120] + "...",
            )

        console.print(Panel(table, title="[bold blue]Retrieved Chunks[/bold blue]", border_style="blue"))


@app.command()
def status():
    """Show how many chunks are in the vector store."""
    from store import VectorStore
    store = VectorStore()
    count = store.count()
    console.print(Panel(
        f"[bold]{count}[/bold] chunks indexed",
        title="Vector Store Status",
        border_style="yellow",
    ))


@app.command()
def reset():
    """Wipe the vector store."""
    from store import VectorStore
    confirm = typer.confirm("This will delete all indexed documents. Are you sure?")
    if confirm:
        VectorStore().reset()
        console.print("[red]Vector store cleared.[/red]")

@app.command()
def eval(
    top_k: int = typer.Option(5, "--top-k", "-k"),
    init: bool = typer.Option(False, "--init", help="Create a golden set template"),
):
    """Evaluate retrieval quality against a golden test set."""
    import eval as eval_module
    if init:
        eval_module.create_template()
    else:
        results = eval_module.run_eval(top_k=top_k)
        eval_module.print_report(results)

if __name__ == "__main__":
    app()