import requests
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, DownloadColumn, TransferSpeedColumn, TimeRemainingColumn
from config import DOCS_DIR

console = Console()

PAPERS = {
    "AttentionIsAllYouNeed.pdf": "https://arxiv.org/pdf/1706.03762.pdf",
    "BERT-arxiv.pdf": "https://arxiv.org/pdf/1810.04805.pdf",
    "RAG-NLP.pdf": "https://arxiv.org/pdf/2005.11401.pdf",
    "ColBERT.pdf": "https://arxiv.org/pdf/2004.12832.pdf",
}

def download_papers(dest_dir: Path = DOCS_DIR):
    """
    Downloads the default corpus of evaluation academic papers to the specified directory.
    Uses rich to display a professional multi-file progress bar.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    console.print(f"[bold blue]Initiating download of academic corpus to {dest_dir.name}/...[/bold blue]\n")
    
    # We will use requests to stream download each file with a progress bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console
    ) as progress:
        
        for filename, url in PAPERS.items():
            file_path = dest_dir / filename
            
            # Check if file already exists
            if file_path.exists():
                # Let's verify it's not a broken 0-byte download
                if file_path.stat().st_size > 1000:
                    progress.console.print(f"[green]✔[/green] {filename} already exists (skipping)")
                    continue
            
            try:
                # Start stream request
                response = requests.get(url, stream=True, timeout=30)
                response.raise_for_status()
                
                total_size = int(response.headers.get("content-length", 0))
                
                # Add task to progress bar
                task_id = progress.add_task(filename, total=total_size)
                
                with open(file_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            progress.update(task_id, advance=len(chunk))
                            
                progress.console.print(f"[green]✔[/green] {filename} downloaded successfully")
                
            except Exception as e:
                progress.console.print(f"[red]✗[/red] Failed to download {filename}: {e}")
                # Clean up partial download
                if file_path.exists():
                    file_path.unlink()

if __name__ == "__main__":
    download_papers()
