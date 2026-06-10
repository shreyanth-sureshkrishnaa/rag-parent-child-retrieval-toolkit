from pathlib import Path
from sentence_transformers import SentenceTransformer
import fitz
from store import VectorStore
from config import CHUNK_SIZE, CHUNK_OVERLAP, EMBED_MODEL, DOCS_DIR


PARENT_SIZE = 1024
CHILD_SIZE  = 512
CHILD_OVERLAP = 16


def load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_pdf(path: Path) -> str:
    doc = fitz.open(str(path))
    pages = []
    for page in doc:
        text = page.get_text("text")
        pages.append(text)
    doc.close()
    return "\n\n".join(pages)


def load_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return load_pdf(path)
    return load_txt(path)


def make_chunks(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunk = " ".join(words[start : start + size])
        chunks.append(chunk)
        start += size - overlap
    return chunks


def make_parent_child(text: str) -> list[dict]:
    """
    Returns a list of child chunks, each carrying its parent text as metadata.
    Child chunks are what get embedded and retrieved.
    Parent text is what gets sent to the LLM.
    """
    parents = make_chunks(text, PARENT_SIZE, CHUNK_OVERLAP)
    pairs = []
    for p_idx, parent in enumerate(parents):
        children = make_chunks(parent, CHILD_SIZE, CHILD_OVERLAP)
        for c_idx, child in enumerate(children):
            pairs.append({
                "child":    child,
                "parent":   parent,
                "p_idx":    p_idx,
                "c_idx":    c_idx,
            })
    return pairs


def embed(texts: list[str], model: SentenceTransformer) -> list[list[float]]:
    vectors = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    return vectors.tolist()


def ingest_file(path: Path, store: VectorStore, model: SentenceTransformer):
    print(f"Loading {path.name}...")
    text = load_document(path)
    pairs = make_parent_child(text)
    print(f"  {len(pairs)} child chunks from {len(set(p['p_idx'] for p in pairs))} parents")

    children   = [p["child"]  for p in pairs]
    metadatas  = [
        {
            "source":   path.name,
            "parent":   p["parent"],
            "p_idx":    p["p_idx"],
            "c_idx":    p["c_idx"],
        }
        for p in pairs
    ]

    embeddings = embed(children, model)
    store.add(children, embeddings, metadatas)
    print(f"  Stored in vector database")


def ingest_folder(folder: Path | str = DOCS_DIR):
    folder = Path(folder)
    store = VectorStore()
    model = SentenceTransformer(EMBED_MODEL)
    exts  = ("**/*.txt", "**/*.md", "**/*.pdf")
    docs  = [p for ext in exts for p in folder.glob(ext)]

    if not docs:
        print(f"No documents found in {folder}")
        return

    print(f"Found {len(docs)} document(s)\n")
    for path in docs:
        ingest_file(path, store, model)

    print(f"\nDone. Total chunks in store: {store.count()}")


if __name__ == "__main__":
    ingest_folder()