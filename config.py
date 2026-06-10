from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
DOCS_DIR        = BASE_DIR / "docs"
CHROMA_DIR      = BASE_DIR / "chroma_db"
GOLDEN_SET_PATH = BASE_DIR / "golden_set.json"

# ── Vector store ─────────────────────────────────────────────────────────
COLLECTION_NAME = "rag-ai"
DISTANCE_METRIC = "cosine"

# ── Chunking ─────────────────────────────────────────────────────────────
CHUNK_SIZE      = 512   # words per chunk
CHUNK_OVERLAP   = 64    # word overlap between consecutive chunks

# ── Embedding ────────────────────────────────────────────────────────────
EMBED_MODEL     = "all-MiniLM-L6-v2"

# ── Generation ───────────────────────────────────────────────────────────
LLM_MODEL       = "qwen2.5-coder:3b"
TOP_K           = 5