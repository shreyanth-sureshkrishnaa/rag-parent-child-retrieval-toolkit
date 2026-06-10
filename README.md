# RAG Evaluation and Retrieval Toolkit

This project implements a parent-child Retrieval-Augmented Generation (RAG) pipeline designed for querying dense academic publications. It includes a layout-aware PDF processing engine and an evaluation framework to measure retrieval performance using standard metrics.

---

## Retrieval Strategy: Parent-Child Chunking

Standard RAG architectures suffer from a trade-off: small text chunks produce precise embeddings for retrieval, but lack context for generation; large text chunks capture context but dilute embedding representations.

This implementation decouples retrieval and generation by mapping child chunks to larger parent chunks:
1. **Child Chunks (512 words):** Embedded using `all-MiniLM-L6-v2` and indexed in ChromaDB for semantic search matching.
2. **Parent Chunks (1024 words):** Linked to child chunks via metadata. When a child chunk is retrieved, its parent chunk is fetched and passed to the LLM as the generation context.

---

## Directory Structure

*   `cli.py`: Entrypoint exposing pipeline tasks via Typer.
*   `config.py`: Central configurations for models, paths, and chunk parameters.
*   `download_docs.py`: Utility to download test-suite academic PDFs.
*   `ingest.py`: Hierarchical parser extracting and structuring document contents.
*   `store.py`: Client interface wrapper for ChromaDB.
*   `query.py`: Query embedding search and context synthesis using a local LLM.
*   `eval.py`: Evaluation metrics suite validating retrievals against a golden set.
*   `golden_set.json`: Ground-truth queries with keyword and source annotations.

---

## Installation and Setup

### Prerequisites
*   Python >= 3.12
*   Local [Ollama](https://ollama.com/) instance running

### 1. Model Verification
Ensure the reference LLM is pulled and running locally:
```bash
ollama run qwen2.5-coder:3b
```

### 2. Environment Setup
Clone the repository, create a virtual environment, and activate it:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Dependency Installation
Install required packages into your virtual environment:
```bash
pip install -e .
pip install PyMuPDF requests
```
*Note: Installs ChromaDB, FastAPI, Typer, Rich, Sentence-Transformers, PyMuPDF, and Requests.*

---

## Command Reference

All pipeline steps are coordinated using the CLI:

### 1. Download Reference Corpus
Download the baseline research papers used for testing:
```bash
python cli.py download
```
This saves the papers directly into the configured document directory.

### 2. Document Ingestion
Process, chunk, and index the papers into the Chroma vector database:
```bash
python cli.py ingest
```

### 3. Query the System
Run questions against the knowledge base:
```bash
python cli.py ask "How does ColBERT's late interaction mechanism work?" --chunks
```
Add the `--chunks` flag to display retrieval similarity scores and source filenames.

### 4. Evaluate Retrieval Quality
Run the evaluation suite to measure retrieval accuracy against the golden set:
```bash
python cli.py eval
```

---

## Evaluation Framework

Retrieval quality is measured against the ground-truth set in `golden_set.json` using two main metrics:

*   **Hit Rate:** The proportion of queries for which the correct document source containing key concepts is retrieved within the top $K$ results.
*   **Mean Reciprocal Rank (MRR):** Measures where the first relevant document appears in the retrieved results. Higher rank indices yield higher scores (e.g., first place = 1.0, second place = 0.5).
