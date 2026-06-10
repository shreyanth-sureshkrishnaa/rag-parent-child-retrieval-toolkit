from sentence_transformers import SentenceTransformer
from store import VectorStore
import ollama


from config import EMBED_MODEL, LLM_MODEL, TOP_K

def embed_query(text: str, model: SentenceTransformer) -> list[float]:
    vector = model.encode(text, normalize_embeddings=True)
    return vector.tolist()


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join(
        f"[Source: {c['metadata']['source']}]\n{c['metadata'].get('parent', c['text'])}"
        for c in chunks
    )
    return f"""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't have enough information to answer that."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""


def query(question: str, top_k: int = TOP_K) -> dict:
    model = SentenceTransformer(EMBED_MODEL)
    store = VectorStore()

    if store.count() == 0:
        return {"answer": "The vector store is empty. Run ingest.py first.", "chunks": []}

    query_vector = embed_query(question, model)
    chunks = store.query(query_vector, top_k=TOP_K)

    prompt = build_prompt(question, chunks)

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    return {
        "answer": response.message.content,
        "chunks": chunks,
    }


if __name__ == "__main__":
    import sys
    question = " ".join(sys.argv[1:]) or "What is this document about?"
    result = query(question)

    print("\n── ANSWER ──────────────────────────────")
    print(result["answer"])

    print("\n── SOURCES ─────────────────────────────")
    for i, chunk in enumerate(result["chunks"], 1):
        print(f"\n[{i}] {chunk['metadata']['source']} (score: {chunk['score']:.3f})")
        print(chunk["text"][:200] + "...")