import chromadb
from chromadb.config import Settings
from config import CHROMA_DIR, COLLECTION_NAME, DISTANCE_METRIC


class VectorStore:
    def __init__(self, path: str = str(CHROMA_DIR), collection: str = COLLECTION_NAME):
        self.client = chromadb.PersistentClient(
            path=path,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": DISTANCE_METRIC},
        )

    def add(self, chunks: list[str], embeddings: list[list[float]], metadatas: list[dict]):
        ids = [f"chunk_{self.collection.count()}_{i}" for i in range(len(chunks))]
        self.collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

    def query(self, embedding: list[float], top_k: int = 5) -> list[dict]:
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({"text": doc, "metadata": meta, "score": 1 - dist})
        return chunks

    def count(self) -> int:
        return self.collection.count()

    def reset(self):
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": DISTANCE_METRIC},
        )