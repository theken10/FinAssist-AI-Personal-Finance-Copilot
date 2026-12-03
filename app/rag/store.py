import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import Settings
from app.rag.embeddings import Embedder


@dataclass
class Chunk:
    chunk_id: str  # "<doc_id>#<section-slug>" - this is the citation key
    doc_id: str
    title: str
    section: str
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, settings: Settings, embedder: Embedder) -> None:
        self.collection = settings.qdrant_collection
        self.embedder = embedder
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url)
        elif settings.qdrant_path:
            self.client = QdrantClient(path=settings.qdrant_path)
        else:
            self.client = QdrantClient(":memory:")

    def reset_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
        )

    def upsert(self, chunks: list[Chunk]) -> None:
        vectors = self.embedder.embed([f"{c.title} - {c.section}\n{c.text}" for c in chunks])
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)),
                vector=v,
                payload={
                    "chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title,
                    "section": c.section, "text": c.text,
                },
            )
            for c, v in zip(chunks, vectors)
        ]
        self.client.upsert(self.collection, points=points)

    def search(self, query: str, k: int) -> list[Hit]:
        vec = self.embedder.embed([query])[0]
        res = self.client.query_points(
            self.collection, query=vec, limit=k, with_payload=True
        ).points
        return [
            Hit(Chunk(p.payload["chunk_id"], p.payload["doc_id"], p.payload["title"],
                      p.payload["section"], p.payload["text"]), float(p.score))
            for p in res
        ]
