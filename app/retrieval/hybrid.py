from rank_bm25 import BM25Okapi
from app.ingestion.chunker import Chunk
from app.retrieval.vector_store import InMemoryVectorStore


class HybridRetriever:
    def __init__(self, vector_store: InMemoryVectorStore) -> None:
        self.vector_store = vector_store
        self._bm25: BM25Okapi | None = None
        self._corpus_ids: list[str] = []
        self._rebuild_bm25()

    def _tokenize(self, text: str) -> list[str]:
        return [tok.lower() for tok in text.split() if tok.strip()]

    def _rebuild_bm25(self) -> None:
        chunks = self.vector_store.chunks
        if not chunks:
            self._bm25 = None
            self._corpus_ids = []
            return
        self._corpus_ids = [c.chunk_id for c in chunks]
        self._bm25 = BM25Okapi([self._tokenize(c.text) for c in chunks])

    def retrieve(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[tuple[Chunk, float]]:
        if len(self._corpus_ids) != len(self.vector_store.chunks):
            self._rebuild_bm25()

        dense_hits = self.vector_store.search(query_embedding, top_k=top_k * 2)
        scores: dict[str, float] = {}
        chunk_map: dict[str, Chunk] = {}
        max_dense = max((s for _, s in dense_hits), default=0.0)

        for rank, (chunk, _) in enumerate(dense_hits, start=1):
            chunk_map[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

        if self._bm25 is not None:
            bm25_scores = self._bm25.get_scores(self._tokenize(query))
            top_bm25 = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[: top_k * 2]
            for rank, idx in enumerate(top_bm25, start=1):
                chunk = self.vector_store.chunks[idx]
                chunk_map[chunk.chunk_id] = chunk
                scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        # Blend normalized RRF with top dense similarity so threshold checks remain meaningful
        return [(chunk_map[cid], max(rrf_score, max_dense if rank == 0 else rrf_score)) for rank, (cid, rrf_score) in enumerate(ranked)]