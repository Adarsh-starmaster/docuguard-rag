from pathlib import Path
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.config import settings
from app.generation.llm_client import LLMClient
from app.generation.verifier import verify_response
from app.ingestion.chunker import chunk_documents
from app.ingestion.loader import load_file
from app.retrieval.embeddings import EmbeddingClient
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.vector_store import InMemoryVectorStore
from app.schemas import QueryResponse

app = FastAPI(title="DocuGuard RAG")

vector_store = InMemoryVectorStore()
retriever = HybridRetriever(vector_store)
embedder = EmbeddingClient(
    api_key=settings.llm_api_key,
    base_url=settings.llm_base_url,
    model=settings.embedding_model,
    cache_path=settings.cache_path,
)
llm = LLMClient(
    api_key=settings.llm_api_key,
    base_url=settings.llm_base_url,
    model=settings.llm_model,
    timeout_s=settings.request_timeout_s,
    max_retries=settings.max_retries,
)


class IngestRequest(BaseModel):
    file_path: str


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "indexed_chunks": len(vector_store.chunks)}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    path = Path(req.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    docs = load_file(path)
    chunks = chunk_documents(docs, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    if not chunks:
        return {"ingested_chunks": 0}
    vectors = embedder.embed([c.text for c in chunks])
    vector_store.add(chunks, vectors)
    return {"ingested_chunks": len(chunks)}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    k = req.top_k or settings.top_k
    q_vec = embedder.embed([req.question])[0]
    hits = retriever.retrieve(req.question, q_vec, top_k=k)
    if not hits:
        return verify_response("", [], set(), 0.0, settings.min_retrieval_score, 0.0)

    chunks = [c for c, _ in hits]
    max_score = max(s for _, s in hits)
    answer, citations, usage = llm.generate_grounded(req.question, chunks)
    total_ms = (time.perf_counter() - t0) * 1000

    return verify_response(
        answer=answer,
        citations=citations,
        allowed_chunk_ids={c.chunk_id for c in chunks},
        max_retrieval_score=max_score,
        min_score_threshold=settings.min_retrieval_score,
        latency_ms=round(usage.get("latency_ms", total_ms), 2),
    )