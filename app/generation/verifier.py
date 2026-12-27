from app.schemas import Citation, QueryResponse

def verify_response(
    answer: str,
    citations: list[Citation],
    allowed_chunk_ids: set[str],
    max_retrieval_score: float,
    min_score_threshold: float,
    latency_ms: float,
) -> QueryResponse:
    if max_retrieval_score < min_score_threshold or not citations:
        return QueryResponse(
            answer="Insufficient evidence in the indexed documents to answer reliably.",
            citations=[],
            abstained=True,
            latency_ms=latency_ms,
        )

    valid_citations = [c for c in citations if c.chunk_id in allowed_chunk_ids]
    if not valid_citations:
        return QueryResponse(
            answer="Citations could not be verified against retrieved context.",
            citations=[],
            abstained=True,
            latency_ms=latency_ms,
        )

    return QueryResponse(
        answer=answer.strip(),
        citations=valid_citations,
        abstained=False,
        latency_ms=latency_ms,
    )