from app.generation.verifier import verify_response
from app.schemas import Citation


def test_abstains_on_low_score():
    res = verify_response(
        answer="Some answer",
        citations=[Citation(chunk_id="C1_abc", source="doc.pdf", quote="q")],
        allowed_chunk_ids={"C1_abc"},
        max_retrieval_score=0.1,
        min_score_threshold=0.25,
        latency_ms=12.0,
    )
    assert res.abstained is True
    assert res.citations == []


def test_filters_unverified_citations():
    res = verify_response(
        answer="Grounded claim",
        citations=[
            Citation(chunk_id="C9_fake", source="doc.pdf", quote="nope"),
            Citation(chunk_id="C1_real", source="doc.pdf", quote="yes"),
        ],
        allowed_chunk_ids={"C1_real"},
        max_retrieval_score=0.8,
        min_score_threshold=0.25,
        latency_ms=20.0,
    )
    assert res.abstained is False
    assert [c.chunk_id for c in res.citations] == ["C1_real"]