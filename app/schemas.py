from pydantic import BaseModel, Field

class Citation(BaseModel):
    chunk_id: str
    source: str
    quote: str

class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    latency_ms: float