from app.ingestion.chunker import Chunk

SYSTEM_PROMPT = """You are a grounded document QA assistant.
Rules:
1. Answer ONLY using the provided context chunks.
2. Every factual claim must cite exact chunk_id values from the context.
3. If the context does not contain enough evidence, return answer="Insufficient evidence in the indexed documents." and citations=[].
4. Respond strictly as JSON matching: {"answer": string, "citations": [{"chunk_id": string, "source": string, "quote": string}]}
"""


def build_user_prompt(question: str, chunks: list[Chunk]) -> str:
    context_blocks = "\n\n".join(
        f"[{c.chunk_id}] (source={c.source})\n{c.text}" for c in chunks
    )
    return f"Context:\n{context_blocks}\n\nQuestion:\n{question}"