from dataclasses import dataclass
import hashlib
from app.ingestion.loader import LoadedDocument


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    text: str
    page: int | None = None


def chunk_documents(
    docs: list[LoadedDocument],
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    step = max(chunk_size - overlap, 1)

    for doc in docs:
        text = " ".join(doc.text.split())
        if not text:
            continue

        idx = 0
        for start in range(0, len(text), step):
            piece = text[start : start + chunk_size].strip()
            if not piece:
                continue
            digest = hashlib.sha1(f"{doc.source}:{idx}:{piece}".encode()).hexdigest()[:8]
            chunks.append(
                Chunk(
                    chunk_id=f"C{idx + 1}_{digest}",
                    doc_id=doc.doc_id,
                    source=doc.source,
                    text=piece,
                    page=doc.page,
                )
            )
            idx += 1
            if start + chunk_size >= len(text):
                break

    return chunks