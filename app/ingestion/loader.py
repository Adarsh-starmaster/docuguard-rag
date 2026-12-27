from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader


@dataclass
class LoadedDocument:
    doc_id: str
    source: str
    text: str
    page: int | None = None


def load_file(path: str | Path) -> list[LoadedDocument]:
    file_path = Path(path)
    doc_id = file_path.stem

    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))
        docs: list[LoadedDocument] = []
        for idx, page in enumerate(reader.pages, start=1):
            content = (page.extract_text() or "").strip()
            if content:
                docs.append(
                    LoadedDocument(
                        doc_id=doc_id,
                        source=f"{file_path.name}#p{idx}",
                        text=content,
                        page=idx,
                    )
                )
        return docs

    content = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not content:
        return []
    return [LoadedDocument(doc_id=doc_id, source=file_path.name, text=content)]