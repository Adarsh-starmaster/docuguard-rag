# DocuGuard RAG

A grounded Document Q&A service built with **Python**, **FastAPI**, **Hybrid Retrieval (Dense Embeddings + BM25 RRF)**, **Pydantic schema validation**, and an automated **offline evaluation harness**.

DocuGuard RAG reduces ungrounded LLM responses by enforcing exact chunk citations, verifying citations against retrieved context, and automatically abstaining when retrieval confidence falls below a configurable threshold.

---

## Key Features

- **Document Ingestion:** Parses `.pdf`, `.md`, and `.txt` files with page and source metadata preservation.
- **Overlapping Chunking:** Splits documents into configurable character chunks with deterministic SHA-1 chunk IDs (`C{idx}_{hash}`).
- **Disk-Cached Embeddings:** Persists embeddings locally (`data/embedding_cache.json`) to avoid redundant API calls and reduce latency/cost.
- **Hybrid Retrieval (RRF):** Combines cosine-similarity dense vector search with **BM25** lexical search via Reciprocal Rank Fusion (RRF) for both semantic and exact-keyword queries.
- **Post-Generation Verifier:** Validates returned `chunk_id` citations against retrieved context using Pydantic schemas and abstains on low-evidence queries.
- **Observability:** Logs per-request latency (`latency_ms`) and token usage metadata.
- **Testing & Evaluation:** Includes `pytest` unit tests for guardrail verification and an evaluation script (`eval/run_eval.py`) measuring citation hit rate and abstention accuracy.

---

## Project Structure

```text
docuguard-rag/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI endpoints (/health, /ingest, /query)
│   ├── config.py            # Pydantic settings (.env loader)
│   ├── schemas.py           # Request/response schemas
│   ├── ingestion/
│   │   ├── loader.py        # PDF/Markdown/TXT parsers
│   │   └── chunker.py       # Overlapping chunking + deterministic IDs
│   ├── retrieval/
│   │   ├── embeddings.py    # OpenAI-compatible embedding client + disk cache
│   │   ├── vector_store.py  # Normalized NumPy cosine-similarity store
│   │   └── hybrid.py        # Dense + BM25 Reciprocal Rank Fusion
│   └── generation/
│       ├── prompt.py        # Strict grounding prompt + JSON schema rules
│       ├── llm_client.py    # LLM wrapper with retries + latency/usage logs
│       └── verifier.py      # Citation check + abstention guardrail
├── eval/
│   ├── dataset.jsonl        # Answerable + unanswerable evaluation queries
│   ├── run_eval.py          # Citation hit rate & abstention accuracy script
│   └── report.md            # Benchmark notes / ablation results
├── tests/
│   └── test_verifier.py     # Unit tests for verification & abstention logic
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone [https://github.com/Adarsh-starmaster/docuguard-rag.git](https://github.com/Adarsh-starmaster/docuguard-rag.git)
cd docuguard-rag
```

### 2. Create a virtual environment and install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and add your API credentials:

```env
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=[https://api.openai.com/v1](https://api.openai.com/v1)
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```

---

## Usage

### 1. Run Unit Tests
```bash
python -m pytest -q
```

### 2. Start the FastAPI Server
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Interactive Swagger UI is available at `http://127.0.0.1:8000/docs`.

### 3. API Endpoints

#### `GET /health`
Check server status and indexed chunk count:
```json
{
  "status": "ok",
  "indexed_chunks": 0
}
```

#### `POST /ingest`
Ingest a local `.pdf`, `.md`, or `.txt` file into the index.

**PowerShell:**
```powershell
$ingestBody = @{ file_path = "data/docs/hr_policy.txt" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri [http://127.0.0.1:8000/ingest](http://127.0.0.1:8000/ingest) -ContentType "application/json" -Body $ingestBody
```

**cURL:**
```bash
curl -X POST [http://127.0.0.1:8000/ingest](http://127.0.0.1:8000/ingest) \
  -H "Content-Type: application/json" \
  -d '{"file_path": "data/docs/hr_policy.txt"}'
```

#### `POST /query`
Ask a question against the indexed documents.

**PowerShell:**
```powershell
$queryBody = @{ question = "What is the minimum notice period required for termination?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri [http://127.0.0.1:8000/query](http://127.0.0.1:8000/query) -ContentType "application/json" -Body $queryBody
```

**cURL:**
```bash
curl -X POST [http://127.0.0.1:8000/query](http://127.0.0.1:8000/query) \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the minimum notice period required for termination?"}'
```

---

## Evaluation

1. Inspect generated chunk IDs for your indexed document:
```bash
python -c "from app.ingestion.loader import load_file; from app.ingestion.chunker import chunk_documents; [print(c.chunk_id, '|', c.source, '|', c.text[:80]) for c in chunk_documents(load_file('data/docs/hr_policy.txt'))]"
```

2. Update `expected_chunk_ids` in `eval/dataset.jsonl` (keep `[]` for unanswerable/out-of-scope prompts).

3. Run the evaluation harness against the running API:
```bash
python -c "import httpx; from types import SimpleNamespace; from eval.run_eval import evaluate; from app.schemas import Citation; run = lambda q: (lambda d: SimpleNamespace(abstained=d['abstained'], citations=[Citation(**c) for c in d['citations']]))(httpx.post('[http://127.0.0.1:8000/query](http://127.0.0.1:8000/query)', json={'question': q}, timeout=60).json()); print(evaluate('eval/dataset.jsonl', run))"
```

---

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, Pydantic, httpx
- **Retrieval & NLP:** NumPy (cosine similarity), `rank-bm25`, `pypdf`
- **Testing:** Pytest

## License

This project is open-source and available under the MIT License.
