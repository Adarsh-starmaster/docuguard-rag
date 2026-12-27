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
EMBEDDING
