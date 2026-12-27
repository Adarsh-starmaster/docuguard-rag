# DocuGuard RAG

Grounded document Q&A service using hybrid retrieval (dense embeddings + BM25 RRF),
schema-validated citations, and post-generation abstention checks.

## Run
export LLM_API_KEY="your_key"
uvicorn app.main:app --reload
pytest -q