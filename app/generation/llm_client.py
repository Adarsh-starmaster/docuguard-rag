import json
import time
import httpx
from app.generation.prompt import SYSTEM_PROMPT, build_user_prompt
from app.ingestion.chunker import Chunk
from app.schemas import Citation


class LLMClient:
    def __init__(self, api_key: str, base_url: str, model: str, timeout_s: float = 30.0, max_retries: int = 2):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def generate_grounded(self, question: str, chunks: list[Chunk]) -> tuple[str, list[Citation], dict]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, chunks)},
            ],
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                    resp.raise_for_status()
                    body = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000
                content = body["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                citations = [Citation(**c) for c in parsed.get("citations", [])]
                usage = body.get("usage", {})
                usage["latency_ms"] = round(latency_ms, 2)
                return parsed.get("answer", ""), citations, usage
            except Exception as exc:
                last_err = exc
                if attempt == self.max_retries:
                    raise RuntimeError(f"LLM request failed after retries: {last_err}") from last_err