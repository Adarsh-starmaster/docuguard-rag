import hashlib
import json
from pathlib import Path
import httpx


class EmbeddingClient:
    def __init__(self, api_key: str, base_url: str, model: str, cache_path: str):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, list[float]] = (
            json.loads(self.cache_path.read_text(encoding="utf-8"))
            if self.cache_path.exists()
            else {}
        )

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}:{text}".encode()).hexdigest()

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in texts if self._key(t) not in self._cache]
        if missing:
            headers = {"Authorization": f"Bearer {self.api_key}"}
            payload = {"model": self.model, "input": missing}
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(f"{self.base_url}/embeddings", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()["data"]
            for text, item in zip(missing, data):
                self._cache[self._key(text)] = item["embedding"]
            self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")

        return [self._cache[self._key(t)] for t in texts]