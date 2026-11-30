"""Ollama-backed LLM client with structured (schema-constrained) output.

Uses Ollama's ``/api/chat`` with ``format=<json schema>`` so the model returns
JSON conforming to the supplied schema, plus ``/api/version`` and ``/api/show``
for version and model-digest metadata.

The experiment runner talks to this through the :class:`LLMClient` protocol and
never touches HTTP details directly. ``httpx`` is imported lazily.
"""

from __future__ import annotations

import time

from missionrag.common.logging_setup import get_logger
from missionrag.llm.base import GenerationResult
from missionrag.llm.config import GenerationConfig

log = get_logger(__name__)


class OllamaModelUnavailableError(Exception):
    """Raised when the configured model is not installed in Ollama."""


class OllamaClient:
    """Talks to a local Ollama server."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._digest: str | None = None

    # ------------------------------------------------------------------
    def _client(self):
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover
            raise ImportError("httpx is required for OllamaClient") from exc
        return httpx.Client(base_url=self.base_url, timeout=600.0)

    # ------------------------------------------------------------------
    def version(self) -> str | None:
        try:
            with self._client() as c:
                r = c.get("/api/version")
                r.raise_for_status()
                return r.json().get("version")
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            log.warning("Could not get Ollama version: %s", exc)
            return None

    def _installed_models(self) -> list[str]:
        with self._client() as c:
            r = c.get("/api/tags")
            r.raise_for_status()
            return [m.get("name", "") for m in r.json().get("models", [])]

    def health(self) -> bool:
        """Reachable AND the configured model is installed."""
        try:
            models = self._installed_models()
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            log.error("Ollama not reachable at %s: %s", self.base_url, exc)
            return False
        # Ollama tags may append ":latest"; accept exact or prefix match.
        return any(m == self.model or m.split(":")[0] == self.model.split(":")[0]
                   for m in models)

    def model_digest(self) -> str | None:
        """Resolve the model digest (cached).

        Prefers /api/tags (which carries a stable ``digest`` per model across
        current Ollama versions); falls back to /api/show for older servers.
        """
        if self._digest is not None:
            return self._digest
        # 1) /api/tags — most reliable location for the model digest.
        try:
            with self._client() as c:
                r = c.get("/api/tags")
                r.raise_for_status()
                for m in r.json().get("models", []):
                    name = m.get("name", "")
                    if name == self.model or name.split(":")[0] == self.model.split(":")[0]:
                        digest = m.get("digest")
                        if digest:
                            self._digest = digest
                            return digest
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            log.warning("Could not resolve digest via /api/tags: %s", exc)
        # 2) Fallback: /api/show (older servers).
        try:
            with self._client() as c:
                r = c.post("/api/show", json={"name": self.model})
                r.raise_for_status()
                data = r.json()
            digest = (
                data.get("digest")
                or (data.get("details") or {}).get("digest")
                or (data.get("model_info") or {}).get("digest")
            )
            self._digest = digest
            return digest
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            log.warning("Could not resolve model digest: %s", exc)
            return None

    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        response_schema: dict,
        generation_config: GenerationConfig,
    ) -> GenerationResult:
        """Schema-constrained generation via /api/chat."""
        options = {
            "temperature": generation_config.temperature,
            "seed": generation_config.seed,
            "num_predict": generation_config.num_predict,
            "num_ctx": generation_config.num_ctx,
            "top_p": generation_config.top_p,
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": response_schema,  # structured output
            "options": options,
        }
        start = time.perf_counter()
        with self._client() as c:
            r = c.post("/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
        latency_ms = (time.perf_counter() - start) * 1000.0

        text = (data.get("message") or {}).get("content", "")
        return GenerationResult(
            text=text,
            model_tag=self.model,
            model_digest=self.model_digest(),
            generation_latency_ms=latency_ms,
            prompt_eval_count=data.get("prompt_eval_count"),
            eval_count=data.get("eval_count"),
            options=options,
            metadata={
                "total_duration": data.get("total_duration"),
                "done_reason": data.get("done_reason"),
            },
        )
