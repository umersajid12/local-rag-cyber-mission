"""Deterministic mock LLM client for unit tests (no network, no model).

Returns caller-supplied canned JSON. Useful for testing the experiment runner
and downstream evaluator without Ollama.
"""

from __future__ import annotations

from collections.abc import Callable

from missionrag.llm.base import GenerationResult
from missionrag.llm.config import GenerationConfig


class MockLLMClient:
    """A scripted LLM client.

    Parameters
    ----------
    responder:
        Callable ``(prompt) -> json_string``. Defaults to an empty answer.
    model_tag / digest:
        Reported in the GenerationResult.
    """

    def __init__(
        self,
        responder: Callable[[str], str] | None = None,
        model_tag: str = "mock-model",
        digest: str = "sha256:mock",
    ) -> None:
        self._responder = responder or (
            lambda _p: '{"affected_missions": [], "dependency_path": [], "explanation": ""}'
        )
        self._model_tag = model_tag
        self._digest = digest

    def health(self) -> bool:
        return True

    def model_digest(self) -> str | None:
        return self._digest

    def generate(
        self,
        prompt: str,
        response_schema: dict,
        generation_config: GenerationConfig,
    ) -> GenerationResult:
        text = self._responder(prompt)
        return GenerationResult(
            text=text,
            model_tag=self._model_tag,
            model_digest=self._digest,
            generation_latency_ms=0.0,
            prompt_eval_count=len(prompt.split()),
            eval_count=len(text.split()),
            options=generation_config.as_dict(),
        )
