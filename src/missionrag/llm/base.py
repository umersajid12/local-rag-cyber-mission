"""LLM client interface and result type (Milestone 5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from missionrag.llm.config import GenerationConfig


@dataclass
class GenerationResult:
    """Everything returned from a single LLM generation call."""

    text: str                        # raw model output (should be JSON)
    model_tag: str
    model_digest: str | None = None
    generation_latency_ms: float = 0.0
    prompt_eval_count: int | None = None   # prompt tokens (if reported)
    eval_count: int | None = None          # output tokens (if reported)
    options: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


@runtime_checkable
class LLMClient(Protocol):
    """Common interface for local LLM inference backends."""

    def health(self) -> bool:
        """Return True if the backend is reachable and the model is available."""
        ...

    def model_digest(self) -> str | None:
        """Return the resolved model digest (not just the tag), if available."""
        ...

    def generate(
        self,
        prompt: str,
        response_schema: dict,
        generation_config: GenerationConfig,
    ) -> GenerationResult:
        """Generate a schema-constrained response for the given prompt."""
        ...
