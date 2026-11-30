"""LLM and generation configuration (Milestone 5).

Configuration-driven so the model name is never hard-coded in business logic.
Generation options are hashed so the experiment runner can detect when a run's
configuration changed (cache invalidation / resumability).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GenerationConfig:
    """Deterministic generation options passed to the LLM."""

    temperature: float = 0.0
    seed: int = 42
    num_predict: int = 256
    num_ctx: int = 8192
    top_p: float = 1.0

    def as_dict(self) -> dict:
        return asdict(self)

    def config_hash(self) -> str:
        """Stable short hash of the generation options."""
        raw = json.dumps(self.as_dict(), sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:16]


@dataclass(frozen=True)
class LLMConfig:
    """Which model to use and how to reach it."""

    provider: str = "ollama"
    model: str = "qwen3:4b-instruct"
    base_url: str = "http://localhost:11434"
    generation: GenerationConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.generation is None:
            object.__setattr__(self, "generation", GenerationConfig())

    @classmethod
    def from_dict(cls, d: dict) -> LLMConfig:
        gen_keys = {"temperature", "seed", "num_predict", "num_ctx", "top_p"}
        gen = GenerationConfig(
            **{k: v for k, v in d.items() if k in gen_keys and v is not None}
        )
        return cls(
            provider=d.get("provider", "ollama"),
            model=d.get("model", "qwen3:4b-instruct"),
            base_url=d.get("base_url", "http://localhost:11434"),
            generation=gen,
        )

    def as_dict(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "generation": self.generation.as_dict(),
        }
