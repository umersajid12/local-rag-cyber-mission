"""Local Sentence-Transformers embedding backend (Milestone 3).

* Configuration-driven model name (default all-MiniLM-L6-v2).
* CPU-only; no cloud APIs.
* Optional L2 normalization so an inner-product index behaves like cosine.
* The model is imported lazily so unit tests that don't embed don't pay the
  import/download cost, and the package remains importable without the extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from missionrag.common.logging_setup import get_logger

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

log = get_logger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for the embedding backend."""

    provider: str = "sentence-transformers"
    model: str = DEFAULT_MODEL
    revision: str | None = None
    normalize: bool = True
    batch_size: int = 64

    def as_dict(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "revision": self.revision,
            "normalize": self.normalize,
            "batch_size": self.batch_size,
        }

    @classmethod
    def from_dict(cls, d: dict) -> EmbeddingConfig:
        return cls(
            provider=d.get("provider", "sentence-transformers"),
            model=d.get("model", DEFAULT_MODEL),
            revision=d.get("revision"),
            normalize=d.get("normalize", True),
            batch_size=d.get("batch_size", 64),
        )


class SentenceTransformerEmbedder:
    """Wraps a SentenceTransformer model and returns numpy float32 embeddings."""

    def __init__(self, config: EmbeddingConfig | None = None, model=None) -> None:
        self.config = config or EmbeddingConfig()
        self._model = model  # allow injection for tests

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "sentence-transformers is required. Install with: pip install '.[vector]'"
            ) from exc
        kwargs = {}
        if self.config.revision:
            kwargs["revision"] = self.config.revision
        log.info("Loading embedding model %s", self.config.model)
        self._model = SentenceTransformer(self.config.model, **kwargs)
        return self._model

    @property
    def dimension(self) -> int:
        model = self._ensure_model()
        return int(model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of embeddings for *texts*."""
        import numpy as np

        model = self._ensure_model()
        vecs = model.encode(
            list(texts),
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype="float32")

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
