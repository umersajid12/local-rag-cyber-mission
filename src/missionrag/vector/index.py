"""FAISS vector index with provenance-preserving document store (Milestone 3).

The index is built from a dataset's ``documents.jsonl`` (one document per graph
edge). Alongside the FAISS index we persist:

* ``metadata.json`` — dataset id, corpus size, embedding config, dimension,
  normalization, index type. Used to detect accidental dataset/config mismatch.
* ``documents.jsonl`` — the corpus rows in index order, so a hit at position *i*
  maps back to a document (and thus a ``source_edge_id``).

Index type: ``IndexFlatIP`` over (optionally) normalized embeddings, i.e.
cosine-style similarity with an exact search. No approximate/ANN indexes — the
experiment is about retrieval architecture, not ANN tuning.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from missionrag.common.logging_setup import get_logger
from missionrag.vector.embedding import EmbeddingConfig, SentenceTransformerEmbedder

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

log = get_logger(__name__)

_INDEX_FILE = "index.faiss"
_META_FILE = "metadata.json"
_DOCS_FILE = "documents.jsonl"


@dataclass
class VectorIndexMetadata:
    """Persisted index provenance / configuration."""

    dataset_id: str
    document_count: int
    embedding_provider: str
    embedding_model: str
    embedding_revision: str | None
    embedding_dimension: int
    normalize: bool
    index_type: str
    generator_version: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> VectorIndexMetadata:
        return cls(**d)


class VectorIndexMismatchError(Exception):
    """Raised when a loaded index does not match the requested dataset/config."""


class VectorIndex:
    """Build, persist, load, and search a FAISS index over an edge-level corpus."""

    def __init__(
        self,
        metadata: VectorIndexMetadata,
        faiss_index=None,
        documents: list[dict] | None = None,
    ) -> None:
        self.metadata = metadata
        self._index = faiss_index
        self._documents = documents or []

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        *,
        documents: list[dict],
        dataset_id: str,
        embedder: SentenceTransformerEmbedder,
        generator_version: str | None = None,
    ) -> VectorIndex:
        """Build an index from edge-level documents."""
        import faiss
        import numpy as np

        texts = [d["text"] for d in documents]
        vectors = embedder.embed(texts)
        if vectors.dtype != np.float32:
            vectors = vectors.astype("float32")
        dim = int(vectors.shape[1])

        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        meta = VectorIndexMetadata(
            dataset_id=dataset_id,
            document_count=len(documents),
            embedding_provider=embedder.config.provider,
            embedding_model=embedder.config.model,
            embedding_revision=embedder.config.revision,
            embedding_dimension=dim,
            normalize=embedder.config.normalize,
            index_type="IndexFlatIP",
            generator_version=generator_version,
        )
        log.info(
            "Built FAISS index: %d docs, dim=%d, model=%s",
            len(documents),
            dim,
            embedder.config.model,
        )
        return cls(metadata=meta, faiss_index=index, documents=list(documents))

    # ------------------------------------------------------------------
    # Persist / load
    # ------------------------------------------------------------------

    def save(self, out_dir: Path) -> None:
        import faiss

        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(out_dir / _INDEX_FILE))
        (out_dir / _META_FILE).write_text(
            json.dumps(self.metadata.to_dict(), indent=2), encoding="utf-8"
        )
        with (out_dir / _DOCS_FILE).open("w", encoding="utf-8") as fh:
            for d in self._documents:
                fh.write(json.dumps(d) + "\n")
        log.info("Saved vector index to %s", out_dir)

    @classmethod
    def load(cls, index_dir: Path) -> VectorIndex:
        import faiss

        meta = VectorIndexMetadata.from_dict(
            json.loads((index_dir / _META_FILE).read_text(encoding="utf-8"))
        )
        index = faiss.read_index(str(index_dir / _INDEX_FILE))
        documents = [
            json.loads(line)
            for line in (index_dir / _DOCS_FILE).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(metadata=meta, faiss_index=index, documents=documents)

    def verify_matches(
        self,
        *,
        dataset_id: str,
        embedding_config: EmbeddingConfig,
    ) -> None:
        """Raise VectorIndexMismatchError if the index doesn't match expectations."""
        m = self.metadata
        if m.dataset_id != dataset_id:
            raise VectorIndexMismatchError(
                f"Index built for dataset {m.dataset_id!r}, requested {dataset_id!r}"
            )
        if m.embedding_model != embedding_config.model:
            raise VectorIndexMismatchError(
                f"Index embedding model {m.embedding_model!r} != "
                f"requested {embedding_config.model!r}"
            )
        if m.normalize != embedding_config.normalize:
            raise VectorIndexMismatchError(
                f"Index normalize={m.normalize} != requested {embedding_config.normalize}"
            )
        if m.document_count != len(self._documents):
            raise VectorIndexMismatchError(
                f"Index metadata says {m.document_count} docs but "
                f"{len(self._documents)} present"
            )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[dict, float]]:
        """Return the top-k (document, score) pairs for a query embedding."""
        import numpy as np

        q = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        k = min(top_k, len(self._documents))
        scores, indices = self._index.search(q, k)
        results: list[tuple[dict, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            results.append((self._documents[int(idx)], float(score)))
        return results

    @property
    def documents(self) -> list[dict]:
        return self._documents
