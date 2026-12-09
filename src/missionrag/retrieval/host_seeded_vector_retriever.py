"""HostSeededVectorRetriever: supplementary matched dense control (post hoc).

Added after the final run, at the supervisor's request, to narrow the
difference in what the dense and graph methods are given. Two things change
compared with the one-shot ``VectorRetriever``:

1. **Host seeding.** The query is the canonical source host identifier
   (``question.source_node_id``), the same structured input Graph RAG starts
   from, instead of the full question text.
2. **Relationship filtering.** The corpus holds only the DEPENDS_ON edge
   documents. The AFFECTS documents that link Cyber Events to hosts are left
   out, as Graph RAG never follows AFFECTS.

Because both change at once, this is a *combined* control. Everything else is
the same as one-shot Vector RAG: the embedding model, exact inner-product
search, a budget of twelve documents, ranked evidence order, the shared fact
format, the prompt and the model.

The retriever never reads the ground truth.
"""

from __future__ import annotations

import time

from missionrag.common.logging_setup import get_logger
from missionrag.domain.models import Question
from missionrag.retrieval.base import RetrievalResult
from missionrag.retrieval.serialization import serialize_facts
from missionrag.vector.embedding import SentenceTransformerEmbedder
from missionrag.vector.index import VectorIndex

log = get_logger(__name__)

METHOD_NAME = "host_seeded_vector_rag"
ALLOWED_RELATIONSHIPS = ("DEPENDS_ON",)


def filter_dependency_documents(documents: list[dict]) -> list[dict]:
    """Keep only the documents whose relationship is in ALLOWED_RELATIONSHIPS."""
    return [
        d for d in documents
        if (d.get("relationship_type") or d.get("relationship")) in ALLOWED_RELATIONSHIPS
    ]


def build_dependency_index(
    documents: list[dict], dataset_id: str, embedder: SentenceTransformerEmbedder
) -> VectorIndex:
    """Build an in-memory FAISS index over the DEPENDS_ON documents only."""
    docs = filter_dependency_documents(documents)
    log.info("Host-seeded control: %d of %d documents kept (DEPENDS_ON only)",
             len(docs), len(documents))
    return VectorIndex.build(documents=docs, dataset_id=dataset_id, embedder=embedder)


class HostSeededVectorRetriever:
    """One-shot dense retrieval seeded with the canonical host identifier."""

    def __init__(
        self,
        index: VectorIndex,
        embedder: SentenceTransformerEmbedder,
        top_k: int = 12,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._top_k = top_k

    def retrieve(self, question: Question, scenario_id: str) -> RetrievalResult:
        start = time.perf_counter()
        query = question.source_node_id
        hits = self._index.search(self._embedder.embed_one(query), self._top_k)

        edge_ids: list[str] = []
        node_ids: set[str] = set()
        doc_ids: list[str] = []
        scores: list[float] = []
        facts: list[tuple[str, str, str]] = []
        for doc, score in hits:
            edge_id = doc.get("source_edge_id")
            if edge_id and edge_id not in edge_ids:
                edge_ids.append(edge_id)
            src, tgt = doc.get("source_node"), doc.get("target_node")
            rel = doc.get("relationship", "DEPENDS_ON")
            if src:
                node_ids.add(src)
            if tgt:
                node_ids.add(tgt)
            doc_ids.append(doc.get("document_id"))
            scores.append(round(score, 6))
            if src and tgt:
                facts.append((src, rel, tgt))

        return RetrievalResult(
            method=METHOD_NAME,
            context=serialize_facts(facts),
            node_ids=sorted(node_ids),
            edge_ids=edge_ids,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            metadata={
                "top_k": self._top_k,
                "document_ids": doc_ids,
                "similarity_scores": scores,
                "embedding_model": self._index.metadata.embedding_model,
                "query": query,
                "corpus_documents": self._index.metadata.document_count,
                "allowed_relationships": list(ALLOWED_RELATIONSHIPS),
            },
        )
