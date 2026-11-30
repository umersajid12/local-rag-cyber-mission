"""VectorRetriever — dense retrieval baseline (Milestone 3).

Given a question, it:

1. embeds the **question text** (the query) with the same local model used to
   build the index;
2. searches the FAISS index for the top-k most similar edge-level documents;
3. maps each hit back to its graph edge via document provenance
   (``source_edge_id``) and to its endpoint node ids;
4. returns a `RetrievalResult` with retrieved `edge_ids`, `node_ids`, a
   deterministic serialized `context`, and metadata (top_k, document_ids,
   similarity_scores, embedding_model).

**Fairness / anti-cheating (Milestone 3):** the query is the raw question text
only. The retriever never reads `ground_truth_targets`, `ground_truth_nodes`, or
`ground_truth_edges`. The corpus is the same edge-level facts the graph
retriever traverses, so both methods have access to identical knowledge.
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

METHOD_NAME = "vector_rag"


class VectorRetriever:
    """Dense top-k retriever over the edge-level document corpus."""

    def __init__(
        self,
        index: VectorIndex,
        embedder: SentenceTransformerEmbedder,
        top_k: int = 8,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._top_k = top_k

    def retrieve(self, question: Question, scenario_id: str) -> RetrievalResult:
        start = time.perf_counter()

        # Query = raw question text only (no ground-truth information).
        query_vec = self._embedder.embed_one(question.text)
        hits = self._index.search(query_vec, self._top_k)

        edge_ids: list[str] = []
        node_ids: set[str] = set()
        doc_ids: list[str] = []
        scores: list[float] = []
        facts: list[tuple[str, str, str]] = []

        for doc, score in hits:
            edge_id = doc.get("source_edge_id")
            if edge_id and edge_id not in edge_ids:
                edge_ids.append(edge_id)
            src = doc.get("source_node")
            tgt = doc.get("target_node")
            rel = doc.get("relationship", "DEPENDS_ON")
            if src:
                node_ids.add(src)
            if tgt:
                node_ids.add(tgt)
            doc_ids.append(doc.get("document_id"))
            scores.append(round(score, 6))
            # Shared fact style; ranked order preserved. Scores stay in metadata
            # only (not exposed to the LLM) — see retrieval/serialization.py.
            if src and tgt:
                facts.append((src, rel, tgt))

        latency_ms = (time.perf_counter() - start) * 1000.0

        return RetrievalResult(
            method=METHOD_NAME,
            context=serialize_facts(facts),
            node_ids=sorted(node_ids),
            edge_ids=edge_ids,
            latency_ms=latency_ms,
            metadata={
                "top_k": self._top_k,
                "document_ids": doc_ids,
                "similarity_scores": scores,
                "embedding_model": self._index.metadata.embedding_model,
                "query": question.text,
            },
        )
