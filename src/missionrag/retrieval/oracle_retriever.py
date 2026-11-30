"""OracleRetriever — evaluator-controlled perfect-evidence retriever (Milestone 5).

Unlike Graph/Vector retrievers, the Oracle is *deliberately allowed* to read the
question's ground-truth edges. It returns exactly those dependency facts, using
the **same** fact serialization as the graph retriever. It adds no labelling
(no "this is the correct answer") and reveals nothing beyond the relevant facts.

Its purpose is diagnostic: it establishes the LLM's reasoning ceiling given
complete, correct evidence. Because it uses ground truth, it must never be used
as a normal retrieval baseline.
"""

from __future__ import annotations

import time

from missionrag.domain.models import Question
from missionrag.retrieval.base import RetrievalResult
from missionrag.retrieval.serialization import serialize_facts

METHOD_NAME = "oracle_graph"


class OracleRetriever:
    """Returns the exact ground-truth dependency facts for a question."""

    def retrieve(self, question: Question, scenario_id: str) -> RetrievalResult:
        start = time.perf_counter()
        gt_edges = list(question.ground_truth_edges)
        # Deterministic order by edge id, same as GraphRetriever.
        gt_edges_sorted = sorted(gt_edges, key=lambda e: e.edge_id)
        facts = [(e.source, e.relationship, e.target) for e in gt_edges_sorted]

        edge_ids = [e.edge_id for e in gt_edges_sorted]
        node_ids: set[str] = set()
        for e in gt_edges_sorted:
            node_ids.add(e.source)
            node_ids.add(e.target)

        context = serialize_facts(facts)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResult(
            method=METHOD_NAME,
            context=context,
            node_ids=sorted(node_ids),
            edge_ids=edge_ids,
            latency_ms=latency_ms,
            metadata={"oracle": True},
        )


class NoContextRetriever:
    """Negative-control retriever: supplies no evidence at all (smoke test only)."""

    def retrieve(self, question: Question, scenario_id: str) -> RetrievalResult:
        return RetrievalResult(
            method="no_context",
            context=serialize_facts([]),
            node_ids=[],
            edge_ids=[],
            latency_ms=0.0,
            metadata={"no_context": True},
        )
