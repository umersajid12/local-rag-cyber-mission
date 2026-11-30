"""GraphRetriever — graph-structured retrieval baseline (Milestone 2).

Given a question, it:

1. takes the question's ``source_node_id`` (a canonical entity id) and the
   requested ``target_type``;
2. traverses dependency edges upward via the :class:`GraphRepository`, bounded
   by a configurable ``max_depth``;
3. collects the reachable subgraph (nodes + edges);
4. returns exact retrieved edge IDs and node IDs;
5. serializes the evidence deterministically for later LLM consumption.

**Anti-cheating (Milestone 2 §5):** the retriever must never read
``ground_truth_targets``, ``ground_truth_nodes``, or ``ground_truth_edges``.
It only uses ``source_node_id`` and ``target_type`` from the question, and
discovers the mission through traversal. The unit test
``test_graph_retriever_does_not_use_ground_truth`` enforces this.
"""

from __future__ import annotations

import time

from missionrag.common.logging_setup import get_logger
from missionrag.domain.models import Question
from missionrag.graph.repository import GraphRepository, RetrievedEdge
from missionrag.retrieval.base import RetrievalResult
from missionrag.retrieval.serialization import serialize_facts

log = get_logger(__name__)

METHOD_NAME = "graph_rag"


class GraphRetriever:
    """Deterministic graph traversal retriever."""

    def __init__(self, repository: GraphRepository, max_depth: int = 6) -> None:
        self._repo = repository
        self._max_depth = max_depth

    def retrieve(self, question: Question, scenario_id: str) -> RetrievalResult:
        start = time.perf_counter()

        # Only question-visible information is used here.
        source = question.source_node_id
        target_types: set[str] | None
        if question.target_type is not None:
            target_types = {question.target_type.value}
        else:
            target_types = None

        paths = self._repo.get_dependency_paths(
            source_node_id=source,
            scenario_id=scenario_id,
            max_depth=self._max_depth,
            target_types=target_types,
        )

        # Deduplicate nodes and edges across all returned paths, preserving
        # a deterministic order (by edge_id / node id).
        edge_map: dict[str, RetrievedEdge] = {}
        node_set: set[str] = {source}
        for p in paths:
            node_set.update(p.node_ids)
            for e in p.edges:
                edge_map[e.edge_id] = e

        edges_sorted = sorted(edge_map.values(), key=lambda e: e.edge_id)
        edge_ids = [e.edge_id for e in edges_sorted]
        node_ids = sorted(node_set)

        context = self._serialize(edges_sorted)
        latency_ms = (time.perf_counter() - start) * 1000.0

        return RetrievalResult(
            method=METHOD_NAME,
            context=context,
            node_ids=node_ids,
            edge_ids=edge_ids,
            latency_ms=latency_ms,
            metadata={
                "source_node": source,
                "target_type": question.target_type.value
                if question.target_type
                else None,
                "max_depth": self._max_depth,
                "num_paths": len(paths),
            },
        )

    @staticmethod
    def _serialize(edges: list[RetrievedEdge]) -> str:
        """Deterministic textual evidence block (shared fact style)."""
        return serialize_facts(
            (e.source_id, e.relationship, e.target_id) for e in edges
        )
