"""In-memory graph repository.

Implements the same :class:`~missionrag.graph.repository.GraphRepository`
interface as :class:`Neo4jGraphRepository`, backed by a :class:`Scenario`
held in memory. This lets ``GraphRetriever`` and the retrieval evaluator be
unit-tested without a running Neo4j (spec: "keep retrieval logic testable
independently"). The Neo4j-backed integration tests exercise the same behaviour
against the real database.

Traversal semantics are identical to the Neo4j implementation: dependency edges
(``DEPENDS_ON``/``RUNS_ON``) are followed in reverse, from the source node
toward the entities that depend on it.
"""

from __future__ import annotations

from missionrag.domain.models import Edge, Node, Scenario
from missionrag.graph.repository import RetrievedEdge, RetrievedPath

_DEPENDENCY_RELS = {"DEPENDS_ON", "RUNS_ON"}


class InMemoryGraphRepository:
    """A GraphRepository backed by an in-memory scenario."""

    def __init__(self, scenario: Scenario) -> None:
        self._scenario = scenario
        self._nodes: dict[str, Node] = {n.id: n for n in scenario.nodes}
        self._edges: list[Edge] = list(scenario.edges)
        # Reverse adjacency for dependency edges only:
        # incoming[target_id] = list of (edge, source_id)
        self._incoming: dict[str, list[Edge]] = {}
        for e in self._edges:
            if e.relationship_type.value in _DEPENDENCY_RELS:
                self._incoming.setdefault(e.target_id, []).append(e)

    # ------------------------------------------------------------------

    def get_node(self, node_id: str, scenario_id: str | None = None) -> dict | None:
        node = self._nodes.get(node_id)
        if node is None:
            return None
        return {
            "id": node.id,
            "type": node.node_type.value,
            "name": node.name,
            "scenario_id": node.scenario_id,
        }

    def node_count(self, scenario_id: str | None = None) -> int:
        return len(self._nodes)

    def edge_count(self, scenario_id: str | None = None) -> int:
        return len(self._edges)

    def get_dependency_paths(
        self,
        source_node_id: str,
        scenario_id: str,
        max_depth: int,
        target_types: set[str] | None = None,
    ) -> list[RetrievedPath]:
        """DFS upward along reverse dependency edges, bounded by max_depth."""
        if source_node_id not in self._nodes:
            return []

        results: list[RetrievedPath] = []

        def _walk(
            current: str,
            node_path: list[str],
            edge_path: list[RetrievedEdge],
        ) -> None:
            depth = len(edge_path)
            # Record a path whenever it satisfies the target-type filter and
            # has at least one hop.
            if depth >= 1:
                endpoint_type = self._nodes[current].node_type.value
                if target_types is None or endpoint_type in target_types:
                    results.append(
                        RetrievedPath(
                            node_ids=list(node_path),
                            edges=list(edge_path),
                        )
                    )
            if depth >= max_depth:
                return
            # Traverse edges that point *into* `current` (i.e. X -> current),
            # moving to the higher-level entity X.
            for e in self._incoming.get(current, []):
                higher = e.source_id
                if higher in node_path:  # avoid cycles
                    continue
                _walk(
                    higher,
                    node_path + [higher],
                    edge_path
                    + [
                        RetrievedEdge(
                            edge_id=e.id,
                            source_id=e.source_id,
                            relationship=e.relationship_type.value,
                            target_id=e.target_id,
                        )
                    ],
                )

        _walk(source_node_id, [source_node_id], [])
        # Deterministic ordering: by path length then endpoint id
        results.sort(key=lambda p: (len(p.edges), p.node_ids[-1]))
        return results
