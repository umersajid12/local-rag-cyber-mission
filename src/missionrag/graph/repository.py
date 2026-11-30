"""Graph repository abstraction.

The rest of the codebase talks to the graph through :class:`GraphRepository`
rather than embedding Cypher. This keeps retrieval logic testable and lets an
alternative graph engine replace Neo4j later (spec §31).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class RetrievedEdge:
    """A single edge returned by the graph, in canonical graph direction."""

    edge_id: str
    source_id: str
    relationship: str
    target_id: str


@dataclass
class RetrievedPath:
    """A path returned from a traversal: ordered nodes plus its edges."""

    node_ids: list[str] = field(default_factory=list)
    edges: list[RetrievedEdge] = field(default_factory=list)

    @property
    def endpoint(self) -> str | None:
        return self.node_ids[-1] if self.node_ids else None


@runtime_checkable
class GraphRepository(Protocol):
    """Interface for reading the mission-dependency graph."""

    def get_node(self, node_id: str, scenario_id: str | None = None) -> dict | None:
        """Return node properties as a dict, or None if not found."""
        ...

    def get_dependency_paths(
        self,
        source_node_id: str,
        scenario_id: str,
        max_depth: int,
        target_types: set[str] | None = None,
    ) -> list[RetrievedPath]:
        """Return dependency paths reachable *upward* from a source node.

        "Upward" means following the reverse of the stored dependency edges:
        from a Host toward the Mission that ultimately depends on it. The
        traversal must not consult any ground-truth information.

        Parameters
        ----------
        source_node_id:
            Starting node (e.g. a Host id from the question).
        scenario_id:
            Restrict traversal to a single scenario.
        max_depth:
            Maximum number of hops to traverse.
        target_types:
            If given, only return paths whose endpoint is one of these node
            types (e.g. {"Mission"}). If None, return all reachable paths up to
            max_depth.
        """
        ...

    def node_count(self, scenario_id: str | None = None) -> int:
        ...

    def edge_count(self, scenario_id: str | None = None) -> int:
        ...
