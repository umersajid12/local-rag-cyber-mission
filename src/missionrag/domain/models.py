"""Core domain models for MissionRAG.

These are the canonical data structures shared across all components.
All fields are immutable by default (frozen Pydantic models).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator

# ─── Enumerations ─────────────────────────────────────────────────────────────


class NodeType(str, Enum):
    """Allowed node types in the mission-dependency graph."""

    CYBER_EVENT = "CyberEvent"
    HOST = "Host"
    APPLICATION = "Application"
    TECHNICAL_SERVICE = "TechnicalService"
    OPERATIONAL_SERVICE = "OperationalService"
    CAPABILITY = "Capability"
    MISSION = "Mission"


class RelationshipType(str, Enum):
    """Allowed relationship (edge) types."""

    AFFECTS = "AFFECTS"
    RUNS_ON = "RUNS_ON"
    DEPENDS_ON = "DEPENDS_ON"
    SUPPORTS = "SUPPORTS"
    ENABLES = "ENABLES"
    PART_OF = "PART_OF"
    REQUIRES = "REQUIRES"
    IMPACTS = "IMPACTS"


class QuestionFamily(str, Enum):
    """Question families.

    Milestone 4 split:
    * ``mission_impact`` is the **primary** benchmark family: fixed endpoints
      (Host source, Mission target), semantics constant, only the exact
      dependency path length varies (5–9 edges).
    * ``hierarchy_probe`` is a **secondary diagnostic** family in which the
      requested target type changes with depth (Application, TechnicalService,
      …, Mission). Kept for exploratory analysis; not primary thesis evidence.
    """

    # Primary (Milestone 4)
    MISSION_IMPACT = "mission_impact"
    # Secondary diagnostic (formerly the depth-varying-target families)
    HIERARCHY_PROBE = "hierarchy_probe"

    # Legacy family labels retained for backward compatibility. These are all
    # hierarchy-probe-style (target type changes with depth).
    ENDPOINT_IDENTIFICATION = "endpoint_identification"
    DEPENDENCY_EXPLANATION = "dependency_explanation"
    CAPABILITY_IMPACT = "capability_impact"
    ROOT_CAUSE_TRACE = "root_cause_trace"
    MULTIPLE_IMPACT = "multiple_impact"

    @property
    def is_primary(self) -> bool:
        """True only for the primary fixed-endpoint benchmark family."""
        return self is QuestionFamily.MISSION_IMPACT

    @property
    def is_hierarchy_probe(self) -> bool:
        """True for the secondary diagnostic families (target type varies)."""
        return self in _HIERARCHY_PROBE_FAMILIES


_HIERARCHY_PROBE_FAMILIES = frozenset(
    {
        QuestionFamily.HIERARCHY_PROBE,
        QuestionFamily.ENDPOINT_IDENTIFICATION,
        QuestionFamily.DEPENDENCY_EXPLANATION,
        QuestionFamily.CAPABILITY_IMPACT,
        QuestionFamily.ROOT_CAUSE_TRACE,
        QuestionFamily.MULTIPLE_IMPACT,
    }
)


# ─── Graph primitives ─────────────────────────────────────────────────────────


class Node(BaseModel, frozen=True):
    """A node in the mission-dependency graph."""

    id: str = Field(..., description="Canonical unique identifier, e.g. 'host-001'")
    node_type: NodeType = Field(..., description="Ontological type of the node")
    name: str = Field(..., description="Human-readable label")
    scenario_id: str = Field(..., description="Owning scenario identifier")
    attributes: dict[str, Any] = Field(
        default_factory=dict, description="Additional arbitrary attributes"
    )

    def __str__(self) -> str:
        return self.id


class Edge(BaseModel, frozen=True):
    """A directed relationship between two nodes."""

    id: str = Field(..., description="Canonical edge identifier, e.g. 'edge-001'")
    source_id: str = Field(..., description="Source node id")
    target_id: str = Field(..., description="Target node id")
    relationship_type: RelationshipType = Field(..., description="Edge label")
    scenario_id: str = Field(..., description="Owning scenario identifier")
    attributes: dict[str, Any] = Field(default_factory=dict)

    def as_tuple(self) -> tuple[str, str, str]:
        """Return (source_id, relationship_type, target_id) triple."""
        return (self.source_id, self.relationship_type.value, self.target_id)


# ─── Scenario ─────────────────────────────────────────────────────────────────


class Scenario(BaseModel, frozen=True):
    """A self-contained synthetic mission-dependency scenario.

    A scenario is a subgraph together with its cyber events.
    Multiple scenarios make up a dataset.
    """

    id: str = Field(..., description="Scenario identifier, e.g. 'scenario-001'")
    dataset_id: str = Field(..., description="Parent dataset identifier")
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    seed: int = Field(..., description="Random seed used to generate this scenario")

    @property
    def node_index(self) -> dict[str, Node]:
        """Return {node_id: Node} mapping."""
        return {n.id: n for n in self.nodes}

    @property
    def edge_list(self) -> list[tuple[str, str, str]]:
        """Return list of (source, rel_type, target) triples."""
        return [e.as_tuple() for e in self.edges]

    def nodes_of_type(self, node_type: NodeType) -> list[Node]:
        return [n for n in self.nodes if n.node_type == node_type]


# ─── Ground truth ─────────────────────────────────────────────────────────────


class DependencyPath(BaseModel, frozen=True):
    """An ordered sequence of node ids representing a dependency chain."""

    nodes: list[str] = Field(..., description="Ordered node ids from source to target")
    edges: list[tuple[str, str, str]] = Field(
        ..., description="Ordered (source, rel_type, target) triples"
    )

    @property
    def depth(self) -> int:
        """Number of hops (relationships) in the path."""
        return len(self.edges)

    @property
    def source(self) -> str:
        return self.nodes[0]

    @property
    def target(self) -> str:
        return self.nodes[-1]

    @model_validator(mode="after")
    def _check_consistency(self) -> DependencyPath:
        if len(self.nodes) < 2:
            raise ValueError("A DependencyPath must contain at least 2 nodes.")
        if len(self.edges) != len(self.nodes) - 1:
            raise ValueError(
                f"Expected {len(self.nodes) - 1} edges for {len(self.nodes)} nodes, "
                f"got {len(self.edges)}."
            )
        return self


class GroundTruthEdge(BaseModel, frozen=True):
    """A single ground-truth edge in the Update-001 structured format.

    Matches the JSON structure::

        {"edge_id": "edge-004", "source": "app-004",
         "relationship": "RUNS_ON", "target": "h-001"}

    The ``edge_id`` is the stable, deterministic identifier of the underlying
    graph edge (Milestone 2). Retrieval evaluation compares retrieved edge IDs
    against these ground-truth edge IDs to compute precision / recall / F1
    independently of the natural-language content.
    """

    edge_id: str = Field(
        ..., description="Stable graph edge identifier, e.g. 'edge-004'"
    )
    source: str
    relationship: str
    target: str

    def as_tuple(self) -> tuple[str, str, str]:
        return (self.source, self.relationship, self.target)


class GroundTruth(BaseModel, frozen=True):
    """Complete ground-truth information for a question."""

    target_nodes: list[str] = Field(
        ..., description="Correct answer node ids (e.g. mission ids)"
    )
    paths: list[DependencyPath] = Field(
        ..., description="All valid dependency paths from source to targets"
    )

    @property
    def primary_path(self) -> DependencyPath:
        """Shortest path (or first path if lengths equal)."""
        return min(self.paths, key=lambda p: p.depth)

    @property
    def depth(self) -> int:
        return self.primary_path.depth


# ─── Question ─────────────────────────────────────────────────────────────────


class Question(BaseModel, frozen=True):
    """A single evaluation question derived from a known graph structure."""

    id: str = Field(..., description="Unique question identifier, e.g. 'q-000001'")
    scenario_id: str = Field(..., description="Source scenario")
    dataset_id: str = Field(..., description="Parent dataset")

    text: str = Field(..., description="Natural-language question text")
    family: QuestionFamily = Field(..., description="Question family")

    source_node_id: str = Field(
        ..., description="Entity the question asks about (e.g. a Host id)"
    )
    source_type: NodeType = Field(
        default=NodeType.HOST,
        description="Type of the source node (Host for the primary benchmark)",
    )
    target_type: NodeType = Field(
        ..., description="Expected answer node type (e.g. Mission)"
    )

    ground_truth: GroundTruth = Field(..., description="Correct answer and evidence")

    # Update-001: explicit edge list for retrieval-recall evaluation
    ground_truth_edges: list[GroundTruthEdge] = Field(
        ...,
        description=(
            "Ordered list of ground-truth edges along the primary dependency path. "
            "Used directly for retrieval-recall calculation (Update-001)."
        ),
    )

    depth: int = Field(
        ..., ge=1, description="Required reasoning depth (number of hops)"
    )

    paraphrase_id: int | None = Field(
        default=None, description="Paraphrase variant index (None = canonical)"
    )
    base_question_id: str | None = Field(
        default=None, description="Links a paraphrase back to its canonical question"
    )

    @model_validator(mode="after")
    def _depth_matches_ground_truth(self) -> Question:
        if self.ground_truth.depth != self.depth:
            raise ValueError(
                f"Question depth ({self.depth}) does not match "
                f"ground-truth depth ({self.ground_truth.depth})."
            )
        if len(self.ground_truth_edges) != self.depth:
            raise ValueError(
                f"ground_truth_edges length ({len(self.ground_truth_edges)}) "
                f"must equal depth ({self.depth})."
            )
        return self


# ─── Dataset metadata ─────────────────────────────────────────────────────────


class DatasetMetadata(BaseModel):
    """Metadata written alongside every generated dataset."""

    dataset_id: str
    name: str
    description: str
    seed: int
    generator_version: str
    config_hash: str
    created_at: str  # ISO-8601

    total_nodes: int
    total_edges: int
    total_scenarios: int
    total_questions: int
    questions_by_depth: dict[int, int]
    questions_by_family: dict[str, int]

    graph_config: dict[str, Any]
    branching_config: dict[str, Any]
    noise_config: dict[str, Any]
    question_config: dict[str, Any]
