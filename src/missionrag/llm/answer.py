"""Structured answer schema for the mission_impact task (Milestone 5).

The model must return JSON matching :class:`MissionImpactAnswer`. The
``dependency_path`` is written in *reasoning direction* (Host → … → Mission),
which is the reverse of how canonical dependency edges are stored in the graph.
The evaluator normalizes this against the graph (see docs/methodology.md).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class MissionImpactAnswer(BaseModel):
    """Structured answer for a mission-impact question."""

    affected_missions: list[str] = Field(
        default_factory=list,
        description="Canonical Mission IDs ultimately affected (empty if undetermined).",
    )
    dependency_path: list[str] = Field(
        default_factory=list,
        description=(
            "Ordered node IDs in reasoning direction, from the affected source "
            "entity (Host) to the Mission. Every entity must appear in the evidence."
        ),
    )
    explanation: str = Field(
        default="",
        description="Brief natural-language justification grounded in the evidence.",
    )

    @classmethod
    def json_schema(cls) -> dict:
        """JSON schema used for Ollama structured output."""
        return cls.model_json_schema()
