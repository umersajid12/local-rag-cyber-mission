"""Retriever interface and result type (spec §65)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from missionrag.domain.models import Question


@dataclass
class RetrievalResult:
    """Everything a retriever returns for one question.

    Note: this deliberately does **not** contain the correct answer. The
    evaluator compares ``edge_ids`` / ``node_ids`` against ground truth; the
    retriever itself never sees ground truth.
    """

    method: str
    context: str                       # deterministic serialized evidence
    node_ids: list[str] = field(default_factory=list)
    edge_ids: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    metadata: dict = field(default_factory=dict)


@runtime_checkable
class Retriever(Protocol):
    """Common interface for all retrieval methods (graph, vector, oracle…)."""

    def retrieve(self, question: Question, scenario_id: str) -> RetrievalResult:
        ...
