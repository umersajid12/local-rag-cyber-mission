"""Retrieval-only evaluation (Milestone 2, spec §6–§7).

Compares a retriever's retrieved edge IDs against a question's ground-truth
edge IDs — **without any LLM** — to quantify retrieval quality. This is the
first, mechanistic half of the two-stage research model:

    dependency depth → RETRIEVAL QUALITY → LLM reasoning → answer

Ground-truth edge IDs are used *only here* (in the evaluator), never by the
retriever.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field

from missionrag.domain.models import Question
from missionrag.retrieval.base import RetrievalResult


@dataclass
class RetrievalMetrics:
    """Per-question retrieval metrics."""

    question_id: str
    scenario_id: str
    depth: int
    method: str

    retrieval_precision: float
    retrieval_recall: float
    retrieval_f1: float

    target_retrieved: bool
    ground_truth_edge_count: int
    retrieved_edge_count: int
    retrieved_node_count: int
    retrieval_latency_ms: float

    # Provenance / traceability
    dataset_id: str = ""
    retrieved_edge_ids: list[str] = field(default_factory=list)
    ground_truth_edge_ids: list[str] = field(default_factory=list)
    # Method-specific extras (e.g. vector: top_k, document_ids, scores, model)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _prf(retrieved: set[str], truth: set[str]) -> tuple[float, float, float]:
    """Return (precision, recall, f1) for two edge-id sets."""
    if not retrieved and not truth:
        return 1.0, 1.0, 1.0
    tp = len(retrieved & truth)
    precision = tp / len(retrieved) if retrieved else 0.0
    recall = tp / len(truth) if truth else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


# Keys copied from a RetrievalResult's metadata into RetrievalMetrics.extra
# when present (vector-specific provenance).
_EXTRA_KEYS = ("top_k", "document_ids", "similarity_scores", "embedding_model")


def evaluate_question(
    question: Question,
    result: RetrievalResult,
    dataset_id: str = "",
) -> RetrievalMetrics:
    """Score a single retrieval result against a question's ground truth."""
    truth_edges = {gte.edge_id for gte in question.ground_truth_edges}
    retrieved_edges = set(result.edge_ids)

    precision, recall, f1 = _prf(retrieved_edges, truth_edges)

    # The answer node(s) must appear among the retrieved nodes.
    targets = set(question.ground_truth.target_nodes)
    target_retrieved = bool(targets) and targets.issubset(set(result.node_ids))

    extra = {k: result.metadata[k] for k in _EXTRA_KEYS if k in result.metadata}

    return RetrievalMetrics(
        question_id=question.id,
        scenario_id=question.scenario_id,
        depth=question.depth,
        method=result.method,
        retrieval_precision=precision,
        retrieval_recall=recall,
        retrieval_f1=f1,
        target_retrieved=target_retrieved,
        ground_truth_edge_count=len(truth_edges),
        retrieved_edge_count=len(retrieved_edges),
        retrieved_node_count=len(result.node_ids),
        retrieval_latency_ms=result.latency_ms,
        dataset_id=dataset_id,
        retrieved_edge_ids=list(result.edge_ids),
        ground_truth_edge_ids=sorted(truth_edges),
        extra=extra,
    )


@dataclass
class DepthSummary:
    """Aggregated metrics for one (method, depth) group."""

    method: str
    depth: int
    n: int
    mean_precision: float
    mean_recall: float
    mean_f1: float
    median_recall: float
    std_recall: float
    target_retrieved_rate: float
    mean_retrieved_edges: float
    mean_latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


def _std(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def summarize_by_depth(metrics: list[RetrievalMetrics]) -> list[DepthSummary]:
    """Group per-question metrics by (method, depth) and aggregate.

    Grouping by method as well as depth lets a single metrics list contain both
    graph and vector results (e.g. from a combined comparison run).
    """
    by_key: dict[tuple[str, int], list[RetrievalMetrics]] = {}
    for m in metrics:
        by_key.setdefault((m.method, m.depth), []).append(m)

    summaries: list[DepthSummary] = []
    for method, depth in sorted(by_key, key=lambda k: (k[0], k[1])):
        group = by_key[(method, depth)]
        recalls = [m.retrieval_recall for m in group]
        summaries.append(
            DepthSummary(
                method=method,
                depth=depth,
                n=len(group),
                mean_precision=statistics.fmean(m.retrieval_precision for m in group),
                mean_recall=statistics.fmean(recalls),
                mean_f1=statistics.fmean(m.retrieval_f1 for m in group),
                median_recall=statistics.median(recalls),
                std_recall=_std(recalls),
                target_retrieved_rate=statistics.fmean(
                    1.0 if m.target_retrieved else 0.0 for m in group
                ),
                mean_retrieved_edges=statistics.fmean(
                    m.retrieved_edge_count for m in group
                ),
                mean_latency_ms=statistics.fmean(m.retrieval_latency_ms for m in group),
            )
        )
    return summaries
