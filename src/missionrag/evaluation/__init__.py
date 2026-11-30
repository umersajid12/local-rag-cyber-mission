"""Evaluation (M2: retrieval-only; M5: downstream LLM answers)."""

from missionrag.evaluation.downstream_eval import (
    DownstreamDepthSummary,
    DownstreamMetrics,
    GraphIndex,
    evaluate_downstream,
    normalize_predicted_path,
    summarize_downstream_by_depth,
)
from missionrag.evaluation.id_diagnostics import (
    NearMatchResult,
    analyze_near_match_identifiers,
    levenshtein,
)
from missionrag.evaluation.path_audit import classify_path_error
from missionrag.evaluation.retrieval_eval import (
    DepthSummary,
    RetrievalMetrics,
    evaluate_question,
    summarize_by_depth,
)

__all__ = [
    "DepthSummary",
    "RetrievalMetrics",
    "evaluate_question",
    "summarize_by_depth",
    "DownstreamDepthSummary",
    "DownstreamMetrics",
    "GraphIndex",
    "evaluate_downstream",
    "normalize_predicted_path",
    "summarize_downstream_by_depth",
    "classify_path_error",
    "NearMatchResult",
    "analyze_near_match_identifiers",
    "levenshtein",
]
