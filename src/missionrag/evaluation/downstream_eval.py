"""Downstream (LLM-answer) evaluation and reasoning-vs-retrieval attribution.

Scores a parsed :class:`MissionImpactAnswer` against a question's ground truth,
*separately* from retrieval quality, so a wrong answer can be attributed to
either retrieval failure or reasoning failure (Milestone 5 §16–§25).

Path normalization (§18)
------------------------
The model emits a path in reasoning direction (Host → … → Mission). Canonical
graph edges are stored in the opposite (dependency) direction
(e.g. ``application -[DEPENDS_ON]-> host``). For each adjacent predicted pair
(A, B) we look up a real graph edge in *either* orientation and map it to the
canonical ``edge_id``. Pairs with no such edge are unsupported (hallucinated).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from missionrag.domain.models import Edge, Question, Scenario
from missionrag.llm.answer import MissionImpactAnswer

_TOL = 1e-9


# ─── Error categories (§23) ───────────────────────────────────────────────────

SUCCESS = "SUCCESS"
RETRIEVAL_INCOMPLETE = "RETRIEVAL_INCOMPLETE"
RETRIEVAL_TARGET_MISSING = "RETRIEVAL_TARGET_MISSING"
REASONING_WRONG_MISSION = "REASONING_WRONG_MISSION"
REASONING_INCOMPLETE_PATH = "REASONING_INCOMPLETE_PATH"
REASONING_UNSUPPORTED_EDGE = "REASONING_UNSUPPORTED_EDGE"
REASONING_UNSUPPORTED_ENTITY = "REASONING_UNSUPPORTED_ENTITY"
OUTPUT_PARSE_FAILURE = "OUTPUT_PARSE_FAILURE"
UNKNOWN = "UNKNOWN"


@dataclass
class DownstreamMetrics:
    """Per-run downstream metrics + retrieval context + attribution."""

    question_id: str
    depth: int
    method: str

    parse_success: bool

    mission_accuracy: float = 0.0
    mission_precision: float = 0.0
    mission_recall: float = 0.0
    mission_f1: float = 0.0

    path_edge_precision: float = 0.0
    path_edge_recall: float = 0.0
    path_edge_f1: float = 0.0
    exact_path_match: bool = False

    unsupported_entity_rate: float = 0.0
    unsupported_edge_rate: float = 0.0

    # Path-validity metrics (Milestone 6, Stage A §3)
    path_graph_valid: bool = False
    path_connects_source_to_target: bool = False
    path_contains_correct_mission: bool = False

    # Retrieval context carried alongside downstream metrics
    retrieval_recall: float = 0.0
    retrieval_complete: bool = False
    target_retrieved: bool = False

    error_category: str = UNKNOWN
    predicted_edge_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class GraphIndex:
    """Adjacency helper over a scenario for path normalization."""

    def __init__(self, scenario: Scenario) -> None:
        self._node_ids = {n.id for n in scenario.nodes}
        # (source_id, target_id) -> Edge, canonical graph direction
        self._edge_by_pair: dict[tuple[str, str], Edge] = {
            (e.source_id, e.target_id): e for e in scenario.edges
        }

    def node_exists(self, node_id: str) -> bool:
        return node_id in self._node_ids

    def edge_for_pair(self, a: str, b: str) -> Edge | None:
        """Return the canonical edge connecting a and b in either orientation."""
        return self._edge_by_pair.get((a, b)) or self._edge_by_pair.get((b, a))


def normalize_predicted_path(path: list[str], index: GraphIndex) -> tuple[list[str], int]:
    """Map a reasoning-direction path to canonical edge IDs.

    Returns ``(predicted_edge_ids, unsupported_step_count)``. A step is an
    adjacent (A, B) pair; unsupported if no graph edge connects them.
    """
    edge_ids: list[str] = []
    unsupported = 0
    for a, b in zip(path[:-1], path[1:]):
        edge = index.edge_for_pair(a, b)
        if edge is None:
            unsupported += 1
        else:
            edge_ids.append(edge.id)
    return edge_ids, unsupported


def _prf(pred: set[str], truth: set[str]) -> tuple[float, float, float]:
    if not pred and not truth:
        return 1.0, 1.0, 1.0
    tp = len(pred & truth)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(truth) if truth else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def evaluate_downstream(
    *,
    question: Question,
    answer: MissionImpactAnswer | None,
    parse_success: bool,
    retrieval_recall: float,
    target_retrieved: bool,
    index: GraphIndex,
) -> DownstreamMetrics:
    """Score one LLM answer against ground truth and attribute the outcome."""
    depth = question.depth
    method_targets = set(question.ground_truth.target_nodes)
    gt_edge_ids = [e.edge_id for e in question.ground_truth_edges]
    retrieval_complete = retrieval_recall >= 1.0 - _TOL

    m = DownstreamMetrics(
        question_id=question.id,
        depth=depth,
        method="",  # filled by caller if desired
        parse_success=parse_success,
        retrieval_recall=retrieval_recall,
        retrieval_complete=retrieval_complete,
        target_retrieved=target_retrieved,
    )

    if not parse_success or answer is None:
        m.error_category = OUTPUT_PARSE_FAILURE
        return m

    # ── Mission metrics ──────────────────────────────────────────────────────
    pred_missions = set(answer.affected_missions)
    mp, mr, mf = _prf(pred_missions, method_targets)
    m.mission_precision, m.mission_recall, m.mission_f1 = mp, mr, mf
    m.mission_accuracy = 1.0 if pred_missions == method_targets else 0.0

    # ── Path edge metrics (normalized) ───────────────────────────────────────
    pred_edge_ids, unsupported_steps = normalize_predicted_path(
        answer.dependency_path, index
    )
    m.predicted_edge_ids = pred_edge_ids
    pe, pr, pf = _prf(set(pred_edge_ids), set(gt_edge_ids))
    m.path_edge_precision, m.path_edge_recall, m.path_edge_f1 = pe, pr, pf
    m.exact_path_match = pred_edge_ids == gt_edge_ids  # ordered

    # ── Unsupported entity rate ──────────────────────────────────────────────
    predicted_entities = list(answer.dependency_path) + list(answer.affected_missions)
    if predicted_entities:
        unsupported_entities = sum(
            1 for e in predicted_entities if not index.node_exists(e)
        )
        m.unsupported_entity_rate = unsupported_entities / len(predicted_entities)
    else:
        m.unsupported_entity_rate = 0.0

    # ── Unsupported edge rate ────────────────────────────────────────────────
    n_steps = max(len(answer.dependency_path) - 1, 0)
    m.unsupported_edge_rate = (unsupported_steps / n_steps) if n_steps > 0 else 0.0

    # ── Path-validity metrics (Milestone 6 §3) ───────────────────────────────
    path = answer.dependency_path
    # path_graph_valid: every adjacent pair is a real graph edge (and >=1 step).
    m.path_graph_valid = n_steps > 0 and unsupported_steps == 0
    # path_contains_correct_mission: terminal node is the GT mission.
    m.path_contains_correct_mission = bool(path) and path[-1] in method_targets
    # path_connects_source_to_target: valid, starts at the question source,
    # and ends at the correct mission.
    m.path_connects_source_to_target = (
        m.path_graph_valid
        and bool(path)
        and path[0] == question.source_node_id
        and m.path_contains_correct_mission
    )

    m.error_category = _attribute_error(m)
    return m


def _attribute_error(m: DownstreamMetrics) -> str:
    """Single primary error label; all boolean flags are retained on the record."""
    if m.mission_accuracy >= 1.0 - _TOL and m.exact_path_match:
        return SUCCESS
    # Retrieval-limited outcomes take precedence over blaming the LLM.
    if not m.retrieval_complete:
        if not m.target_retrieved:
            return RETRIEVAL_TARGET_MISSING
        return RETRIEVAL_INCOMPLETE
    # Retrieval was complete → any remaining failure is reasoning.
    if m.unsupported_entity_rate > _TOL:
        return REASONING_UNSUPPORTED_ENTITY
    if m.unsupported_edge_rate > _TOL:
        return REASONING_UNSUPPORTED_EDGE
    if m.mission_accuracy < 1.0 - _TOL:
        return REASONING_WRONG_MISSION
    if not m.exact_path_match:
        return REASONING_INCOMPLETE_PATH
    return UNKNOWN


# ─── Aggregation ──────────────────────────────────────────────────────────────


@dataclass
class DownstreamDepthSummary:
    method: str
    depth: int
    n: int
    mission_accuracy: float
    mission_f1: float
    path_edge_f1: float
    exact_path_match_rate: float
    path_graph_valid_rate: float
    path_connects_rate: float
    path_contains_mission_rate: float
    unsupported_edge_rate: float
    unsupported_entity_rate: float
    parse_success_rate: float
    retrieval_recall: float
    # accuracy computed only over runs with complete retrieval (may be None)
    mission_accuracy_given_complete_retrieval: float | None
    path_f1_given_complete_retrieval: float | None
    n_complete_retrieval: int

    def to_dict(self) -> dict:
        return asdict(self)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def summarize_downstream_by_depth(
    metrics: list[DownstreamMetrics],
) -> list[DownstreamDepthSummary]:
    """Group per-run downstream metrics by (method, depth)."""
    by_key: dict[tuple[str, int], list[DownstreamMetrics]] = {}
    for m in metrics:
        by_key.setdefault((m.method, m.depth), []).append(m)

    out: list[DownstreamDepthSummary] = []
    for method, depth in sorted(by_key, key=lambda k: (k[0], k[1])):
        g = by_key[(method, depth)]
        complete = [x for x in g if x.retrieval_complete]
        acc_given_complete = (
            _mean([x.mission_accuracy for x in complete]) if complete else None
        )
        pathf1_given_complete = (
            _mean([x.path_edge_f1 for x in complete]) if complete else None
        )
        out.append(
            DownstreamDepthSummary(
                method=method,
                depth=depth,
                n=len(g),
                mission_accuracy=_mean([x.mission_accuracy for x in g]),
                mission_f1=_mean([x.mission_f1 for x in g]),
                path_edge_f1=_mean([x.path_edge_f1 for x in g]),
                exact_path_match_rate=_mean(
                    [1.0 if x.exact_path_match else 0.0 for x in g]
                ),
                path_graph_valid_rate=_mean(
                    [1.0 if x.path_graph_valid else 0.0 for x in g]
                ),
                path_connects_rate=_mean(
                    [1.0 if x.path_connects_source_to_target else 0.0 for x in g]
                ),
                path_contains_mission_rate=_mean(
                    [1.0 if x.path_contains_correct_mission else 0.0 for x in g]
                ),
                unsupported_edge_rate=_mean([x.unsupported_edge_rate for x in g]),
                unsupported_entity_rate=_mean([x.unsupported_entity_rate for x in g]),
                parse_success_rate=_mean([1.0 if x.parse_success else 0.0 for x in g]),
                retrieval_recall=_mean([x.retrieval_recall for x in g]),
                mission_accuracy_given_complete_retrieval=acc_given_complete,
                path_f1_given_complete_retrieval=pathf1_given_complete,
                n_complete_retrieval=len(complete),
            )
        )
    return out


def isclose(a: float, b: float) -> bool:
    return math.isclose(a, b, abs_tol=_TOL)
