"""Hand-checked cases for the supplementary path scorer (post hoc).

The small graph mirrors question q-000001 of the clean dataset:
mission-001 -> capability-002 -> operationalservice-003 -> technicalservice-004
-> application-005 -> host-006, with edges e1 (top) to e5 (bottom). An edge
u -> v means "u depends on v".
"""

from __future__ import annotations

import pytest

from missionrag.evaluation.path_rescoring import (
    DirectedGraphIndex,
    graph_only_answer,
    score_answer,
)

M, C, O, T, A, H = ("mission-001", "capability-002", "operationalservice-003",
                    "technicalservice-004", "application-005", "host-006")
TYPES = {M: "Mission", C: "Capability", O: "OperationalService",
         T: "TechnicalService", A: "Application", H: "Host"}
EDGES = [("e1", M, C), ("e2", C, O), ("e3", O, T), ("e4", T, A), ("e5", A, H)]
GT = ["e5", "e4", "e3", "e2", "e1"]            # host -> mission order
EXACT = [H, A, T, O, C, M]


@pytest.fixture(scope="module")
def index():
    nodes = [{"id": k, "node_type": v} for k, v in TYPES.items()]
    edges = [{"id": i, "source_id": s, "target_id": t, "relationship_type": "DEPENDS_ON"}
             for i, s, t in EDGES]
    return DirectedGraphIndex(nodes, edges)


def score(index, path, missions=(M,), evidence=GT, parse=True):
    return score_answer(
        question_id="q", method="m", depth=5, source_node=H, targets=[M],
        gt_edge_ids=GT, evidence_edge_ids=list(evidence), parse_success=parse,
        affected_missions=list(missions), dependency_path=path, index=index)


def test_exact_path(index):
    s = score(index, EXACT)
    assert (s.e2e_path_precision, s.e2e_path_recall, s.e2e_path_f1) == (1.0, 1.0, 1.0)
    assert s.exact_ordered_path and s.direction_valid_path and s.evidence_grounded_path
    assert s.path_outcome == "exact" and s.answer_outcome == "correct"
    assert s.evidence_status == "complete"


def test_q000001_mis_copied_identifier(index):
    # The thesis example: capability-0_02 instead of capability-002.
    s = score(index, [H, A, T, O, "capability-0_02", M])
    assert s.n_steps == 5 and s.steps_direction_correct == 3 and s.steps_not_an_edge == 2
    assert s.e2e_path_precision == pytest.approx(0.6)
    assert s.e2e_path_recall == pytest.approx(0.6)
    assert s.e2e_path_f1 == pytest.approx(0.6)
    assert not s.exact_ordered_path and not s.direction_valid_path
    assert s.unsupported_id_occurrences == 1 and s.predicted_id_occurrences == 7
    assert s.unsupported_unique_ids == 1 and s.predicted_unique_ids == 6
    assert s.path_outcome == "contains_non_edge" and s.mission_correct


def test_reversed_path_gets_no_credit(index):
    s = score(index, list(reversed(EXACT)))
    assert s.steps_reversed == 5 and s.e2e_path_f1 == 0.0
    assert not s.direction_valid_path and s.evidence_grounded_path
    assert s.path_outcome == "contains_reversed_step"


def test_repeated_steps_stay_in_the_denominator(index):
    s = score(index, [H, A, T, A, T, O, C, M])
    assert s.n_steps == 7 and s.steps_reversed == 1 and s.repeated_nodes
    assert s.e2e_path_precision == pytest.approx(5 / 7)
    assert s.e2e_path_recall == 1.0
    assert s.e2e_path_f1 == pytest.approx(10 / 12)


def test_real_edge_missing_from_evidence_is_ungrounded(index):
    s = score(index, EXACT, evidence=["e5", "e4", "e2", "e1"])
    assert s.direction_valid_path and s.exact_ordered_path
    assert not s.evidence_grounded_path and s.steps_ungrounded == 1
    assert s.evidence_status == "incomplete"


def test_path_that_stops_below_the_mission(index):
    s = score(index, [H, A, T, O, C])
    assert s.e2e_path_precision == 1.0 and s.e2e_path_recall == pytest.approx(0.8)
    assert not s.direction_valid_path and s.path_outcome == "wrong_endpoint"


def test_abstained_and_empty_path(index):
    s = score(index, [], missions=())
    assert s.answer_outcome == "abstained" and s.path_outcome == "empty"
    assert s.e2e_path_f1 == 0.0 and not s.direction_valid_path


def test_parse_failure(index):
    s = score(index, EXACT, parse=False)
    assert s.answer_outcome == "parse_failure" and s.path_outcome == "parse_failure"
    assert s.e2e_path_f1 == 0.0 and not s.mission_correct


def test_wrong_mission_is_incorrect(index):
    s = score(index, [H, A], missions=("mission-999",))
    assert s.answer_outcome == "incorrect" and not s.mission_correct


def test_graph_only_answer_rebuilds_the_chain():
    missions, path = graph_only_answer(H, EDGES, TYPES)
    assert missions == [M] and path == EXACT


def test_graph_only_answer_with_two_missions_returns_no_single_path():
    types = dict(TYPES, **{"mission-002": "Mission"})
    edges = EDGES + [("e6", "mission-002", C)]
    missions, path = graph_only_answer(H, edges, types)
    assert missions == [M, "mission-002"] and path == []
