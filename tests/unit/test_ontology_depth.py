"""Milestone 3 ontology + depth tests.

* test_operational_service_layer_exists
* test_depth_five_questions_exist
* test_depth_matches_ground_truth_edge_count
"""

from __future__ import annotations

import pytest

from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.domain.models import NodeType, QuestionFamily


@pytest.fixture(scope="module")
def scenario_questions():
    gen = MissionGraphGenerator(
        seed=42,
        missions=3,
        capabilities_per_mission=1,
        op_services_per_capability=1,
        services_per_op_service=1,
        applications_per_service=1,
        hosts_per_application=1,
        events_count=5,
        dataset_id="ont-ds",
        scenario_id="ont-sc",
    )
    scenario = gen.generate()
    questions = QuestionBuilder(
        scenario=scenario,
        host_chains=gen.get_host_chains(),
        depths=[1, 2, 3, 4, 5],
        families=[QuestionFamily.ENDPOINT_IDENTIFICATION],
        questions_per_depth=3,
        seed=42,
    ).build()
    return scenario, questions


@pytest.mark.unit
def test_operational_service_layer_exists(scenario_questions):
    """The six-level ontology must include OperationalService nodes and edges."""
    scenario, _ = scenario_questions
    op_nodes = [n for n in scenario.nodes if n.node_type == NodeType.OPERATIONAL_SERVICE]
    assert op_nodes, "No OperationalService nodes found"

    # An OperationalService must sit between Capability and TechnicalService:
    # some Capability DEPENDS_ON an OperationalService, and that OperationalService
    # DEPENDS_ON a TechnicalService.
    by_id = {n.id: n for n in scenario.nodes}
    cap_to_op = [
        e
        for e in scenario.edges
        if by_id[e.source_id].node_type == NodeType.CAPABILITY
        and by_id[e.target_id].node_type == NodeType.OPERATIONAL_SERVICE
    ]
    op_to_tech = [
        e
        for e in scenario.edges
        if by_id[e.source_id].node_type == NodeType.OPERATIONAL_SERVICE
        and by_id[e.target_id].node_type == NodeType.TECHNICAL_SERVICE
    ]
    assert cap_to_op, "No Capability -> OperationalService edge"
    assert op_to_tech, "No OperationalService -> TechnicalService edge"


@pytest.mark.unit
def test_depth_five_questions_exist(scenario_questions):
    _, questions = scenario_questions
    depth5 = [q for q in questions if q.depth == 5]
    assert depth5, "No depth-5 questions generated"
    for q in depth5:
        assert q.target_type == NodeType.MISSION


@pytest.mark.unit
def test_depth_matches_ground_truth_edge_count(scenario_questions):
    _, questions = scenario_questions
    for q in questions:
        assert len(q.ground_truth_edges) == q.depth
        assert len(q.ground_truth.primary_path.nodes) == q.depth + 1
