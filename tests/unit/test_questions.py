"""Tests: test_question_depth_correct, test_ground_truth_path_exists (spec §78)
plus Update-001 ground_truth_edges checks."""

from __future__ import annotations

import pytest

from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.domain.models import NodeType, QuestionFamily

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def scenario_and_chains():
    gen = MissionGraphGenerator(
        seed=42,
        missions=3,
        capabilities_per_mission=1,
        services_per_capability=1,
        applications_per_service=1,
        hosts_per_application=1,
        events_count=5,
        dataset_id="test-ds",
        scenario_id="test-sc",
    )
    scenario = gen.generate()
    return scenario, gen.get_host_chains()


@pytest.fixture(scope="module")
def all_questions(scenario_and_chains):
    scenario, chains = scenario_and_chains
    builder = QuestionBuilder(
        scenario=scenario,
        host_chains=chains,
        depths=[1, 2, 3, 4, 5],
        families=[
            QuestionFamily.ENDPOINT_IDENTIFICATION,
            QuestionFamily.DEPENDENCY_EXPLANATION,
        ],
        questions_per_depth=3,
        seed=42,
    )
    return builder.build()


# ---------------------------------------------------------------------------
# test_question_depth_correct
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_question_depth_correct(all_questions):
    """Declared depth must equal the number of hops in ground_truth path."""
    assert len(all_questions) > 0, "No questions generated"
    for q in all_questions:
        assert q.depth == q.ground_truth.depth, (
            f"Question {q.id!r}: declared depth {q.depth} != "
            f"ground truth depth {q.ground_truth.depth}"
        )


@pytest.mark.unit
def test_question_depths_cover_requested_range(all_questions):
    """Questions must be present for every requested depth."""
    depths_present = {q.depth for q in all_questions}
    for d in [1, 2, 3, 4, 5]:
        assert d in depths_present, f"No questions generated for depth {d}"


# ---------------------------------------------------------------------------
# test_ground_truth_path_exists
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_ground_truth_path_exists(scenario_and_chains, all_questions):
    """Every node in every ground-truth path must exist in the scenario."""
    scenario, _ = scenario_and_chains
    node_ids = {n.id for n in scenario.nodes}

    for q in all_questions:
        for path in q.ground_truth.paths:
            for nid in path.nodes:
                assert nid in node_ids, (
                    f"Question {q.id!r}: path node {nid!r} not in scenario"
                )


@pytest.mark.unit
def test_ground_truth_path_edges_exist_in_scenario(scenario_and_chains, all_questions):
    """Every consecutive pair in the ground-truth path must be connected by an edge."""
    scenario, _ = scenario_and_chains
    edge_set = {(e.source_id, e.target_id) for e in scenario.edges}

    for q in all_questions:
        for path in q.ground_truth.paths:
            nodes = path.nodes
            for a, b in zip(nodes[:-1], nodes[1:]):
                connected = (a, b) in edge_set or (b, a) in edge_set
                assert connected, (
                    f"Question {q.id!r}: no edge between {a!r} and {b!r} in scenario"
                )


# ---------------------------------------------------------------------------
# Update-001: ground_truth_edges checks
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_ground_truth_edges_length_equals_depth(all_questions):
    """ground_truth_edges count must equal question depth (Update-001)."""
    for q in all_questions:
        assert len(q.ground_truth_edges) == q.depth, (
            f"Question {q.id!r}: "
            f"ground_truth_edges={len(q.ground_truth_edges)}, depth={q.depth}"
        )


@pytest.mark.unit
def test_ground_truth_edges_reference_real_graph_edges(scenario_and_chains, all_questions):
    """Each GroundTruthEdge must reference an edge that exists in the scenario."""
    scenario, _ = scenario_and_chains
    edge_set = {(e.source_id, e.target_id) for e in scenario.edges}

    for q in all_questions:
        for gte in q.ground_truth_edges:
            pair = (gte.source, gte.target)
            assert pair in edge_set, (
                f"Question {q.id!r}: ground_truth_edge "
                f"({gte.source!r} → {gte.target!r}) not found in scenario edges"
            )


@pytest.mark.unit
def test_ground_truth_edges_form_connected_chain(all_questions):
    """Consecutive GroundTruthEdge pairs must share a node (chain is connected)."""
    for q in all_questions:
        edges = q.ground_truth_edges
        if len(edges) < 2:
            continue
        for prev, nxt in zip(edges[:-1], edges[1:]):
            # The chain goes host→app→… in chain direction, but edge direction
            # is app→host, svc→app, …  The target of prev should be the source
            # of nxt OR they share a node via the chain direction.
            # We check connectivity in chain (subchain) node order.
            prev_nodes = {prev.source, prev.target}
            nxt_nodes = {nxt.source, nxt.target}
            assert prev_nodes & nxt_nodes, (
                f"Question {q.id!r}: ground_truth_edge chain is disconnected "
                f"between ({prev.source},{prev.target}) and ({nxt.source},{nxt.target})"
            )


@pytest.mark.unit
def test_questions_have_non_empty_text(all_questions):
    """Every question must have non-empty text."""
    for q in all_questions:
        assert q.text.strip(), f"Question {q.id!r} has empty text"


@pytest.mark.unit
def test_depth5_questions_target_mission(all_questions):
    """Depth-5 questions must target a Mission node (six-level hierarchy)."""
    depth5 = [q for q in all_questions if q.depth == 5]
    assert depth5, "No depth-5 questions generated"
    for q in depth5:
        assert q.target_type == NodeType.MISSION, (
            f"Depth-5 question {q.id!r} targets {q.target_type!r}, expected Mission"
        )


@pytest.mark.unit
def test_depth4_questions_target_capability(all_questions):
    """Depth-4 questions must target a Capability node."""
    depth4 = [q for q in all_questions if q.depth == 4]
    assert depth4, "No depth-4 questions generated"
    for q in depth4:
        assert q.target_type == NodeType.CAPABILITY, (
            f"Depth-4 question {q.id!r} targets {q.target_type!r}, expected Capability"
        )


@pytest.mark.unit
def test_questions_are_reproducible(scenario_and_chains):
    """Building questions twice with the same seed must produce identical results."""
    scenario, chains = scenario_and_chains

    def _build():
        return QuestionBuilder(
            scenario=scenario,
            host_chains=chains,
            depths=[1, 2, 3, 4],
            families=[QuestionFamily.ENDPOINT_IDENTIFICATION],
            questions_per_depth=2,
            seed=42,
        ).build()

    qs1 = _build()
    qs2 = _build()

    assert len(qs1) == len(qs2)
    for q1, q2 in zip(qs1, qs2):
        assert q1.id == q2.id
        assert q1.text == q2.text
        assert q1.depth == q2.depth
        assert q1.ground_truth.target_nodes == q2.ground_truth.target_nodes
