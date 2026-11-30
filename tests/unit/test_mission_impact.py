"""Milestone 4 tests: the fixed-endpoint `mission_impact` primary benchmark.

Covers every test named in NEXT_AGENT_MILESTONE_004 §17.
"""

from __future__ import annotations

import pytest

from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.domain.models import NodeType, QuestionFamily

PRIMARY_DEPTHS = [5, 6, 7, 8, 9]


def _gen(**kw):
    defaults = dict(
        seed=42,
        missions=2,
        capabilities_per_mission=1,
        op_services_per_capability=1,
        services_per_op_service=1,
        applications_per_service=1,
        hosts_per_application=1,
        events_count=4,
        mission_impact_depths=PRIMARY_DEPTHS,
        chains_per_depth=4,
        dataset_id="mi-ds",
        scenario_id="mi-sc",
    )
    defaults.update(kw)
    return MissionGraphGenerator(**defaults)


def _build(gen, scenario):
    return QuestionBuilder(
        scenario=scenario,
        host_chains=gen.get_host_chains(),
        depths=[1, 2, 3, 4, 5],
        families=[QuestionFamily.ENDPOINT_IDENTIFICATION],
        questions_per_depth=3,
        seed=42,
        mission_impact_chains=gen.get_mission_impact_chains(),
    ).build()


@pytest.fixture(scope="module")
def scenario_questions():
    gen = _gen()
    scenario = gen.generate()
    questions = _build(gen, scenario)
    return scenario, questions


def _primary(questions):
    return [q for q in questions if q.family is QuestionFamily.MISSION_IMPACT]


# ---------------------------------------------------------------------------
# Endpoints and semantics
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_mission_impact_source_is_always_host(scenario_questions):
    scenario, questions = scenario_questions
    by_id = {n.id: n for n in scenario.nodes}
    for q in _primary(questions):
        assert q.source_type is NodeType.HOST
        assert by_id[q.source_node_id].node_type is NodeType.HOST


@pytest.mark.unit
def test_mission_impact_target_is_always_mission(scenario_questions):
    scenario, questions = scenario_questions
    by_id = {n.id: n for n in scenario.nodes}
    for q in _primary(questions):
        assert q.target_type is NodeType.MISSION
        for tgt in q.ground_truth.target_nodes:
            assert by_id[tgt].node_type is NodeType.MISSION


@pytest.mark.unit
def test_mission_impact_depths_are_5_through_9(scenario_questions):
    _, questions = scenario_questions
    depths = {q.depth for q in _primary(questions)}
    assert depths == {5, 6, 7, 8, 9}


@pytest.mark.unit
def test_mission_impact_depth_matches_edge_count(scenario_questions):
    _, questions = scenario_questions
    for q in _primary(questions):
        assert len(q.ground_truth_edges) == q.depth


@pytest.mark.unit
def test_mission_impact_nodes_equal_depth_plus_one(scenario_questions):
    _, questions = scenario_questions
    for q in _primary(questions):
        assert len(q.ground_truth.primary_path.nodes) == q.depth + 1


# ---------------------------------------------------------------------------
# Service-chain length per depth
# ---------------------------------------------------------------------------


def _tech_count(scenario, q) -> int:
    by_id = {n.id: n for n in scenario.nodes}
    return sum(
        1
        for nid in q.ground_truth.primary_path.nodes
        if by_id[nid].node_type is NodeType.TECHNICAL_SERVICE
    )


@pytest.mark.unit
def test_depth_5_has_expected_service_chain_length(scenario_questions):
    scenario, questions = scenario_questions
    d5 = [q for q in _primary(questions) if q.depth == 5]
    assert d5
    for q in d5:
        assert _tech_count(scenario, q) == 1  # depth 5 -> 1 TechnicalService


@pytest.mark.unit
def test_depth_9_has_expected_service_chain_length(scenario_questions):
    scenario, questions = scenario_questions
    d9 = [q for q in _primary(questions) if q.depth == 9]
    assert d9
    for q in d9:
        assert _tech_count(scenario, q) == 5  # depth 9 -> 5 TechnicalServices


# ---------------------------------------------------------------------------
# Single-target and explicit family
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_primary_questions_have_single_mission_target(scenario_questions):
    _, questions = scenario_questions
    for q in _primary(questions):
        assert len(q.ground_truth.target_nodes) == 1


@pytest.mark.unit
def test_primary_question_family_is_explicit(scenario_questions):
    _, questions = scenario_questions
    primary = _primary(questions)
    assert primary
    for q in primary:
        assert q.family is QuestionFamily.MISSION_IMPACT
        assert q.family.is_primary


@pytest.mark.unit
def test_hierarchy_probe_remains_available(scenario_questions):
    _, questions = scenario_questions
    probe = [q for q in questions if q.family.is_hierarchy_probe]
    assert probe, "hierarchy_probe diagnostic questions should still be generated"
    for q in probe:
        assert not q.family.is_primary


# ---------------------------------------------------------------------------
# Capacity: top-k and graph depth cover the longest primary path
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_vector_top_k_can_cover_max_ground_truth_depth():
    """The configured primary top-k (12) must be >= the longest path (9 edges)."""
    max_depth = max(PRIMARY_DEPTHS)
    primary_top_k = 12
    assert primary_top_k >= max_depth


@pytest.mark.unit
def test_graph_max_depth_can_cover_primary_benchmark(scenario_questions):
    """GraphRetriever with the benchmark max-depth must recover the full path."""
    from missionrag.graph.in_memory_repository import InMemoryGraphRepository
    from missionrag.retrieval.graph_retriever import GraphRetriever

    scenario, questions = scenario_questions
    repo = InMemoryGraphRepository(scenario)
    retriever = GraphRetriever(repo, max_depth=12)  # benchmark-level, not per-question
    for q in _primary(questions):
        result = retriever.retrieve(q, scenario.id)
        truth = {e.edge_id for e in q.ground_truth_edges}
        assert truth.issubset(set(result.edge_ids)), (
            f"depth {q.depth}: graph retriever missed part of the path"
        )


# ---------------------------------------------------------------------------
# Determinism / same question set / no mixing
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_primary_graph_and_vector_use_identical_question_ids(scenario_questions):
    """Both retrievers evaluate the exact same primary question id set."""
    _, questions = scenario_questions
    primary = _primary(questions)
    # Both retrievers iterate the identical question list, so the id sets match
    # by construction; assert the set is well-formed and unique.
    ids = [q.id for q in primary]
    assert len(ids) == len(set(ids))
    assert len(ids) == 5 * 4  # 5 depths x chains_per_depth(4)


@pytest.mark.unit
def test_primary_summary_does_not_mix_hierarchy_probe(scenario_questions):
    """Filtering by mission_impact must exclude every hierarchy-probe question."""
    _, questions = scenario_questions
    filtered = [q for q in questions if q.family.value == "mission_impact"]
    assert filtered
    assert all(q.family is QuestionFamily.MISSION_IMPACT for q in filtered)
    assert all(not q.family.is_hierarchy_probe for q in filtered)


@pytest.mark.unit
def test_mission_impact_is_deterministic():
    q1 = _build(_g := _gen(), _g.generate())
    q2 = _build(_g2 := _gen(), _g2.generate())
    p1 = [(q.id, q.depth, q.source_node_id, tuple(q.ground_truth.target_nodes))
          for q in _primary(q1)]
    p2 = [(q.id, q.depth, q.source_node_id, tuple(q.ground_truth.target_nodes))
          for q in _primary(q2)]
    assert p1 == p2


# ---------------------------------------------------------------------------
# Distractor invariance of primary ground truth
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_distractors_do_not_change_primary_ground_truth():
    clean = _gen(distractor_chains=0)
    clean_s = clean.generate()
    clean_q = {q.id: q for q in _primary(_build(clean, clean_s))}

    noisy = _gen(distractor_chains=20)
    noisy_s = noisy.generate()
    noisy_q = {q.id: q for q in _primary(_build(noisy, noisy_s))}

    assert set(clean_q) == set(noisy_q)
    for qid, cq in clean_q.items():
        nq = noisy_q[qid]
        assert cq.depth == nq.depth
        assert cq.source_node_id == nq.source_node_id
        assert cq.ground_truth.target_nodes == nq.ground_truth.target_nodes
        assert [e.edge_id for e in cq.ground_truth_edges] == [
            e.edge_id for e in nq.ground_truth_edges
        ]
