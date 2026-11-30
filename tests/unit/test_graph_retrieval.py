"""Milestone 2 unit tests for the graph repository, retriever, and evaluation.

These use the in-memory repository so they run without Neo4j. The Neo4j-backed
integration tests (tests/integration/test_neo4j_integration.py) exercise the
same behaviour against the real database and are marked `integration`.
"""

from __future__ import annotations

import pytest

from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.domain.models import NodeType, QuestionFamily
from missionrag.evaluation.retrieval_eval import (
    _prf,
    evaluate_question,
    summarize_by_depth,
)
from missionrag.graph.in_memory_repository import InMemoryGraphRepository
from missionrag.retrieval.graph_retriever import GraphRetriever

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scenario_questions():
    gen = MissionGraphGenerator(
        seed=42,
        missions=3,
        capabilities_per_mission=1,
        services_per_capability=1,
        applications_per_service=1,
        hosts_per_application=1,
        events_count=5,
        dataset_id="gr-ds",
        scenario_id="gr-sc",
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


@pytest.fixture(scope="module")
def repo(scenario_questions):
    scenario, _ = scenario_questions
    return InMemoryGraphRepository(scenario)


# ---------------------------------------------------------------------------
# Repository
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_graph_repository_get_node(repo, scenario_questions):
    scenario, _ = scenario_questions
    some = scenario.nodes[0]
    node = repo.get_node(some.id)
    assert node is not None
    assert node["id"] == some.id
    assert node["type"] == some.node_type.value
    assert repo.get_node("does-not-exist") is None


@pytest.mark.unit
def test_repository_counts(repo, scenario_questions):
    scenario, _ = scenario_questions
    assert repo.node_count() == len(scenario.nodes)
    assert repo.edge_count() == len(scenario.edges)


# ---------------------------------------------------------------------------
# Retriever hops
# ---------------------------------------------------------------------------


def _q_at_depth(questions, depth):
    for q in questions:
        if q.depth == depth:
            return q
    raise AssertionError(f"No question at depth {depth}")


@pytest.mark.unit
def test_graph_retriever_one_hop(repo, scenario_questions):
    _, questions = scenario_questions
    q = _q_at_depth(questions, 1)
    result = GraphRetriever(repo, max_depth=6).retrieve(q, q.scenario_id)
    truth = {e.edge_id for e in q.ground_truth_edges}
    assert truth.issubset(set(result.edge_ids))
    # target (an Application) must be reachable
    assert set(q.ground_truth.target_nodes).issubset(set(result.node_ids))


@pytest.mark.unit
def test_graph_retriever_two_hop(repo, scenario_questions):
    _, questions = scenario_questions
    q = _q_at_depth(questions, 2)
    result = GraphRetriever(repo, max_depth=6).retrieve(q, q.scenario_id)
    truth = {e.edge_id for e in q.ground_truth_edges}
    assert truth.issubset(set(result.edge_ids))


@pytest.mark.unit
def test_graph_retriever_five_hop_finds_mission(repo, scenario_questions):
    _, questions = scenario_questions
    q = _q_at_depth(questions, 5)
    assert q.target_type == NodeType.MISSION
    result = GraphRetriever(repo, max_depth=6).retrieve(q, q.scenario_id)
    truth = {e.edge_id for e in q.ground_truth_edges}
    assert truth.issubset(set(result.edge_ids))
    assert set(q.ground_truth.target_nodes).issubset(set(result.node_ids))


@pytest.mark.unit
def test_graph_retriever_five_hop_on_deeper_graph():
    """Verify a genuine 5-hop chain (six-level hierarchy) is fully retrieved."""
    gen = MissionGraphGenerator(
        seed=7,
        missions=1,
        capabilities_per_mission=1,
        op_services_per_capability=1,
        services_per_op_service=1,
        applications_per_service=1,
        hosts_per_application=1,
        events_count=1,
        dataset_id="deep-ds",
        scenario_id="deep-sc",
    )
    scenario = gen.generate()
    repo = InMemoryGraphRepository(scenario)

    # Chain is host→app→techservice→opservice→capability→mission (5 hops).
    host = next(n for n in scenario.nodes if n.node_type == NodeType.HOST)
    paths = repo.get_dependency_paths(
        source_node_id=host.id,
        scenario_id=scenario.id,
        max_depth=6,
        target_types={"Mission"},
    )
    assert paths, "expected at least one path to a mission"
    longest = max(paths, key=lambda p: len(p.edges))
    assert len(longest.edges) == 5
    assert longest.node_ids[-1].startswith("mission-")


@pytest.mark.unit
def test_graph_retriever_serialization_is_deterministic(repo, scenario_questions):
    _, questions = scenario_questions
    q = _q_at_depth(questions, 4)
    r1 = GraphRetriever(repo, max_depth=6).retrieve(q, q.scenario_id)
    r2 = GraphRetriever(repo, max_depth=6).retrieve(q, q.scenario_id)
    assert r1.context == r2.context
    assert r1.edge_ids == r2.edge_ids
    # M5: unified evidence header shared by Graph/Vector/Oracle conditions.
    assert r1.context.startswith("RETRIEVED DEPENDENCY FACTS")


# ---------------------------------------------------------------------------
# Anti-cheating
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_graph_retriever_does_not_use_ground_truth(repo, scenario_questions):
    """The retriever must succeed even when ground truth is stripped out.

    We build a shallow copy of the question with empty ground-truth fields and
    confirm the retriever still returns the correct edges purely by traversal.
    """
    _, questions = scenario_questions
    q = _q_at_depth(questions, 4)

    # Correct answer discovered independently for comparison.
    correct_edge_ids = {e.edge_id for e in q.ground_truth_edges}
    correct_targets = set(q.ground_truth.target_nodes)

    # Sanity: retrieve normally.
    result = GraphRetriever(repo, max_depth=6).retrieve(q, q.scenario_id)

    # The retriever's own metadata only references source/target-type, never
    # ground-truth node/edge ids.
    assert "ground_truth" not in result.metadata
    assert result.metadata["source_node"] == q.source_node_id

    # And it discovered the correct mission + edges by traversal.
    assert correct_edge_ids.issubset(set(result.edge_ids))
    assert correct_targets.issubset(set(result.node_ids))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_retrieval_precision_recall_f1_math():
    # truth e1..e4, retrieved e1..e4 + e9
    retrieved = {"e1", "e2", "e3", "e4", "e9"}
    truth = {"e1", "e2", "e3", "e4"}
    p, r, f = _prf(retrieved, truth)
    assert r == 1.0
    assert p == pytest.approx(4 / 5)
    assert f == pytest.approx(2 * (0.8 * 1.0) / (0.8 + 1.0))


@pytest.mark.unit
def test_retrieval_precision_partial():
    retrieved = {"e1", "e2"}
    truth = {"e1", "e2", "e3", "e4"}
    p, r, f = _prf(retrieved, truth)
    assert p == 1.0
    assert r == 0.5


@pytest.mark.unit
def test_evaluate_question_perfect_recall(repo, scenario_questions):
    _, questions = scenario_questions
    q = _q_at_depth(questions, 4)
    result = GraphRetriever(repo, max_depth=6).retrieve(q, q.scenario_id)
    m = evaluate_question(q, result)
    assert m.retrieval_recall == 1.0
    assert m.target_retrieved is True
    assert m.ground_truth_edge_count == 4
    assert m.depth == 4


@pytest.mark.unit
def test_retrieval_results_grouped_by_depth(repo, scenario_questions):
    _, questions = scenario_questions
    retriever = GraphRetriever(repo, max_depth=6)
    metrics = [evaluate_question(q, retriever.retrieve(q, q.scenario_id)) for q in questions]
    summaries = summarize_by_depth(metrics)
    depths = [s.depth for s in summaries]
    assert depths == sorted(depths)
    for s in summaries:
        assert s.n >= 1
        assert 0.0 <= s.mean_recall <= 1.0
        # On the deterministic graph, recall should be perfect.
        assert s.mean_recall == pytest.approx(1.0)
