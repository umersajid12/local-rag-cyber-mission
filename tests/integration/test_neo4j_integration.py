"""Neo4j-backed integration tests (Milestone 2).

Run with:  pytest -m integration

These require a running Neo4j reachable via the NEO4J_* environment variables
(see docker-compose.yml). If the driver isn't installed or Neo4j isn't
reachable, the tests are skipped rather than failed.

Covers:
* test_neo4j_loader_creates_expected_nodes
* test_neo4j_loader_creates_expected_edges
* test_loader_is_idempotent
* graph retrieval + metrics parity with the in-memory backend
"""

from __future__ import annotations

import uuid

import pytest

from missionrag.common.settings import Neo4jSettings
from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.domain.models import NodeType, QuestionFamily
from missionrag.evaluation.retrieval_eval import evaluate_question
from missionrag.retrieval.graph_retriever import GraphRetriever

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def neo4j_repo():
    neo4j = pytest.importorskip("neo4j")  # noqa: F841
    from missionrag.graph.neo4j_repository import Neo4jGraphRepository

    repo = Neo4jGraphRepository(Neo4jSettings.from_env())
    try:
        repo.connect()
        if not repo.verify_connectivity():
            pytest.skip("Neo4j is not reachable")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Neo4j unavailable: {exc}")
    yield repo
    repo.close()


@pytest.fixture(scope="module")
def scenario_questions():
    # Unique scenario id per run so tests don't collide with existing data.
    sid = f"it-sc-{uuid.uuid4().hex[:8]}"
    gen = MissionGraphGenerator(
        seed=42,
        missions=3,
        events_count=4,
        dataset_id="it-ds",
        scenario_id=sid,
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


def test_neo4j_loader_creates_expected_nodes(neo4j_repo, scenario_questions):
    scenario, _ = scenario_questions
    neo4j_repo.load_scenario(scenario)
    assert neo4j_repo.node_count(scenario.id) == len(scenario.nodes)


def test_neo4j_loader_creates_expected_edges(neo4j_repo, scenario_questions):
    scenario, _ = scenario_questions
    neo4j_repo.load_scenario(scenario)
    assert neo4j_repo.edge_count(scenario.id) == len(scenario.edges)


def test_loader_is_idempotent(neo4j_repo, scenario_questions):
    scenario, _ = scenario_questions
    neo4j_repo.load_scenario(scenario)
    n1, e1 = neo4j_repo.node_count(scenario.id), neo4j_repo.edge_count(scenario.id)
    # Re-load: counts must not change.
    neo4j_repo.load_scenario(scenario)
    n2, e2 = neo4j_repo.node_count(scenario.id), neo4j_repo.edge_count(scenario.id)
    assert (n1, e1) == (n2, e2)
    assert n1 == len(scenario.nodes)
    assert e1 == len(scenario.edges)


def test_neo4j_graph_retriever_matches_ground_truth(neo4j_repo, scenario_questions):
    scenario, questions = scenario_questions
    neo4j_repo.load_scenario(scenario)
    retriever = GraphRetriever(neo4j_repo, max_depth=6)

    depth5 = [q for q in questions if q.depth == 5]
    assert depth5
    for q in depth5:
        assert q.target_type == NodeType.MISSION
        result = retriever.retrieve(q, scenario.id)
        m = evaluate_question(q, result)
        assert m.retrieval_recall == 1.0
        assert m.target_retrieved is True
