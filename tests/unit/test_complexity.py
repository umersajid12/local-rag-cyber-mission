"""Milestone 3 benchmark-complexity tests: distractors and branching.

* test_distractor_generation_is_deterministic
* test_distractors_do_not_change_ground_truth_path
* test_branching_generation_is_deterministic
"""

from __future__ import annotations

import pytest

from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.domain.models import NodeType, QuestionFamily


def _gen(**kw):
    defaults = dict(
        seed=42,
        missions=3,
        capabilities_per_mission=1,
        op_services_per_capability=1,
        services_per_op_service=1,
        applications_per_service=1,
        hosts_per_application=1,
        events_count=5,
        dataset_id="cx-ds",
        scenario_id="cx-sc",
    )
    defaults.update(kw)
    return MissionGraphGenerator(**defaults)


def _questions(gen, scenario):
    return QuestionBuilder(
        scenario=scenario,
        host_chains=gen.get_host_chains(),
        depths=[1, 2, 3, 4, 5],
        families=[QuestionFamily.ENDPOINT_IDENTIFICATION],
        questions_per_depth=3,
        seed=42,
    ).build()


# ---------------------------------------------------------------------------
# Distractors
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_distractor_generation_is_deterministic():
    s1 = _gen(distractor_chains=10).generate()
    s2 = _gen(distractor_chains=10).generate()
    assert [(n.id, n.node_type) for n in s1.nodes] == [
        (n.id, n.node_type) for n in s2.nodes
    ]
    assert [(e.id, e.source_id, e.target_id) for e in s1.edges] == [
        (e.id, e.source_id, e.target_id) for e in s2.edges
    ]


@pytest.mark.unit
def test_distractors_add_nodes_without_new_question_sources():
    clean = _gen(distractor_chains=0)
    clean_scenario = clean.generate()
    clean_hosts = set(clean.get_host_chains())

    noisy = _gen(distractor_chains=10)
    noisy_scenario = noisy.generate()
    noisy_hosts = set(noisy.get_host_chains())

    # Distractors enlarge the graph...
    assert len(noisy_scenario.nodes) > len(clean_scenario.nodes)
    # ...but do not introduce new question-source hosts.
    assert clean_hosts == noisy_hosts


@pytest.mark.unit
def test_distractors_do_not_change_ground_truth_path():
    """Same seed: each question's ground-truth path is identical with/without noise."""
    clean = _gen(distractor_chains=0)
    clean_scenario = clean.generate()
    clean_qs = {q.id: q for q in _questions(clean, clean_scenario)}

    noisy = _gen(distractor_chains=10)
    noisy_scenario = noisy.generate()
    noisy_qs = {q.id: q for q in _questions(noisy, noisy_scenario)}

    assert set(clean_qs) == set(noisy_qs)
    for qid, cq in clean_qs.items():
        nq = noisy_qs[qid]
        assert cq.ground_truth.target_nodes == nq.ground_truth.target_nodes
        assert cq.ground_truth.primary_path.nodes == nq.ground_truth.primary_path.nodes
        assert [e.edge_id for e in cq.ground_truth_edges] == [
            e.edge_id for e in nq.ground_truth_edges
        ]


# ---------------------------------------------------------------------------
# Branching
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_branching_generation_is_deterministic():
    s1 = _gen(missions=4, shared_op_service_probability=0.5).generate()
    s2 = _gen(missions=4, shared_op_service_probability=0.5).generate()
    assert [(n.id, n.node_type) for n in s1.nodes] == [
        (n.id, n.node_type) for n in s2.nodes
    ]
    assert [(e.id, e.source_id, e.target_id) for e in s1.edges] == [
        (e.id, e.source_id, e.target_id) for e in s2.edges
    ]


@pytest.mark.unit
def test_branching_can_share_op_services():
    """With high branching probability, at least one op-service is shared.

    A shared OperationalService has more than one incoming Capability DEPENDS_ON
    edge.
    """
    gen = _gen(missions=6, shared_op_service_probability=1.0)
    scenario = gen.generate()
    by_id = {n.id: n for n in scenario.nodes}

    incoming_caps: dict[str, int] = {}
    for e in scenario.edges:
        if (
            by_id[e.source_id].node_type == NodeType.CAPABILITY
            and by_id[e.target_id].node_type == NodeType.OPERATIONAL_SERVICE
        ):
            incoming_caps[e.target_id] = incoming_caps.get(e.target_id, 0) + 1

    assert any(c > 1 for c in incoming_caps.values()), (
        "Expected at least one shared OperationalService under high branching"
    )


@pytest.mark.unit
def test_branching_questions_remain_single_target():
    gen = _gen(missions=4, shared_op_service_probability=0.5)
    scenario = gen.generate()
    for q in _questions(gen, scenario):
        assert len(q.ground_truth.target_nodes) == 1
