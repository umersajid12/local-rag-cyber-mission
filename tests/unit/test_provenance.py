"""Milestone 2, Stage A tests: stable edge IDs and document provenance.

* test_edge_ids_are_deterministic
* test_ground_truth_edges_have_ids
* test_document_provenance_maps_to_edge
"""

from __future__ import annotations

import json

import pytest

from missionrag.datasets.exporter import export_dataset
from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.domain.models import QuestionFamily


def _make_scenario(seed: int = 42):
    gen = MissionGraphGenerator(
        seed=seed,
        missions=3,
        capabilities_per_mission=1,
        services_per_capability=1,
        applications_per_service=1,
        hosts_per_application=1,
        events_count=5,
        dataset_id="prov-ds",
        scenario_id="prov-sc",
    )
    scenario = gen.generate()
    return scenario, gen.get_host_chains()


def _make_questions(scenario, chains):
    return QuestionBuilder(
        scenario=scenario,
        host_chains=chains,
        depths=[1, 2, 3, 4],
        families=[QuestionFamily.ENDPOINT_IDENTIFICATION],
        questions_per_depth=3,
        seed=42,
    ).build()


# ---------------------------------------------------------------------------
# test_edge_ids_are_deterministic
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_edge_ids_are_deterministic():
    """The same seed/config must yield the same edge IDs and endpoints."""
    s1, _ = _make_scenario(seed=42)
    s2, _ = _make_scenario(seed=42)

    e1 = [(e.id, e.source_id, e.target_id, e.relationship_type.value) for e in s1.edges]
    e2 = [(e.id, e.source_id, e.target_id, e.relationship_type.value) for e in s2.edges]
    assert e1 == e2

    # IDs must be unique
    ids = [e.id for e in s1.edges]
    assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# test_ground_truth_edges_have_ids
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_ground_truth_edges_have_ids():
    """Every ground-truth edge must carry the stable graph edge_id."""
    scenario, chains = _make_scenario()
    questions = _make_questions(scenario, chains)
    assert questions

    edge_id_set = {e.id for e in scenario.edges}
    for q in questions:
        assert q.ground_truth_edges
        for gte in q.ground_truth_edges:
            assert gte.edge_id, f"Question {q.id!r} has a ground-truth edge without an id"
            assert gte.edge_id in edge_id_set, (
                f"Question {q.id!r} references unknown edge_id {gte.edge_id!r}"
            )


@pytest.mark.unit
def test_ground_truth_edge_ids_match_endpoints():
    """The edge referenced by edge_id must connect the stated source/target."""
    scenario, chains = _make_scenario()
    questions = _make_questions(scenario, chains)
    edge_by_id = {e.id: e for e in scenario.edges}

    for q in questions:
        for gte in q.ground_truth_edges:
            edge = edge_by_id[gte.edge_id]
            assert edge.source_id == gte.source
            assert edge.target_id == gte.target
            assert edge.relationship_type.value == gte.relationship


# ---------------------------------------------------------------------------
# test_document_provenance_maps_to_edge
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_document_provenance_maps_to_edge(tmp_path):
    """Every exported document must trace back to exactly one graph edge."""
    scenario, chains = _make_scenario()
    questions = _make_questions(scenario, chains)

    export_dataset(
        scenario=scenario,
        questions=questions,
        output_dir=tmp_path,
        config_dict={"seed": 42, "graph": {}, "branching": {}, "noise": {}, "questions": {}},
        dataset_name="prov",
        dataset_description="provenance test",
    )

    edge_by_id = {e.id: e for e in scenario.edges}
    docs = [
        json.loads(line)
        for line in (tmp_path / "documents.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(docs) == len(scenario.edges)

    seen_edges = set()
    for doc in docs:
        # Canonical provenance fields required by Milestone 2 Stage A
        for field in ("document_id", "scenario_id", "source_edge_id",
                      "source_node", "relationship", "target_node", "text"):
            assert field in doc, f"document missing provenance field {field!r}"

        eid = doc["source_edge_id"]
        assert eid in edge_by_id, f"document references unknown edge {eid!r}"
        edge = edge_by_id[eid]
        # Provenance fields must match the actual edge
        assert doc["source_node"] == edge.source_id
        assert doc["target_node"] == edge.target_id
        assert doc["relationship"] == edge.relationship_type.value
        seen_edges.add(eid)

    # One document per edge, no duplicates
    assert seen_edges == set(edge_by_id.keys())
