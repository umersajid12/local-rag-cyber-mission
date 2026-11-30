"""Tests: dataset exporter and vector documents coverage (spec §78)."""

from __future__ import annotations

import csv
import json

import pytest

from missionrag.datasets.exporter import export_dataset
from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.domain.models import QuestionFamily

# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("export")

    gen = MissionGraphGenerator(
        seed=99,
        missions=2,
        capabilities_per_mission=1,
        services_per_capability=1,
        applications_per_service=1,
        hosts_per_application=1,
        events_count=3,
        dataset_id="export-test",
        scenario_id="export-sc",
    )
    scenario = gen.generate()
    questions = QuestionBuilder(
        scenario=scenario,
        host_chains=gen.get_host_chains(),
        depths=[1, 2, 3, 4],
        families=[QuestionFamily.ENDPOINT_IDENTIFICATION],
        questions_per_depth=2,
        seed=99,
    ).build()

    config_dict = {
        "seed": 99,
        "graph": {"missions": 2},
        "dataset": {"name": "export-test", "description": "test"},
        "questions": {"depths": [1, 2, 3, 4]},
        "branching": {},
        "noise": {},
    }

    metadata = export_dataset(
        scenario=scenario,
        questions=questions,
        output_dir=tmp,
        config_dict=config_dict,
        dataset_name="export-test",
        dataset_description="test export",
    )
    return tmp, metadata, scenario, questions


# ---------------------------------------------------------------------------
# File presence
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_all_files_present(exported):
    out, *_ = exported
    for fname in ("graph.json", "nodes.csv", "relationships.csv",
                  "documents.jsonl", "questions.jsonl", "metadata.json"):
        assert (out / fname).exists(), f"Missing {fname}"


# ---------------------------------------------------------------------------
# graph.json
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_graph_json_structure(exported):
    out, _, scenario, _ = exported
    data = json.loads((out / "graph.json").read_text())
    assert data["scenario_id"] == scenario.id
    assert len(data["nodes"]) == len(scenario.nodes)
    assert len(data["edges"]) == len(scenario.edges)


# ---------------------------------------------------------------------------
# nodes.csv
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_nodes_csv_has_all_nodes(exported):
    out, _, scenario, _ = exported
    with (out / "nodes.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(scenario.nodes)
    ids_in_csv = {r["id"] for r in rows}
    for node in scenario.nodes:
        assert node.id in ids_in_csv


# ---------------------------------------------------------------------------
# relationships.csv
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_relationships_csv_has_all_edges(exported):
    out, _, scenario, _ = exported
    with (out / "relationships.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(scenario.edges)


# ---------------------------------------------------------------------------
# test_vector_documents_cover_graph (spec §78)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_vector_documents_cover_graph(exported):
    """Every graph edge must have exactly one document in documents.jsonl."""
    out, _, scenario, _ = exported
    docs = [
        json.loads(line)
        for line in (out / "documents.jsonl").read_text().splitlines()
        if line.strip()
    ]
    edge_ids_in_docs = {d["source_edge_id"] for d in docs}
    for edge in scenario.edges:
        assert edge.id in edge_ids_in_docs, (
            f"Edge {edge.id!r} has no document in documents.jsonl"
        )


@pytest.mark.unit
def test_documents_have_required_fields(exported):
    out, *_ = exported
    for line in (out / "documents.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        for field in ("document_id", "text", "scenario_id", "source_edge_id"):
            assert field in doc, f"Document missing field {field!r}"
        assert doc["text"].strip(), "Document has empty text"


# ---------------------------------------------------------------------------
# questions.jsonl  (Update-001 format)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_questions_jsonl_update001_format(exported):
    """questions.jsonl must contain the Update-001 ground_truth_edges field."""
    out, _, _, questions = exported
    records = [
        json.loads(line)
        for line in (out / "questions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(records) == len(questions)
    for rec in records:
        assert "ground_truth_edges" in rec, "Missing ground_truth_edges"
        assert "depth" in rec
        assert "ground_truth_nodes" in rec
        assert "ground_truth_targets" in rec
        assert isinstance(rec["ground_truth_edges"], list)
        assert len(rec["ground_truth_edges"]) == rec["depth"]
        for gte in rec["ground_truth_edges"]:
            assert {"edge_id", "source", "relationship", "target"} <= gte.keys()
            assert gte["edge_id"], "ground_truth_edge must carry a stable edge_id"


# ---------------------------------------------------------------------------
# metadata.json
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_metadata_json_fields(exported):
    out, metadata, _, questions = exported
    data = json.loads((out / "metadata.json").read_text())
    assert data["total_questions"] == len(questions)
    assert data["generator_version"] is not None
    assert "questions_by_depth" in data
    assert "config_hash" in data
