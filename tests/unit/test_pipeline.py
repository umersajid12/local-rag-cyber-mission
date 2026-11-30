"""Tests: end-to-end pipeline determinism and dataset-ID stability."""

from __future__ import annotations

import json

import pytest

from missionrag.datasets.pipeline import _derive_dataset_id, generate_and_export

# ---------------------------------------------------------------------------
# Dataset ID
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_dataset_id_is_stable():
    """Same config dict must always produce the same dataset ID."""
    cfg = {"seed": 42, "graph": {"missions": 2}}
    assert _derive_dataset_id(cfg) == _derive_dataset_id(cfg)


@pytest.mark.unit
def test_dataset_id_changes_with_seed():
    cfg1 = {"seed": 42, "graph": {"missions": 2}}
    cfg2 = {"seed": 99, "graph": {"missions": 2}}
    assert _derive_dataset_id(cfg1) != _derive_dataset_id(cfg2)


@pytest.mark.unit
def test_dataset_id_prefix():
    cfg = {"seed": 1}
    assert _derive_dataset_id(cfg).startswith("missiongraph-")


# ---------------------------------------------------------------------------
# Full pipeline determinism
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fixture_config(tmp_path_factory):
    """Write a minimal fixture YAML and return its path."""
    tmp = tmp_path_factory.mktemp("pipeline_cfg")
    cfg = tmp / "fixture.yaml"
    cfg.write_text(
        "seed: 5\n"
        "dataset:\n"
        "  name: pipeline-test\n"
        "  description: test\n"
        "graph:\n"
        "  missions: 2\n"
        "  capabilities_per_mission: 1\n"
        "  services_per_capability: 1\n"
        "  applications_per_service: 1\n"
        "  hosts_per_application: 1\n"
        "branching:\n"
        "  shared_services_probability: 0.0\n"
        "  shared_app_probability: 0.0\n"
        "noise:\n"
        "  distractor_nodes: 0\n"
        "  distractor_edges: 0\n"
        "events:\n"
        "  count: 3\n"
        "questions:\n"
        "  depths: [1, 2, 3, 4]\n"
        "  questions_per_depth: 2\n"
        "  families:\n"
        "    - endpoint_identification\n"
    )
    return cfg


@pytest.mark.unit
def test_pipeline_produces_all_output_files(fixture_config, tmp_path):
    metadata = generate_and_export(
        config_path=fixture_config,
        output_root=tmp_path,
        strict_validation=True,
    )
    out = tmp_path / metadata.dataset_id
    for fname in ("graph.json", "nodes.csv", "relationships.csv",
                  "documents.jsonl", "questions.jsonl", "metadata.json"):
        assert (out / fname).exists(), f"Pipeline did not write {fname}"


@pytest.mark.unit
def test_pipeline_is_deterministic(fixture_config, tmp_path):
    """Running the pipeline twice must produce identical questions.jsonl."""
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    m1 = generate_and_export(config_path=fixture_config, output_root=out1)
    m2 = generate_and_export(config_path=fixture_config, output_root=out2)

    assert m1.dataset_id == m2.dataset_id

    q1 = (out1 / m1.dataset_id / "questions.jsonl").read_text()
    q2 = (out2 / m2.dataset_id / "questions.jsonl").read_text()
    assert q1 == q2, "questions.jsonl differs across two runs with same config"


@pytest.mark.unit
def test_pipeline_question_sample_has_valid_chain(fixture_config, tmp_path):
    """The first generated question must have a valid dependency chain."""
    metadata = generate_and_export(
        config_path=fixture_config, output_root=tmp_path / "chain-test"
    )
    out = tmp_path / "chain-test" / metadata.dataset_id
    lines = [
        line
        for line in (out / "questions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert lines, "No questions in output"
    q = json.loads(lines[0])

    # nodes and edges counts are consistent
    assert len(q["ground_truth_nodes"]) == q["depth"] + 1
    assert len(q["ground_truth_edges"]) == q["depth"]

    # Each edge connects consecutive nodes in the chain
    nodes = q["ground_truth_nodes"]
    edges = q["ground_truth_edges"]
    for i, gte in enumerate(edges):
        pair = {gte["source"], gte["target"]}
        chain_pair = {nodes[i], nodes[i + 1]}
        assert pair == chain_pair, (
            f"Edge {i}: {pair} does not connect {chain_pair}"
        )
