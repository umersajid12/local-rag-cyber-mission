"""Unit tests for loading a generated dataset back from disk."""

from __future__ import annotations

import pytest

from missionrag.datasets.exporter import export_dataset
from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.loader import (
    find_dataset_dir,
    load_questions,
    load_scenario,
)
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.domain.models import QuestionFamily


@pytest.fixture()
def written_dataset(tmp_path):
    gen = MissionGraphGenerator(
        seed=42,
        missions=2,
        events_count=3,
        dataset_id="load-ds",
        scenario_id="load-sc",
    )
    scenario = gen.generate()
    questions = QuestionBuilder(
        scenario=scenario,
        host_chains=gen.get_host_chains(),
        depths=[1, 2, 3, 4],
        families=[QuestionFamily.ENDPOINT_IDENTIFICATION],
        questions_per_depth=2,
        seed=42,
    ).build()
    out = tmp_path / "ds"
    export_dataset(
        scenario=scenario,
        questions=questions,
        output_dir=out,
        config_dict={"seed": 42, "graph": {}, "branching": {}, "noise": {}, "questions": {}},
        dataset_name="load",
        dataset_description="loader test",
    )
    return out, scenario, questions


@pytest.mark.unit
def test_load_scenario_roundtrip(written_dataset):
    out, scenario, _ = written_dataset
    loaded = load_scenario(out)
    assert loaded.id == scenario.id
    assert len(loaded.nodes) == len(scenario.nodes)
    assert len(loaded.edges) == len(scenario.edges)
    orig_edges = {(e.id, e.source_id, e.target_id) for e in scenario.edges}
    loaded_edges = {(e.id, e.source_id, e.target_id) for e in loaded.edges}
    assert orig_edges == loaded_edges


@pytest.mark.unit
def test_load_questions_roundtrip(written_dataset):
    out, _, questions = written_dataset
    loaded = load_questions(out)
    assert len(loaded) == len(questions)
    by_id = {q.id: q for q in questions}
    for lq in loaded:
        oq = by_id[lq.id]
        assert lq.depth == oq.depth
        assert lq.source_node_id == oq.source_node_id
        assert {e.edge_id for e in lq.ground_truth_edges} == {
            e.edge_id for e in oq.ground_truth_edges
        }


@pytest.mark.unit
def test_find_dataset_dir_direct(written_dataset):
    out, _, _ = written_dataset
    assert find_dataset_dir(out) == out


@pytest.mark.unit
def test_find_dataset_dir_parent(written_dataset):
    out, _, _ = written_dataset
    # parent contains exactly one dataset
    assert find_dataset_dir(out.parent) == out
