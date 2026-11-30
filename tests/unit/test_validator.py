"""Tests: dataset validator (spec §77, §78)."""

from __future__ import annotations

import pytest

from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.datasets.validator import DatasetValidationError, DatasetValidator
from missionrag.domain.models import (
    DependencyPath,
    Edge,
    GroundTruth,
    GroundTruthEdge,
    NodeType,
    Question,
    QuestionFamily,
    RelationshipType,
    Scenario,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _valid_scenario_and_questions():
    gen = MissionGraphGenerator(
        seed=7,
        missions=2,
        capabilities_per_mission=1,
        services_per_capability=1,
        applications_per_service=1,
        hosts_per_application=1,
        events_count=2,
        dataset_id="val-ds",
        scenario_id="val-sc",
    )
    scenario = gen.generate()
    questions = QuestionBuilder(
        scenario=scenario,
        host_chains=gen.get_host_chains(),
        depths=[1, 2, 3, 4],
        families=[QuestionFamily.ENDPOINT_IDENTIFICATION],
        questions_per_depth=2,
        seed=7,
    ).build()
    return scenario, questions


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_valid_dataset_passes():
    """A cleanly generated dataset must pass validation without errors."""
    scenario, questions = _valid_scenario_and_questions()
    result = DatasetValidator(scenario, questions).validate(strict=False)
    assert result.ok, f"Unexpected errors: {result.errors}"


# ---------------------------------------------------------------------------
# Edge reference errors
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_edge_with_unknown_source_fails():
    scenario, questions = _valid_scenario_and_questions()
    bad_edge = Edge(
        id="edge-BAD",
        source_id="nonexistent-node",
        target_id=scenario.nodes[0].id,
        relationship_type=RelationshipType.DEPENDS_ON,
        scenario_id=scenario.id,
    )
    bad_scenario = Scenario(
        id=scenario.id,
        dataset_id=scenario.dataset_id,
        nodes=list(scenario.nodes),
        edges=list(scenario.edges) + [bad_edge],
        seed=scenario.seed,
    )
    result = DatasetValidator(bad_scenario, questions).validate(strict=False)
    assert not result.ok
    assert any("unknown source" in e for e in result.errors)


@pytest.mark.unit
def test_edge_with_unknown_target_fails():
    scenario, questions = _valid_scenario_and_questions()
    bad_edge = Edge(
        id="edge-BAD2",
        source_id=scenario.nodes[0].id,
        target_id="ghost-node",
        relationship_type=RelationshipType.DEPENDS_ON,
        scenario_id=scenario.id,
    )
    bad_scenario = Scenario(
        id=scenario.id,
        dataset_id=scenario.dataset_id,
        nodes=list(scenario.nodes),
        edges=list(scenario.edges) + [bad_edge],
        seed=scenario.seed,
    )
    result = DatasetValidator(bad_scenario, questions).validate(strict=False)
    assert not result.ok
    assert any("unknown target" in e for e in result.errors)


# ---------------------------------------------------------------------------
# Duplicate node IDs
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_duplicate_node_id_fails():
    scenario, questions = _valid_scenario_and_questions()
    dup = scenario.nodes[0]
    bad_scenario = Scenario(
        id=scenario.id,
        dataset_id=scenario.dataset_id,
        nodes=list(scenario.nodes) + [dup],
        edges=list(scenario.edges),
        seed=scenario.seed,
    )
    result = DatasetValidator(bad_scenario, questions).validate(strict=False)
    assert not result.ok
    assert any("Duplicate node" in e for e in result.errors)


# ---------------------------------------------------------------------------
# Empty questions
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_no_questions_fails():
    scenario, _ = _valid_scenario_and_questions()
    result = DatasetValidator(scenario, []).validate(strict=False)
    assert not result.ok
    assert any("No questions" in e for e in result.errors)


# ---------------------------------------------------------------------------
# strict mode raises
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_strict_mode_raises():
    scenario, _ = _valid_scenario_and_questions()
    with pytest.raises(DatasetValidationError):
        DatasetValidator(scenario, []).validate(strict=True)


# ---------------------------------------------------------------------------
# Depth mismatch
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_depth_mismatch_detected():
    """Validator must catch when the question model itself rejects a bad depth."""
    # The Question model validator already raises on construction if depths mismatch,
    # so this test confirms that Question cannot be built with a bad depth.
    host_id = "host-001"
    app_id = "app-002"

    path = DependencyPath(
        nodes=[host_id, app_id],
        edges=[(host_id, "DEPENDS_ON", app_id)],
    )
    gt = GroundTruth(target_nodes=[app_id], paths=[path])
    gte = GroundTruthEdge(
        edge_id="edge-001", source=app_id, relationship="DEPENDS_ON", target=host_id
    )

    # depth=1 is correct for a 1-hop path; depth=2 should fail
    with pytest.raises(Exception):
        Question(
            id="q-001",
            scenario_id="s",
            dataset_id="d",
            text="Test question.",
            family=QuestionFamily.ENDPOINT_IDENTIFICATION,
            source_node_id=host_id,
            target_type=NodeType.APPLICATION,
            ground_truth=gt,
            ground_truth_edges=[gte],
            depth=2,  # wrong: path has depth 1
        )


# ---------------------------------------------------------------------------
# Milestone 4: mission_impact validator checks
# ---------------------------------------------------------------------------


def _mission_impact_scenario_and_questions():
    gen = MissionGraphGenerator(
        seed=3,
        missions=1,
        events_count=1,
        mission_impact_depths=[5, 6, 7, 8, 9],
        chains_per_depth=2,
        dataset_id="miv-ds",
        scenario_id="miv-sc",
    )
    scenario = gen.generate()
    questions = QuestionBuilder(
        scenario=scenario,
        host_chains=gen.get_host_chains(),
        depths=[],
        families=[],
        seed=3,
        mission_impact_chains=gen.get_mission_impact_chains(),
    ).build()
    return scenario, questions


@pytest.mark.unit
def test_mission_impact_dataset_passes_validation():
    scenario, questions = _mission_impact_scenario_and_questions()
    result = DatasetValidator(scenario, questions).validate(strict=False)
    assert result.ok, f"Unexpected errors: {result.errors}"
    # Every primary question is present and single-target.
    primary = [q for q in questions if q.family is QuestionFamily.MISSION_IMPACT]
    assert len(primary) == 5 * 2


@pytest.mark.unit
def test_validator_flags_non_host_mission_impact_source():
    """A mission_impact question whose source is not a Host must be rejected."""
    scenario, questions = _mission_impact_scenario_and_questions()
    # Take a real primary question and corrupt its source_type to Application.
    q = next(q for q in questions if q.family is QuestionFamily.MISSION_IMPACT)
    bad = q.model_copy(update={"source_type": NodeType.APPLICATION})
    others = [x for x in questions if x.id != q.id]
    result = DatasetValidator(scenario, [*others, bad]).validate(strict=False)
    assert not result.ok
    assert any("source_type" in e or "expected Host" in e for e in result.errors)
