"""Final-configuration tests.

Verify the final configuration, seed policy, method roles, the prompt hash and
model digest recorded in config/final/model.yaml, and that the exploratory
near-match identifier diagnostic never alters primary metrics.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from missionrag.common.config import Config
from missionrag.evaluation.id_diagnostics import (
    analyze_near_match_identifiers,
    levenshtein,
)

_REPO = Path(__file__).resolve().parents[2]
_FINAL = _REPO / "config" / "final"

# Seed groups (THESIS_MASTER_PLAN §107): dev<100, pilot 2000-2099, final 9000-9999.
_DEV_GROUP = range(0, 100)
_PILOT_GROUP = range(2000, 2100)
_FINAL_GROUP = range(9000, 10000)


def _cfg(name: str) -> dict:
    return Config.from_file(_FINAL / name).to_dict()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── config parsing ────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_final_configs_parse():
    for name in ("clean.yaml", "distractor.yaml", "branching.yaml",
                 "model.yaml", "experiment.yaml"):
        cfg = _cfg(name)
        assert isinstance(cfg, dict) and cfg, f"{name} did not parse to a dict"


# ── seeds ──────────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_final_seed_ranges_disjoint_from_dev_and_pilot():
    clean = _cfg("clean.yaml")["seed"]
    distractor = _cfg("distractor.yaml")["seed"]
    branching = _cfg("branching.yaml")["seed"]
    for s in (clean, distractor, branching):
        assert s in _FINAL_GROUP, f"seed {s} not in final group 9000-9999"
        assert s not in _DEV_GROUP
        assert s not in _PILOT_GROUP
    assert len({clean, distractor, branching}) == 3  # distinct
    assert clean == 9001 and distractor == 9101 and branching == 9201


# ── condition invariants ────────────────────────────────────────────────────────


@pytest.mark.unit
def test_final_clean_has_no_distractors():
    clean = _cfg("clean.yaml")
    assert clean["noise"]["enabled"] is False
    assert clean["noise"]["distractor_chains"] == 0
    assert clean["branching"]["shared_op_service_probability"] == 0.0


@pytest.mark.unit
def test_final_distractor_level_is_30():
    distractor = _cfg("distractor.yaml")
    assert distractor["noise"]["enabled"] is True
    assert distractor["noise"]["distractor_chains"] == 30


@pytest.mark.unit
def test_final_question_count_is_30_per_depth():
    for name in ("clean.yaml", "distractor.yaml"):
        q = _cfg(name)["questions"]
        assert q["chains_per_depth"] == 30
        assert q["primary_family"] == "mission_impact"


@pytest.mark.unit
def test_final_depths_are_5_to_9():
    for name in ("clean.yaml", "distractor.yaml", "branching.yaml"):
        assert _cfg(name)["questions"]["mission_depths"] == [5, 6, 7, 8, 9]


# ── retrieval parameters ────────────────────────────────────────────────────────


@pytest.mark.unit
def test_final_vector_top_k_is_12():
    assert _cfg("experiment.yaml")["retrieval"]["vector_rag"]["top_k"] == 12


@pytest.mark.unit
def test_final_iterative_budget_is_12():
    it = _cfg("experiment.yaml")["retrieval"]["iterative_vector_rag"]
    assert it["total_document_budget"] == 12


@pytest.mark.unit
def test_final_iterative_parameters_frozen():
    it = _cfg("experiment.yaml")["retrieval"]["iterative_vector_rag"]
    assert it["initial_top_k"] == 3
    assert it["per_frontier_top_k"] == 2
    assert it["max_rounds"] == 9
    assert it["stop_on_mission"] is True


@pytest.mark.unit
def test_final_graph_max_depth_is_frozen():
    assert _cfg("experiment.yaml")["retrieval"]["graph_rag"]["max_depth"] == 12


# ── prompt / model recorded in model.yaml ──────────────────────────────────────


@pytest.mark.unit
def test_final_prompt_hash_matches_model_config():
    # model.yaml records the hash of the prompt file used in the final run.
    prompt = _cfg("model.yaml")["prompt"]
    assert _sha256(_REPO / prompt["path"]) == prompt["sha256"]


@pytest.mark.unit
def test_final_model_tag_and_digest():
    llm = _cfg("model.yaml")["llm"]
    assert llm["tag"] == "qwen3:4b-instruct"
    assert llm["digest"] == (
        "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0")


# ── method roles ────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_primary_methods_are_vector_iterative_graph():
    methods = _cfg("experiment.yaml")["methods"]
    assert methods["primary"] == ["vector_rag", "iterative_vector_rag", "graph_rag"]


@pytest.mark.unit
def test_oracle_is_marked_diagnostic():
    exp = _cfg("experiment.yaml")
    assert exp["methods"]["diagnostic"] == ["oracle_graph"]
    assert "oracle_graph" not in exp["methods"]["primary"]
    assert exp["retrieval"]["oracle_graph"]["role"] == "diagnostic"


@pytest.mark.unit
def test_branching_not_in_primary_final_matrix():
    conditions = _cfg("experiment.yaml")["conditions"]
    assert "branching" not in conditions["primary"]
    assert "branching" in conditions["secondary_robustness"]


# ── near-match identifier diagnostic (must not change primary metrics) ──────────


@pytest.mark.unit
def test_levenshtein_basic():
    assert levenshtein("a", "a") == 0
    assert levenshtein("mission-0", "mission-O") == 1  # one substitution
    assert levenshtein("mission-0", "mission-01") == 1  # one insertion
    assert levenshtein("abc", "xyz") == 3


@pytest.mark.unit
def test_near_match_identifier_requires_unique_evidence_candidate():
    # A predicted unsupported id with two equally-close evidence candidates must
    # NOT be flagged (ambiguous).
    res = analyze_near_match_identifiers(
        predicted_ids=["mission-0"],
        evidence_ids=["mission-1", "mission-2"],  # both edit distance 1
        valid_ids={"mission-1", "mission-2"},     # "mission-0" is unsupported
    )
    assert res.unsupported_id_count == 1
    assert res.near_match_identifier_error_count == 0  # ambiguous → not flagged

    # Exactly one close candidate → flagged.
    res2 = analyze_near_match_identifiers(
        predicted_ids=["mission-0"],
        evidence_ids=["mission-1", "capability-9"],
        valid_ids={"mission-1", "capability-9"},
    )
    assert res2.near_match_identifier_error_count == 1
    assert res2.near_match_pairs == (("mission-0", "mission-1"),)


@pytest.mark.unit
def test_near_match_identifier_diagnostic_does_not_change_primary_metrics():
    # The diagnostic is pure: running it must not mutate its inputs, and it must
    # not expose any hook to alter primary metrics (it only returns counts/pairs).
    predicted = ["host-0", "mission-0"]
    evidence = ["host-0", "mission-1"]
    valid = {"host-0", "mission-1"}
    predicted_before = list(predicted)
    evidence_before = list(evidence)
    valid_before = set(valid)

    res = analyze_near_match_identifiers(
        predicted_ids=predicted, evidence_ids=evidence, valid_ids=valid
    )

    # Inputs unchanged.
    assert predicted == predicted_before
    assert evidence == evidence_before
    assert valid == valid_before
    # Result carries no prediction replacement / no metric fields.
    fields = set(res.to_dict().keys())
    forbidden = {"mission_accuracy", "path_edge_f1", "unsupported_edge_rate",
                 "unsupported_entity_rate", "corrected_path", "repaired_ids"}
    assert not (fields & forbidden)
    # A supported (valid) id is never flagged as an error.
    assert "host-0" not in res.near_match_ids
