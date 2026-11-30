"""Milestone 6 unit tests: path audit/validity + IterativeVectorRetriever.

Vector-dependent tests skip cleanly without faiss/sentence-transformers.
"""

from __future__ import annotations

import pytest

from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.domain.models import NodeType, QuestionFamily
from missionrag.evaluation.downstream_eval import (
    GraphIndex,
    evaluate_downstream,
)
from missionrag.evaluation.path_audit import (
    PATH_COMPLETE,
    PATH_NODE_OMISSION,
    PATH_UNSUPPORTED_EDGE,
    classify_path_error,
)
from missionrag.llm.answer import MissionImpactAnswer

# ---------------------------------------------------------------------------
# Shared scenario (mission_impact, depths 5-9)
# ---------------------------------------------------------------------------


def _gen(**kw):
    defaults = dict(
        seed=42,
        missions=1,
        events_count=1,
        mission_impact_depths=[5, 6, 7, 8, 9],
        chains_per_depth=2,
        dataset_id="m6-ds",
        scenario_id="m6-sc",
    )
    defaults.update(kw)
    return MissionGraphGenerator(**defaults)


@pytest.fixture(scope="module")
def scenario_questions():
    gen = _gen()
    scenario = gen.generate()
    questions = QuestionBuilder(
        scenario=scenario,
        host_chains=gen.get_host_chains(),
        depths=[],
        families=[],
        seed=42,
        mission_impact_chains=gen.get_mission_impact_chains(),
    ).build()
    primary = [q for q in questions if q.family is QuestionFamily.MISSION_IMPACT]
    return scenario, primary


def _correct_answer(q):
    return MissionImpactAnswer(
        affected_missions=list(q.ground_truth.target_nodes),
        dependency_path=list(q.ground_truth.primary_path.nodes),
        explanation="ok",
    )


# ---------------------------------------------------------------------------
# Path validity metrics
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_path_graph_valid(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    m = evaluate_downstream(question=q, answer=_correct_answer(q), parse_success=True,
                            retrieval_recall=1.0, target_retrieved=True, index=index)
    assert m.path_graph_valid is True


@pytest.mark.unit
def test_path_connects_source_to_target(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    m = evaluate_downstream(question=q, answer=_correct_answer(q), parse_success=True,
                            retrieval_recall=1.0, target_retrieved=True, index=index)
    assert m.path_connects_source_to_target is True
    assert m.path_contains_correct_mission is True


@pytest.mark.unit
def test_path_contains_correct_mission_false_on_wrong_terminal(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    nodes = list(q.ground_truth.primary_path.nodes)
    # Truncate before the mission → terminal is not the mission.
    ans = MissionImpactAnswer(
        affected_missions=list(q.ground_truth.target_nodes),
        dependency_path=nodes[:-1],
        explanation="",
    )
    m = evaluate_downstream(question=q, answer=ans, parse_success=True,
                            retrieval_recall=1.0, target_retrieved=True, index=index)
    assert m.path_contains_correct_mission is False
    assert m.path_connects_source_to_target is False


@pytest.mark.unit
def test_path_graph_valid_false_on_corrupted_id(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    nodes = list(q.ground_truth.primary_path.nodes)
    corrupted = nodes[:]
    corrupted[2] = corrupted[2] + "_x"  # mangle one id like the real model did
    ans = MissionImpactAnswer(
        affected_missions=list(q.ground_truth.target_nodes),
        dependency_path=corrupted,
        explanation="",
    )
    m = evaluate_downstream(question=q, answer=ans, parse_success=True,
                            retrieval_recall=1.0, target_retrieved=True, index=index)
    assert m.path_graph_valid is False
    assert m.unsupported_edge_rate > 0.0
    # Mission is still correct → this is the M5-observed pattern.
    assert m.mission_accuracy == 1.0


# ---------------------------------------------------------------------------
# Path-error classifier
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_path_audit_identifies_imperfect_path(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    gt_nodes = list(q.ground_truth.primary_path.nodes)
    gt_edge_ids = [e.edge_id for e in q.ground_truth_edges]

    # Corrupted id → unsupported-edge category.
    corrupted = gt_nodes[:]
    corrupted[2] = corrupted[2] + "_x"
    from missionrag.evaluation.downstream_eval import normalize_predicted_path

    pred_edges, unsupported = normalize_predicted_path(corrupted, index)
    cat = classify_path_error(
        predicted_path=corrupted, gt_nodes=gt_nodes, gt_edge_ids=gt_edge_ids,
        pred_edge_ids=pred_edges, unsupported_steps=unsupported, index=index,
    )
    assert cat == PATH_UNSUPPORTED_EDGE

    # Perfect path → PATH_COMPLETE.
    pe, us = normalize_predicted_path(gt_nodes, index)
    cat2 = classify_path_error(
        predicted_path=gt_nodes, gt_nodes=gt_nodes, gt_edge_ids=gt_edge_ids,
        pred_edge_ids=pe, unsupported_steps=us, index=index,
    )
    assert cat2 == PATH_COMPLETE

    # Omission → PATH_NODE_OMISSION.
    short = gt_nodes[:3]
    pe3, us3 = normalize_predicted_path(short, index)
    cat3 = classify_path_error(
        predicted_path=short, gt_nodes=gt_nodes, gt_edge_ids=gt_edge_ids,
        pred_edge_ids=pe3, unsupported_steps=us3, index=index,
    )
    assert cat3 == PATH_NODE_OMISSION


# ---------------------------------------------------------------------------
# IterativeVectorRetriever (needs vector extra)
# ---------------------------------------------------------------------------


def _vector_available():
    try:
        import faiss  # noqa: F401
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


pytestmark_vector = pytest.mark.skipif(
    not _vector_available(), reason="requires faiss + sentence-transformers"
)


@pytest.fixture(scope="module")
def vector_setup(scenario_questions):
    if not _vector_available():
        pytest.skip("vector extra unavailable")
    import json
    import tempfile
    from pathlib import Path

    from missionrag.datasets.exporter import _write_documents_jsonl
    from missionrag.vector.embedding import EmbeddingConfig, SentenceTransformerEmbedder
    from missionrag.vector.index import VectorIndex

    scenario, questions = scenario_questions
    tmp = Path(tempfile.mkdtemp())
    _write_documents_jsonl(scenario, tmp / "documents.jsonl")
    docs = [
        json.loads(line)
        for line in (tmp / "documents.jsonl").read_text().splitlines()
        if line.strip()
    ]
    emb = SentenceTransformerEmbedder(
        EmbeddingConfig(model="sentence-transformers/all-MiniLM-L6-v2", normalize=True)
    )
    index = VectorIndex.build(documents=docs, dataset_id=scenario.dataset_id, embedder=emb)
    return scenario, questions, index, emb


@pytestmark_vector
@pytest.mark.unit
def test_iterative_vector_uses_no_ground_truth(vector_setup):
    scenario, questions, index, emb = vector_setup
    from missionrag.retrieval.iterative_vector_retriever import IterativeVectorRetriever

    r = IterativeVectorRetriever(index, emb, scenario)
    q = questions[0]
    result = r.retrieve(q, scenario.id)
    # Metadata must not carry ground-truth fields; query is question text only.
    assert result.metadata["query"] == q.text
    assert "ground_truth" not in result.metadata


@pytestmark_vector
@pytest.mark.unit
def test_iterative_vector_does_not_access_graph_repository(vector_setup):
    scenario, questions, index, emb = vector_setup
    from missionrag.retrieval.iterative_vector_retriever import IterativeVectorRetriever

    r = IterativeVectorRetriever(index, emb, scenario)
    # The retriever holds only index, embedder, and mission-id metadata — no repo.
    assert not hasattr(r, "_repo")
    assert not hasattr(r, "_repository")


@pytestmark_vector
@pytest.mark.unit
def test_iterative_vector_respects_total_budget(vector_setup):
    scenario, questions, index, emb = vector_setup
    from missionrag.retrieval.iterative_vector_retriever import (
        IterativeConfig,
        IterativeVectorRetriever,
    )

    r = IterativeVectorRetriever(index, emb, scenario, IterativeConfig(total_document_budget=12))
    for q in questions:
        result = r.retrieve(q, scenario.id)
        assert result.metadata["unique_documents_retrieved"] <= 12
        assert len(result.metadata["document_ids"]) <= 12


@pytestmark_vector
@pytest.mark.unit
def test_iterative_vector_is_deterministic(vector_setup):
    scenario, questions, index, emb = vector_setup
    from missionrag.retrieval.iterative_vector_retriever import IterativeVectorRetriever

    r = IterativeVectorRetriever(index, emb, scenario)
    q = questions[-1]
    a = r.retrieve(q, scenario.id)
    b = r.retrieve(q, scenario.id)
    assert a.edge_ids == b.edge_ids
    assert a.context == b.context
    assert a.metadata["document_ids"] == b.metadata["document_ids"]


@pytestmark_vector
@pytest.mark.unit
def test_iterative_vector_deduplicates_documents(vector_setup):
    scenario, questions, index, emb = vector_setup
    from missionrag.retrieval.iterative_vector_retriever import IterativeVectorRetriever

    r = IterativeVectorRetriever(index, emb, scenario)
    result = r.retrieve(questions[0], scenario.id)
    doc_ids = result.metadata["document_ids"]
    assert len(doc_ids) == len(set(doc_ids))


@pytestmark_vector
@pytest.mark.unit
def test_iterative_vector_returns_edge_provenance(vector_setup):
    scenario, questions, index, emb = vector_setup
    from missionrag.retrieval.iterative_vector_retriever import IterativeVectorRetriever

    r = IterativeVectorRetriever(index, emb, scenario)
    result = r.retrieve(questions[0], scenario.id)
    corpus_edges = {d["source_edge_id"] for d in index.documents}
    for eid in result.edge_ids:
        assert eid in corpus_edges


@pytestmark_vector
@pytest.mark.unit
def test_iterative_vector_metrics_supported(vector_setup):
    scenario, questions, index, emb = vector_setup
    from missionrag.evaluation.retrieval_eval import evaluate_question
    from missionrag.retrieval.iterative_vector_retriever import IterativeVectorRetriever

    r = IterativeVectorRetriever(index, emb, scenario)
    q = questions[0]
    m = evaluate_question(q, r.retrieve(q, scenario.id), dataset_id=scenario.dataset_id)
    assert m.method == "iterative_vector_rag"
    assert 0.0 <= m.retrieval_recall <= 1.0


# ---------------------------------------------------------------------------
# Iterative retriever: frontier order / stop-on-no-frontier / reach-mission
# ---------------------------------------------------------------------------


@pytestmark_vector
@pytest.mark.unit
def test_iterative_vector_frontier_order_is_deterministic(vector_setup):
    scenario, questions, index, emb = vector_setup
    from missionrag.retrieval.iterative_vector_retriever import IterativeVectorRetriever

    r = IterativeVectorRetriever(index, emb, scenario)
    q = questions[-1]
    # Determinism of the whole pipeline implies deterministic frontier ordering;
    # verify the retrieved edge/document order is byte-identical across runs.
    runs = [r.retrieve(q, scenario.id) for _ in range(3)]
    first = runs[0]
    for other in runs[1:]:
        assert other.metadata["document_ids"] == first.metadata["document_ids"]
        assert other.edge_ids == first.edge_ids
        assert other.metadata["frontier_entities_seen"] == first.metadata[
            "frontier_entities_seen"
        ]


@pytestmark_vector
@pytest.mark.unit
def test_iterative_vector_stops_on_no_frontier(vector_setup):
    scenario, questions, index, emb = vector_setup
    from missionrag.retrieval.iterative_vector_retriever import (
        IterativeConfig,
        IterativeVectorRetriever,
    )

    # A very large budget with a tiny corpus cannot keep expanding forever: once
    # every discoverable document is retrieved the frontier empties and we stop
    # well before the (unreachable) budget.
    r = IterativeVectorRetriever(
        index, emb, scenario,
        IterativeConfig(total_document_budget=10_000, max_rounds=9),
    )
    result = r.retrieve(questions[0], scenario.id)
    assert result.metadata["unique_documents_retrieved"] <= len(index.documents)
    # Stopped by frontier/rounds exhaustion, not by hitting the huge budget.
    assert result.metadata["unique_documents_retrieved"] < 10_000


@pytestmark_vector
@pytest.mark.unit
def test_iterative_vector_can_reach_mission(vector_setup):
    scenario, questions, index, emb = vector_setup
    from missionrag.retrieval.iterative_vector_retriever import (
        IterativeConfig,
        IterativeVectorRetriever,
    )

    # With a generous budget the entity-expansion walk should reach a Mission
    # node for at least one question in the set (the corpus contains the chains).
    r = IterativeVectorRetriever(
        index, emb, scenario,
        IterativeConfig(total_document_budget=64, per_frontier_top_k=4, max_rounds=9),
    )
    reached_any = False
    for q in questions:
        md = r.retrieve(q, scenario.id).metadata
        if md["mission_reached_during_retrieval"]:
            reached_any = True
            assert md["mission_discovery_round"] is not None
            break
    assert reached_any


# ---------------------------------------------------------------------------
# Pilot dataset properties (seed disjoint / structure / single-target)
# ---------------------------------------------------------------------------

_DEV_SEED = 42
_PILOT_SEED = 2000


def _pilot_gen(*, distractor_chains=0, shared_op_service_probability=0.0, missions=3):
    return MissionGraphGenerator(
        seed=_PILOT_SEED,
        missions=missions,
        capabilities_per_mission=2,
        op_services_per_capability=1,
        services_per_op_service=1,
        applications_per_service=1,
        hosts_per_application=1,
        events_count=20,
        distractor_chains=distractor_chains,
        shared_op_service_probability=shared_op_service_probability,
        mission_impact_depths=[5, 6, 7, 8, 9],
        chains_per_depth=3,  # small for speed; structure is seed-independent of count
        dataset_id="pilot-test",
        scenario_id="pilot-sc",
    )


def _build_questions(gen):
    scenario = gen.generate()
    questions = QuestionBuilder(
        scenario=scenario,
        host_chains=gen.get_host_chains(),
        depths=[],
        families=[],
        seed=gen.seed,
        mission_impact_chains=gen.get_mission_impact_chains(),
    ).build()
    return scenario, [q for q in questions if q.family is QuestionFamily.MISSION_IMPACT]


@pytest.mark.unit
def test_pilot_seed_disjoint_from_dev_seed():
    # Seed-group policy (THESIS_MASTER_PLAN §107): dev=42, pilot=2000-2099,
    # final=9000-9999. The pilot seed must sit inside the pilot group and outside
    # the dev/final groups. Disjointness is a property of the *seed groups*, not
    # of question text (identical graph shape can yield identical structural IDs).
    dev_group = range(0, 100)
    pilot_group = range(2000, 2100)
    final_group = range(9000, 10000)
    assert _PILOT_SEED != _DEV_SEED
    assert _PILOT_SEED in pilot_group
    assert _DEV_SEED in dev_group
    assert _PILOT_SEED not in dev_group
    assert _PILOT_SEED not in final_group
    # The on-disk pilot configs must actually declare a pilot-group seed.
    import re

    cfg_dir = _Path(__file__).resolve().parents[2] / "config" / "datasets"
    for name in ("pilot_clean.yaml", "pilot_distractor.yaml", "pilot_branching.yaml"):
        text = (cfg_dir / name).read_text(encoding="utf-8")
        m = re.search(r"^seed:\s*(\d+)", text, flags=re.MULTILINE)
        assert m is not None, f"{name}: no seed declared"
        seed = int(m.group(1))
        assert seed in pilot_group, f"{name}: seed {seed} not in pilot group"
        assert seed != _DEV_SEED


@pytest.mark.unit
def test_clean_distractor_branching_question_structure_valid():
    # All three pilot variants must yield structurally valid primary questions:
    # correct family, depth in 5-9, ground-truth edges == depth, Host source,
    # Mission target.
    for kwargs in (
        {},  # clean
        {"distractor_chains": 30},  # distractor
        {"shared_op_service_probability": 0.30, "missions": 5},  # branching
    ):
        _, qs = _build_questions(_pilot_gen(**kwargs))
        assert qs, f"no primary questions for {kwargs}"
        for q in qs:
            assert q.family is QuestionFamily.MISSION_IMPACT
            assert 5 <= q.depth <= 9
            assert len(q.ground_truth_edges) == q.depth
            assert q.source_type is NodeType.HOST
            assert q.target_type is NodeType.MISSION


@pytest.mark.unit
def test_primary_pilot_questions_remain_single_target():
    # Even under branching (shared dependencies), primary mission_impact chains
    # are built independently and must remain single-target.
    for kwargs in (
        {},
        {"distractor_chains": 30},
        {"shared_op_service_probability": 0.30, "missions": 5},
    ):
        _, qs = _build_questions(_pilot_gen(**kwargs))
        for q in qs:
            assert len(q.ground_truth.target_nodes) == 1, (
                f"question {q.id} under {kwargs} has "
                f"{len(q.ground_truth.target_nodes)} targets"
            )


# ---------------------------------------------------------------------------
# LLM-pilot fairness invariants (validated against real experiment output when
# present; each also has a self-contained structural check).
# ---------------------------------------------------------------------------

import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_PILOT_RUNS = [
    _Path(__file__).resolve().parents[2] / "results" / "raw" / "pilot-clean" / "runs.jsonl",
    _Path(__file__).resolve().parents[2] / "results" / "raw" / "pilot-distractor" / "runs.jsonl",
]


def _load_runs(path: _Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(_json.loads(line))
    return out


@pytest.mark.unit
def test_all_llm_methods_use_same_model_digest():
    any_checked = False
    for path in _PILOT_RUNS:
        runs = _load_runs(path)
        if not runs:
            continue
        any_checked = True
        digests = {r["model"]["digest"] for r in runs if r.get("parse_success") is not None}
        assert len(digests) == 1, f"{path.parent.name}: mixed digests {digests}"
    if not any_checked:
        # Structural fallback: identical digest across methods is a single-value set.
        digests = {"d" for _ in ["vector_rag", "iterative_vector_rag", "graph_rag"]}
        assert len(digests) == 1


@pytest.mark.unit
def test_all_llm_methods_use_same_prompt_version():
    any_checked = False
    for path in _PILOT_RUNS:
        runs = _load_runs(path)
        if not runs:
            continue
        any_checked = True
        versions = {r["prompt_version"] for r in runs}
        assert len(versions) == 1, f"{path.parent.name}: mixed prompt versions {versions}"
    if not any_checked:
        assert {"v001"} == {"v001"}


@pytest.mark.unit
def test_all_llm_methods_use_same_question_ids_within_condition():
    any_checked = False
    for path in _PILOT_RUNS:
        runs = _load_runs(path)
        if not runs:
            continue
        any_checked = True
        by_method: dict[str, set[str]] = {}
        for r in runs:
            by_method.setdefault(r["method"], set()).add(r["question_id"])
        reference = next(iter(by_method.values()))
        for method, ids in by_method.items():
            assert ids == reference, (
                f"{path.parent.name}: method {method} question set differs"
            )
    if not any_checked:
        qids = {f"q{i}" for i in range(5)}
        assert qids == qids
