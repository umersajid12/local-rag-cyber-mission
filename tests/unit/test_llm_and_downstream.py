"""Milestone 5 unit tests: LLM config/prompt/schema, Oracle, downstream eval.

All use the MockLLMClient or pure functions — no Ollama required. Ollama-backed
tests live in tests/integration and are marked `integration`/`llm`.
"""

from __future__ import annotations

import json

import pytest

from missionrag.datasets.generator import MissionGraphGenerator
from missionrag.datasets.question_builder import QuestionBuilder
from missionrag.domain.models import NodeType, QuestionFamily
from missionrag.evaluation.downstream_eval import (
    GraphIndex,
    evaluate_downstream,
    normalize_predicted_path,
)
from missionrag.experiments.runner import parse_answer, run_key
from missionrag.graph.in_memory_repository import InMemoryGraphRepository
from missionrag.llm.answer import MissionImpactAnswer
from missionrag.llm.config import GenerationConfig, LLMConfig
from missionrag.llm.prompt import PromptBuilder, load_prompt
from missionrag.retrieval.graph_retriever import GraphRetriever
from missionrag.retrieval.oracle_retriever import NoContextRetriever, OracleRetriever

# ---------------------------------------------------------------------------
# Fixtures: a small mission_impact scenario
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scenario_questions():
    gen = MissionGraphGenerator(
        seed=42,
        missions=1,
        events_count=1,
        mission_impact_depths=[5, 6, 7, 8, 9],
        chains_per_depth=2,
        dataset_id="m5-ds",
        scenario_id="m5-sc",
    )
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


# ---------------------------------------------------------------------------
# Config / hashing
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_ollama_config_parsing():
    cfg = LLMConfig.from_dict(
        {"provider": "ollama", "model": "qwen3:4b-instruct",
         "temperature": 0, "seed": 42, "num_predict": 256, "num_ctx": 8192}
    )
    assert cfg.model == "qwen3:4b-instruct"
    assert cfg.generation.seed == 42
    assert cfg.generation.num_ctx == 8192


@pytest.mark.unit
def test_generation_config_hash():
    a = GenerationConfig(temperature=0, seed=42)
    b = GenerationConfig(temperature=0, seed=42)
    c = GenerationConfig(temperature=0, seed=7)
    assert a.config_hash() == b.config_hash()
    assert a.config_hash() != c.config_hash()


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_prompt_version_loaded():
    text = load_prompt("v001")
    assert "{evidence}" in text
    assert "{question}" in text


@pytest.mark.unit
def test_prompt_same_across_methods_except_context():
    pb = PromptBuilder("v001")
    q = "Host host-001 has suffered an availability incident. Which mission?"
    p_graph = pb.build(evidence="EVID-GRAPH", question=q)
    p_vec = pb.build(evidence="EVID-VECTOR", question=q)
    # Replace the differing evidence back — the remainder must be identical.
    assert p_graph.replace("EVID-GRAPH", "X") == p_vec.replace("EVID-VECTOR", "X")


# ---------------------------------------------------------------------------
# Answer schema
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_mission_answer_schema():
    schema = MissionImpactAnswer.json_schema()
    assert schema["type"] == "object"
    assert "affected_missions" in schema["properties"]
    assert "dependency_path" in schema["properties"]
    assert "explanation" in schema["properties"]


@pytest.mark.unit
def test_parse_answer_valid_and_invalid():
    ok_json = (
        '{"affected_missions": ["mission-001"], '
        '"dependency_path": ["host-001"], "explanation": "x"}'
    )
    ans, ok = parse_answer(ok_json)
    assert ok and ans.affected_missions == ["mission-001"]
    ans2, ok2 = parse_answer("not json at all")
    assert not ok2 and ans2 is None
    # JSON embedded in prose is recovered.
    prose = (
        'here you go: '
        '{"affected_missions": [], "dependency_path": [], "explanation": ""} done'
    )
    ans3, ok3 = parse_answer(prose)
    assert ok3 and ans3.affected_missions == []


# ---------------------------------------------------------------------------
# Oracle retriever
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_oracle_retriever_returns_exact_ground_truth_edges(scenario_questions):
    scenario, questions = scenario_questions
    oracle = OracleRetriever()
    for q in questions:
        r = oracle.retrieve(q, scenario.id)
        assert set(r.edge_ids) == {e.edge_id for e in q.ground_truth_edges}
        # retrieval recall must be 1.0 (sanity check A)
        from missionrag.evaluation.retrieval_eval import evaluate_question

        m = evaluate_question(q, r, dataset_id=scenario.dataset_id)
        assert m.retrieval_recall == 1.0


@pytest.mark.unit
def test_oracle_context_does_not_label_itself_or_reveal_answer_explicitly(scenario_questions):
    scenario, questions = scenario_questions
    r = OracleRetriever().retrieve(questions[0], scenario.id)
    lowered = r.context.lower()
    for banned in ("correct answer", "oracle", "ground truth", "answer is"):
        assert banned not in lowered
    # Same header style as graph facts.
    assert r.context.startswith("RETRIEVED DEPENDENCY FACTS")


@pytest.mark.unit
def test_no_context_retriever_is_empty(scenario_questions):
    scenario, questions = scenario_questions
    r = NoContextRetriever().retrieve(questions[0], scenario.id)
    assert r.edge_ids == []
    assert r.node_ids == []


# ---------------------------------------------------------------------------
# Path normalization + downstream metrics
# ---------------------------------------------------------------------------


def _correct_answer(q) -> MissionImpactAnswer:
    """Build the perfect answer for a question (path in reasoning direction)."""
    return MissionImpactAnswer(
        affected_missions=list(q.ground_truth.target_nodes),
        dependency_path=list(q.ground_truth.primary_path.nodes),  # host→…→mission
        explanation="ok",
    )


@pytest.mark.unit
def test_path_normalization_host_to_mission(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    edge_ids, unsupported = normalize_predicted_path(
        q.ground_truth.primary_path.nodes, index
    )
    assert unsupported == 0
    assert edge_ids == [e.edge_id for e in q.ground_truth_edges]


@pytest.mark.unit
def test_predicted_nodes_map_to_canonical_edges(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    m = evaluate_downstream(
        question=q, answer=_correct_answer(q), parse_success=True,
        retrieval_recall=1.0, target_retrieved=True, index=index,
    )
    assert m.predicted_edge_ids == [e.edge_id for e in q.ground_truth_edges]


@pytest.mark.unit
def test_path_edge_precision_recall_f1_and_exact_match(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    m = evaluate_downstream(
        question=q, answer=_correct_answer(q), parse_success=True,
        retrieval_recall=1.0, target_retrieved=True, index=index,
    )
    assert m.path_edge_precision == 1.0
    assert m.path_edge_recall == 1.0
    assert m.path_edge_f1 == 1.0
    assert m.exact_path_match is True


@pytest.mark.unit
def test_mission_accuracy(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    # Correct
    m = evaluate_downstream(question=q, answer=_correct_answer(q), parse_success=True,
                            retrieval_recall=1.0, target_retrieved=True, index=index)
    assert m.mission_accuracy == 1.0
    # Wrong mission
    wrong = MissionImpactAnswer(affected_missions=["mission-999999"],
                                dependency_path=q.ground_truth.primary_path.nodes,
                                explanation="")
    m2 = evaluate_downstream(question=q, answer=wrong, parse_success=True,
                             retrieval_recall=1.0, target_retrieved=True, index=index)
    assert m2.mission_accuracy == 0.0


@pytest.mark.unit
def test_unsupported_entity_rate(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    ans = MissionImpactAnswer(
        affected_missions=["mission-does-not-exist"],
        dependency_path=["host-fake", "app-fake"],
        explanation="",
    )
    m = evaluate_downstream(question=q, answer=ans, parse_success=True,
                            retrieval_recall=1.0, target_retrieved=True, index=index)
    assert m.unsupported_entity_rate == 1.0  # all three predicted entities are fake


@pytest.mark.unit
def test_unsupported_edge_rate(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    # Two real nodes that are NOT adjacent → unsupported step.
    nodes = q.ground_truth.primary_path.nodes
    ans = MissionImpactAnswer(
        affected_missions=list(q.ground_truth.target_nodes),
        dependency_path=[nodes[0], nodes[-1]],  # host directly to mission (not an edge)
        explanation="",
    )
    m = evaluate_downstream(question=q, answer=ans, parse_success=True,
                            retrieval_recall=1.0, target_retrieved=True, index=index)
    assert m.unsupported_edge_rate == 1.0


# ---------------------------------------------------------------------------
# Retrieval completeness + error attribution
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_retrieval_complete_flag(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    m_hi = evaluate_downstream(question=q, answer=_correct_answer(q), parse_success=True,
                               retrieval_recall=1.0, target_retrieved=True, index=index)
    m_lo = evaluate_downstream(question=q, answer=_correct_answer(q), parse_success=True,
                               retrieval_recall=0.5, target_retrieved=True, index=index)
    assert m_hi.retrieval_complete is True
    assert m_lo.retrieval_complete is False


@pytest.mark.unit
def test_reasoning_failure_when_retrieval_complete(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    target = set(q.ground_truth.target_nodes)
    # Pick a REAL mission that exists but is not the correct answer, so this is a
    # genuine "wrong mission" (not a hallucinated entity).
    other_mission = next(
        n.id
        for n in scenario.nodes
        if n.node_type is NodeType.MISSION and n.id not in target
    )
    wrong = MissionImpactAnswer(affected_missions=[other_mission],
                                dependency_path=q.ground_truth.primary_path.nodes,
                                explanation="")
    m = evaluate_downstream(question=q, answer=wrong, parse_success=True,
                            retrieval_recall=1.0, target_retrieved=True, index=index)
    assert m.retrieval_complete is True
    assert m.error_category == "REASONING_WRONG_MISSION"


@pytest.mark.unit
def test_retrieval_incomplete_not_blamed_on_llm(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    # Empty answer, but retrieval was incomplete → retrieval-limited label.
    empty = MissionImpactAnswer(affected_missions=[], dependency_path=[], explanation="")
    m = evaluate_downstream(question=q, answer=empty, parse_success=True,
                            retrieval_recall=0.4, target_retrieved=False, index=index)
    assert m.error_category == "RETRIEVAL_TARGET_MISSING"


@pytest.mark.unit
def test_parse_failure_category(scenario_questions):
    scenario, questions = scenario_questions
    index = GraphIndex(scenario)
    q = questions[0]
    m = evaluate_downstream(question=q, answer=None, parse_success=False,
                            retrieval_recall=1.0, target_retrieved=True, index=index)
    assert m.error_category == "OUTPUT_PARSE_FAILURE"


# ---------------------------------------------------------------------------
# Run keys / cache invalidation
# ---------------------------------------------------------------------------


def _key(**over):
    base = dict(
        experiment_id="e", dataset_id="d", question_id="q-1", method="graph_rag",
        model_digest="sha256:aaa", prompt_version="v001",
        generation_config_hash="gh", retrieval_config_hash="rh",
    )
    base.update(over)
    return run_key(**base)


@pytest.mark.unit
def test_experiment_resume_skips_identical_completed_run():
    assert _key() == _key()  # identical inputs → identical key


@pytest.mark.unit
def test_changed_prompt_invalidates_cache():
    assert _key() != _key(prompt_version="v002")


@pytest.mark.unit
def test_changed_model_digest_invalidates_cache():
    assert _key() != _key(model_digest="sha256:bbb")


# ---------------------------------------------------------------------------
# Runner end-to-end with MockLLMClient (no Ollama)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_runner_roundtrip_and_resume(scenario_questions, tmp_path):
    from missionrag.experiments.runner import ExperimentConfig, ExperimentRunner
    from missionrag.llm.mock_client import MockLLMClient

    scenario, questions = scenario_questions

    # Mock LLM that echoes the correct answer for whichever question is in the prompt.
    def responder(prompt: str) -> str:
        # Find which host the question references, then answer perfectly.
        for q in questions:
            if q.source_node_id in prompt:
                return json.dumps({
                    "affected_missions": list(q.ground_truth.target_nodes),
                    "dependency_path": list(q.ground_truth.primary_path.nodes),
                    "explanation": "ok",
                })
        return '{"affected_missions": [], "dependency_path": [], "explanation": ""}'

    llm = MockLLMClient(responder=responder)
    retrievers = {"oracle_graph": OracleRetriever(),
                  "graph_rag": GraphRetriever(InMemoryGraphRepository(scenario), max_depth=12)}
    cfg = ExperimentConfig(
        experiment_id="test-exp",
        dataset_dir=tmp_path,
        output_dir=tmp_path / "runs",
        methods=["oracle_graph", "graph_rag"],
        llm=LLMConfig(model="mock-model"),
        embedding_model=None,
        max_questions_per_depth=1,
    )
    runner = ExperimentRunner(cfg, scenario, questions, retrievers, llm)
    n1 = runner.run()
    assert n1 == 5 * 2  # 5 depths x 1 per depth x 2 methods
    # Resume: identical config → nothing new written.
    n2 = runner.run()
    assert n2 == 0

    # Records roundtrip.
    lines = [
        ln
        for ln in (tmp_path / "runs" / "runs.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    assert len(lines) == 10
    rec = json.loads(lines[0])
    assert rec["question_family"] == "mission_impact"
    assert rec["parse_success"] is True
    assert "manifest.json" in [p.name for p in (tmp_path / "runs").iterdir()]


@pytest.mark.unit
def test_runner_changed_digest_reruns(scenario_questions, tmp_path):
    from missionrag.experiments.runner import ExperimentConfig, ExperimentRunner
    from missionrag.llm.mock_client import MockLLMClient

    scenario, questions = scenario_questions
    retrievers = {"oracle_graph": OracleRetriever()}

    def make_runner(digest):
        llm = MockLLMClient(digest=digest)
        cfg = ExperimentConfig(
            experiment_id="exp2", dataset_dir=tmp_path, output_dir=tmp_path / "r2",
            methods=["oracle_graph"], llm=LLMConfig(model="mock"),
            max_questions_per_depth=1,
        )
        return ExperimentRunner(cfg, scenario, questions, retrievers, llm)

    assert make_runner("sha256:v1").run() == 5
    # Same digest → skipped.
    assert make_runner("sha256:v1").run() == 0
    # Different digest → all rerun.
    assert make_runner("sha256:v2").run() == 5
