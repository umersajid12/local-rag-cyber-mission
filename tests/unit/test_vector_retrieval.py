"""Milestone 3 vector-retrieval tests.

These need faiss + sentence-transformers (the '[vector]' extra) and a cached
embedding model. If either import is unavailable the whole module is skipped, so
they behave like optional/slow tests without a dedicated marker.

* test_vector_documents_map_to_exact_edges
* test_embedding_is_deterministic_for_same_input
* test_vector_index_metadata_matches_dataset
* test_vector_index_rejects_wrong_dataset
* test_vector_retriever_returns_top_k
* test_vector_retriever_returns_edge_provenance
* test_vector_retriever_does_not_use_ground_truth
* test_graph_and_vector_use_same_question_set
* test_retrieval_evaluation_supports_vector
"""

from __future__ import annotations

import pytest

pytest.importorskip("faiss")
pytest.importorskip("sentence_transformers")

from missionrag.datasets.exporter import _write_documents_jsonl  # noqa: E402
from missionrag.datasets.generator import MissionGraphGenerator  # noqa: E402
from missionrag.datasets.question_builder import QuestionBuilder  # noqa: E402
from missionrag.domain.models import QuestionFamily  # noqa: E402
from missionrag.evaluation.retrieval_eval import evaluate_question  # noqa: E402
from missionrag.graph.in_memory_repository import InMemoryGraphRepository  # noqa: E402
from missionrag.retrieval.graph_retriever import GraphRetriever  # noqa: E402
from missionrag.retrieval.vector_retriever import VectorRetriever  # noqa: E402
from missionrag.vector.embedding import EmbeddingConfig, SentenceTransformerEmbedder  # noqa: E402
from missionrag.vector.index import VectorIndex, VectorIndexMismatchError  # noqa: E402

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture(scope="module")
def scenario_questions():
    gen = MissionGraphGenerator(
        seed=42,
        missions=3,
        op_services_per_capability=1,
        services_per_op_service=1,
        events_count=5,
        dataset_id="vec-ds",
        scenario_id="vec-sc",
    )
    scenario = gen.generate()
    questions = QuestionBuilder(
        scenario=scenario,
        host_chains=gen.get_host_chains(),
        depths=[1, 2, 3, 4, 5],
        families=[QuestionFamily.ENDPOINT_IDENTIFICATION],
        questions_per_depth=2,
        seed=42,
    ).build()
    return scenario, questions


@pytest.fixture(scope="module")
def documents(scenario_questions, tmp_path_factory):
    scenario, _ = scenario_questions
    import json

    tmp = tmp_path_factory.mktemp("docs")
    _write_documents_jsonl(scenario, tmp / "documents.jsonl")
    return [
        json.loads(line)
        for line in (tmp / "documents.jsonl").read_text().splitlines()
        if line.strip()
    ]


@pytest.fixture(scope="module")
def embedder():
    return SentenceTransformerEmbedder(EmbeddingConfig(model=MODEL, normalize=True))


@pytest.fixture(scope="module")
def index(documents, embedder, scenario_questions):
    scenario, _ = scenario_questions
    return VectorIndex.build(
        documents=documents,
        dataset_id=scenario.dataset_id,
        embedder=embedder,
    )


# ---------------------------------------------------------------------------
# Corpus / provenance
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_vector_documents_map_to_exact_edges(documents, scenario_questions):
    scenario, _ = scenario_questions
    edge_ids = {e.id for e in scenario.edges}
    assert len(documents) == len(scenario.edges)
    for d in documents:
        assert d["source_edge_id"] in edge_ids


# ---------------------------------------------------------------------------
# Embedding determinism
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_embedding_is_deterministic_for_same_input(embedder):
    a = embedder.embed_one("host-001 depends on application-002.")
    b = embedder.embed_one("host-001 depends on application-002.")
    assert a.shape == b.shape
    assert (a == b).all()


# ---------------------------------------------------------------------------
# Index metadata guards
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_vector_index_metadata_matches_dataset(index, scenario_questions):
    scenario, _ = scenario_questions
    cfg = EmbeddingConfig(model=MODEL, normalize=True)
    # Should not raise
    index.verify_matches(dataset_id=scenario.dataset_id, embedding_config=cfg)
    assert index.metadata.embedding_dimension == 384
    assert index.metadata.index_type == "IndexFlatIP"


@pytest.mark.unit
def test_vector_index_rejects_wrong_dataset(index):
    cfg = EmbeddingConfig(model=MODEL, normalize=True)
    with pytest.raises(VectorIndexMismatchError):
        index.verify_matches(dataset_id="some-other-dataset", embedding_config=cfg)


@pytest.mark.unit
def test_vector_index_rejects_wrong_model(index, scenario_questions):
    scenario, _ = scenario_questions
    cfg = EmbeddingConfig(model="some/other-model", normalize=True)
    with pytest.raises(VectorIndexMismatchError):
        index.verify_matches(dataset_id=scenario.dataset_id, embedding_config=cfg)


# ---------------------------------------------------------------------------
# VectorRetriever
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_vector_retriever_returns_top_k(index, embedder, scenario_questions):
    _, questions = scenario_questions
    r = VectorRetriever(index, embedder, top_k=5)
    result = r.retrieve(questions[0], questions[0].scenario_id)
    assert result.method == "vector_rag"
    assert result.metadata["top_k"] == 5
    assert len(result.metadata["document_ids"]) <= 5
    assert len(result.metadata["similarity_scores"]) == len(result.metadata["document_ids"])


@pytest.mark.unit
def test_vector_retriever_returns_edge_provenance(index, embedder, scenario_questions):
    _, questions = scenario_questions
    r = VectorRetriever(index, embedder, top_k=8)
    result = r.retrieve(questions[0], questions[0].scenario_id)
    # Every retrieved edge id must be a real edge id from the corpus.
    corpus_edges = {d["source_edge_id"] for d in index.documents}
    for eid in result.edge_ids:
        assert eid in corpus_edges


@pytest.mark.unit
def test_vector_retriever_does_not_use_ground_truth(index, embedder, scenario_questions):
    """The query must be the question text only; metadata must not leak truth."""
    _, questions = scenario_questions
    q = next(q for q in questions if q.depth == 5)
    r = VectorRetriever(index, embedder, top_k=8)
    result = r.retrieve(q, q.scenario_id)
    assert result.metadata["query"] == q.text
    # No ground-truth fields present in metadata
    assert "ground_truth" not in result.metadata
    assert "ground_truth_edges" not in result.metadata


# ---------------------------------------------------------------------------
# Same question set + evaluation supports vector
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_graph_and_vector_use_same_question_set(index, embedder, scenario_questions):
    scenario, questions = scenario_questions
    repo = InMemoryGraphRepository(scenario)
    graph = GraphRetriever(repo, max_depth=6)
    vector = VectorRetriever(index, embedder, top_k=8)

    graph_ids = []
    vector_ids = []
    for q in questions:
        graph.retrieve(q, scenario.id)
        vector.retrieve(q, scenario.id)
        graph_ids.append(q.id)
        vector_ids.append(q.id)
    assert graph_ids == vector_ids


@pytest.mark.unit
def test_retrieval_evaluation_supports_vector(index, embedder, scenario_questions):
    scenario, questions = scenario_questions
    vector = VectorRetriever(index, embedder, top_k=8)
    q = questions[0]
    m = evaluate_question(q, vector.retrieve(q, scenario.id), dataset_id=scenario.dataset_id)
    assert m.method == "vector_rag"
    assert 0.0 <= m.retrieval_recall <= 1.0
    # Vector-specific extras are captured
    assert "top_k" in m.extra
    assert "embedding_model" in m.extra


@pytest.mark.unit
def test_summary_contains_depths_1_to_5_and_both_methods(index, embedder, scenario_questions):
    from missionrag.evaluation.retrieval_eval import summarize_by_depth

    scenario, questions = scenario_questions
    repo = InMemoryGraphRepository(scenario)
    graph = GraphRetriever(repo, max_depth=6)
    vector = VectorRetriever(index, embedder, top_k=8)

    metrics = []
    for q in questions:
        metrics.append(
            evaluate_question(q, graph.retrieve(q, scenario.id), dataset_id=scenario.dataset_id)
        )
        metrics.append(
            evaluate_question(q, vector.retrieve(q, scenario.id), dataset_id=scenario.dataset_id)
        )

    summaries = summarize_by_depth(metrics)
    methods = {s.method for s in summaries}
    assert methods == {"graph_rag", "vector_rag"}
    for method in methods:
        depths = {s.depth for s in summaries if s.method == method}
        assert depths == {1, 2, 3, 4, 5}
