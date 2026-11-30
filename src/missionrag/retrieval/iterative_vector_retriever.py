"""IterativeVectorRetriever — deterministic entity-expansion dense retrieval.

A stronger, still non-LLM, still graph-free multi-hop dense baseline
(Milestone 6, Stage B). It seeds retrieval with the question, then expands by
issuing further dense queries built from entity IDs observed in previously
retrieved edge-documents, under a fixed total unique-document budget.

Hard constraints (enforced by tests):
* no ground truth;
* no Neo4j / in-memory graph traversal;
* no LLM-generated follow-up queries.

It may use only: the question text, documents from the FAISS corpus, canonical
entity IDs contained in those documents (via document provenance), and node-type
metadata (to recognise when a Mission has been reached). Node types are dataset
metadata, not ground-truth answer information.

Algorithm (Milestone 6 §5)
--------------------------
1. Dense-retrieve with the raw question; keep top ``initial_top_k`` unique docs.
2. Extract endpoint entity IDs from newly retrieved docs → frontier.
3. Rank frontier by (earliest round, source-doc rank, stable ID tie-break).
4. For each frontier entity, dense-query ``"Dependencies involving entity <ID>"``
   and add unseen docs (up to ``per_frontier_top_k`` each) until the total unique
   document budget is reached.
5. Add newly discovered endpoints to the frontier.
6. Stop when: budget exhausted, no unseen frontier, ``max_rounds`` reached, or a
   Mission node is reached (``stop_on_mission``).
7. Return all unique docs in deterministic retrieval order.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from missionrag.common.logging_setup import get_logger
from missionrag.domain.models import NodeType, Question, Scenario
from missionrag.retrieval.base import RetrievalResult
from missionrag.retrieval.serialization import serialize_facts
from missionrag.vector.embedding import SentenceTransformerEmbedder
from missionrag.vector.index import VectorIndex

log = get_logger(__name__)

METHOD_NAME = "iterative_vector_rag"


@dataclass(frozen=True)
class IterativeConfig:
    total_document_budget: int = 12
    initial_top_k: int = 3
    per_frontier_top_k: int = 2
    max_rounds: int = 9
    stop_on_mission: bool = True

    def as_dict(self) -> dict:
        return {
            "total_document_budget": self.total_document_budget,
            "initial_top_k": self.initial_top_k,
            "per_frontier_top_k": self.per_frontier_top_k,
            "max_rounds": self.max_rounds,
            "stop_on_mission": self.stop_on_mission,
        }


class IterativeVectorRetriever:
    """Deterministic iterative dense retriever (entity expansion)."""

    def __init__(
        self,
        index: VectorIndex,
        embedder: SentenceTransformerEmbedder,
        scenario: Scenario,
        config: IterativeConfig | None = None,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._config = config or IterativeConfig()
        # Node-type metadata (allowed): which IDs are Missions, for stop_on_mission.
        self._mission_ids = {
            n.id for n in scenario.nodes if n.node_type is NodeType.MISSION
        }

    def _dense(self, query: str, k: int) -> list[dict]:
        vec = self._embedder.embed_one(query)
        return [doc for doc, _score in self._index.search(vec, k)]

    @staticmethod
    def _endpoints(doc: dict) -> list[str]:
        out = []
        for key in ("source_node", "target_node"):
            v = doc.get(key)
            if v:
                out.append(v)
        return out

    def retrieve(self, question: Question, scenario_id: str) -> RetrievalResult:
        cfg = self._config
        start = time.perf_counter()

        seen_doc_ids: set[str] = set()
        ordered_docs: list[dict] = []
        # frontier entries: entity_id -> (round_discovered, doc_rank, entity_id)
        frontier_rank: dict[str, tuple[int, int, str]] = {}
        seen_entities: set[str] = set()
        queried: set[str] = set()  # frontier entities already used as a query
        queries_issued = 0
        mission_reached = False
        mission_round: int | None = None

        def _add_doc(doc: dict, round_idx: int, rank: int) -> bool:
            """Add a doc if unseen and within budget. Returns True if added."""
            did = doc.get("document_id")
            if did in seen_doc_ids:
                return False
            if len(ordered_docs) >= cfg.total_document_budget:
                return False
            seen_doc_ids.add(did)
            ordered_docs.append(doc)
            for ent in self._endpoints(doc):
                if ent not in seen_entities:
                    seen_entities.add(ent)
                    frontier_rank.setdefault(ent, (round_idx, rank, ent))
            return True

        # ── Round 0: question query ──────────────────────────────────────────
        queries_issued += 1
        for rank, doc in enumerate(self._dense(question.text, cfg.initial_top_k)):
            _add_doc(doc, 0, rank)

        mission_reached = bool(self._mission_ids & seen_entities)
        if mission_reached:
            mission_round = 0

        # ── Expansion rounds ─────────────────────────────────────────────────
        round_idx = 1
        while round_idx <= cfg.max_rounds:
            if len(ordered_docs) >= cfg.total_document_budget:
                break
            if cfg.stop_on_mission and mission_reached:
                break
            # Frontier = discovered entities not yet queried, deterministically
            # ordered by (earliest round, source-doc rank, stable ID tie-break).
            pending = sorted(
                (e for e in frontier_rank if e not in queried),
                key=lambda e: frontier_rank[e],
            )
            if not pending:
                break

            progressed = False
            for entity in pending:
                if len(ordered_docs) >= cfg.total_document_budget:
                    break
                queried.add(entity)
                queries_issued += 1
                q = f"Dependencies involving entity {entity}"
                added_this = 0
                for rank, doc in enumerate(self._dense(q, cfg.per_frontier_top_k)):
                    if _add_doc(doc, round_idx, rank):
                        added_this += 1
                        progressed = True
                if not mission_reached and (self._mission_ids & seen_entities):
                    mission_reached = True
                    mission_round = round_idx
                if cfg.stop_on_mission and mission_reached:
                    break
                if len(ordered_docs) >= cfg.total_document_budget:
                    break
            if not progressed:
                break
            round_idx += 1

        # ── Build result ─────────────────────────────────────────────────────
        edge_ids: list[str] = []
        node_ids: set[str] = set()
        doc_ids: list[str] = []
        facts: list[tuple[str, str, str]] = []
        for doc in ordered_docs:
            eid = doc.get("source_edge_id")
            if eid and eid not in edge_ids:
                edge_ids.append(eid)
            src, tgt = doc.get("source_node"), doc.get("target_node")
            rel = doc.get("relationship", "DEPENDS_ON")
            if src:
                node_ids.add(src)
            if tgt:
                node_ids.add(tgt)
            doc_ids.append(doc.get("document_id"))
            if src and tgt:
                facts.append((src, rel, tgt))

        latency_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResult(
            method=METHOD_NAME,
            context=serialize_facts(facts),
            node_ids=sorted(node_ids),
            edge_ids=edge_ids,
            latency_ms=latency_ms,
            metadata={
                "document_ids": doc_ids,
                "unique_documents_retrieved": len(ordered_docs),
                "retrieval_rounds": round_idx if round_idx <= cfg.max_rounds else cfg.max_rounds,
                "queries_issued": queries_issued,
                "frontier_entities_seen": len(seen_entities),
                "mission_reached_during_retrieval": mission_reached,
                "mission_discovery_round": mission_round,
                "embedding_model": self._index.metadata.embedding_model,
                "config": cfg.as_dict(),
                "query": question.text,
            },
        )



