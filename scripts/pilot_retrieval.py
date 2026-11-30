#!/usr/bin/env python3
"""CLI: retrieval-only pilot (Milestone 6, Stage C).

Runs Vector / Iterative-Vector / Graph / Oracle retrieval on a pilot dataset
(same question set for all methods), computes retrieval metrics by depth, and
also runs one-shot Vector top-k sensitivity (9/12/16). No LLM.

Usage
-----
    python scripts/pilot_retrieval.py --dataset data/generated/<pilot-id>
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import argparse
import json
import statistics

from missionrag.common.logging_setup import configure_logging, get_logger
from missionrag.datasets.loader import find_dataset_dir, load_questions, load_scenario
from missionrag.evaluation.retrieval_eval import evaluate_question, summarize_by_depth
from missionrag.graph.in_memory_repository import InMemoryGraphRepository
from missionrag.retrieval.graph_retriever import GraphRetriever
from missionrag.retrieval.iterative_vector_retriever import (
    IterativeConfig,
    IterativeVectorRetriever,
)
from missionrag.retrieval.oracle_retriever import OracleRetriever
from missionrag.retrieval.vector_retriever import VectorRetriever
from missionrag.vector.embedding import EmbeddingConfig, SentenceTransformerEmbedder
from missionrag.vector.index import VectorIndex

log = get_logger(__name__)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--index", type=Path, default=None)
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--budget", type=int, default=12)
    p.add_argument("--initial-top-k", type=int, default=3)
    p.add_argument("--topk-sensitivity", type=int, nargs="+", default=[9, 12, 16])
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def _summ_rows(summaries):
    return [s.to_dict() for s in summaries]


def main() -> int:
    import logging
    args = _parse_args()
    configure_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    dataset_dir = find_dataset_dir(args.dataset)
    scenario = load_scenario(dataset_dir)
    questions = [q for q in load_questions(dataset_dir) if q.family.value == "mission_impact"]
    dataset_id = scenario.dataset_id

    index_dir = args.index or (_REPO_ROOT / "data" / "indexes" / dataset_id)
    index = VectorIndex.load(index_dir)
    emb_cfg = EmbeddingConfig(model=index.metadata.embedding_model,
                              normalize=index.metadata.normalize)
    index.verify_matches(dataset_id=dataset_id, embedding_config=emb_cfg)
    embedder = SentenceTransformerEmbedder(emb_cfg)

    repo = InMemoryGraphRepository(scenario)
    retrievers = {
        "vector_rag": VectorRetriever(index, embedder, top_k=args.top_k),
        "iterative_vector_rag": IterativeVectorRetriever(
            index, embedder, scenario,
            IterativeConfig(total_document_budget=args.budget,
                            initial_top_k=args.initial_top_k),
        ),
        "graph_rag": GraphRetriever(repo, max_depth=12),
        "oracle_graph": OracleRetriever(),
    }

    all_metrics = []
    extra_by_method: dict[str, list] = {}
    for q in questions:
        for method, r in retrievers.items():
            res = r.retrieve(q, scenario.id)
            m = evaluate_question(q, res, dataset_id=dataset_id)
            all_metrics.append(m)
            if method == "iterative_vector_rag":
                extra_by_method.setdefault(method, []).append(res.metadata)

    summaries = summarize_by_depth(all_metrics)

    # ── Top-k sensitivity (one-shot vector only) ─────────────────────────────
    sensitivity = {}
    for k in args.topk_sensitivity:
        vr = VectorRetriever(index, embedder, top_k=k)
        ms = [evaluate_question(q, vr.retrieve(q, scenario.id), dataset_id=dataset_id)
              for q in questions]
        by_depth = {}
        for m in ms:
            by_depth.setdefault(m.depth, []).append(m)
        sensitivity[k] = {
            d: {
                "recall": statistics.fmean(x.retrieval_recall for x in g),
                "precision": statistics.fmean(x.retrieval_precision for x in g),
                "mean_retrieved_edges": statistics.fmean(x.retrieved_edge_count for x in g),
            }
            for d, g in sorted(by_depth.items())
        }

    # ── Iterative retrieval diagnostics ──────────────────────────────────────
    iter_diag = {}
    if extra_by_method.get("iterative_vector_rag"):
        md = extra_by_method["iterative_vector_rag"]
        iter_diag = {
            "mean_rounds": statistics.fmean(x["retrieval_rounds"] for x in md),
            "mean_queries": statistics.fmean(x["queries_issued"] for x in md),
            "mean_unique_docs": statistics.fmean(x["unique_documents_retrieved"] for x in md),
            "mission_reached_rate": statistics.fmean(
                1.0 if x["mission_reached_during_retrieval"] else 0.0 for x in md
            ),
        }

    out_dir = args.output or (
        _REPO_ROOT / "results" / "evaluated" / f"pilot-retrieval-{dataset_dir.name}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary_by_depth.json").write_text(
        json.dumps(_summ_rows(summaries), indent=2), encoding="utf-8"
    )
    (out_dir / "topk_sensitivity.json").write_text(
        json.dumps(sensitivity, indent=2), encoding="utf-8"
    )
    (out_dir / "iterative_diagnostics.json").write_text(
        json.dumps(iter_diag, indent=2), encoding="utf-8"
    )
    with (out_dir / "retrieval_metrics.jsonl").open("w", encoding="utf-8") as fh:
        for m in all_metrics:
            fh.write(json.dumps(m.to_dict()) + "\n")

    # ── Print ────────────────────────────────────────────────────────────────
    print()
    print("=" * 80)
    print(f"  Retrieval pilot — {dataset_dir.name}  (n={len(questions)} questions)")
    print("=" * 80)
    print(f"  {'method':>22} {'depth':>5} {'recall':>8} {'precision':>10} {'target%':>8}")
    print("  " + "-" * 74)
    for s in summaries:
        print(f"  {s.method:>22} {s.depth:>5} {s.mean_recall:>8.3f} "
              f"{s.mean_precision:>10.3f} {s.target_retrieved_rate*100:>7.1f}%")
    print()
    print("  One-shot Vector top-k sensitivity (mean recall by depth):")
    for k, per in sensitivity.items():
        rec = ", ".join(f"d{d}={v['recall']:.2f}" for d, v in per.items())
        print(f"    top_k={k}: {rec}")
    if iter_diag:
        print()
        print(f"  Iterative diagnostics: {iter_diag}")
    print("=" * 80)
    print(f"  Outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
