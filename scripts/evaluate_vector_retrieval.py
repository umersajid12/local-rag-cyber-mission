#!/usr/bin/env python3
"""CLI: evaluate VectorRetriever over a dataset, grouped by depth (Milestone 3).

Retrieval-only — NO LLM. Requires a vector index built for the dataset via
scripts/build_vector_index.py.

Usage
-----
    python scripts/evaluate_vector_retrieval.py --dataset data/generated/<id> --top-k 8
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import argparse
import json
import logging

from missionrag.common.logging_setup import configure_logging
from missionrag.datasets.loader import find_dataset_dir, load_questions, load_scenario
from missionrag.evaluation.retrieval_eval import evaluate_question, summarize_by_depth
from missionrag.retrieval.vector_retriever import VectorRetriever
from missionrag.vector.embedding import EmbeddingConfig, SentenceTransformerEmbedder
from missionrag.vector.index import VectorIndex


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--index", type=Path, default=None)
    p.add_argument("--family", default="mission_impact",
                   help="Question family to evaluate (default primary; 'all' for every).")
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    configure_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    try:
        dataset_dir = find_dataset_dir(args.dataset)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    scenario = load_scenario(dataset_dir)
    questions = load_questions(dataset_dir)
    if args.family != "all":
        questions = [q for q in questions if q.family.value == args.family]
    if not questions:
        print(f"ERROR: no questions for family {args.family!r}.", file=sys.stderr)
        return 1
    dataset_id = scenario.dataset_id

    index_dir = args.index or (_REPO_ROOT / "data" / "indexes" / dataset_id)
    if not (index_dir / "index.faiss").exists():
        print(f"ERROR: no vector index at {index_dir}. Build it first.", file=sys.stderr)
        return 1

    try:
        index = VectorIndex.load(index_dir)
        emb_cfg = EmbeddingConfig(
            model=index.metadata.embedding_model, normalize=index.metadata.normalize
        )
        index.verify_matches(dataset_id=dataset_id, embedding_config=emb_cfg)
        embedder = SentenceTransformerEmbedder(emb_cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: vector index problem: {exc}", file=sys.stderr)
        return 1

    retriever = VectorRetriever(index, embedder, top_k=args.top_k)
    metrics = [
        evaluate_question(q, retriever.retrieve(q, scenario.id), dataset_id=dataset_id)
        for q in questions
    ]
    summaries = summarize_by_depth(metrics)

    out_dir = args.output or (
        _REPO_ROOT / "results" / "evaluated" / f"vector-retrieval-{dataset_dir.name}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "retrieval_metrics.jsonl").open("w", encoding="utf-8") as fh:
        for m in metrics:
            fh.write(json.dumps(m.to_dict()) + "\n")
    (out_dir / "summary_by_depth.json").write_text(
        json.dumps([s.to_dict() for s in summaries], indent=2), encoding="utf-8"
    )

    print()
    print("=" * 78)
    print(f"  Vector-retrieval evaluation — {dataset_dir.name}  (top_k={args.top_k})")
    print("=" * 78)
    print(f"  Questions evaluated: {len(metrics)}")
    print()
    print(f"  {'depth':>5} {'n':>4} {'precision':>10} {'recall':>8} "
          f"{'f1':>8} {'target%':>8}")
    print("  " + "-" * 60)
    for s in summaries:
        print(f"  {s.depth:>5} {s.n:>4} {s.mean_precision:>10.3f} {s.mean_recall:>8.3f} "
              f"{s.mean_f1:>8.3f} {s.target_retrieved_rate*100:>7.1f}%")
    print("=" * 78)
    print(f"  Per-question metrics: {out_dir / 'retrieval_metrics.jsonl'}")
    print(f"  Depth summary       : {out_dir / 'summary_by_depth.json'}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
