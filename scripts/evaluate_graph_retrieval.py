#!/usr/bin/env python3
"""CLI: evaluate GraphRetriever over a dataset, grouped by depth (Milestone 2).

Usage
-----
    # Against Neo4j (dataset must be loaded first via scripts/load_graph.py):
    python scripts/evaluate_graph_retrieval.py --dataset data/generated/<id>

    # Against an in-memory graph (no Docker/Neo4j needed, reads graph.json):
    python scripts/evaluate_graph_retrieval.py --dataset data/generated/<id> \\
        --backend memory

Writes per-question metrics (JSONL) and a by-depth summary (JSON) to
``results/evaluated/graph-retrieval-<dataset-name>/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import argparse
import json
import logging

from missionrag.common.logging_setup import configure_logging, get_logger
from missionrag.common.settings import Neo4jSettings
from missionrag.datasets.loader import find_dataset_dir, load_questions, load_scenario
from missionrag.evaluation.retrieval_eval import (
    evaluate_question,
    summarize_by_depth,
)
from missionrag.graph.in_memory_repository import InMemoryGraphRepository
from missionrag.retrieval.graph_retriever import GraphRetriever

log = get_logger(__name__)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--backend", choices=["neo4j", "memory"], default="neo4j")
    p.add_argument("--family", default="mission_impact",
                   help="Question family to evaluate (default primary; 'all' for every).")
    p.add_argument("--max-depth", type=int, default=12,
                   help="Graph traversal max depth (default 12 covers primary paths).")
    p.add_argument("--output", type=Path, default=None,
                   help="Output dir (default: results/evaluated/graph-retrieval-<name>)")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def _make_repository(backend: str, dataset_dir: Path):
    scenario = load_scenario(dataset_dir)
    if backend == "memory":
        return InMemoryGraphRepository(scenario), scenario, None
    # neo4j
    from missionrag.graph.neo4j_repository import Neo4jGraphRepository

    repo = Neo4jGraphRepository(Neo4jSettings.from_env())
    repo.connect()
    if not repo.verify_connectivity():
        raise RuntimeError("Neo4j is not reachable; start it or use --backend memory.")
    # Ensure the scenario is loaded (idempotent).
    if repo.node_count(scenario.id) == 0:
        log.info("Scenario not present in Neo4j; loading it now.")
        repo.load_scenario(scenario)
    return repo, scenario, repo


def main() -> int:
    args = _parse_args()
    configure_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    try:
        dataset_dir = find_dataset_dir(args.dataset)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    questions = load_questions(dataset_dir)
    if args.family != "all":
        questions = [q for q in questions if q.family.value == args.family]
    if not questions:
        print("ERROR: no questions found in dataset.", file=sys.stderr)
        return 1

    try:
        repo, scenario, closable = _make_repository(args.backend, dataset_dir)
    except (ImportError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    retriever = GraphRetriever(repo, max_depth=args.max_depth)

    metrics = []
    try:
        for q in questions:
            result = retriever.retrieve(q, scenario.id)
            metrics.append(evaluate_question(q, result, dataset_id=scenario.dataset_id))
    finally:
        if closable is not None:
            closable.close()

    summaries = summarize_by_depth(metrics)

    # ── Write results ────────────────────────────────────────────────────────
    dataset_name = dataset_dir.name
    out_dir = args.output or (
        _REPO_ROOT / "results" / "evaluated" / f"graph-retrieval-{dataset_name}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    per_q_path = out_dir / "retrieval_metrics.jsonl"
    with per_q_path.open("w", encoding="utf-8") as fh:
        for m in metrics:
            fh.write(json.dumps(m.to_dict()) + "\n")

    summary_path = out_dir / "summary_by_depth.json"
    summary_path.write_text(
        json.dumps([s.__dict__ for s in summaries], indent=2), encoding="utf-8"
    )

    # ── Print summary ────────────────────────────────────────────────────────
    print()
    print("=" * 78)
    print(f"  Graph-retrieval evaluation — {dataset_name}  (backend={args.backend})")
    print("=" * 78)
    print(f"  Questions evaluated: {len(metrics)}")
    print()
    header = f"  {'depth':>5} {'n':>4} {'precision':>10} {'recall':>8} " \
             f"{'f1':>8} {'target%':>8} {'edges':>7} {'ms':>8}"
    print(header)
    print("  " + "-" * 74)
    for s in summaries:
        print(
            f"  {s.depth:>5} {s.n:>4} {s.mean_precision:>10.3f} {s.mean_recall:>8.3f} "
            f"{s.mean_f1:>8.3f} {s.target_retrieved_rate*100:>7.1f}% "
            f"{s.mean_retrieved_edges:>7.2f} {s.mean_latency_ms:>8.3f}"
        )
    print("=" * 78)
    print(f"  Per-question metrics: {per_q_path}")
    print(f"  Depth summary       : {summary_path}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
