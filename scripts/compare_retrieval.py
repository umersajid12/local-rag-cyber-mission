#!/usr/bin/env python3
"""CLI: compare Graph vs Vector retrieval on the same questions (Milestone 3).

Retrieval-only — NO LLM. Evaluates both methods on exactly the same question set
and writes machine-readable results plus a recall-vs-depth plot and summary CSV.

Usage
-----
    python scripts/compare_retrieval.py --dataset data/generated/<id> --top-k 8
    python scripts/compare_retrieval.py --dataset data/generated/<id> \\
        --graph-backend memory --top-k 8

Requires a vector index built for the dataset (scripts/build_vector_index.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import argparse
import csv
import json
import logging

from missionrag.common.logging_setup import configure_logging, get_logger
from missionrag.common.settings import Neo4jSettings
from missionrag.datasets.loader import find_dataset_dir, load_questions, load_scenario
from missionrag.evaluation.retrieval_eval import (
    RetrievalMetrics,
    evaluate_question,
    summarize_by_depth,
)
from missionrag.graph.in_memory_repository import InMemoryGraphRepository
from missionrag.retrieval.graph_retriever import GraphRetriever
from missionrag.retrieval.vector_retriever import VectorRetriever
from missionrag.vector.embedding import EmbeddingConfig, SentenceTransformerEmbedder
from missionrag.vector.index import VectorIndex

log = get_logger(__name__)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--index", type=Path, default=None,
                   help="Vector index dir (default: data/indexes/<dataset-id>)")
    p.add_argument("--graph-backend", choices=["memory", "neo4j"], default="memory")
    p.add_argument("--family", default="mission_impact",
                   help="Question family to evaluate (default: mission_impact primary; "
                        "use 'all' to include every family).")
    p.add_argument("--top-k", type=int, default=12,
                   help="Vector top-k (default 12 covers the 9-edge primary path).")
    p.add_argument("--max-depth", type=int, default=12,
                   help="Graph traversal max depth (default 12 covers primary paths).")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--no-plot", action="store_true", help="Skip PNG plot generation.")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def _graph_repo(backend: str, scenario):
    if backend == "memory":
        return InMemoryGraphRepository(scenario), None
    from missionrag.graph.neo4j_repository import Neo4jGraphRepository

    repo = Neo4jGraphRepository(Neo4jSettings.from_env())
    repo.connect()
    if not repo.verify_connectivity():
        raise RuntimeError("Neo4j unreachable; use --graph-backend memory.")
    if repo.node_count(scenario.id) == 0:
        repo.load_scenario(scenario)
    return repo, repo


def _write_plot(summaries, out_dir: Path) -> Path | None:
    """Recall-vs-depth line plot, one line per method. Returns path or None."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        log.warning("matplotlib not available; skipping plot")
        return None

    by_method: dict[str, list] = {}
    for s in summaries:
        by_method.setdefault(s.method, []).append(s)

    fig, ax = plt.subplots(figsize=(7, 5))
    for method, rows in sorted(by_method.items()):
        rows = sorted(rows, key=lambda r: r.depth)
        depths = [r.depth for r in rows]
        recalls = [r.mean_recall for r in rows]
        ax.plot(depths, recalls, marker="o", label=method)
    ax.set_xlabel("Host→Mission dependency path length (edges)")
    ax.set_ylabel("Mean retrieval recall")
    ax.set_title("Retrieval recall vs dependency path length")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(sorted({s.depth for s in summaries}))
    ax.grid(True, alpha=0.3)
    ax.legend()
    plot_path = out_dir / "recall_vs_depth.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    return plot_path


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
        print(
            f"ERROR: no questions for family {args.family!r} in dataset.",
            file=sys.stderr,
        )
        return 1

    dataset_id = scenario.dataset_id

    # ── Vector index ─────────────────────────────────────────────────────────
    index_dir = args.index or (_REPO_ROOT / "data" / "indexes" / dataset_id)
    if not (index_dir / "index.faiss").exists():
        print(
            f"ERROR: no vector index at {index_dir}. "
            f"Build it first with scripts/build_vector_index.py.",
            file=sys.stderr,
        )
        return 1
    try:
        index = VectorIndex.load(index_dir)
        emb_cfg = EmbeddingConfig(
            model=index.metadata.embedding_model,
            normalize=index.metadata.normalize,
        )
        index.verify_matches(dataset_id=dataset_id, embedding_config=emb_cfg)
        embedder = SentenceTransformerEmbedder(emb_cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: vector index problem: {exc}", file=sys.stderr)
        return 1

    # ── Graph repo ───────────────────────────────────────────────────────────
    try:
        repo, closable = _graph_repo(args.graph_backend, scenario)
    except (ImportError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    graph_ret = GraphRetriever(repo, max_depth=args.max_depth)
    vector_ret = VectorRetriever(index, embedder, top_k=args.top_k)

    # ── Evaluate both on the SAME questions ──────────────────────────────────
    all_metrics: list[RetrievalMetrics] = []
    try:
        for q in questions:
            g = graph_ret.retrieve(q, scenario.id)
            all_metrics.append(evaluate_question(q, g, dataset_id=dataset_id))
            v = vector_ret.retrieve(q, scenario.id)
            all_metrics.append(evaluate_question(q, v, dataset_id=dataset_id))
    finally:
        if closable is not None:
            closable.close()

    summaries = summarize_by_depth(all_metrics)

    # ── Write results ────────────────────────────────────────────────────────
    out_dir = args.output or (
        _REPO_ROOT / "results" / "evaluated"
        / f"compare-{args.family}-{dataset_dir.name}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "retrieval_metrics.jsonl").open("w", encoding="utf-8") as fh:
        for m in all_metrics:
            fh.write(json.dumps(m.to_dict()) + "\n")

    (out_dir / "summary_by_depth.json").write_text(
        json.dumps([s.to_dict() for s in summaries], indent=2), encoding="utf-8"
    )

    csv_path = out_dir / "summary_by_depth.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "depth", "n", "mean_precision", "mean_recall",
                    "mean_f1", "median_recall", "std_recall",
                    "target_retrieved_rate", "mean_latency_ms"])
        for s in summaries:
            w.writerow([s.method, s.depth, s.n,
                        f"{s.mean_precision:.4f}", f"{s.mean_recall:.4f}",
                        f"{s.mean_f1:.4f}", f"{s.median_recall:.4f}",
                        f"{s.std_recall:.4f}", f"{s.target_retrieved_rate:.4f}",
                        f"{s.mean_latency_ms:.4f}"])

    plot_path = None
    if not args.no_plot:
        plot_path = _write_plot(summaries, out_dir)

    # ── Print ────────────────────────────────────────────────────────────────
    n_q = len(questions)
    print()
    print("=" * 82)
    print(f"  Retrieval comparison — {dataset_dir.name}  (family={args.family}, "
          f"top_k={args.top_k}, graph={args.graph_backend})")
    print("=" * 82)
    print(f"  Questions per method: {n_q}")
    print()
    print(f"  {'method':>10} {'depth':>5} {'n':>4} {'precision':>10} "
          f"{'recall':>8} {'f1':>8} {'target%':>8}")
    print("  " + "-" * 76)
    for s in summaries:
        print(f"  {s.method:>10} {s.depth:>5} {s.n:>4} {s.mean_precision:>10.3f} "
              f"{s.mean_recall:>8.3f} {s.mean_f1:>8.3f} "
              f"{s.target_retrieved_rate*100:>7.1f}%")
    print("=" * 82)
    print(f"  Metrics : {out_dir / 'retrieval_metrics.jsonl'}")
    print(f"  Summary : {out_dir / 'summary_by_depth.json'}")
    print(f"  CSV     : {csv_path}")
    if plot_path:
        print(f"  Plot    : {plot_path}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
