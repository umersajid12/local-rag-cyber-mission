#!/usr/bin/env python3
"""CLI: evaluate raw experiment runs → downstream metrics, summaries, plots (M5).

Reads an experiment's append-only ``runs.jsonl``, scores each run against ground
truth (mission accuracy, path edge F1, unsupported entity/edge rates, error
attribution, retrieval-completeness), and writes per-run metrics, a by-depth
summary (per method), a CSV, and development plots.

Usage
-----
    python scripts/evaluate_results.py --experiment results/raw/<experiment-id> \\
        --dataset data/generated/<dataset-id>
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
from missionrag.datasets.loader import find_dataset_dir, load_questions, load_scenario
from missionrag.evaluation.downstream_eval import (
    GraphIndex,
    evaluate_downstream,
    summarize_downstream_by_depth,
)
from missionrag.llm.answer import MissionImpactAnswer

log = get_logger(__name__)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", type=Path, required=True,
                   help="Experiment dir containing runs.jsonl")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def _plots(summaries, out_dir: Path) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        log.warning("matplotlib unavailable; skipping plots")
        return []

    by_method: dict[str, list] = {}
    for s in summaries:
        by_method.setdefault(s.method, []).append(s)
    for rows in by_method.values():
        rows.sort(key=lambda r: r.depth)
    depths = sorted({s.depth for s in summaries})

    written = []
    specs = [
        ("mission_accuracy_vs_depth.png", "Mission accuracy", lambda s: s.mission_accuracy),
        ("path_f1_vs_depth.png", "Path edge F1", lambda s: s.path_edge_f1),
        ("retrieval_recall_vs_depth.png", "Retrieval recall", lambda s: s.retrieval_recall),
        ("unsupported_edge_rate_vs_depth.png", "Unsupported edge rate",
         lambda s: s.unsupported_edge_rate),
    ]
    for fname, ylabel, getter in specs:
        fig, ax = plt.subplots(figsize=(7, 5))
        for method, rows in sorted(by_method.items()):
            ax.plot([r.depth for r in rows], [getter(r) for r in rows],
                    marker="o", label=method)
        ax.set_xlabel("Host→Mission dependency path length (edges)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs dependency path length")
        ax.set_xticks(depths)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=120)
        plt.close(fig)
        written.append(out_dir / fname)

    # Latency by method (bar).
    fig, ax = plt.subplots(figsize=(7, 5))
    methods = sorted(by_method)
    means = []
    for m in methods:
        rows = by_method[m]
        means.append(sum(r.retrieval_recall for r in rows))  # placeholder if no latency
    # latency isn't in summary; skip if not meaningful
    plt.close(fig)
    return written


def main() -> int:
    args = _parse_args()
    configure_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    runs_path = args.experiment / "runs.jsonl"
    if not runs_path.exists():
        print(f"ERROR: no runs.jsonl at {args.experiment}", file=sys.stderr)
        return 1

    dataset_dir = find_dataset_dir(args.dataset)
    scenario = load_scenario(dataset_dir)
    questions = {q.id: q for q in load_questions(dataset_dir)}
    index = GraphIndex(scenario)

    metrics = []
    parse_failures = 0
    total = 0
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        total += 1
        q = questions.get(rec["question_id"])
        if q is None:
            continue
        parsed = rec.get("response_parsed")
        parse_success = bool(rec.get("parse_success"))
        answer = MissionImpactAnswer.model_validate(parsed) if parsed else None
        if not parse_success:
            parse_failures += 1
        retr = rec.get("retrieval", {})
        m = evaluate_downstream(
            question=q,
            answer=answer,
            parse_success=parse_success,
            retrieval_recall=float(retr.get("recall", 0.0)),
            target_retrieved=bool(retr.get("target_retrieved", False)),
            index=index,
        )
        m.method = rec["method"]
        metrics.append(m)

    summaries = summarize_downstream_by_depth(metrics)

    out_dir = args.output or (_REPO_ROOT / "results" / "evaluated" / args.experiment.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "downstream_metrics.jsonl").open("w", encoding="utf-8") as fh:
        for m in metrics:
            fh.write(json.dumps(m.to_dict()) + "\n")
    (out_dir / "downstream_summary_by_depth.json").write_text(
        json.dumps([s.to_dict() for s in summaries], indent=2), encoding="utf-8"
    )

    csv_path = out_dir / "downstream_summary_by_depth.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "depth", "n", "retrieval_recall", "mission_accuracy",
                    "mission_f1", "path_edge_f1", "exact_path_match_rate",
                    "path_graph_valid_rate", "path_connects_rate",
                    "path_contains_mission_rate",
                    "unsupported_edge_rate", "unsupported_entity_rate",
                    "parse_success_rate", "mission_accuracy_given_complete_retrieval",
                    "path_f1_given_complete_retrieval", "n_complete_retrieval"])
        for s in summaries:
            acc_c = ("" if s.mission_accuracy_given_complete_retrieval is None
                     else f"{s.mission_accuracy_given_complete_retrieval:.4f}")
            pf1_c = ("" if s.path_f1_given_complete_retrieval is None
                     else f"{s.path_f1_given_complete_retrieval:.4f}")
            w.writerow([s.method, s.depth, s.n, f"{s.retrieval_recall:.4f}",
                        f"{s.mission_accuracy:.4f}", f"{s.mission_f1:.4f}",
                        f"{s.path_edge_f1:.4f}", f"{s.exact_path_match_rate:.4f}",
                        f"{s.path_graph_valid_rate:.4f}", f"{s.path_connects_rate:.4f}",
                        f"{s.path_contains_mission_rate:.4f}",
                        f"{s.unsupported_edge_rate:.4f}", f"{s.unsupported_entity_rate:.4f}",
                        f"{s.parse_success_rate:.4f}", acc_c, pf1_c,
                        s.n_complete_retrieval])

    plots = [] if args.no_plot else _plots(summaries, out_dir)

    # ── Print ────────────────────────────────────────────────────────────────
    print()
    print("=" * 100)
    print(f"  Downstream evaluation — {args.experiment.name}  "
          f"({total} runs, {parse_failures} parse failures)")
    print("=" * 100)
    hdr = (f"  {'method':>20} {'depth':>5} {'n':>3} {'ret_recall':>10} "
           f"{'mission_acc':>11} {'path_f1':>8} {'p_valid':>8} {'p_conn':>8} "
           f"{'unsup_edge':>10} {'acc|compl':>10} {'pf1|compl':>10}")
    print(hdr)
    print("  " + "-" * 120)
    for s in summaries:
        acc_c = ("     n/a" if s.mission_accuracy_given_complete_retrieval is None
                 else f"{s.mission_accuracy_given_complete_retrieval:>10.3f}")
        pf1_c = ("     n/a" if s.path_f1_given_complete_retrieval is None
                 else f"{s.path_f1_given_complete_retrieval:>10.3f}")
        print(f"  {s.method:>20} {s.depth:>5} {s.n:>3} {s.retrieval_recall:>10.3f} "
              f"{s.mission_accuracy:>11.3f} {s.path_edge_f1:>8.3f} "
              f"{s.path_graph_valid_rate:>8.3f} {s.path_connects_rate:>8.3f} "
              f"{s.unsupported_edge_rate:>10.3f} {acc_c} {pf1_c}")
    print("=" * 100)
    print(f"  Per-run metrics : {out_dir / 'downstream_metrics.jsonl'}")
    print(f"  Summary CSV     : {csv_path}")
    for p in plots:
        print(f"  Plot            : {p}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
