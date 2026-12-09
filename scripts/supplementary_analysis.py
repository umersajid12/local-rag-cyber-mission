#!/usr/bin/env python3
"""Supplementary post hoc analysis (added after the final run).

Everything here is computed from the saved files. No model is run, and nothing
in results/raw/, results/evaluated/ or results/final/ is changed.

1. Rescoring of the 1,200 saved answers with the stricter path definitions in
   ``missionrag.evaluation.path_rescoring`` (end-to-end path F1, direction-aware
   validity, evidence grounding, step classes, per-occurrence and unique-ID
   unsupported counts).
2. Graph-only baseline: the mission and the ordered path read straight from the
   Graph RAG evidence by a deterministic walk, without the language model.
3. Matched dense control (host-seeded, DEPENDS_ON-only corpus), scored the same
   way when its runs exist under results/supplementary/raw/.
4. Tables: path metrics, path F1 by depth, evidence status by answer outcome,
   McNemar paired cells, paired bootstrap of end-to-end path F1, graph-only
   comparison, chain recovery by depth, latency split, unsupported identifiers.
5. Figures: end-to-end path F1 by depth, evidence status by answer outcome.

Output: results/supplementary/{rescored,graph_only,tables,figures}/ and
results/supplementary/SUPPLEMENTARY_SUMMARY.json.

Run: python scripts/supplementary_analysis.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from missionrag.datasets.loader import load_questions, load_scenario  # noqa: E402
from missionrag.evaluation.path_rescoring import (  # noqa: E402
    DirectedGraphIndex,
    graph_only_answer,
    score_answer,
    score_saved_run,
)
from missionrag.evaluation.stats import mcnemar, paired_bootstrap_diff  # noqa: E402
from missionrag.graph.in_memory_repository import InMemoryGraphRepository  # noqa: E402
from missionrag.retrieval.graph_retriever import GraphRetriever  # noqa: E402

CONDITIONS = {
    "clean": ("final-clean", "missiongraph-e0dfba4f"),
    "distractor": ("final-distractor", "missiongraph-0614e8a1"),
}
LLM_METHODS = ["vector_rag", "iterative_vector_rag", "graph_rag", "oracle_graph"]
HOST_SEEDED = "host_seeded_vector_rag"
GRAPH_ONLY = "graph_only"
PAIRS = [("graph_rag", "vector_rag"), ("graph_rag", "iterative_vector_rag"),
         ("iterative_vector_rag", "vector_rag")]
DEPTHS = [5, 6, 7, 8, 9]
BOOT_N, BOOT_SEED = 10_000, 9000
OUT = _REPO / "results/supplementary"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _table(name: str, header: list[str], rows: list[list]) -> None:
    d = OUT / "tables"
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    md += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    (d / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def _mean(v):
    v = list(v)
    return sum(v) / len(v) if v else 0.0


def _r(x, n=3):
    return round(x, n)


def _host_seeded_runs(cond: str) -> list[dict] | None:
    p = OUT / "raw" / f"supplementary-host-seeded-{cond}" / "runs.jsonl"
    if not p.exists():
        return None
    rows = _jsonl(p)
    return rows if len(rows) == 150 else None


def main() -> int:
    summary: dict = {"note": "Post hoc supplementary analysis. Original results unchanged.",
                     "conditions": {}}
    scores_all: dict[str, dict[str, dict[str, dict]]] = {}   # cond -> method -> qid -> scores
    raw_all: dict[str, list[dict]] = {}

    for cond, (exp, dsid) in CONDITIONS.items():
        ds_dir = _REPO / "data/generated" / dsid
        scenario = load_scenario(ds_dir)
        questions = {q.id: q for q in load_questions(ds_dir) if q.family.value == "mission_impact"}
        index = DirectedGraphIndex.from_scenario(scenario)
        raw = _jsonl(_REPO / "results/raw" / exp / "runs.jsonl")
        hs = _host_seeded_runs(cond)
        raw_all[cond] = raw + (hs or [])

        by_method: dict[str, dict[str, dict]] = defaultdict(dict)
        rescored = []
        for rec in raw + (hs or []):
            s = score_saved_run(rec, questions[rec["question_id"]].source_node_id, index)
            d = s.to_dict()
            d["retrieval_recall"] = rec["retrieval"]["recall"]
            d["target_retrieved"] = rec["retrieval"]["target_retrieved"]
            rescored.append(d)
            by_method[rec["method"]][rec["question_id"]] = d
        _write_jsonl(OUT / "rescored" / cond / "path_scores.jsonl", rescored)

        # graph-only baseline from the Graph RAG evidence, no model
        retriever = GraphRetriever(InMemoryGraphRepository(scenario), max_depth=12)
        edge_by_id = {e.id: e for e in scenario.edges}
        go_rows = []
        for qid, q in sorted(questions.items()):
            res = retriever.retrieve(q, scenario.id)
            ev = [(eid, edge_by_id[eid].source_id, edge_by_id[eid].target_id)
                  for eid in res.edge_ids]
            missions, path = graph_only_answer(q.source_node_id, ev, index.node_type)
            s = score_answer(
                question_id=qid, method=GRAPH_ONLY, depth=q.depth,
                source_node=q.source_node_id, targets=q.ground_truth.target_nodes,
                gt_edge_ids=[e.edge_id for e in q.ground_truth_edges],
                evidence_edge_ids=res.edge_ids, parse_success=True,
                affected_missions=missions, dependency_path=path, index=index)
            d = s.to_dict()
            d["retrieval_recall"] = 1.0 if s.evidence_status == "complete" else None
            d["predicted_missions"] = missions
            d["predicted_path"] = path
            go_rows.append(d)
            by_method[GRAPH_ONLY][qid] = d
        _write_jsonl(OUT / "graph_only" / cond / "graph_only_answers.jsonl", go_rows)
        scores_all[cond] = by_method

    methods_present = lambda c: [m for m in LLM_METHODS + [HOST_SEEDED, GRAPH_ONLY]  # noqa: E731
                                 if m in scores_all[c]]

    # ── S1 path metrics, pooled ─────────────────────────────────────────────
    orig = {}
    for cond, (exp, _ds) in CONDITIONS.items():
        for r in _jsonl(_REPO / "results/evaluated" / exp / "downstream_metrics.jsonl"):
            orig[(cond, r["method"], r["question_id"])] = r
    rows = []
    for cond in CONDITIONS:
        summary["conditions"][cond] = {}
        for m in methods_present(cond):
            v = list(scores_all[cond][m].values())
            by_d = {d: [x for x in v if x["depth"] == d] for d in DEPTHS}
            e2e_by_d = [_mean(x["e2e_path_f1"] for x in by_d[d]) for d in DEPTHS]
            o = [orig[(cond, m, x["question_id"])]["path_edge_f1"] for x in v
                 if (cond, m, x["question_id"]) in orig]
            row = {
                "N": len(v),
                "mission_correct": sum(x["mission_correct"] for x in v),
                "exact_ordered_path": sum(x["exact_ordered_path"] for x in v),
                "direction_valid_path": sum(x["direction_valid_path"] for x in v),
                "evidence_grounded_path": sum(x["evidence_grounded_path"] for x in v),
                "original_path_f1_mean": _r(_mean(o)) if o else None,
                "e2e_path_f1_mean": _r(_mean(x["e2e_path_f1"] for x in v)),
                "e2e_path_f1_depth_range": f"{_r(min(e2e_by_d))} to {_r(max(e2e_by_d))}",
                "steps_reversed": sum(x["steps_reversed"] for x in v),
                "steps_not_an_edge": sum(x["steps_not_an_edge"] for x in v),
                "steps_ungrounded": sum(x["steps_ungrounded"] for x in v),
            }
            summary["conditions"][cond][m] = row
            rows.append([cond, m] + list(row.values()))
    _table("S1_path_metrics", ["condition", "method", "N", "mission correct",
                               "exact ordered path", "direction-valid path",
                               "evidence-grounded path", "path F1 (original, matched edges)",
                               "end-to-end path F1", "end-to-end path F1 range d5-d9",
                               "reversed steps", "non-edge steps", "ungrounded steps"], rows)

    # ── S2 path F1 by depth ─────────────────────────────────────────────────
    rows = []
    for cond in CONDITIONS:
        for m in methods_present(cond):
            for d in DEPTHS:
                v = [x for x in scores_all[cond][m].values() if x["depth"] == d]
                o = [orig[(cond, m, x["question_id"])]["path_edge_f1"] for x in v
                     if (cond, m, x["question_id"]) in orig]
                rows.append([cond, m, d, len(v), _r(_mean(o)) if o else "",
                             _r(_mean(x["e2e_path_f1"] for x in v)),
                             _r(_mean(1.0 if x["exact_ordered_path"] else 0.0 for x in v))])
    _table("S2_path_f1_by_depth", ["condition", "method", "depth", "N",
                                   "path F1 (original)", "end-to-end path F1",
                                   "exact ordered path rate"], rows)

    # ── S3 evidence status x answer outcome ─────────────────────────────────
    rows = []
    outcomes = ["correct", "incorrect", "abstained", "parse_failure"]
    for cond in CONDITIONS:
        summary["conditions"][cond]["evidence_by_outcome"] = {}
        for m in methods_present(cond):
            if m == GRAPH_ONLY:
                continue
            cell = defaultdict(int)
            for x in scores_all[cond][m].values():
                cell[(x["evidence_status"], x["answer_outcome"])] += 1
            summary["conditions"][cond]["evidence_by_outcome"][m] = {
                f"{k[0]}/{k[1]}": v for k, v in sorted(cell.items())}
            for status in ["complete", "incomplete"]:
                rows.append([cond, m, status] + [cell[(status, o)] for o in outcomes]
                            + [sum(cell[(status, o)] for o in outcomes)])
    _table("S3_evidence_by_outcome", ["condition", "method", "evidence", "correct",
                                      "incorrect", "abstained", "parse failure", "total"], rows)

    # ── S4 McNemar paired cells (all six pre-specified tests) ───────────────
    stats = json.loads((_REPO / "results/final/statistics.json").read_text(encoding="utf-8"))
    rows = []
    for cond in CONDITIONS:
        for c in stats["mission_accuracy"][cond]:
            pc = c["paired_counts"]
            rows.append([cond, c["comparison"], c["n"], pc["both"], pc["a_only"], pc["b_only"],
                         pc["neither"], f"{c['p_value']:.3g}", f"{c['p_holm']:.3g}"])
    _table("S4_mcnemar_paired_cells", ["condition", "comparison (A vs B)", "N", "both correct",
                                       "A only", "B only", "neither", "exact p", "Holm p"], rows)

    # ── S5 paired bootstrap of end-to-end path F1 + exploratory exact-path test
    rows = []
    for cond in CONDITIONS:
        qids = sorted(scores_all[cond]["graph_rag"])
        for a, b in PAIRS:
            av = [scores_all[cond][a][q]["e2e_path_f1"] for q in qids]
            bv = [scores_all[cond][b][q]["e2e_path_f1"] for q in qids]
            bt = paired_bootstrap_diff(av, bv, n_resamples=BOOT_N, seed=BOOT_SEED)
            rows.append([cond, f"{a}_vs_{b}", "end-to-end path F1", _r(bt["mean_diff"]),
                         _r(bt["ci95_low"]), _r(bt["ci95_high"]), "", ""])
        go = [int(scores_all[cond][GRAPH_ONLY][q]["exact_ordered_path"]) for q in qids]
        gr = [int(scores_all[cond]["graph_rag"][q]["exact_ordered_path"]) for q in qids]
        mc = mcnemar(go, gr)
        rows.append([cond, "graph_only_vs_graph_rag", "exact ordered path (exploratory McNemar)",
                     _r(mc["acc_diff"]), "", "", f"{mc['paired_counts']}", f"{mc['p_value']:.3g}"])
        summary["conditions"][cond]["graph_only_vs_graph_rag_exact_path"] = mc
    _table("S5_supplementary_tests", ["condition", "comparison", "metric", "difference",
                                      "ci95 low", "ci95 high", "paired cells", "exact p"], rows)

    # ── S6 chain recovery by depth (retrieval only) ─────────────────────────
    rows = []
    for cond in CONDITIONS:
        retr = _jsonl(_REPO / "results/final/retrieval" / cond / "retrieval_metrics.jsonl")
        g = defaultdict(list)
        for r in retr:
            g[(r["method"], r["depth"])].append(r)
        for r in raw_all[cond]:
            if r["method"] == HOST_SEEDED:
                g[(HOST_SEEDED, r["depth"])].append({
                    "retrieval_recall": r["retrieval"]["recall"],
                    "target_retrieved": r["retrieval"]["target_retrieved"],
                    "ground_truth_edge_count": len(r["ground_truth"]["edge_ids"])})
        for m in ["vector_rag", "iterative_vector_rag", HOST_SEEDED, "graph_rag", "oracle_graph"]:
            for d in DEPTHS:
                v = g.get((m, d), [])
                if not v:
                    continue
                rows.append([cond, m, d, len(v), d,
                             _r(_mean(x["retrieval_recall"] * x["ground_truth_edge_count"]
                                      for x in v), 2),
                             _r(_mean(x["retrieval_recall"] for x in v)),
                             sum(1 for x in v if x["retrieval_recall"] >= 1 - 1e-9),
                             sum(1 for x in v if x["target_retrieved"])])
    _table("S6_chain_recovery_by_depth", ["condition", "method", "depth", "N",
                                          "chain edges needed", "chain edges found (mean)",
                                          "recall", "complete chains", "mission node retrieved"],
           rows)

    # ── S7 latency, descriptive and order-dependent ─────────────────────────
    rows = []
    for cond, (exp, _ds) in CONDITIONS.items():
        manifest = json.loads((_REPO / "results/raw" / exp / "manifest.json").read_text())
        order = manifest.get("retrieval_methods", [])
        lat_g, lat_r = defaultdict(list), defaultdict(list)
        for r in raw_all[cond]:
            if r.get("generation_latency_ms") is not None:
                lat_g[r["method"]].append(r["generation_latency_ms"] / 1000)
            lat_r[r["method"]].append(r["retrieval"].get("latency_ms", 0.0) / 1000)
        for m in LLM_METHODS + [HOST_SEEDED]:
            if not lat_g[m]:
                continue
            q = quantiles(lat_g[m], n=4)
            pos = (order.index(m) + 1) if m in order else "separate run"
            rows.append([cond, m, pos, len(lat_g[m]), _r(median(lat_r[m]), 3),
                         _r(median(lat_g[m]), 1), _r(q[0], 1), _r(q[2], 1),
                         _r(_mean(lat_g[m]), 1)])
    _table("S7_latency_descriptive", ["condition", "method", "position in run order",
                                      "N", "retrieval median (s)", "generation median (s)",
                                      "generation Q1 (s)", "generation Q3 (s)",
                                      "generation mean (s)"], rows)

    # ── S8 unsupported identifiers: occurrences and unique ──────────────────
    rows = []
    for cond in CONDITIONS:
        for m in methods_present(cond):
            if m == GRAPH_ONLY:
                continue
            v = list(scores_all[cond][m].values())
            occ = sum(x["unsupported_id_occurrences"] for x in v)
            tot = sum(x["predicted_id_occurrences"] for x in v)
            uq = sum(x["unsupported_unique_ids"] for x in v)
            utot = sum(x["predicted_unique_ids"] for x in v)
            rows.append([cond, m, occ, tot, _r(occ / tot, 4) if tot else 0, uq, utot,
                         _r(uq / utot, 4) if utot else 0])
    _table("S8_unsupported_identifiers", ["condition", "method", "unsupported occurrences",
                                          "predicted occurrences", "rate (occurrences)",
                                          "unsupported unique per run (sum)",
                                          "predicted unique per run (sum)", "rate (unique)"], rows)

    # ── Figures ─────────────────────────────────────────────────────────────
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for i, cond in enumerate(CONDITIONS):
        data = {}
        fig, ax = plt.subplots(figsize=(7, 5))
        for m in methods_present(cond):
            ys = [_mean(x["e2e_path_f1"] for x in scores_all[cond][m].values() if x["depth"] == d)
                  for d in DEPTHS]
            data[m] = ys
            ax.plot(DEPTHS, ys, marker="o", label=m,
                    linestyle="--" if m in (GRAPH_ONLY, HOST_SEEDED) else "-")
        ax.set_xlabel("Host-to-mission dependency path length (edges)")
        ax.set_ylabel("end-to-end path F1")
        ax.set_title(f"End-to-end path F1 vs depth ({cond})")
        ax.set_xticks(DEPTHS)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        name = f"1{i}_e2e_path_f1_vs_depth_{cond}"
        fig.savefig(fig_dir / f"{name}.png", dpi=150)
        fig.savefig(fig_dir / f"{name}.pdf")
        plt.close(fig)
        (fig_dir / f"{name}.data.json").write_text(
            json.dumps({"depths": DEPTHS, "series": data}, indent=2), encoding="utf-8")

    for cond in CONDITIONS:
        ms = [m for m in methods_present(cond) if m != GRAPH_ONLY]
        cats = [("complete", "correct"), ("incomplete", "correct"), ("incomplete", "incorrect"),
                ("incomplete", "abstained"), ("incomplete", "parse_failure"),
                ("complete", "incorrect"), ("complete", "abstained")]
        counts = {f"{a}/{b}": [sum(1 for x in scores_all[cond][m].values()
                                   if (x["evidence_status"], x["answer_outcome"]) == (a, b))
                               for m in ms] for a, b in cats}
        counts = {k: v for k, v in counts.items() if any(v)}
        fig, ax = plt.subplots(figsize=(8, 5))
        bottom = [0] * len(ms)
        for k, v in counts.items():
            ax.bar(ms, v, bottom=bottom, label=k.replace("/", " evidence, ").replace("_", " "))
            bottom = [b + x for b, x in zip(bottom, v)]
        ax.set_ylabel("runs")
        ax.set_title(f"Evidence status and answer outcome ({cond})")
        ax.legend(fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        fig.tight_layout()
        name = f"12_evidence_by_outcome_{cond}"
        fig.savefig(fig_dir / f"{name}.png", dpi=150)
        fig.savefig(fig_dir / f"{name}.pdf")
        plt.close(fig)
        (fig_dir / f"{name}.data.json").write_text(
            json.dumps({"methods": ms, "counts": counts}, indent=2), encoding="utf-8")

    # ── Checks requested in the review (R4, R6) ─────────────────────────────
    # R6: are the primary questions and paths the same in both conditions?
    gt = {}
    for cond, (exp, _ds) in CONDITIONS.items():
        gt[cond] = {r["question_id"]: (r["ground_truth"]["targets"], r["ground_truth"]["nodes"],
                                       r["ground_truth"]["edge_ids"])
                    for r in raw_all[cond] if r["method"] == "graph_rag"}
    same = sum(1 for q in gt["clean"] if gt["distractor"].get(q) == gt["clean"][q])
    summary["primary_paths_identical_across_conditions"] = f"{same}/{len(gt['clean'])}"
    # R4: does sorting the evidence by edge id keep the chain order?
    order = {}
    for cond in CONDITIONS:
        c = defaultdict(int)
        for r in raw_all[cond]:
            if r["method"] in ("graph_rag", "oracle_graph"):
                ev = sorted(r["retrieval"]["edge_ids"])
                chain = r["ground_truth"]["edge_ids"]
                c["mission_to_host_order" if ev == list(reversed(chain)) else
                  "host_to_mission_order" if ev == chain else "other_order"] += 1
        order[cond] = dict(c)
    summary["sorted_evidence_order_graph_and_oracle"] = order

    summary["host_seeded_included"] = {c: HOST_SEEDED in scores_all[c] for c in CONDITIONS}
    (OUT / "SUPPLEMENTARY_SUMMARY.json").write_text(json.dumps(summary, indent=2),
                                                     encoding="utf-8")
    for cond in CONDITIONS:
        print(f"\n== {cond}")
        for m, row in summary["conditions"][cond].items():
            if isinstance(row, dict) and "N" in row:
                print(f"  {m:<24} mission {row['mission_correct']:>3}  exact {row['exact_ordered_path']:>3}"
                      f"  F1 orig {row['original_path_f1_mean']}  e2e {row['e2e_path_f1_mean']}")
    print(f"\nhost-seeded included: {summary['host_seeded_included']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
