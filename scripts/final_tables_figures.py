#!/usr/bin/env python3
"""Stage 12-13 (Milestone 8): machine-generated final tables and figures.

Derives everything from the evaluated results + statistics (never hand-edited).
Writes CSV + Markdown tables to results/final/tables/ and PNG + PDF figures to
results/final/figures/, with the underlying plotted data saved beside each.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

CONDITIONS = {"clean": "final-clean", "distractor": "final-distractor"}
METHODS = ["vector_rag", "iterative_vector_rag", "graph_rag", "oracle_graph"]
PRIMARY = ["vector_rag", "iterative_vector_rag", "graph_rag"]
DEPTHS = [5, 6, 7, 8, 9]
TABLES = _REPO / "results/final/tables"
FIGS = _REPO / "results/final/figures"


def _load_eval(exp: str) -> list[dict]:
    p = _REPO / "results/evaluated" / exp / "downstream_metrics.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _load_retrieval(cond: str) -> list[dict]:
    p = _REPO / "results/final/retrieval" / cond / "retrieval_metrics.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _mean(v):
    return sum(v) / len(v) if v else 0.0


def _write_table(name: str, header: list[str], rows: list[list]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    md = ["| " + " | ".join(header) + " |",
          "| " + " | ".join("---" for _ in header) + " |"]
    for r in rows:
        md.append("| " + " | ".join(str(x) for x in r) + " |")
    (TABLES / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    ev = {c: _load_eval(exp) for c, exp in CONDITIONS.items()}
    retr = {c: _load_retrieval(c) for c in CONDITIONS}
    stats = json.loads((_REPO / "results/final/statistics.json").read_text(encoding="utf-8"))

    # index eval by (cond, method, depth)
    def grp(rows):
        g = defaultdict(list)
        for r in rows:
            g[(r["method"], r["depth"])].append(r)
        return g

    egrp = {c: grp(ev[c]) for c in CONDITIONS}
    rgrp = {c: grp(retr[c]) for c in CONDITIONS}

    # ── Table A — setup ────────────────────────────────────────────────────
    _write_table(
        "tableA_setup",
        ["field", "value"],
        [
            ["model", "qwen3:4b-instruct (Q4_K_M)"],
            ["model_digest", "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0"],
            ["embedding_model", "sentence-transformers/all-MiniLM-L6-v2"],
            ["primary_methods", "vector_rag; iterative_vector_rag; graph_rag"],
            ["diagnostic_method", "oracle_graph"],
            ["conditions", "clean; distractor(30)"],
            ["depths", "5,6,7,8,9"],
            ["questions_per_depth", "30"],
            ["vector_top_k", "12"],
            ["iterative_budget", "12"],
            ["graph_max_depth", "12"],
            ["prompt_version", "v001"],
        ],
    )

    # ── Table B — retrieval by depth ───────────────────────────────────────
    rows_b = []
    for c in CONDITIONS:
        for m in PRIMARY + ["oracle_graph"]:
            for d in DEPTHS:
                g = rgrp[c][(m, d)]
                rows_b.append([
                    c, m, d, len(g),
                    round(_mean([x["retrieval_precision"] for x in g]), 4),
                    round(_mean([x["retrieval_recall"] for x in g]), 4),
                    round(_mean([x["retrieval_f1"] for x in g]), 4),
                ])
    _write_table("tableB_retrieval_by_depth",
                 ["condition", "method", "depth", "N", "precision", "recall", "f1"], rows_b)

    # ── Table C — mission accuracy by depth (+95% CI from stats) ───────────
    rows_c = []
    for c in CONDITIONS:
        ds = stats["depth_stratified"][c]
        for m in METHODS:
            for d in DEPTHS:
                cell = ds[m][str(d)]["mission_accuracy"]
                rows_c.append([
                    c, m, d, cell["n"], round(cell["mean"], 4),
                    round(cell["ci95_low"], 4), round(cell["ci95_high"], 4),
                ])
    _write_table("tableC_mission_accuracy_by_depth",
                 ["condition", "method", "depth", "N", "mission_accuracy",
                  "ci95_low", "ci95_high"], rows_c)

    # ── Table D — path quality ─────────────────────────────────────────────
    rows_d = []
    for c in CONDITIONS:
        for m in METHODS:
            for d in DEPTHS:
                g = egrp[c][(m, d)]
                rows_d.append([
                    c, m, d,
                    round(_mean([x["path_edge_f1"] for x in g]), 4),
                    round(_mean([1.0 if x["exact_path_match"] else 0.0 for x in g]), 4),
                    round(_mean([1.0 if x["path_graph_valid"] else 0.0 for x in g]), 4),
                    round(_mean([x["unsupported_edge_rate"] for x in g]), 4),
                ])
    _write_table("tableD_path_quality",
                 ["condition", "method", "depth", "path_f1", "exact_path_match",
                  "path_graph_valid", "unsupported_edge_rate"], rows_d)

    # ── Table E — statistical comparisons ──────────────────────────────────
    rows_e = []
    for c in CONDITIONS:
        for comp in stats["mission_accuracy"][c]:
            rows_e.append([
                c, comp["comparison"], "mission_accuracy",
                round(comp["acc_diff"], 4),
                f"[{comp['acc_diff_ci95'][0]:.4f}, {comp['acc_diff_ci95'][1]:.4f}]",
                f"{comp['p_value']:.3e}", f"{comp['p_holm']:.3e}",
            ])
        for comp in stats["retrieval_recall"][c]:
            rows_e.append([
                c, comp["comparison"], "retrieval_recall",
                round(comp["mean_diff"], 4),
                f"[{comp['ci95_low']:.4f}, {comp['ci95_high']:.4f}]", "", "",
            ])
        for comp in stats["path_edge_f1"][c]:
            rows_e.append([
                c, comp["comparison"], "path_edge_f1",
                round(comp["mean_diff"], 4),
                f"[{comp['ci95_low']:.4f}, {comp['ci95_high']:.4f}]", "", "",
            ])
    _write_table("tableE_statistics",
                 ["condition", "comparison", "metric", "effect_diff", "ci95",
                  "p_raw", "p_holm"], rows_e)

    # ── Table F — error attribution ────────────────────────────────────────
    rows_f = []
    for c in CONDITIONS:
        for m in METHODS:
            rows = [r for r in ev[c] if r["method"] == m]
            retr_lim = sum(1 for r in rows if r["error_category"].startswith("RETRIEVAL"))
            reason_lim = sum(1 for r in rows if r["error_category"].startswith("REASONING"))
            parse_f = sum(1 for r in rows if r["error_category"] == "OUTPUT_PARSE_FAILURE")
            success = sum(1 for r in rows if r["error_category"] == "SUCCESS")
            rows_f.append([c, m, len(rows), success, retr_lim, reason_lim, parse_f])
    _write_table("tableF_error_attribution",
                 ["condition", "method", "N", "success", "retrieval_limited",
                  "reasoning_limited", "parse_failures"], rows_f)

    # ── Figures ─────────────────────────────────────────────────────────────
    figures_written = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; tables written, figures skipped")
        return 0

    FIGS.mkdir(parents=True, exist_ok=True)

    def line_fig(fname, title, ylabel, valuefn, source, methods):
        data = {}
        fig, ax = plt.subplots(figsize=(7, 5))
        for m in methods:
            ys = []
            for d in DEPTHS:
                g = source[(m, d)]
                ys.append(valuefn(g))
            data[m] = ys
            ax.plot(DEPTHS, ys, marker="o", label=m)
        ax.set_xlabel("Host→Mission dependency path length (edges)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(DEPTHS)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGS / f"{fname}.png", dpi=150)
        fig.savefig(FIGS / f"{fname}.pdf")
        plt.close(fig)
        (FIGS / f"{fname}.data.json").write_text(
            json.dumps({"depths": DEPTHS, "series": data}, indent=2), encoding="utf-8")
        figures_written.append(fname)

    for c in CONDITIONS:
        n = "clean" if c == "clean" else "distractor"
        idx = "01" if c == "clean" else "02"
        line_fig(f"{idx}_retrieval_recall_vs_depth_{n}",
                 f"Retrieval recall vs depth ({n})", "retrieval recall",
                 lambda g: _mean([x["retrieval_recall"] for x in g]),
                 rgrp[c], PRIMARY + ["oracle_graph"])
    for c in CONDITIONS:
        n = "clean" if c == "clean" else "distractor"
        idx = "03" if c == "clean" else "04"
        line_fig(f"{idx}_mission_accuracy_vs_depth_{n}",
                 f"Mission accuracy vs depth ({n})", "mission accuracy",
                 lambda g: _mean([x["mission_accuracy"] for x in g]), egrp[c], METHODS)
    for c in CONDITIONS:
        n = "clean" if c == "clean" else "distractor"
        idx = "05" if c == "clean" else "06"
        line_fig(f"{idx}_path_f1_vs_depth_{n}",
                 f"Path edge F1 vs depth ({n})", "path edge F1",
                 lambda g: _mean([x["path_edge_f1"] for x in g]), egrp[c], METHODS)

    # 07 unsupported edge rate (both conditions, clean solid)
    line_fig("07_unsupported_edge_rate_vs_depth_clean",
             "Unsupported edge rate vs depth (clean)", "unsupported edge rate",
             lambda g: _mean([x["unsupported_edge_rate"] for x in g]), egrp["clean"], METHODS)

    # 09 error attribution (stacked bar, clean)
    fig, ax = plt.subplots(figsize=(8, 5))
    cats = ["success", "retrieval_limited", "reasoning_limited", "parse_failures"]
    bottom = [0] * len(METHODS)
    attribution = {}
    for cat in cats:
        vals = []
        for m in METHODS:
            rows = [r for r in ev["clean"] if r["method"] == m]
            if cat == "success":
                v = sum(1 for r in rows if r["error_category"] == "SUCCESS")
            elif cat == "retrieval_limited":
                v = sum(1 for r in rows if r["error_category"].startswith("RETRIEVAL"))
            elif cat == "reasoning_limited":
                v = sum(1 for r in rows if r["error_category"].startswith("REASONING"))
            else:
                v = sum(1 for r in rows if r["error_category"] == "OUTPUT_PARSE_FAILURE")
            vals.append(v)
        attribution[cat] = vals
        ax.bar(METHODS, vals, bottom=bottom, label=cat)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("count")
    ax.set_title("Error attribution by method (clean)")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(FIGS / "09_error_attribution.png", dpi=150)
    fig.savefig(FIGS / "09_error_attribution.pdf")
    plt.close(fig)
    (FIGS / "09_error_attribution.data.json").write_text(
        json.dumps({"methods": METHODS, "attribution": attribution}, indent=2),
        encoding="utf-8")
    figures_written.append("09_error_attribution")

    # 08 latency by method (mean generation latency, clean, from raw runs)
    raw = [json.loads(x) for x in
           (_REPO / "results/raw/final-clean/runs.jsonl").read_text(encoding="utf-8").splitlines()
           if x.strip()]
    lat = defaultdict(list)
    for r in raw:
        gl = r.get("generation_latency_ms")
        if gl is not None:
            lat[r["method"]].append(gl)
    means = [(_mean(lat[m]) / 1000.0) for m in METHODS]  # seconds
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(METHODS, means)
    ax.set_ylabel("mean generation latency (s)")
    ax.set_title("Generation latency by method (clean, CPU)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(FIGS / "08_latency_by_method.png", dpi=150)
    fig.savefig(FIGS / "08_latency_by_method.pdf")
    plt.close(fig)
    (FIGS / "08_latency_by_method.data.json").write_text(
        json.dumps({"methods": METHODS, "mean_generation_latency_s": means}, indent=2),
        encoding="utf-8")
    figures_written.append("08_latency_by_method")

    print(f"tables -> {TABLES}")
    print(f"figures ({len(figures_written)}) -> {FIGS}")
    for f in figures_written:
        print(f"  {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
