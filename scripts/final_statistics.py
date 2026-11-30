#!/usr/bin/env python3
"""Stage 10-11 (Milestone 8): near-match ID diagnostic + pre-specified statistics.

Reads the evaluated per-run metrics (paired by question_id) and the raw runs,
and produces:

* ``results/final/near_match_diagnostic.json`` — exploratory near-match
  identifier counts (Levenshtein <= 1, unique evidence candidate). NEVER alters
  primary metrics.
* ``results/final/statistics.json`` — exact McNemar + Holm for the three primary
  mission-accuracy comparisons per condition; paired bootstrap CIs (10,000
  question-level resamples, seed 9000) for retrieval recall and path F1;
  depth-stratified estimates with 95% CIs; exploratory Spearman depth trends.

Frozen analysis parameters (FINAL_EXPERIMENT_PROTOCOL.md §15): McNemar exact,
Holm across the 3 within-condition pairwise comparisons (Oracle excluded);
bootstrap resample unit = question, 10,000 resamples, seed 9000.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
import sys  # noqa: E402

sys.path.insert(0, str(_REPO / "src"))

from missionrag.datasets.loader import load_scenario  # noqa: E402
from missionrag.evaluation.id_diagnostics import (  # noqa: E402
    analyze_near_match_identifiers,
)
from missionrag.evaluation.stats import holm, mcnemar, spearman  # noqa: E402
from missionrag.evaluation.stats import paired_bootstrap_diff as _pbd  # noqa: E402

PRIMARY = ["vector_rag", "iterative_vector_rag", "graph_rag"]
ALL_METHODS = ["vector_rag", "iterative_vector_rag", "graph_rag", "oracle_graph"]
PAIRS = [
    ("graph_rag", "vector_rag"),
    ("graph_rag", "iterative_vector_rag"),
    ("iterative_vector_rag", "vector_rag"),
]
CONDITIONS = {
    "clean": ("final-clean", "missiongraph-e0dfba4f"),
    "distractor": ("final-distractor", "missiongraph-0614e8a1"),
}
DEPTHS = [5, 6, 7, 8, 9]
BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 9000


# ── loading ────────────────────────────────────────────────────────────────


def _load_evaluated(exp: str) -> dict:
    """Return {method: {question_id: metrics_dict}}."""
    path = _REPO / "results/evaluated" / exp / "downstream_metrics.jsonl"
    by_method: dict[str, dict[str, dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        by_method.setdefault(r["method"], {})[r["question_id"]] = r
    return by_method


def _load_raw(exp: str) -> list[dict]:
    path = _REPO / "results/raw" / exp / "runs.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def paired_bootstrap_diff(a_vals, b_vals, n_resamples, seed):
    """Thin wrapper preserving the script's positional call style."""
    return _pbd(a_vals, b_vals, n_resamples=n_resamples, seed=seed)


def _mean_ci_proportion(vals: list[int]) -> dict:
    n = len(vals)
    p = sum(vals) / n if n else 0.0
    # Wald normal-approx 95% CI (reported alongside exact tests for context).
    se = math.sqrt(p * (1 - p) / n) if n else 0.0
    return {"n": n, "mean": p, "ci95_low": max(0.0, p - 1.96 * se),
            "ci95_high": min(1.0, p + 1.96 * se)}


def _mean_ci_continuous(vals: list[float], seed: int) -> dict:
    n = len(vals)
    m = sum(vals) / n if n else 0.0
    rng = random.Random(seed)
    boots = []
    for _ in range(2000):
        s = sum(vals[rng.randrange(n)] for _ in range(n))
        boots.append(s / n)
    boots.sort()
    return {"n": n, "mean": m, "ci95_low": boots[49], "ci95_high": boots[-50]}


# ── main ──────────────────────────────────────────────────────────────────────


def main() -> int:
    near_match = {}
    stats: dict = {
        "bootstrap": {"n_resamples": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED,
                      "resample_unit": "question"},
        "mission_accuracy": {}, "retrieval_recall": {}, "path_edge_f1": {},
        "depth_stratified": {}, "spearman_depth_trend": {},
    }

    for cond, (exp, dsid) in CONDITIONS.items():
        ev = _load_evaluated(exp)
        raw = _load_raw(exp)
        scenario = load_scenario(_REPO / "data/generated" / dsid)
        valid_ids = {n.id for n in scenario.nodes}

        # ── near-match ID diagnostic (raw runs) ──────────────────────────────
        nm_total = 0
        nm_unsupported = 0
        nm_by_method: dict[str, dict] = {}
        for r in raw:
            ans = r.get("response_parsed") or {}
            predicted = list(ans.get("dependency_path", []) or []) + \
                list(ans.get("affected_missions", []) or [])
            evidence = list(dict.fromkeys(
                [n for n in r.get("retrieval", {}).get("node_ids", [])]
            ))
            res = analyze_near_match_identifiers(
                predicted_ids=predicted, evidence_ids=evidence, valid_ids=valid_ids,
            )
            m = nm_by_method.setdefault(
                r["method"], {"near_match": 0, "unsupported": 0})
            m["near_match"] += res.near_match_identifier_error_count
            m["unsupported"] += res.unsupported_id_count
            nm_total += res.near_match_identifier_error_count
            nm_unsupported += res.unsupported_id_count
        near_match[cond] = {
            "total_near_match_identifier_errors": nm_total,
            "total_unsupported_identifiers": nm_unsupported,
            "rate": (nm_total / nm_unsupported) if nm_unsupported else 0.0,
            "by_method": nm_by_method,
            "note": "Diagnostic only; does not alter any primary/secondary metric.",
        }

        # Common question id order (all methods share the same set).
        qids = sorted(ev["graph_rag"].keys())

        def series(method: str, key: str) -> list:
            return [ev[method][q][key] for q in qids]

        # ── mission accuracy: exact McNemar + Holm ───────────────────────────
        comps = []
        pvals = []
        for a, b in PAIRS:
            res = mcnemar(
                [int(x) for x in series(a, "mission_accuracy")],
                [int(x) for x in series(b, "mission_accuracy")],
            )
            res["comparison"] = f"{a}_vs_{b}"
            boot = paired_bootstrap_diff(
                series(a, "mission_accuracy"), series(b, "mission_accuracy"),
                BOOTSTRAP_N, BOOTSTRAP_SEED,
            )
            res["acc_diff_ci95"] = [boot["ci95_low"], boot["ci95_high"]]
            comps.append(res)
            pvals.append(res["p_value"])
        for res, adj in zip(comps, holm(pvals)):
            res["p_holm"] = adj
        stats["mission_accuracy"][cond] = comps

        # ── retrieval recall + path F1: paired bootstrap ─────────────────────
        for metric, dest in (("retrieval_recall", "retrieval_recall"),
                             ("path_edge_f1", "path_edge_f1")):
            out = []
            for a, b in PAIRS:
                boot = paired_bootstrap_diff(
                    series(a, metric), series(b, metric), BOOTSTRAP_N, BOOTSTRAP_SEED)
                boot["comparison"] = f"{a}_vs_{b}"
                out.append(boot)
            stats[dest][cond] = out

        # ── depth-stratified estimates ───────────────────────────────────────
        ds = {}
        for method in ALL_METHODS:
            per_depth = {}
            for d in DEPTHS:
                dq = [q for q in qids if ev[method][q]["depth"] == d]
                acc = [int(ev[method][q]["mission_accuracy"]) for q in dq]
                rec = [ev[method][q]["retrieval_recall"] for q in dq]
                pf1 = [ev[method][q]["path_edge_f1"] for q in dq]
                per_depth[d] = {
                    "mission_accuracy": _mean_ci_proportion(acc),
                    "retrieval_recall": _mean_ci_continuous(rec, BOOTSTRAP_SEED),
                    "path_edge_f1": _mean_ci_continuous(pf1, BOOTSTRAP_SEED),
                }
            ds[method] = per_depth
        stats["depth_stratified"][cond] = ds

        # ── exploratory Spearman: depth vs per-question retrieval recall ─────
        sp = {}
        for method in ALL_METHODS:
            xs = [ev[method][q]["depth"] for q in qids]
            ys = [ev[method][q]["retrieval_recall"] for q in qids]
            sp[method] = spearman(xs, ys)
        stats["spearman_depth_trend"][cond] = sp

    (_REPO / "results/final/near_match_diagnostic.json").write_text(
        json.dumps(near_match, indent=2), encoding="utf-8")
    (_REPO / "results/final/statistics.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")

    # console summary
    for cond in CONDITIONS:
        print(f"\n=== {cond}: mission-accuracy McNemar (Holm-adjusted) ===")
        for c in stats["mission_accuracy"][cond]:
            print(f"  {c['comparison']:<40} accA={c['acc_a']:.3f} accB={c['acc_b']:.3f} "
                  f"diff={c['acc_diff']:+.3f} p={c['p_value']:.2e} p_holm={c['p_holm']:.2e}")
        print(f"  near-match ID errors: {near_match[cond]['total_near_match_identifier_errors']} "
              f"/ {near_match[cond]['total_unsupported_identifiers']} unsupported")
    print("\nwrote results/final/statistics.json + near_match_diagnostic.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
