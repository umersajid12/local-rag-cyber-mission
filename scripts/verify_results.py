#!/usr/bin/env python3
"""Verify the frozen final results and redo the analysis, without the LLM.

Nothing under results/ or data/ is modified. Everything that is recomputed is
written to a separate work directory and compared with the frozen files.

Checks (in order)
  B  datasets       regenerate both final datasets from their frozen configs and
                    compare them byte for byte with data/generated/ (only the
                    created_at timestamp in metadata.json may differ)
  C  validation     rerun the dataset validation gate, compare with
                    results/final/validation/*.json
  D  rescoring      rescore all 1,200 stored answers (results/raw) with the project
                    evaluator, compare with results/evaluated/*/downstream_metrics.jsonl
  E  statistics     rerun scripts/final_statistics.py on a shadow copy, compare with
                    results/final/statistics.json and near_match_diagnostic.json
  F  tables         rerun scripts/final_tables_figures.py on a shadow copy, compare the
                    tables (CSV/MD) and the plotted data (*.data.json); images are
                    not compared byte for byte because they depend on the renderer
  G  independent    recompute retrieval recall/precision, mission accuracy, path F1,
                    counts, McNemar and Holm with plain Python (no project code) and
                    check them against the frozen files and the numbers in the thesis
  H  retrieval      (optional, --with-retrieval) rebuild the vector indexes and rerun
                    the retrieval-only stage; needs faiss + sentence-transformers and
                    the embedding model (downloaded on first use)
  I  tests          (optional, --with-tests) run the unit tests (no LLM, no Docker)

Usage (from the repository root)
    python scripts/verify_results.py
    python scripts/verify_results.py --with-retrieval --with-tests
    python scripts/verify_results.py --workdir /tmp/verify --keep

Exit code 0 when every check that ran passed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

CONDITIONS = {
    "clean": {"exp": "final-clean", "ds": "missiongraph-e0dfba4f", "seed": 9001,
              "distractors": 0, "config": "config/final/clean.yaml"},
    "distractor": {"exp": "final-distractor", "ds": "missiongraph-0614e8a1", "seed": 9101,
                   "distractors": 30, "config": "config/final/distractor.yaml"},
}
METHODS = ["vector_rag", "iterative_vector_rag", "graph_rag", "oracle_graph"]
PAIRS = [("graph_rag", "vector_rag"), ("graph_rag", "iterative_vector_rag"),
         ("iterative_vector_rag", "vector_rag")]
DATASET_FILES = ["graph.json", "nodes.csv", "relationships.csv", "documents.jsonl",
                 "questions.jsonl"]

# Numbers as reported in the thesis (Chapter 5, Tables 10 and 11).
THESIS = {
    "correct": {"clean": {"vector_rag": 8, "iterative_vector_rag": 5, "graph_rag": 150,
                          "oracle_graph": 150},
                "distractor": {"vector_rag": 6, "iterative_vector_rag": 3, "graph_rag": 150,
                               "oracle_graph": 150}},
    "pooled_recall": {"clean": {"vector_rag": 0.151, "iterative_vector_rag": 0.162,
                                "graph_rag": 1.000, "oracle_graph": 1.000},
                      "distractor": {"vector_rag": 0.138, "iterative_vector_rag": 0.129,
                                     "graph_rag": 1.000, "oracle_graph": 1.000}},
    "parse_failures": {"clean": 1, "distractor": 0},
    # Holm-adjusted p-values, as printed (2 significant figures)
    "p_holm": {"clean": {"graph_rag_vs_vector_rag": 7.2e-43,
                         "graph_rag_vs_iterative_vector_rag": 1.3e-43,
                         "iterative_vector_rag_vs_vector_rag": 0.375},
               "distractor": {"graph_rag_vs_vector_rag": 1.8e-43,
                              "graph_rag_vs_iterative_vector_rag": 3.4e-44,
                              "iterative_vector_rag_vs_vector_rag": 0.250}},
}


# ── reporting ────────────────────────────────────────────────────────────────

class Report:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, step: str, name: str, ok: bool | None, detail: str = ""):
        status = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        self.rows.append({"step": step, "check": name, "status": status, "detail": detail})
        print(f"  [{status}] {step} {name}" + (f"  - {detail}" if detail else ""))

    @property
    def failed(self):
        return [r for r in self.rows if r["status"] == "FAIL"]


def section(title: str):
    print(f"\n== {title} ==")


# ── helpers ──────────────────────────────────────────────────────────────────

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def diff(a, b, path="", tol=1e-9, ignore=(), out=None, limit=20):
    """Deep comparison with a relative float tolerance. Returns a list of paths."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k in ignore:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing on one side")
            else:
                diff(a[k], b[k], f"{path}/{k}", tol, ignore, out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", tol, ignore, out, limit)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        if not math.isclose(a, b, rel_tol=tol, abs_tol=tol):
            out.append(f"{path}: {a} vs {b}")
    elif a != b:
        out.append(f"{path}: {str(a)[:60]!r} vs {str(b)[:60]!r}")
    return out


def run(cmd: list[str], cwd=REPO) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)[-2000:]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── B datasets ───────────────────────────────────────────────────────────────

def check_datasets(rep: Report, work: Path):
    section("B  regenerate datasets from the frozen configs")
    from missionrag.datasets.pipeline import generate_and_export

    out_root = work / "datasets"
    for cond, c in CONDITIONS.items():
        md = generate_and_export(config_path=REPO / c["config"], output_root=out_root,
                                 strict_validation=True)
        if md.dataset_id != c["ds"]:
            rep.add("B", f"{cond} dataset id", False, f"{md.dataset_id} != {c['ds']}")
            continue
        new, old = out_root / c["ds"], REPO / "data/generated" / c["ds"]
        changed = [f for f in DATASET_FILES if sha256(new / f) != sha256(old / f)]
        mdiff = diff(json.loads((new / "metadata.json").read_text(encoding="utf-8")),
                     json.loads((old / "metadata.json").read_text(encoding="utf-8")),
                     ignore=("created_at",))
        rep.add("B", f"{cond} ({c['ds']})", not changed and not mdiff,
                "6 files identical (metadata created_at ignored)" if not changed and not mdiff
                else f"different: {changed} {mdiff[:3]}")


# ── C validation ─────────────────────────────────────────────────────────────

def check_validation(rep: Report, work: Path):
    section("C  dataset validation gate")
    for cond, c in CONDITIONS.items():
        out = work / "validation" / f"{cond}.json"
        code, log = run([sys.executable, "scripts/final_validate_dataset.py",
                         "--dataset", f"data/generated/{c['ds']}", "--condition", cond,
                         "--expected-seed", str(c["seed"]),
                         "--expected-distractors", str(c["distractors"]), "--out", str(out)])
        if not out.exists():
            rep.add("C", cond, False, log[-300:])
            continue
        new = json.loads(out.read_text(encoding="utf-8"))
        old = json.loads((REPO / "results/final/validation" / f"{cond}.json")
                         .read_text(encoding="utf-8"))
        d = diff(new, old, ignore=("dataset_dir",))
        rep.add("C", cond, new.get("all_ok") and not d,
                f"{new.get('n_checks')} checks, {new.get('n_failed')} failed"
                + (f"; differs from frozen: {d[:3]}" if d else "; same as frozen report"))


# ── D rescoring ──────────────────────────────────────────────────────────────

def check_rescoring(rep: Report, work: Path):
    section("D  rescore the stored answers")
    for cond, c in CONDITIONS.items():
        out = work / "shadow/results/evaluated" / c["exp"]
        code, log = run([sys.executable, "scripts/evaluate_results.py",
                         "--experiment", f"results/raw/{c['exp']}",
                         "--dataset", f"data/generated/{c['ds']}",
                         "--output", str(out), "--no-plot"])
        f = out / "downstream_metrics.jsonl"
        if code != 0 or not f.exists():
            rep.add("D", cond, False, log[-300:])
            continue
        new = {(r["question_id"], r["method"]): r for r in jsonl(f)}
        old = {(r["question_id"], r["method"]): r
               for r in jsonl(REPO / "results/evaluated" / c["exp"] / "downstream_metrics.jsonl")}
        d = [] if set(new) == set(old) else ["different run keys"]
        for k in old:
            if k in new:
                d += diff(new[k], old[k], path=f"{k}")
            if len(d) > 10:
                break
        rep.add("D", cond, not d, f"{len(new)} runs rescored, identical" if not d else str(d[:3]))


# ── E statistics, F tables ───────────────────────────────────────────────────

def _prepare_shadow(work: Path):
    sh = work / "shadow"
    for c in CONDITIONS.values():
        dst = sh / "data/generated" / c["ds"]
        if not dst.exists():
            shutil.copytree(REPO / "data/generated" / c["ds"], dst)
        raw = sh / "results/raw" / c["exp"]
        raw.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / "results/raw" / c["exp"] / "runs.jsonl", raw / "runs.jsonl")
    for cond in CONDITIONS:
        dst = sh / "results/final/retrieval" / cond
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / "results/final/retrieval" / cond / "retrieval_metrics.jsonl",
                     dst / "retrieval_metrics.jsonl")
    (sh / "results/final").mkdir(parents=True, exist_ok=True)
    return sh


def check_statistics(rep: Report, work: Path):
    section("E  rerun the statistics (scripts/final_statistics.py)")
    sh = _prepare_shadow(work)
    if not all((sh / "results/evaluated" / c["exp"] / "downstream_metrics.jsonl").exists()
               for c in CONDITIONS.values()):
        rep.add("E", "statistics", False, "step D did not produce rescored files")
        return
    mod = load_module(REPO / "scripts/final_statistics.py", "verify_final_statistics")
    mod._REPO = sh
    mod.main()
    for name in ("statistics.json", "near_match_diagnostic.json"):
        new = json.loads((sh / "results/final" / name).read_text(encoding="utf-8"))
        old = json.loads((REPO / "results/final" / name).read_text(encoding="utf-8"))
        d = diff(new, old)
        rep.add("E", name, not d, "identical" if not d else str(d[:3]))


def check_tables(rep: Report, work: Path):
    section("F  rerun the tables and figures (scripts/final_tables_figures.py)")
    sh = work / "shadow"
    if not (sh / "results/final/statistics.json").exists():
        rep.add("F", "tables", False, "step E did not produce statistics.json")
        return
    mod = load_module(REPO / "scripts/final_tables_figures.py", "verify_final_tables")
    mod._REPO = sh
    mod.TABLES = sh / "results/final/tables"
    mod.FIGS = sh / "results/final/figures"
    mod.main()
    bad = []
    tables = sorted((REPO / "results/final/tables").glob("*.*"))
    for f in tables:
        g = mod.TABLES / f.name
        if not g.exists() or g.read_text(encoding="utf-8") != f.read_text(encoding="utf-8"):
            bad.append(f.name)
    rep.add("F", f"tables ({len(tables)} files)", not bad, "identical" if not bad else str(bad))
    bad = []
    data = sorted((REPO / "results/final/figures").glob("*.data.json"))
    for f in data:
        g = mod.FIGS / f.name
        if not g.exists() or diff(json.loads(g.read_text(encoding="utf-8")),
                                  json.loads(f.read_text(encoding="utf-8"))):
            bad.append(f.name)
    rep.add("F", f"figure data ({len(data)} files)", not bad,
            "identical (images regenerated, not byte-compared)" if not bad else str(bad))


# ── G independent recomputation ──────────────────────────────────────────────

def _prf(pred: set, truth: set):
    if not pred and not truth:
        return 1.0, 1.0, 1.0
    tp = len(pred & truth)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(truth) if truth else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) * 0.5 ** n)


def _holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def _sig2(x: float) -> float:
    return float(f"{x:.2g}")


def check_independent(rep: Report):
    section("G  independent recomputation (plain Python, no project code)")
    stats = json.loads((REPO / "results/final/statistics.json").read_text(encoding="utf-8"))
    for cond, c in CONDITIONS.items():
        ds = REPO / "data/generated" / c["ds"]
        qs = {q["question_id"]: q for q in jsonl(ds / "questions.jsonl")}
        pairs = {}
        with (ds / "relationships.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pairs[(row["source_id"], row["target_id"])] = row["id"]
                pairs[(row["target_id"], row["source_id"])] = row["id"]
        runs = jsonl(REPO / "results/raw" / c["exp"] / "runs.jsonl")
        frozen = {(r["question_id"], r["method"]): r for r in
                  jsonl(REPO / "results/evaluated" / c["exp"] / "downstream_metrics.jsonl")}

        mism = []
        correct = defaultdict(dict)
        recall = defaultdict(list)
        parse_fail = 0
        for r in runs:
            q = qs[r["question_id"]]
            gt_edges = {e["edge_id"] for e in q["ground_truth_edges"]}
            p, rc, _ = _prf(set(r["retrieval"]["edge_ids"]), gt_edges)
            if not (math.isclose(p, r["retrieval"]["precision"], abs_tol=1e-12)
                    and math.isclose(rc, r["retrieval"]["recall"], abs_tol=1e-12)):
                mism.append(f"retrieval {r['question_id']} {r['method']}")
            ans = r.get("response_parsed") or {}
            ok = bool(r["parse_success"]) and set(ans.get("affected_missions") or []) \
                == set(q["ground_truth_targets"])
            parse_fail += 0 if r["parse_success"] else 1
            path = ans.get("dependency_path") or []
            pred = {pairs[(a, b)] for a, b in zip(path, path[1:]) if (a, b) in pairs}
            pf1 = _prf(pred, gt_edges)[2] if r["parse_success"] else 0.0
            f = frozen[(r["question_id"], r["method"])]
            if int(ok) != int(f["mission_accuracy"]):
                mism.append(f"mission {r['question_id']} {r['method']}")
            if not math.isclose(pf1, f["path_edge_f1"], abs_tol=1e-9):
                mism.append(f"path F1 {r['question_id']} {r['method']}")
            correct[r["method"]][r["question_id"]] = int(ok)
            recall[r["method"]].append(rc)
        rep.add("G", f"{cond}: per-run recall, precision, mission, path F1", not mism,
                f"{len(runs)} runs agree with the stored scores" if not mism else str(mism[:3]))

        counts = {m: sum(correct[m].values()) for m in METHODS}
        rep.add("G", f"{cond}: correct missions vs thesis", counts == THESIS["correct"][cond],
                ", ".join(f"{m}={counts[m]}" for m in METHODS))
        pooled = {m: round(sum(recall[m]) / len(recall[m]), 3) for m in METHODS}
        rep.add("G", f"{cond}: pooled recall vs thesis", pooled == THESIS["pooled_recall"][cond],
                ", ".join(f"{m}={pooled[m]:.3f}" for m in METHODS))
        rep.add("G", f"{cond}: parse failures vs thesis",
                parse_fail == THESIS["parse_failures"][cond], str(parse_fail))

        qids = sorted(correct["graph_rag"])
        ps, names = [], []
        for a, b in PAIRS:
            b_ = sum(1 for q in qids if correct[a][q] == 1 and correct[b][q] == 0)
            c_ = sum(1 for q in qids if correct[a][q] == 0 and correct[b][q] == 1)
            ps.append(_mcnemar_p(b_, c_))
            names.append(f"{a}_vs_{b}")
        holm = _holm(ps)
        frozen_cmp = {x["comparison"]: x for x in stats["mission_accuracy"][cond]}
        ok_stats = all(math.isclose(p, frozen_cmp[n]["p_value"], rel_tol=1e-9)
                       and math.isclose(h, frozen_cmp[n]["p_holm"], rel_tol=1e-9)
                       for n, p, h in zip(names, ps, holm))
        rep.add("G", f"{cond}: McNemar + Holm vs statistics.json", ok_stats,
                ", ".join(f"{n.replace('_rag', '')}: p_holm={h:.2g}" for n, h in zip(names, holm)))
        ok_thesis = all(_sig2(h) == _sig2(THESIS["p_holm"][cond][n]) for n, h in zip(names, holm))
        rep.add("G", f"{cond}: Holm p-values vs thesis Table 11", ok_thesis)


# ── H retrieval rerun ────────────────────────────────────────────────────────

def check_retrieval(rep: Report, work: Path):
    section("H  rebuild indexes and rerun retrieval (no LLM)")
    manifest = json.loads((REPO / "results/final/index-manifest.json").read_text(encoding="utf-8"))
    for cond, c in CONDITIONS.items():
        idx = work / "indexes" / c["ds"]
        code, log = run([sys.executable, "scripts/build_vector_index.py",
                         "--dataset", f"data/generated/{c['ds']}", "--output", str(idx)])
        if code != 0:
            rep.add("H", f"{cond} index build", False, log[-300:])
            continue
        faiss_files = sorted(idx.glob("*.faiss")) or sorted(idx.glob("*index*"))
        frozen_sha = manifest["indexes"][cond]["faiss_sha256"]
        same = bool(faiss_files) and sha256(faiss_files[0]) == frozen_sha
        rep.add("H", f"{cond} index bytes vs index-manifest", same if same else None,
                "identical" if same else "differs (can happen with other library or CPU "
                                         "versions); the retrieval check below decides")
        out = work / "retrieval" / cond
        code, log = run([sys.executable, "scripts/pilot_retrieval.py",
                         "--dataset", f"data/generated/{c['ds']}", "--index", str(idx),
                         "--output", str(out)])
        f = out / "retrieval_metrics.jsonl"
        if code != 0 or not f.exists():
            rep.add("H", f"{cond} retrieval rerun", False, log[-300:])
            continue
        new = {(r["question_id"], r["method"]): r for r in jsonl(f)}
        old = {(r["question_id"], r["method"]): r for r in
               jsonl(REPO / "results/final/retrieval" / cond / "retrieval_metrics.jsonl")}
        d = []
        for k, o in old.items():
            n = new.get(k)
            if n is None:
                d.append(f"{k} missing")
                continue
            if n["retrieved_edge_ids"] != o["retrieved_edge_ids"]:
                d.append(f"{k} retrieved edges differ")
            d += diff(n, o, path=str(k), ignore=("retrieval_latency_ms", "extra"))
            if len(d) > 10:
                break
        rep.add("H", f"{cond} retrieval rerun vs frozen", not d,
                f"{len(new)} question-method pairs identical" if not d else str(d[:3]))


# ── I tests ──────────────────────────────────────────────────────────────────

def check_tests(rep: Report):
    section("I  unit tests (no LLM, no Docker)")
    code, log = run([sys.executable, "-m", "pytest", "-q", "-m", "not llm and not integration"])
    last = [ln for ln in log.splitlines() if ln.strip()][-1:] or [""]
    rep.add("I", "pytest", code == 0, last[0][:120])


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", type=Path, default=None,
                    help="Where recomputed files go (default: a new temporary folder).")
    ap.add_argument("--keep", action="store_true", help="Keep the work directory.")
    ap.add_argument("--with-retrieval", action="store_true",
                    help="Also rebuild the indexes and rerun retrieval (needs faiss).")
    ap.add_argument("--with-tests", action="store_true", help="Also run the unit tests.")
    ap.add_argument("--skip", nargs="*", default=[], choices=list("BCDEFG"),
                    help="Skip some of the default checks.")
    args = ap.parse_args()

    work = args.workdir or Path(tempfile.mkdtemp(prefix="missionrag_verify_"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"Repository : {REPO}\nWork dir   : {work}  (nothing under results/ or data/ is written)")
    rep = Report()
    steps = [("B", lambda: check_datasets(rep, work)),
             ("C", lambda: check_validation(rep, work)), ("D", lambda: check_rescoring(rep, work)),
             ("E", lambda: check_statistics(rep, work)), ("F", lambda: check_tables(rep, work)),
             ("G", lambda: check_independent(rep))]
    for key, fn in steps:
        if key in args.skip:
            rep.add(key, "(skipped by --skip)", None)
            continue
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            rep.add(key, "error", False, f"{type(exc).__name__}: {exc}")
    if args.with_retrieval:
        try:
            check_retrieval(rep, work)
        except Exception as exc:  # noqa: BLE001
            rep.add("H", "error", False, f"{type(exc).__name__}: {exc}")
    if args.with_tests:
        check_tests(rep)

    (work / "verification_report.json").write_text(json.dumps(rep.rows, indent=2),
                                                    encoding="utf-8")
    section("Summary")
    n_pass = sum(r["status"] == "PASS" for r in rep.rows)
    print(f"  {n_pass} passed, {len(rep.failed)} failed, "
          f"{sum(r['status'] == 'SKIP' for r in rep.rows)} skipped")
    print(f"  Report: {work / 'verification_report.json'}")
    if not args.keep and args.workdir is None and not rep.failed:
        shutil.rmtree(work, ignore_errors=True)
        print("  (temporary work directory removed; use --keep to keep it)")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
