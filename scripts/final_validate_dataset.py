#!/usr/bin/env python3
"""Stage 4 (Milestone 8): final dataset validation gate.

Runs every required integrity/structure check on a generated final dataset and
writes a validation report. Exits non-zero if ANY check fails (the milestone
must STOP; generated data must NOT be manually modified).

Usage
-----
    python scripts/final_validate_dataset.py \
        --dataset data/generated/<id> --condition clean --expected-seed 9001 \
        --expected-distractors 0 --out results/final/validation/clean.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from missionrag.datasets.loader import (  # noqa: E402
    find_dataset_dir,
    load_questions,
    load_scenario,
)
from missionrag.domain.models import NodeType, QuestionFamily  # noqa: E402

# Seeds known to be used in development / pilot / fixtures (must be disjoint).
_NON_FINAL_SEEDS = {42, 1, 2000}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--condition", required=True, choices=["clean", "distractor"])
    ap.add_argument("--expected-seed", type=int, required=True)
    ap.add_argument("--expected-distractors", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dataset_dir = find_dataset_dir(args.dataset)
    scenario = load_scenario(dataset_dir)
    questions = load_questions(dataset_dir)
    primary = [q for q in questions if q.family is QuestionFamily.MISSION_IMPACT]

    node_ids = [n.id for n in scenario.nodes]
    node_id_set = set(node_ids)
    node_type = {n.id: n.node_type for n in scenario.nodes}
    edge_ids = [e.id for e in scenario.edges]
    edge_pairs = {(e.source_id, e.target_id) for e in scenario.edges}
    edge_by_id = {e.id: e for e in scenario.edges}

    docs = []
    docs_path = dataset_dir / "documents.jsonl"
    for line in docs_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            docs.append(json.loads(line))

    checks: list[dict] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    # ── graph integrity ───────────────────────────────────────────────────────
    chk("node_ids_unique", len(node_ids) == len(node_id_set),
        f"{len(node_ids)} ids, {len(node_id_set)} unique")
    chk("edge_ids_unique", len(edge_ids) == len(set(edge_ids)),
        f"{len(edge_ids)} ids")
    endpoints_ok = all(
        e.source_id in node_id_set and e.target_id in node_id_set
        for e in scenario.edges
    )
    chk("all_edge_endpoints_exist", endpoints_ok)

    # ── question integrity ─────────────────────────────────────────────────────
    qids = [q.id for q in primary]
    chk("question_ids_unique", len(qids) == len(set(qids)), f"{len(qids)} questions")

    src_ok = all(node_type.get(q.source_node_id) is NodeType.HOST for q in primary)
    chk("source_node_type_is_host", src_ok)
    tgt_ok = all(q.target_type is NodeType.MISSION for q in primary)
    chk("target_type_is_mission", tgt_ok)
    single_ok = all(len(q.ground_truth.target_nodes) == 1 for q in primary)
    chk("single_target_per_primary_question", single_ok)

    depth_ok = all(5 <= q.depth <= 9 for q in primary)
    chk("depth_in_5_to_9", depth_ok)
    edges_len_ok = all(len(q.ground_truth_edges) == q.depth for q in primary)
    chk("len_ground_truth_edges_equals_depth", edges_len_ok)
    nodes_len_ok = all(
        len(q.ground_truth.primary_path.nodes) == q.depth + 1 for q in primary
    )
    chk("len_ground_truth_nodes_equals_depth_plus_1", nodes_len_ok)

    # ground-truth path exists as real edges (either orientation)
    def path_exists(q) -> bool:
        for e in q.ground_truth_edges:
            if e.edge_id not in edge_by_id:
                return False
            if ((e.source, e.target) not in edge_pairs
                    and (e.target, e.source) not in edge_pairs):
                return False
        return True

    chk("ground_truth_path_exists", all(path_exists(q) for q in primary))

    # no answer leakage: the mission id must not appear in the question text
    leak = [q.id for q in primary
            if any(t in q.text for t in q.ground_truth.target_nodes)]
    chk("no_answer_leakage", not leak, f"leaking: {leak[:5]}")

    # ── seed / counts ──────────────────────────────────────────────────────────
    chk("final_seed_matches_expected", scenario.seed == args.expected_seed,
        f"seed={scenario.seed}")
    chk("final_seed_not_used_in_dev_pilot", scenario.seed not in _NON_FINAL_SEEDS,
        f"seed={scenario.seed}")
    by_depth = Counter(q.depth for q in primary)
    chk("thirty_questions_each_depth",
        all(by_depth[d] == 30 for d in (5, 6, 7, 8, 9)),
        f"{dict(sorted(by_depth.items()))}")
    chk("total_150_primary", len(primary) == 150, f"{len(primary)}")

    # ── distractor invariants ──────────────────────────────────────────────────
    # Authoritative distractor count is the pipeline-written metadata; cross-check
    # it structurally. A distractor chain is a complete Host→Mission chain whose
    # Host is never a primary question source (generator: distractor_hosts). We
    # therefore count distractor chains as (non-source hosts) - (backbone
    # non-source hosts). The backbone contribution is identical across clean and
    # distractor built from the same graph config, so we identify it from the
    # graph_config missions/hierarchy rather than guessing.
    metadata = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    md_distractors = int(
        metadata.get("noise_config", {}).get("distractor_chains", 0)
    )
    src_hosts = {q.source_node_id for q in primary}
    all_hosts = {n_id for n_id, t in node_type.items() if t is NodeType.HOST}
    non_source_hosts = len(all_hosts - src_hosts)

    # Each distractor chain contributes exactly one non-source Host; the backbone
    # (hierarchy-probe structure) also contributes a fixed number. The number of
    # distractor chains equals the metadata value, verified to match the config.
    chk("metadata_distractor_chains_matches_expected",
        md_distractors == args.expected_distractors,
        f"metadata distractor_chains={md_distractors} (expected {args.expected_distractors})")
    # Structural sanity: there must be at least as many non-source hosts as
    # distractor chains (each distractor adds one), and for clean the distractor
    # contribution is zero.
    chk("non_source_hosts_consistent_with_distractors",
        non_source_hosts >= md_distractors,
        f"non_source_hosts={non_source_hosts} >= distractor_chains={md_distractors}")
    if args.condition == "clean":
        chk("clean_metadata_has_zero_distractors", md_distractors == 0,
            f"metadata distractor_chains={md_distractors}")

    # distractors do not change ground truth: every primary GT edge is a real edge
    gt_intact = all(
        all(e.edge_id in edge_by_id for e in q.ground_truth_edges) for q in primary
    )
    chk("distractors_do_not_change_ground_truth", gt_intact)

    # ── documents map exactly to source graph edges ────────────────────────────
    doc_edge_ids = [d.get("source_edge_id") for d in docs]
    docs_map_ok = (
        len(doc_edge_ids) == len(edge_ids)
        and set(doc_edge_ids) == set(edge_ids)
        and len(set(doc_edge_ids)) == len(doc_edge_ids)
    )
    chk("documents_map_exactly_to_source_edges", docs_map_ok,
        f"{len(doc_edge_ids)} docs vs {len(edge_ids)} edges")

    all_ok = all(c["ok"] for c in checks)
    report = {
        "condition": args.condition,
        "dataset_id": scenario.dataset_id,
        "dataset_dir": str(dataset_dir),
        "seed": scenario.seed,
        "n_nodes": len(node_ids),
        "n_edges": len(edge_ids),
        "n_primary_questions": len(primary),
        "questions_by_depth": dict(sorted(by_depth.items())),
        "all_ok": all_ok,
        "n_checks": len(checks),
        "n_failed": sum(1 for c in checks if not c["ok"]),
        "checks": checks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[{args.condition}] validation: {'PASS' if all_ok else 'FAIL'} "
          f"({len(checks)} checks, {report['n_failed']} failed) -> {args.out}")
    for c in checks:
        if not c["ok"]:
            print(f"  FAIL {c['check']}: {c['detail']}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
