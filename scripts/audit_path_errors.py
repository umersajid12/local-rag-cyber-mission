#!/usr/bin/env python3
"""CLI: audit Graph/Oracle path-reconstruction errors (Milestone 6, Stage A).

Flags runs where the mission is correct but the reconstructed dependency path is
imperfect (path F1 < 1, unsupported edges > 0, or not an exact match), and
classifies each into a deterministic path-error category so we can tell a genuine
model omission from an evaluator normalization artefact.

Usage
-----
    python scripts/audit_path_errors.py \\
        --experiment results/raw/dev-m5 \\
        --dataset data/generated/<dataset-id>
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import argparse
import json

from missionrag.datasets.loader import find_dataset_dir, load_questions, load_scenario
from missionrag.evaluation.downstream_eval import GraphIndex, normalize_predicted_path
from missionrag.evaluation.path_audit import classify_path_error

_AUDIT_METHODS = {"graph_rag", "oracle_graph"}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    runs_path = args.experiment / "runs.jsonl"
    if not runs_path.exists():
        print(f"ERROR: no runs.jsonl at {args.experiment}", file=sys.stderr)
        return 1

    dataset_dir = find_dataset_dir(args.dataset)
    scenario = load_scenario(dataset_dir)
    questions = {q.id: q for q in load_questions(dataset_dir)}
    index = GraphIndex(scenario)

    flagged = []
    category_counts: dict[str, int] = {}
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec["method"] not in _AUDIT_METHODS:
            continue
        q = questions.get(rec["question_id"])
        parsed = rec.get("response_parsed")
        if q is None or not parsed:
            continue

        pred_path = parsed.get("dependency_path", [])
        pred_missions = set(parsed.get("affected_missions", []))
        gt_edge_ids = [e.edge_id for e in q.ground_truth_edges]
        gt_targets = set(q.ground_truth.target_nodes)

        pred_edge_ids, unsupported = normalize_predicted_path(pred_path, index)
        exact = pred_edge_ids == gt_edge_ids
        mission_ok = pred_missions == gt_targets

        # Flag: mission correct but path imperfect.
        path_imperfect = (not exact) or unsupported > 0
        if not (mission_ok and path_imperfect):
            continue

        category = classify_path_error(
            predicted_path=pred_path,
            gt_nodes=q.ground_truth.primary_path.nodes,
            gt_edge_ids=gt_edge_ids,
            pred_edge_ids=pred_edge_ids,
            unsupported_steps=unsupported,
            index=index,
        )
        category_counts[category] = category_counts.get(category, 0) + 1
        missing = [e for e in gt_edge_ids if e not in set(pred_edge_ids)]
        extra = [e for e in pred_edge_ids if e not in set(gt_edge_ids)]
        flagged.append({
            "question_id": rec["question_id"],
            "depth": rec["depth"],
            "method": rec["method"],
            "question": rec.get("prompt", "").split("QUESTION:")[-1].strip()[:200],
            "gt_nodes": q.ground_truth.primary_path.nodes,
            "gt_edge_ids": gt_edge_ids,
            "predicted_mission": sorted(pred_missions),
            "predicted_path": pred_path,
            "normalized_predicted_edges": pred_edge_ids,
            "missing_gt_edges": missing,
            "extra_predicted_edges": extra,
            "unsupported_steps": unsupported,
            "category": category,
        })

    out_dir = args.output or (_REPO_ROOT / "results" / "audit" / args.experiment.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "path_audit.jsonl").write_text(
        "\n".join(json.dumps(f) for f in flagged) + ("\n" if flagged else ""),
        encoding="utf-8",
    )

    # Human-readable report
    lines = [f"# Path-error audit — {args.experiment.name}", ""]
    lines.append(f"Flagged runs (mission correct, path imperfect): {len(flagged)}")
    lines.append("")
    lines.append("## Category counts")
    for cat, n in sorted(category_counts.items()):
        lines.append(f"- {cat}: {n}")
    lines.append("")
    lines.append("## Examples (first 8)")
    for f in flagged[:8]:
        lines.append(f"### {f['question_id']} (depth {f['depth']}, {f['method']}, {f['category']})")
        lines.append(f"- GT nodes: {' -> '.join(f['gt_nodes'])}")
        lines.append(f"- Predicted path: {' -> '.join(f['predicted_path'])}")
        lines.append(f"- Predicted mission: {f['predicted_mission']}")
        lines.append(f"- Missing GT edges: {f['missing_gt_edges']}")
        lines.append(f"- Extra predicted edges: {f['extra_predicted_edges']}")
        lines.append(f"- Unsupported steps: {f['unsupported_steps']}")
        lines.append("")
    (out_dir / "path_audit.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Flagged {len(flagged)} runs; categories: {category_counts}")
    print(f"Reports: {out_dir / 'path_audit.jsonl'} , {out_dir / 'path_audit.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
