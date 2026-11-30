#!/usr/bin/env python3
"""Stage 15 (Milestone 8): build the final run provenance manifest + checksums."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:  # noqa: BLE001
        return None


CRITICAL = [
    "FINAL_EXPERIMENT_PROTOCOL.md",
    "config/final/design-freeze-manifest.json",
    "config/final/clean.yaml",
    "config/final/distractor.yaml",
    "config/final/branching.yaml",
    "config/final/model.yaml",
    "config/final/experiment.yaml",
    "prompts/answer/v001.txt",
    "results/final/freeze-verification.json",
    "results/final/runtime-environment.json",
    "results/final/index-manifest.json",
    "results/final/validation/clean.json",
    "results/final/validation/distractor.json",
    "results/final/statistics.json",
    "results/final/near_match_diagnostic.json",
    "results/final/FINAL_RESULTS_SUMMARY.md",
    "data/generated/missiongraph-e0dfba4f/metadata.json",
    "data/generated/missiongraph-0614e8a1/metadata.json",
    "results/raw/final-clean/runs.jsonl",
    "results/raw/final-clean/manifest.json",
    "results/raw/final-distractor/runs.jsonl",
    "results/raw/final-distractor/manifest.json",
    "results/evaluated/final-clean/downstream_metrics.jsonl",
    "results/evaluated/final-distractor/downstream_metrics.jsonl",
]


def main() -> int:
    hashes = {}
    for rel in CRITICAL:
        p = _REPO / rel
        hashes[rel] = _sha256(p) if p.exists() else None

    # hash tables + figures directories
    for sub in ("results/final/tables", "results/final/figures"):
        d = _REPO / sub
        if d.exists():
            for f in sorted(d.iterdir()):
                if f.is_file():
                    hashes[str(f.relative_to(_REPO))] = _sha256(f)

    manifest = {
        "milestone": "M8-final-execution",
        "git_commit": _git_commit(),
        "design_freeze_tag": "design-freeze-v1",
        "final_datasets": {
            "clean": "missiongraph-e0dfba4f",
            "distractor": "missiongraph-0614e8a1",
            "branching_robustness": "missiongraph-d5455667",
        },
        "model": {
            "tag": "qwen3:4b-instruct",
            "digest": "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0",
        },
        "total_primary_generations": 1200,
        "artifact_sha256": hashes,
    }
    out = _REPO / "results/final/FINAL_RUN_MANIFEST.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # flat checksums file for the final results dir
    lines = []
    for rel, h in sorted(hashes.items()):
        if h:
            lines.append(f"{h}  {rel}")
    (_REPO / "results/final/checksums.sha256").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    n = sum(1 for v in hashes.values() if v)
    print(f"FINAL_RUN_MANIFEST.json: {n} artifacts hashed")
    print(f"git_commit={manifest['git_commit']}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
