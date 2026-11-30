#!/usr/bin/env python3
"""CLI: generate a synthetic mission-dependency dataset.

Usage
-----
    python scripts/generate_dataset.py --config config/datasets/dev.yaml

    # Override output directory
    python scripts/generate_dataset.py \\
        --config config/datasets/dev.yaml \\
        --output data/generated

    # Write fixture dataset for tests
    python scripts/generate_dataset.py \\
        --config config/datasets/fixture.yaml \\
        --output tests/fixtures/example_dataset
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from the repo root without installing the package
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import argparse
import logging

from missionrag.common.logging_setup import configure_logging
from missionrag.datasets.pipeline import generate_and_export


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic synthetic mission-dependency dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the dataset YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Root directory under which <dataset-id>/ will be created. "
            "Defaults to data/generated/ relative to the repo root."
        ),
    )
    parser.add_argument(
        "--no-strict",
        action="store_true",
        default=False,
        help="Continue even if validation errors are found (not recommended).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=False,
        help="Enable DEBUG logging.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    configure_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    config_path = args.config.resolve()
    if not config_path.exists():
        print(f"ERROR: config file not found: {config_path}", file=sys.stderr)
        return 1

    output_root = (
        args.output.resolve()
        if args.output
        else (_REPO_ROOT / "data" / "generated")
    )

    try:
        metadata = generate_and_export(
            config_path=config_path,
            output_root=output_root,
            strict_validation=not args.no_strict,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # ── Print summary ────────────────────────────────────────────────────────
    out_dir = output_root / metadata.dataset_id
    print()
    print("=" * 60)
    print("  Dataset generation complete")
    print("=" * 60)
    print(f"  Dataset ID    : {metadata.dataset_id}")
    print(f"  Output        : {out_dir}")
    print(f"  Nodes         : {metadata.total_nodes}")
    print(f"  Edges         : {metadata.total_edges}")
    print(f"  Questions     : {metadata.total_questions}")
    print()
    print("  Questions by depth:")
    for depth in sorted(metadata.questions_by_depth):
        print(f"    depth {depth} : {metadata.questions_by_depth[depth]}")
    print()
    print("  Questions by family:")
    for family, count in sorted(metadata.questions_by_family.items()):
        print(f"    {family:<30} : {count}")
    print()
    print("  Files written:")
    for fname in (
        "graph.json",
        "nodes.csv",
        "relationships.csv",
        "documents.jsonl",
        "questions.jsonl",
        "metadata.json",
    ):
        fpath = out_dir / fname
        size = fpath.stat().st_size if fpath.exists() else 0
        print(f"    {fname:<25} ({size:,} bytes)")
    print("=" * 60)
    print()

    # ── Print sample question ────────────────────────────────────────────────
    import json

    questions_file = out_dir / "questions.jsonl"
    sample = None
    with questions_file.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                sample = json.loads(line)
                break

    if sample:
        print("  Sample question (first record):")
        print(f"    ID     : {sample['question_id']}")
        print(f"    Depth  : {sample['depth']}")
        print(f"    Family : {sample['family']}")
        print(f"    Text   : {sample['question']}")
        print(f"    Target : {sample['ground_truth_targets']}")
        print(f"    Path   : {' → '.join(sample['ground_truth_nodes'])}")
        print()
        print("  Ground-truth edges:")
        for gte in sample.get("ground_truth_edges", []):
            print(f"    {gte['source']}  -[{gte['relationship']}]→  {gte['target']}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
