#!/usr/bin/env python3
"""CLI: load a generated dataset into Neo4j (Milestone 2).

Usage
-----
    python scripts/load_graph.py --dataset data/generated/<dataset-id>

    # or point at the parent directory if it holds exactly one dataset:
    python scripts/load_graph.py --dataset data/generated

Reads Neo4j connection details from the environment (NEO4J_URI, NEO4J_USER,
NEO4J_PASSWORD). The loader is idempotent: re-running it does not create
duplicate nodes or edges.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import argparse
import logging

from missionrag.common.logging_setup import configure_logging
from missionrag.common.settings import Neo4jSettings
from missionrag.datasets.loader import find_dataset_dir, load_scenario
from missionrag.graph.neo4j_repository import Neo4jGraphRepository


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True,
                   help="Path to a generated dataset directory (or its parent).")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    configure_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    try:
        dataset_dir = find_dataset_dir(args.dataset)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    scenario = load_scenario(dataset_dir)

    settings = Neo4jSettings.from_env()
    repo = Neo4jGraphRepository(settings)
    try:
        repo.connect()
    except ImportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: could not connect to Neo4j at {settings.uri}: {exc}",
              file=sys.stderr)
        return 1

    try:
        if not repo.verify_connectivity():
            print(f"ERROR: Neo4j at {settings.uri} is not reachable.", file=sys.stderr)
            return 1
        n_nodes, n_edges = repo.load_scenario(scenario)
        total_nodes = repo.node_count(scenario.id)
        total_edges = repo.edge_count(scenario.id)
    finally:
        repo.close()

    print()
    print("=" * 56)
    print("  Graph load complete")
    print("=" * 56)
    print(f"  Dataset dir   : {dataset_dir}")
    print(f"  Scenario      : {scenario.id}")
    print(f"  Loaded        : {n_nodes} nodes, {n_edges} edges")
    print(f"  In Neo4j now  : {total_nodes} nodes, {total_edges} edges (this scenario)")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    sys.exit(main())
