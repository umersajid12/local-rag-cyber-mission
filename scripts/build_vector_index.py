#!/usr/bin/env python3
"""CLI: build a FAISS vector index from a generated dataset (Milestone 3).

Usage
-----
    python scripts/build_vector_index.py --dataset data/generated/<dataset-id>
    python scripts/build_vector_index.py --dataset data/generated/<id> \\
        --model sentence-transformers/all-MiniLM-L6-v2

Reads the dataset's ``documents.jsonl`` (one document per graph edge), embeds
each fact with a local Sentence-Transformers model, and writes a FAISS index +
metadata to ``data/indexes/<dataset-id>/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import argparse
import json
import logging

from missionrag.common.logging_setup import configure_logging
from missionrag.datasets.generator import GENERATOR_VERSION
from missionrag.datasets.loader import find_dataset_dir
from missionrag.vector.embedding import DEFAULT_MODEL, EmbeddingConfig, SentenceTransformerEmbedder
from missionrag.vector.index import VectorIndex


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--model", default=DEFAULT_MODEL, help="Sentence-Transformers model id")
    p.add_argument("--no-normalize", action="store_true",
                   help="Disable L2 normalization (default: normalize for cosine).")
    p.add_argument("--output", type=Path, default=None,
                   help="Index dir (default: data/indexes/<dataset-id>)")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def _load_documents(dataset_dir: Path) -> list[dict]:
    docs = []
    for line in (dataset_dir / "documents.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            docs.append(json.loads(line))
    return docs


def _dataset_id(dataset_dir: Path) -> str:
    meta = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    return meta["dataset_id"]


def main() -> int:
    args = _parse_args()
    configure_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    try:
        dataset_dir = find_dataset_dir(args.dataset)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    dataset_id = _dataset_id(dataset_dir)
    documents = _load_documents(dataset_dir)
    if not documents:
        print("ERROR: no documents found in dataset.", file=sys.stderr)
        return 1

    emb_cfg = EmbeddingConfig(model=args.model, normalize=not args.no_normalize)
    try:
        embedder = SentenceTransformerEmbedder(emb_cfg)
        index = VectorIndex.build(
            documents=documents,
            dataset_id=dataset_id,
            embedder=embedder,
            generator_version=GENERATOR_VERSION,
        )
    except ImportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out_dir = args.output or (_REPO_ROOT / "data" / "indexes" / dataset_id)
    index.save(out_dir)

    m = index.metadata
    print()
    print("=" * 56)
    print("  Vector index build complete")
    print("=" * 56)
    print(f"  Dataset ID   : {m.dataset_id}")
    print(f"  Documents    : {m.document_count}")
    print(f"  Model        : {m.embedding_model}")
    print(f"  Dimension    : {m.embedding_dimension}")
    print(f"  Normalized   : {m.normalize}")
    print(f"  Index type   : {m.index_type}")
    print(f"  Output       : {out_dir}")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    sys.exit(main())
