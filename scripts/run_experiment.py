#!/usr/bin/env python3
"""CLI: run the local-LLM downstream experiment (Milestone 5).

Evaluates the primary `mission_impact` family across Vector / Graph / Oracle
conditions using a local Ollama model. Resumable and append-only.

Usage
-----
    python scripts/run_experiment.py --dataset data/generated/<id> \\
        --methods vector_rag graph_rag oracle_graph \\
        --model qwen3:4b-instruct --max-per-depth 2      # smoke set

    python scripts/run_experiment.py --dataset data/generated/<id>   # full dev
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import argparse
import logging
import subprocess

from missionrag.common.logging_setup import configure_logging, get_logger
from missionrag.datasets.loader import find_dataset_dir, load_questions, load_scenario
from missionrag.experiments.runner import ExperimentConfig, ExperimentRunner
from missionrag.llm.config import GenerationConfig, LLMConfig
from missionrag.llm.ollama_client import OllamaClient
from missionrag.retrieval.graph_retriever import GraphRetriever
from missionrag.retrieval.oracle_retriever import NoContextRetriever, OracleRetriever

log = get_logger(__name__)

_DEFAULT_METHODS = ["vector_rag", "graph_rag", "oracle_graph"]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--index", type=Path, default=None)
    p.add_argument("--methods", nargs="+", default=_DEFAULT_METHODS)
    p.add_argument("--model", default="qwen3:4b-instruct")
    p.add_argument("--base-url", default="http://localhost:11434")
    p.add_argument("--experiment-id", default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--max-depth", type=int, default=12)
    p.add_argument("--max-per-depth", type=int, default=None,
                   help="Cap questions per depth (e.g. 2 for a smoke run).")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--num-predict", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:  # noqa: BLE001
        return None


def _build_retrievers(methods, scenario, index_dir: Path, top_k: int, max_depth: int):
    from missionrag.graph.in_memory_repository import InMemoryGraphRepository

    retrievers: dict = {}
    embedding_model = None
    if "graph_rag" in methods:
        repo = InMemoryGraphRepository(scenario)
        retrievers["graph_rag"] = GraphRetriever(repo, max_depth=max_depth)
    if "oracle_graph" in methods:
        retrievers["oracle_graph"] = OracleRetriever()
    if "no_context" in methods:
        retrievers["no_context"] = NoContextRetriever()

    # Vector index is shared by one-shot and iterative dense retrieval; load once.
    needs_vector = "vector_rag" in methods or "iterative_vector_rag" in methods
    if needs_vector:
        from missionrag.vector.embedding import EmbeddingConfig, SentenceTransformerEmbedder
        from missionrag.vector.index import VectorIndex

        vindex = VectorIndex.load(index_dir)
        emb_cfg = EmbeddingConfig(
            model=vindex.metadata.embedding_model, normalize=vindex.metadata.normalize
        )
        vindex.verify_matches(dataset_id=scenario.dataset_id, embedding_config=emb_cfg)
        embedder = SentenceTransformerEmbedder(emb_cfg)
        embedding_model = vindex.metadata.embedding_model

        if "vector_rag" in methods:
            from missionrag.retrieval.vector_retriever import VectorRetriever

            retrievers["vector_rag"] = VectorRetriever(vindex, embedder, top_k=top_k)
        if "iterative_vector_rag" in methods:
            from missionrag.retrieval.iterative_vector_retriever import (
                IterativeConfig,
                IterativeVectorRetriever,
            )

            retrievers["iterative_vector_rag"] = IterativeVectorRetriever(
                vindex, embedder, scenario, IterativeConfig(),
            )

    # Supplementary matched dense control (post hoc): host-seeded query over a
    # DEPENDS_ON-only corpus, built in memory from the same documents.
    if "host_seeded_vector_rag" in methods:
        from missionrag.retrieval.host_seeded_vector_retriever import (
            HostSeededVectorRetriever,
            build_dependency_index,
        )
        from missionrag.vector.embedding import EmbeddingConfig, SentenceTransformerEmbedder
        from missionrag.vector.index import VectorIndex

        vindex = VectorIndex.load(index_dir)
        emb_cfg = EmbeddingConfig(
            model=vindex.metadata.embedding_model, normalize=vindex.metadata.normalize
        )
        vindex.verify_matches(dataset_id=scenario.dataset_id, embedding_config=emb_cfg)
        embedder = SentenceTransformerEmbedder(emb_cfg)
        embedding_model = vindex.metadata.embedding_model
        dep_index = build_dependency_index(vindex.documents, scenario.dataset_id, embedder)
        retrievers["host_seeded_vector_rag"] = HostSeededVectorRetriever(
            dep_index, embedder, top_k=top_k)
    return retrievers, embedding_model


def main() -> int:
    args = _parse_args()
    configure_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    try:
        dataset_dir = find_dataset_dir(args.dataset)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    scenario = load_scenario(dataset_dir)
    questions = load_questions(dataset_dir)

    # LLM client + hard fail if unavailable (no silent substitution).
    gen = GenerationConfig(
        seed=args.seed, num_predict=args.num_predict, num_ctx=args.num_ctx
    )
    llm_cfg = LLMConfig(model=args.model, base_url=args.base_url, generation=gen)
    client = OllamaClient(model=args.model, base_url=args.base_url)
    if not client.health():
        print(
            f"ERROR: Ollama model {args.model!r} is not available at {args.base_url}. "
            f"Start Ollama and run: ollama pull {args.model}",
            file=sys.stderr,
        )
        return 1

    index_dir = args.index or (_REPO_ROOT / "data" / "indexes" / scenario.dataset_id)
    try:
        retrievers, embedding_model = _build_retrievers(
            args.methods, scenario, index_dir, args.top_k, args.max_depth
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR building retrievers: {exc}", file=sys.stderr)
        return 1

    experiment_id = args.experiment_id or f"dev-{scenario.dataset_id}"
    out_dir = args.output or (_REPO_ROOT / "results" / "raw" / experiment_id)

    config = ExperimentConfig(
        experiment_id=experiment_id,
        dataset_dir=dataset_dir,
        output_dir=out_dir,
        methods=list(args.methods),
        llm=llm_cfg,
        prompt_version="v001",
        vector_top_k=args.top_k,
        graph_max_depth=args.max_depth,
        embedding_model=embedding_model,
        max_questions_per_depth=args.max_per_depth,
        git_commit=_git_commit(),
    )
    runner = ExperimentRunner(config, scenario, questions, retrievers, client)
    n_written = runner.run()

    print()
    print("=" * 60)
    print("  Experiment run complete")
    print("=" * 60)
    print(f"  Experiment : {experiment_id}")
    print(f"  Methods    : {', '.join(args.methods)}")
    print(f"  New runs   : {n_written}")
    print(f"  Output     : {out_dir / 'runs.jsonl'}")
    print(f"  Manifest   : {out_dir / 'manifest.json'}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
