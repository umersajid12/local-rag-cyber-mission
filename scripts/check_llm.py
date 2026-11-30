#!/usr/bin/env python3
"""CLI: quick Ollama / local-LLM health & structured-output benchmark (Milestone 5).

Reports: Ollama reachable, configured model installed, model digest, a simple
structured-output test, and approximate generation latency.

Usage
-----
    python scripts/check_llm.py --model qwen3:4b-instruct
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import argparse

from missionrag.experiments.runner import parse_answer
from missionrag.llm.answer import MissionImpactAnswer
from missionrag.llm.config import GenerationConfig, LLMConfig
from missionrag.llm.ollama_client import OllamaClient


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="qwen3:4b-instruct")
    p.add_argument("--base-url", default="http://localhost:11434")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    client = OllamaClient(model=args.model, base_url=args.base_url)

    version = client.version()
    print(f"Ollama version        : {version or 'UNREACHABLE'}")
    if version is None:
        print("ERROR: Ollama is not reachable.", file=sys.stderr)
        return 1

    installed = client.health()
    print(f"Model installed       : {installed}  ({args.model})")
    if not installed:
        print(
            f"ERROR: model {args.model!r} is not installed. "
            f"Run: ollama pull {args.model}",
            file=sys.stderr,
        )
        return 1

    print(f"Model digest          : {client.model_digest()}")

    # Structured-output smoke test.
    gen = GenerationConfig()
    prompt = (
        "RETRIEVED DEPENDENCY FACTS\n\n"
        "1. application-002 DEPENDS_ON host-001\n"
        "2. mission-003 DEPENDS_ON application-002\n\n"
        "QUESTION:\nHost host-001 has suffered an availability incident. "
        "Which mission could ultimately be affected?"
    )
    result = client.generate(
        prompt=prompt,
        response_schema=MissionImpactAnswer.json_schema(),
        generation_config=gen,
    )
    answer, ok = parse_answer(result.text)
    print(f"Structured output OK  : {ok}")
    print(f"Generation latency    : {result.generation_latency_ms:.0f} ms")
    print(f"Prompt tokens         : {result.prompt_eval_count}")
    print(f"Output tokens         : {result.eval_count}")
    if ok and answer is not None:
        print(f"Sample answer         : missions={answer.affected_missions} "
              f"path_len={len(answer.dependency_path)}")
    else:
        print(f"Raw response (first 300 chars): {result.text[:300]}")
    _ = LLMConfig  # referenced for import completeness
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
