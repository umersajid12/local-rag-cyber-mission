"""Resumable experiment runner (Milestone 5).

Pipeline per (question, method):
  retrieve evidence → build frozen prompt → call LLM → validate JSON →
  append a complete run record immediately.

Runs are keyed so an identical, already-completed run is skipped on resume, and
any change to the model digest, prompt version, or config hashes invalidates the
cache. Raw records are append-only JSONL; the runner never overwrites them.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from missionrag.common.logging_setup import get_logger
from missionrag.domain.models import Question, QuestionFamily, Scenario
from missionrag.evaluation.retrieval_eval import evaluate_question
from missionrag.llm.answer import MissionImpactAnswer
from missionrag.llm.base import LLMClient
from missionrag.llm.config import LLMConfig
from missionrag.llm.prompt import PromptBuilder
from missionrag.retrieval.base import Retriever

log = get_logger(__name__)

_RUNS_FILE = "runs.jsonl"
_MANIFEST_FILE = "manifest.json"


def run_key(
    *,
    experiment_id: str,
    dataset_id: str,
    question_id: str,
    method: str,
    model_digest: str | None,
    prompt_version: str,
    generation_config_hash: str,
    retrieval_config_hash: str,
) -> str:
    """Stable identifier for one run; changes when any input changes."""
    payload = "|".join(
        [
            experiment_id,
            dataset_id,
            question_id,
            method,
            model_digest or "no-digest",
            prompt_version,
            generation_config_hash,
            retrieval_config_hash,
        ]
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def parse_answer(text: str) -> tuple[MissionImpactAnswer | None, bool]:
    """Validate raw model text into a MissionImpactAnswer. No repair."""
    try:
        return MissionImpactAnswer.model_validate_json(text), True
    except Exception:  # noqa: BLE001
        # A second attempt: some models wrap JSON in prose; try to locate a JSON object.
        try:
            start = text.index("{")
            end = text.rindex("}") + 1
            return MissionImpactAnswer.model_validate_json(text[start:end]), True
        except Exception:  # noqa: BLE001
            return None, False


def _hardware_summary() -> dict:
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
    }


@dataclass
class ExperimentConfig:
    experiment_id: str
    dataset_dir: Path
    output_dir: Path
    methods: list[str]
    llm: LLMConfig
    prompt_version: str = "v001"
    vector_top_k: int = 12
    graph_max_depth: int = 12
    embedding_model: str | None = None
    max_questions_per_depth: int | None = None  # None = all
    git_commit: str | None = None


class ExperimentRunner:
    """Executes and persists an experiment; resumable."""

    def __init__(
        self,
        config: ExperimentConfig,
        scenario: Scenario,
        questions: list[Question],
        retrievers: dict[str, Retriever],
        llm: LLMClient,
    ) -> None:
        self.config = config
        self.scenario = scenario
        # Primary family only.
        self.questions = [
            q for q in questions if q.family is QuestionFamily.MISSION_IMPACT
        ]
        self.retrievers = retrievers
        self.llm = llm
        self._prompt = PromptBuilder(config.prompt_version)

    # ------------------------------------------------------------------
    def _retrieval_config_hash(self, method: str) -> str:
        payload = json.dumps(
            {
                "method": method,
                "vector_top_k": self.config.vector_top_k,
                "graph_max_depth": self.config.graph_max_depth,
                "embedding_model": self.config.embedding_model,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def _select_questions(self) -> list[Question]:
        cap = self.config.max_questions_per_depth
        if cap is None:
            return self.questions
        by_depth: dict[int, list[Question]] = {}
        for q in self.questions:
            by_depth.setdefault(q.depth, []).append(q)
        selected: list[Question] = []
        for depth in sorted(by_depth):
            selected.extend(by_depth[depth][:cap])
        return selected

    def _load_completed_keys(self, runs_path: Path) -> set[str]:
        if not runs_path.exists():
            return set()
        done: set[str] = set()
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("parse_success") is not None and rec.get("run_key"):
                done.add(rec["run_key"])
        return done

    def write_manifest(self) -> None:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        digest = self.llm.model_digest()
        ollama_version = getattr(self.llm, "version", lambda: None)()
        manifest = {
            "experiment_id": self.config.experiment_id,
            "git_commit": self.config.git_commit,
            "dataset_id": self.scenario.dataset_id,
            "question_family": "mission_impact",
            "retrieval_methods": self.config.methods,
            "vector_top_k": self.config.vector_top_k,
            "graph_max_depth": self.config.graph_max_depth,
            "embedding_model": self.config.embedding_model,
            "llm_provider": self.config.llm.provider,
            "llm_model_tag": self.config.llm.model,
            "llm_model_digest": digest,
            "ollama_version": ollama_version,
            "prompt_version": self.config.prompt_version,
            "temperature": self.config.llm.generation.temperature,
            "seed": self.config.llm.generation.seed,
            "num_ctx": self.config.llm.generation.num_ctx,
            "num_predict": self.config.llm.generation.num_predict,
            "generation_config_hash": self.config.llm.generation.config_hash(),
            "started_at": datetime.now(tz=timezone.utc).isoformat(),
            "hardware": _hardware_summary(),
        }
        (self.config.output_dir / _MANIFEST_FILE).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    def run(self) -> int:
        """Execute all (question, method) runs; return the count newly written."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        runs_path = self.config.output_dir / _RUNS_FILE
        self.write_manifest()

        completed = self._load_completed_keys(runs_path)
        digest = self.llm.model_digest()
        gen = self.config.llm.generation
        questions = self._select_questions()

        written = 0
        with runs_path.open("a", encoding="utf-8") as fh:
            for q in questions:
                for method in self.config.methods:
                    retriever = self.retrievers.get(method)
                    if retriever is None:
                        log.warning("No retriever for method %s; skipping", method)
                        continue
                    key = run_key(
                        experiment_id=self.config.experiment_id,
                        dataset_id=self.scenario.dataset_id,
                        question_id=q.id,
                        method=method,
                        model_digest=digest,
                        prompt_version=self.config.prompt_version,
                        generation_config_hash=gen.config_hash(),
                        retrieval_config_hash=self._retrieval_config_hash(method),
                    )
                    if key in completed:
                        continue
                    record = self._execute_one(q, method, retriever, key, digest)
                    fh.write(json.dumps(record) + "\n")
                    fh.flush()
                    written += 1
        log.info("Experiment %s: wrote %d new runs", self.config.experiment_id, written)
        return written

    def _execute_one(self, q: Question, method: str, retriever, key: str, digest):
        retrieval = retriever.retrieve(q, self.scenario.id)
        rmetrics = evaluate_question(q, retrieval, dataset_id=self.scenario.dataset_id)
        prompt = self._prompt.build(evidence=retrieval.context, question=q.text)
        gen_result = self.llm.generate(
            prompt=prompt,
            response_schema=MissionImpactAnswer.json_schema(),
            generation_config=self.config.llm.generation,
        )
        answer, parse_success = parse_answer(gen_result.text)

        return {
            "run_key": key,
            "run_id": key,
            "experiment_id": self.config.experiment_id,
            "dataset_id": self.scenario.dataset_id,
            "scenario_id": q.scenario_id,
            "question_id": q.id,
            "question_family": q.family.value,
            "depth": q.depth,
            "method": method,
            "retrieval": {
                "edge_ids": retrieval.edge_ids,
                "node_ids": retrieval.node_ids,
                "context": retrieval.context,
                "precision": rmetrics.retrieval_precision,
                "recall": rmetrics.retrieval_recall,
                "f1": rmetrics.retrieval_f1,
                "target_retrieved": rmetrics.target_retrieved,
                "latency_ms": retrieval.latency_ms,
            },
            "prompt_version": self.config.prompt_version,
            "prompt": prompt,
            "evidence_char_count": len(retrieval.context),
            "evidence_fact_count": max(retrieval.context.count("\n") - 1, 0),
            "model": {
                "tag": gen_result.model_tag,
                "digest": gen_result.model_digest,
                "options": gen_result.options,
            },
            "response_raw": gen_result.text,
            "response_parsed": answer.model_dump() if answer is not None else None,
            "parse_success": parse_success,
            "generation_latency_ms": gen_result.generation_latency_ms,
            "prompt_eval_count": gen_result.prompt_eval_count,
            "eval_count": gen_result.eval_count,
            "ground_truth": {
                "targets": q.ground_truth.target_nodes,
                "nodes": q.ground_truth.primary_path.nodes,
                "edge_ids": [e.edge_id for e in q.ground_truth_edges],
            },
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }
