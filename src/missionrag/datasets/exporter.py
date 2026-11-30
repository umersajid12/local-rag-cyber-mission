"""Dataset exporter.

Writes the generated scenario and questions to the canonical output layout::

    data/generated/<dataset-id>/
        graph.json          – full scenario graph (nodes + edges)
        nodes.csv           – flat node table
        relationships.csv   – flat edge table
        documents.jsonl     – one text document per graph edge (for vector RAG)
        questions.jsonl     – one question record per line (Update-001 format)
        metadata.json       – dataset provenance

All files are written atomically (written to a tmp file then renamed) so a
partial write does not leave corrupt outputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from missionrag.common.logging_setup import get_logger
from missionrag.datasets.generator import GENERATOR_VERSION
from missionrag.domain.models import (
    DatasetMetadata,
    Question,
    Scenario,
)

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------


def export_dataset(
    *,
    scenario: Scenario,
    questions: list[Question],
    output_dir: Path,
    config_dict: dict[str, Any],
    dataset_name: str = "dataset",
    dataset_description: str = "",
) -> DatasetMetadata:
    """Write all dataset artefacts to *output_dir* and return metadata.

    Parameters
    ----------
    scenario:
        Generated scenario (nodes + edges).
    questions:
        Generated questions.
    output_dir:
        Target directory.  Created if it does not exist.
    config_dict:
        Raw configuration dict used to generate this dataset (for provenance).
    dataset_name:
        Human-readable dataset name.
    dataset_description:
        Human-readable description.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    _write_graph_json(scenario, output_dir / "graph.json")
    _write_nodes_csv(scenario, output_dir / "nodes.csv")
    _write_relationships_csv(scenario, output_dir / "relationships.csv")
    _write_documents_jsonl(scenario, output_dir / "documents.jsonl")
    _write_questions_jsonl(questions, output_dir / "questions.jsonl")

    metadata = _build_metadata(
        scenario=scenario,
        questions=questions,
        config_dict=config_dict,
        dataset_name=dataset_name,
        dataset_description=dataset_description,
    )
    _write_json(metadata.model_dump(), output_dir / "metadata.json")

    log.info(
        "Dataset %r written to %s  (%d nodes, %d edges, %d questions)",
        metadata.dataset_id,
        output_dir,
        metadata.total_nodes,
        metadata.total_edges,
        metadata.total_questions,
    )
    return metadata


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def _write_graph_json(scenario: Scenario, path: Path) -> None:
    data = {
        "scenario_id": scenario.id,
        "dataset_id": scenario.dataset_id,
        "seed": scenario.seed,
        "nodes": [
            {
                "id": n.id,
                "node_type": n.node_type.value,
                "name": n.name,
                "scenario_id": n.scenario_id,
                "attributes": n.attributes,
            }
            for n in scenario.nodes
        ],
        "edges": [
            {
                "id": e.id,
                "source_id": e.source_id,
                "target_id": e.target_id,
                "relationship_type": e.relationship_type.value,
                "scenario_id": e.scenario_id,
                "attributes": e.attributes,
            }
            for e in scenario.edges
        ],
    }
    _write_json(data, path)


def _write_nodes_csv(scenario: Scenario, path: Path) -> None:
    rows = [
        {
            "id": n.id,
            "node_type": n.node_type.value,
            "name": n.name,
            "scenario_id": n.scenario_id,
        }
        for n in scenario.nodes
    ]
    _write_csv(rows, ["id", "node_type", "name", "scenario_id"], path)


def _write_relationships_csv(scenario: Scenario, path: Path) -> None:
    rows = [
        {
            "id": e.id,
            "source_id": e.source_id,
            "target_id": e.target_id,
            "relationship_type": e.relationship_type.value,
            "scenario_id": e.scenario_id,
        }
        for e in scenario.edges
    ]
    _write_csv(
        rows, ["id", "source_id", "target_id", "relationship_type", "scenario_id"], path
    )


def _write_documents_jsonl(scenario: Scenario, path: Path) -> None:
    """One natural-language document per graph edge.

    Each document records the source edge ID so retrieval recall can be
    computed against ground-truth edges (spec §94, Update-001 §12).
    """
    node_ids = {n.id for n in scenario.nodes}
    records = []
    for idx, edge in enumerate(scenario.edges, start=1):
        if edge.source_id not in node_ids or edge.target_id not in node_ids:
            continue
        # Use canonical node IDs (not display names) so the vector corpus and
        # the question text share the same identifiers. The graph retriever
        # resolves nodes by ID; expressing facts by ID keeps both methods on an
        # equal footing (fairness requirement, Milestone 3). src/tgt are kept
        # available for potential name-based sensitivity analyses later.
        text = _edge_to_sentence(edge.relationship_type.value, edge.source_id, edge.target_id)
        records.append(
            {
                "document_id": f"doc-{idx:06d}",
                "text": text,
                "scenario_id": scenario.id,
                # Provenance: every fact traces back to exactly one graph edge
                # (Milestone 2, Stage A). The canonical field names below match
                # NEXT_AGENT_MILESTONE_002 §Stage-A; the *_id / *_type aliases
                # are retained for backward compatibility.
                "source_edge_id": edge.id,
                "source_node": edge.source_id,
                "relationship": edge.relationship_type.value,
                "target_node": edge.target_id,
                "source_node_id": edge.source_id,
                "target_node_id": edge.target_id,
                "relationship_type": edge.relationship_type.value,
                "source": "synthetic-generator",
            }
        )
    _write_jsonl(records, path)


def _edge_to_sentence(rel: str, src_name: str, tgt_name: str) -> str:
    """Convert a typed edge to a natural-language sentence.

    Spec §27: one relationship sentence per document chunk.
    """
    templates = {
        "DEPENDS_ON": f"{src_name} depends on {tgt_name}.",
        "RUNS_ON": f"{src_name} runs on {tgt_name}.",
        "AFFECTS": f"{src_name} affects {tgt_name}.",
        "SUPPORTS": f"{src_name} supports {tgt_name}.",
        "ENABLES": f"{src_name} enables {tgt_name}.",
        "PART_OF": f"{src_name} is part of {tgt_name}.",
        "REQUIRES": f"{src_name} requires {tgt_name}.",
        "IMPACTS": f"{src_name} impacts {tgt_name}.",
    }
    return templates.get(rel, f"{src_name} {rel.lower()} {tgt_name}.")


def _write_questions_jsonl(questions: list[Question], path: Path) -> None:
    """Write questions in the Update-001 canonical JSON format."""
    records = []
    for q in questions:
        primary = q.ground_truth.primary_path
        records.append(
            {
                "question_id": q.id,
                "scenario_id": q.scenario_id,
                "dataset_id": q.dataset_id,
                "question": q.text,
                "family": q.family.value,
                "question_family": q.family.value,
                "depth": q.depth,
                "source_node": q.source_node_id,
                "source_type": q.source_type.value,
                "target_type": q.target_type.value,
                "ground_truth_targets": q.ground_truth.target_nodes,
                "ground_truth_nodes": primary.nodes,
                "ground_truth_edges": [
                    {
                        "edge_id": gte.edge_id,
                        "source": gte.source,
                        "relationship": gte.relationship,
                        "target": gte.target,
                    }
                    for gte in q.ground_truth_edges
                ],
                "paraphrase_id": q.paraphrase_id,
                "base_question_id": q.base_question_id,
            }
        )
    _write_jsonl(records, path)


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def _build_metadata(
    *,
    scenario: Scenario,
    questions: list[Question],
    config_dict: dict[str, Any],
    dataset_name: str,
    dataset_description: str,
) -> DatasetMetadata:
    questions_by_depth: dict[int, int] = {}
    questions_by_family: dict[str, int] = {}
    for q in questions:
        questions_by_depth[q.depth] = questions_by_depth.get(q.depth, 0) + 1
        fam = q.family.value
        questions_by_family[fam] = questions_by_family.get(fam, 0) + 1

    config_hash = _dict_hash(config_dict)

    return DatasetMetadata(
        dataset_id=scenario.dataset_id,
        name=dataset_name,
        description=dataset_description,
        seed=scenario.seed,
        generator_version=GENERATOR_VERSION,
        config_hash=config_hash,
        created_at=datetime.now(tz=timezone.utc).isoformat(),
        total_nodes=len(scenario.nodes),
        total_edges=len(scenario.edges),
        total_scenarios=1,
        total_questions=len(questions),
        questions_by_depth=questions_by_depth,
        questions_by_family=questions_by_family,
        graph_config=config_dict.get("graph", {}),
        branching_config=config_dict.get("branching", {}),
        noise_config=config_dict.get("noise", {}),
        question_config=config_dict.get("questions", {}),
    )


# ---------------------------------------------------------------------------
# I/O primitives
# ---------------------------------------------------------------------------


def _write_json(data: Any, path: Path) -> None:
    """Write JSON atomically."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    tmp.replace(path)


def _write_jsonl(records: list[Any], path: Path) -> None:
    """Write newline-delimited JSON atomically."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _write_csv(rows: list[dict[str, Any]], fieldnames: list[str], path: Path) -> None:
    """Write CSV atomically."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _dict_hash(d: dict[str, Any]) -> str:
    """Return a short SHA-256 hex digest of the JSON-serialised dict."""
    raw = json.dumps(d, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()[:16]
