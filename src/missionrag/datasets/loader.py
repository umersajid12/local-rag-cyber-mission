"""Load a previously generated dataset from disk into domain objects.

This reads the *artifacts* produced by the exporter (``graph.json`` and
``questions.jsonl``) rather than regenerating the scenario. That guarantees the
graph loaded into Neo4j and the questions used for evaluation come from the same
on-disk dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

from missionrag.domain.models import (
    DependencyPath,
    Edge,
    GroundTruth,
    GroundTruthEdge,
    Node,
    NodeType,
    Question,
    QuestionFamily,
    RelationshipType,
    Scenario,
)


def load_scenario(dataset_dir: Path) -> Scenario:
    """Load ``graph.json`` from *dataset_dir* into a :class:`Scenario`."""
    data = json.loads((dataset_dir / "graph.json").read_text(encoding="utf-8"))
    nodes = [
        Node(
            id=n["id"],
            node_type=NodeType(n["node_type"]),
            name=n["name"],
            scenario_id=n["scenario_id"],
            attributes=n.get("attributes", {}),
        )
        for n in data["nodes"]
    ]
    edges = [
        Edge(
            id=e["id"],
            source_id=e["source_id"],
            target_id=e["target_id"],
            relationship_type=RelationshipType(e["relationship_type"]),
            scenario_id=e["scenario_id"],
            attributes=e.get("attributes", {}),
        )
        for e in data["edges"]
    ]
    return Scenario(
        id=data["scenario_id"],
        dataset_id=data["dataset_id"],
        nodes=nodes,
        edges=edges,
        seed=data.get("seed", 0),
    )


def load_questions(dataset_dir: Path) -> list[Question]:
    """Load ``questions.jsonl`` from *dataset_dir* into :class:`Question` objects."""
    questions: list[Question] = []
    path = dataset_dir / "questions.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)

        gt_edges = [
            GroundTruthEdge(
                edge_id=e["edge_id"],
                source=e["source"],
                relationship=e["relationship"],
                target=e["target"],
            )
            for e in rec["ground_truth_edges"]
        ]
        # Reconstruct the primary dependency path from stored nodes + edges.
        nodes = rec["ground_truth_nodes"]
        path_edges = [(e.source, e.relationship, e.target) for e in gt_edges]
        dep_path = DependencyPath(nodes=nodes, edges=path_edges)
        ground_truth = GroundTruth(
            target_nodes=rec["ground_truth_targets"],
            paths=[dep_path],
        )

        questions.append(
            Question(
                id=rec["question_id"],
                scenario_id=rec["scenario_id"],
                dataset_id=rec["dataset_id"],
                text=rec["question"],
                family=QuestionFamily(rec["family"]),
                source_node_id=rec["source_node"],
                source_type=NodeType(rec.get("source_type", "Host")),
                target_type=NodeType(rec["target_type"]),
                ground_truth=ground_truth,
                ground_truth_edges=gt_edges,
                depth=rec["depth"],
                paraphrase_id=rec.get("paraphrase_id"),
                base_question_id=rec.get("base_question_id"),
            )
        )
    return questions


def find_dataset_dir(dataset_arg: Path) -> Path:
    """Resolve a dataset directory from a CLI argument.

    Accepts either a direct dataset directory (containing ``graph.json``) or a
    parent directory containing exactly one dataset subdirectory.
    """
    dataset_arg = Path(dataset_arg)
    if (dataset_arg / "graph.json").exists():
        return dataset_arg
    # Look for a single child dataset directory
    candidates = [
        d for d in dataset_arg.iterdir() if d.is_dir() and (d / "graph.json").exists()
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f"No dataset (graph.json) found under {dataset_arg}"
        )
    raise ValueError(
        f"Multiple datasets found under {dataset_arg}; specify one explicitly: "
        + ", ".join(str(c.name) for c in candidates)
    )
