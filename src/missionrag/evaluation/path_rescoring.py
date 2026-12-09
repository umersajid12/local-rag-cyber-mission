"""Supplementary path scoring (post hoc, added after the final run).

The original scorer (``downstream_eval.py``) is kept unchanged so the reported
results stay reproducible. This module adds stricter path metrics that the
supervisor asked for. It scores saved answers only and never runs the model.

Direction convention
--------------------
An edge ``u -> v`` in the graph means "u depends on v" (for example
``application-005 DEPENDS_ON host-006``). The model writes its path in the
reasoning direction, from the affected host up to the mission. A predicted step
``(a, b)`` is therefore **direction-correct** only when the graph holds the edge
``b -> a``: b depends on a.

Definitions
-----------
steps
    Adjacent pairs of the predicted ``dependency_path``. A path with fewer than
    two nodes has no steps.
end-to-end path precision
    Unique ground-truth edges matched by direction-correct steps, divided by
    **all** predicted steps. Steps that are not real edges, reversed steps and
    repeated steps stay in the denominator.
end-to-end path recall
    Unique ground-truth edges matched, divided by the ground-truth edge count.
end-to-end path F1
    Harmonic mean of the two. An empty path, a one-node path or a parse failure
    scores 0.
exact ordered path
    The direction-correct edge sequence equals the ground-truth sequence, with
    no extra or missing steps.
direction-valid path
    At least one step, every step direction-correct, the first node is the
    queried host and the last node is a Mission. The mission need not be the
    correct one.
evidence-grounded path
    At least one step, and every step is a real edge (either orientation) whose
    identifier was in the evidence given to the model.
step classes
    Each step is exactly one of: ``direction_correct``, ``reversed`` (the edge
    exists only as ``a -> b``) or ``not_an_edge``. Separately, a real edge is
    ``ungrounded`` when it was not in the evidence.
unsupported identifiers
    Reported per occurrence (as in the original scorer) and per unique
    identifier.
answer outcome
    ``parse_failure``, ``abstained`` (no mission given), ``correct`` (the
    predicted mission set equals the true set) or ``incorrect``.
evidence status
    ``complete`` when every ground-truth edge is in the evidence, else
    ``incomplete``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

DEPENDENCY_RELATIONSHIPS = ("DEPENDS_ON", "RUNS_ON")


class DirectedGraphIndex:
    """Directed lookup of dependency edges plus node types."""

    def __init__(self, nodes: list[dict], edges: list[dict]) -> None:
        self.node_type = {n["id"]: n["node_type"] for n in nodes}
        self._edge = {}
        for e in edges:
            if e["relationship_type"] in DEPENDENCY_RELATIONSHIPS:
                self._edge[(e["source_id"], e["target_id"])] = e["id"]

    @classmethod
    def from_scenario(cls, scenario) -> DirectedGraphIndex:
        nodes = [{"id": n.id, "node_type": n.node_type.value} for n in scenario.nodes]
        edges = [{"id": e.id, "source_id": e.source_id, "target_id": e.target_id,
                  "relationship_type": e.relationship_type.value} for e in scenario.edges]
        return cls(nodes, edges)

    def edge(self, source: str, target: str) -> str | None:
        """Edge id of ``source -> target`` (source depends on target), if any."""
        return self._edge.get((source, target))

    def node_exists(self, node_id: str) -> bool:
        return node_id in self.node_type


@dataclass
class PathScores:
    question_id: str
    method: str
    depth: int
    answer_outcome: str
    evidence_status: str
    mission_correct: bool
    n_steps: int = 0
    e2e_path_precision: float = 0.0
    e2e_path_recall: float = 0.0
    e2e_path_f1: float = 0.0
    exact_ordered_path: bool = False
    direction_valid_path: bool = False
    evidence_grounded_path: bool = False
    steps_direction_correct: int = 0
    steps_reversed: int = 0
    steps_not_an_edge: int = 0
    steps_ungrounded: int = 0
    repeated_nodes: bool = False
    starts_at_host: bool = False
    ends_at_mission_node: bool = False
    unsupported_id_occurrences: int = 0
    predicted_id_occurrences: int = 0
    unsupported_unique_ids: int = 0
    predicted_unique_ids: int = 0
    path_outcome: str = ""
    direction_correct_edge_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _answer_outcome(parse_success: bool, missions: set[str], targets: set[str]) -> str:
    if not parse_success:
        return "parse_failure"
    if not missions:
        return "abstained"
    return "correct" if missions == targets else "incorrect"


def score_answer(
    *,
    question_id: str,
    method: str,
    depth: int,
    source_node: str,
    targets: list[str],
    gt_edge_ids: list[str],
    evidence_edge_ids: list[str],
    parse_success: bool,
    affected_missions: list[str] | None,
    dependency_path: list[str] | None,
    index: DirectedGraphIndex,
) -> PathScores:
    """Score one saved answer with the supplementary definitions."""
    targets_set = set(targets)
    missions = set(affected_missions or []) if parse_success else set()
    path = list(dependency_path or []) if parse_success else []
    evidence = set(evidence_edge_ids)
    outcome = _answer_outcome(parse_success, missions, targets_set)

    s = PathScores(
        question_id=question_id,
        method=method,
        depth=depth,
        answer_outcome=outcome,
        evidence_status="complete" if set(gt_edge_ids) <= evidence else "incomplete",
        mission_correct=outcome == "correct",
    )
    if not parse_success:
        s.path_outcome = "parse_failure"
        return s

    predicted_ids = path + list(affected_missions or [])
    s.predicted_id_occurrences = len(predicted_ids)
    s.unsupported_id_occurrences = sum(1 for x in predicted_ids if not index.node_exists(x))
    s.predicted_unique_ids = len(set(predicted_ids))
    s.unsupported_unique_ids = sum(1 for x in set(predicted_ids) if not index.node_exists(x))

    steps = list(zip(path[:-1], path[1:]))
    s.n_steps = len(steps)
    s.repeated_nodes = len(path) != len(set(path))
    s.starts_at_host = bool(path) and path[0] == source_node
    s.ends_at_mission_node = bool(path) and index.node_type.get(path[-1]) == "Mission"
    if not steps:
        s.path_outcome = "empty" if not path else "single_node"
        return s

    directed: list[str | None] = []
    all_grounded = True
    for a, b in steps:
        forward = index.edge(b, a)          # b depends on a: correct direction
        backward = index.edge(a, b)         # a depends on b: reversed
        if forward:
            s.steps_direction_correct += 1
        elif backward:
            s.steps_reversed += 1
        else:
            s.steps_not_an_edge += 1
        real = forward or backward
        if real and real not in evidence:
            s.steps_ungrounded += 1
        if not real or real not in evidence:
            all_grounded = False
        directed.append(forward)

    s.direction_correct_edge_ids = [e for e in directed if e]
    matched = set(s.direction_correct_edge_ids) & set(gt_edge_ids)
    s.e2e_path_precision = len(matched) / s.n_steps
    s.e2e_path_recall = len(matched) / len(gt_edge_ids) if gt_edge_ids else 0.0
    p, r = s.e2e_path_precision, s.e2e_path_recall
    s.e2e_path_f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    s.exact_ordered_path = directed == list(gt_edge_ids)
    s.direction_valid_path = (s.steps_direction_correct == s.n_steps
                              and s.starts_at_host and s.ends_at_mission_node)
    s.evidence_grounded_path = all_grounded

    if s.exact_ordered_path:
        s.path_outcome = "exact"
    elif s.steps_not_an_edge:
        s.path_outcome = "contains_non_edge"
    elif s.steps_reversed:
        s.path_outcome = "contains_reversed_step"
    elif not s.starts_at_host or not s.ends_at_mission_node:
        s.path_outcome = "wrong_endpoint"
    else:
        s.path_outcome = "valid_but_not_exact"
    return s


def score_saved_run(record: dict, source_node: str, index: DirectedGraphIndex) -> PathScores:
    """Score one record from ``runs.jsonl``."""
    parsed = record.get("response_parsed") or {}
    gt = record["ground_truth"]
    return score_answer(
        question_id=record["question_id"],
        method=record["method"],
        depth=record["depth"],
        source_node=source_node,
        targets=gt["targets"],
        gt_edge_ids=gt["edge_ids"],
        evidence_edge_ids=record.get("retrieval", {}).get("edge_ids", []),
        parse_success=bool(record.get("parse_success")),
        affected_missions=parsed.get("affected_missions"),
        dependency_path=parsed.get("dependency_path"),
        index=index,
    )


def graph_only_answer(source_node: str, index_edges: list[tuple[str, str, str]],
                      node_type: dict[str, str], max_depth: int = 12) -> tuple[list[str], list[str]]:
    """Deterministic answer from graph evidence alone, without a language model.

    ``index_edges`` are the (edge_id, source, target) dependency edges in the
    evidence. Walk upwards from the host (to the nodes that depend on the current
    node) and return every Mission reached and, when exactly one path reaches a
    Mission, that path in host-to-mission order. With several paths the path is
    left empty, because one ordered path cannot represent them.
    """
    depends_on_me: dict[str, list[str]] = {}
    for _eid, src, tgt in index_edges:
        depends_on_me.setdefault(tgt, []).append(src)
    found: list[list[str]] = []

    def walk(node: str, path: list[str]) -> None:
        if node_type.get(node) == "Mission" and len(path) > 1:
            found.append(path)
        if len(path) - 1 >= max_depth:
            return
        for up in sorted(depends_on_me.get(node, [])):
            if up not in path:
                walk(up, path + [up])

    walk(source_node, [source_node])
    missions = sorted({p[-1] for p in found})
    return missions, (found[0] if len(found) == 1 else [])
