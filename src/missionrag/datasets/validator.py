"""Dataset validation logic (spec §77).

Checks performed
----------------
* Every edge references existing node IDs.
* Every question has at least one valid answer target.
* Ground-truth paths exist in the graph edge set.
* Declared depth equals actual path length.
* Mission target IDs match path endpoints.
* Node IDs are unique.
* No accidental answer leakage in question text.
* ground_truth_edges length equals question depth.
* Each ground_truth_edge references edges present in the scenario.

A :class:`ValidationError` is raised if any check fails.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from missionrag.common.logging_setup import get_logger
from missionrag.domain.models import NodeType, Question, QuestionFamily, Scenario

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class ValidationResult:
    """Outcome of a validation run."""

    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.ok = False

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def raise_if_invalid(self) -> None:
        if not self.ok:
            summary = "\n".join(f"  - {e}" for e in self.errors)
            raise DatasetValidationError(
                f"Dataset validation failed with {len(self.errors)} error(s):\n{summary}"
            )


class DatasetValidationError(Exception):
    """Raised when dataset validation fails."""


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------


class DatasetValidator:
    """Validate a generated dataset before it is written to disk.

    Parameters
    ----------
    scenario:
        The generated scenario graph.
    questions:
        The generated list of questions.
    """

    def __init__(self, scenario: Scenario, questions: list[Question]) -> None:
        self._scenario = scenario
        self._questions = questions

    def validate(self, *, strict: bool = True) -> ValidationResult:
        """Run all checks.

        Parameters
        ----------
        strict:
            If True, call :meth:`ValidationResult.raise_if_invalid` at the end,
            raising :class:`DatasetValidationError` on any error.

        Returns
        -------
        ValidationResult
            The populated result object.
        """
        result = ValidationResult()
        self._check_unique_node_ids(result)
        self._check_edge_references(result)
        self._check_questions(result)
        if strict:
            result.raise_if_invalid()
        return result

    # ------------------------------------------------------------------
    # Graph-level checks
    # ------------------------------------------------------------------

    def _check_unique_node_ids(self, r: ValidationResult) -> None:
        seen: set[str] = set()
        for node in self._scenario.nodes:
            if node.id in seen:
                r.add_error(f"Duplicate node id: {node.id!r}")
            seen.add(node.id)

    def _check_edge_references(self, r: ValidationResult) -> None:
        node_ids = {n.id for n in self._scenario.nodes}
        for edge in self._scenario.edges:
            if edge.source_id not in node_ids:
                r.add_error(
                    f"Edge {edge.id!r} references unknown source node {edge.source_id!r}"
                )
            if edge.target_id not in node_ids:
                r.add_error(
                    f"Edge {edge.id!r} references unknown target node {edge.target_id!r}"
                )

    # ------------------------------------------------------------------
    # Question-level checks
    # ------------------------------------------------------------------

    def _check_questions(self, r: ValidationResult) -> None:
        if not self._questions:
            r.add_error("No questions were generated.")
            return

        node_ids = {n.id for n in self._scenario.nodes}
        edge_set = {(e.source_id, e.target_id) for e in self._scenario.edges}
        q_ids: set[str] = set()

        for q in self._questions:
            # Unique IDs
            if q.id in q_ids:
                r.add_error(f"Duplicate question id: {q.id!r}")
            q_ids.add(q.id)

            # Source node exists
            if q.source_node_id not in node_ids:
                r.add_error(
                    f"Question {q.id!r}: source_node_id {q.source_node_id!r} "
                    "not in scenario nodes"
                )

            # At least one target exists
            for tgt in q.ground_truth.target_nodes:
                if tgt not in node_ids:
                    r.add_error(
                        f"Question {q.id!r}: ground truth target {tgt!r} "
                        "not in scenario nodes"
                    )

            # Depth consistency
            gt_depth = q.ground_truth.depth
            if gt_depth != q.depth:
                r.add_error(
                    f"Question {q.id!r}: declared depth {q.depth} != "
                    f"ground-truth path depth {gt_depth}"
                )

            # Path exists in graph
            for path in q.ground_truth.paths:
                self._check_path_in_graph(q.id, path.nodes, edge_set, r)

            # Mission target matches path endpoint
            primary = q.ground_truth.primary_path
            declared_targets = set(q.ground_truth.target_nodes)
            if primary.target not in declared_targets:
                r.add_error(
                    f"Question {q.id!r}: primary path endpoint {primary.target!r} "
                    f"not in target_nodes {declared_targets}"
                )

            # ground_truth_edges length == depth
            if len(q.ground_truth_edges) != q.depth:
                r.add_error(
                    f"Question {q.id!r}: ground_truth_edges length "
                    f"{len(q.ground_truth_edges)} != depth {q.depth}"
                )

            # Each ground_truth_edge references a real graph edge
            for gte in q.ground_truth_edges:
                pair = (gte.source, gte.target)
                if pair not in edge_set:
                    r.add_error(
                        f"Question {q.id!r}: ground_truth_edge "
                        f"({gte.source!r} → {gte.target!r}) "
                        "not found in scenario edges"
                    )

            # Leakage check: answer ids must not appear literally in question text
            self._check_no_leakage(q, r)

            # Primary-family (mission_impact) invariants
            if q.family is QuestionFamily.MISSION_IMPACT:
                self._check_mission_impact(q, r)

    def _check_mission_impact(self, q: Question, r: ValidationResult) -> None:
        """Enforce the fixed-endpoint primary benchmark invariants (Milestone 4).

        * source node type == Host
        * target type == Mission and all ground-truth targets are Mission nodes
        * exactly one Mission target (single-target primary benchmark)
        * len(ground_truth_edges) == depth and len(ground_truth_nodes) == depth+1
        """
        node_index = {n.id: n for n in self._scenario.nodes}

        if q.source_type is not NodeType.HOST:
            r.add_error(f"mission_impact {q.id!r}: source_type {q.source_type} != Host")
        src = node_index.get(q.source_node_id)
        if src is not None and src.node_type is not NodeType.HOST:
            r.add_error(
                f"mission_impact {q.id!r}: source node {q.source_node_id!r} "
                f"is {src.node_type.value}, expected Host"
            )

        if q.target_type is not NodeType.MISSION:
            r.add_error(
                f"mission_impact {q.id!r}: target_type {q.target_type} != Mission"
            )

        targets = q.ground_truth.target_nodes
        if len(targets) != 1:
            r.add_error(
                f"mission_impact {q.id!r}: expected exactly 1 Mission target, "
                f"got {len(targets)} (primary benchmark is single-target)"
            )
        for tgt in targets:
            tnode = node_index.get(tgt)
            if tnode is not None and tnode.node_type is not NodeType.MISSION:
                r.add_error(
                    f"mission_impact {q.id!r}: target {tgt!r} is "
                    f"{tnode.node_type.value}, expected Mission"
                )

        primary = q.ground_truth.primary_path
        if len(primary.nodes) != q.depth + 1:
            r.add_error(
                f"mission_impact {q.id!r}: nodes ({len(primary.nodes)}) != depth+1 "
                f"({q.depth + 1})"
            )

    def _check_path_in_graph(
        self,
        q_id: str,
        node_ids: list[str],
        edge_set: set[tuple[str, str]],
        r: ValidationResult,
    ) -> None:
        """Verify each consecutive pair in the path is connected by a graph edge."""
        for a, b in zip(node_ids[:-1], node_ids[1:]):
            # Accept either direction (chain is host→app but edge is app→host)
            if (a, b) not in edge_set and (b, a) not in edge_set:
                r.add_error(
                    f"Question {q_id!r}: path contains disconnected pair "
                    f"({a!r}, {b!r}) — no edge in either direction"
                )

    def _check_no_leakage(self, q: Question, r: ValidationResult) -> None:
        """Warn if any ground-truth target id appears literally in the question text."""
        text_lower = q.text.lower()
        for tgt in q.ground_truth.target_nodes:
            if tgt.lower() in text_lower:
                r.add_warning(
                    f"Question {q.id!r}: target id {tgt!r} appears in question text "
                    "(potential answer leakage — review question template)"
                )
