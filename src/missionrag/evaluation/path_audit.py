"""Deterministic classification of predicted-path errors (Milestone 6, Stage A).

Given a predicted reasoning-direction path and the ground-truth path, assign one
category explaining why the path is imperfect. Used by the audit script to tell
a genuine model omission/reorder from an evaluator normalization artefact.
"""

from __future__ import annotations

from missionrag.evaluation.downstream_eval import GraphIndex

PATH_COMPLETE = "PATH_COMPLETE"
PATH_NODE_OMISSION = "PATH_NODE_OMISSION"
PATH_NODE_REORDER = "PATH_NODE_REORDER"
PATH_EXTRA_NODE = "PATH_EXTRA_NODE"
PATH_DUPLICATE_NODE = "PATH_DUPLICATE_NODE"
PATH_UNSUPPORTED_EDGE = "PATH_UNSUPPORTED_EDGE"
PATH_DIRECTION_NORMALIZATION_ERROR = "PATH_DIRECTION_NORMALIZATION_ERROR"
PATH_OTHER = "PATH_OTHER"


def classify_path_error(
    *,
    predicted_path: list[str],
    gt_nodes: list[str],
    gt_edge_ids: list[str],
    pred_edge_ids: list[str],
    unsupported_steps: int,
    index: GraphIndex,
) -> str:
    """Return a single deterministic path-error category.

    Order of checks is deliberate: exact match first, then the most specific
    structural explanations, then unsupported edges, then fallbacks.
    """
    gt_set = set(gt_nodes)
    pred_set = set(predicted_path)

    # Perfect edge reconstruction in order.
    if pred_edge_ids == gt_edge_ids and unsupported_steps == 0:
        return PATH_COMPLETE

    # Duplicate node in prediction.
    if len(predicted_path) != len(pred_set):
        return PATH_DUPLICATE_NODE

    # Unsupported adjacency (a step with no graph edge in either orientation).
    if unsupported_steps > 0:
        # If every predicted node is a real GT node and all are present, but a
        # step is unsupported, it is most likely a reordering that broke adjacency.
        if pred_set == gt_set:
            return PATH_NODE_REORDER
        return PATH_UNSUPPORTED_EDGE

    # All steps supported but not an exact ordered edge match.
    if pred_set == gt_set:
        # Same node set, all steps valid, but edge id sequence differs → reorder.
        return PATH_NODE_REORDER
    if pred_set < gt_set:
        return PATH_NODE_OMISSION
    if pred_set > gt_set:
        return PATH_EXTRA_NODE

    # Mixed (some missing, some extra) — try to detect a pure direction/normalization
    # artefact: predicted edges cover exactly the GT edge set (order aside).
    if set(pred_edge_ids) == set(gt_edge_ids):
        return PATH_DIRECTION_NORMALIZATION_ERROR

    return PATH_OTHER
