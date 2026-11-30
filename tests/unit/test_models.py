"""Tests: domain model validation and DependencyPath / GroundTruth contracts."""

from __future__ import annotations

import pytest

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

# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_node_str_is_id():
    n = Node(id="host-001", node_type=NodeType.HOST, name="Test", scenario_id="s")
    assert str(n) == "host-001"


# ---------------------------------------------------------------------------
# Edge
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_edge_as_tuple():
    e = Edge(
        id="e-001",
        source_id="app-001",
        target_id="host-001",
        relationship_type=RelationshipType.DEPENDS_ON,
        scenario_id="s",
    )
    assert e.as_tuple() == ("app-001", "DEPENDS_ON", "host-001")


# ---------------------------------------------------------------------------
# DependencyPath
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_dependency_path_depth():
    path = DependencyPath(
        nodes=["h", "a", "s", "c", "m"],
        edges=[("h", "D", "a"), ("a", "D", "s"), ("s", "D", "c"), ("c", "D", "m")],
    )
    assert path.depth == 4
    assert path.source == "h"
    assert path.target == "m"


@pytest.mark.unit
def test_dependency_path_rejects_too_few_nodes():
    with pytest.raises(Exception):
        DependencyPath(nodes=["only-one"], edges=[])


@pytest.mark.unit
def test_dependency_path_rejects_edge_count_mismatch():
    with pytest.raises(Exception):
        DependencyPath(
            nodes=["a", "b", "c"],
            edges=[("a", "D", "b")],  # 2 nodes needs 1 edge but 3 nodes needs 2
        )


# ---------------------------------------------------------------------------
# GroundTruth
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_ground_truth_primary_path_is_shortest():
    short = DependencyPath(
        nodes=["h", "a"],
        edges=[("h", "D", "a")],
    )
    long_ = DependencyPath(
        nodes=["h", "a", "s", "c", "m"],
        edges=[("h","D","a"),("a","D","s"),("s","D","c"),("c","D","m")],
    )
    gt = GroundTruth(target_nodes=["a", "m"], paths=[long_, short])
    assert gt.primary_path.depth == 1


# ---------------------------------------------------------------------------
# Question
# ---------------------------------------------------------------------------

def _make_question(depth: int, n_gt_edges: int) -> Question:
    nodes = [f"n{i}" for i in range(depth + 1)]
    edges_path = [(nodes[i], "DEPENDS_ON", nodes[i + 1]) for i in range(depth)]
    path = DependencyPath(nodes=nodes, edges=edges_path)
    gt = GroundTruth(target_nodes=[nodes[-1]], paths=[path])
    gt_edges = [
        GroundTruthEdge(
            edge_id=f"edge-{i:03d}",
            source=nodes[i + 1],
            relationship="DEPENDS_ON",
            target=nodes[i],
        )
        for i in range(n_gt_edges)
    ]
    return Question(
        id="q-001",
        scenario_id="s",
        dataset_id="d",
        text=f"Test question depth {depth}.",
        family=QuestionFamily.ENDPOINT_IDENTIFICATION,
        source_node_id=nodes[0],
        target_type=NodeType.MISSION,
        ground_truth=gt,
        ground_truth_edges=gt_edges,
        depth=depth,
    )


@pytest.mark.unit
def test_question_valid_depth_1():
    q = _make_question(depth=1, n_gt_edges=1)
    assert q.depth == 1


@pytest.mark.unit
def test_question_valid_depth_4():
    q = _make_question(depth=4, n_gt_edges=4)
    assert q.depth == 4


@pytest.mark.unit
def test_question_rejects_depth_mismatch():
    """Question must reject when declared depth != ground-truth path depth."""
    nodes = ["h", "a"]
    path = DependencyPath(nodes=nodes, edges=[("h", "D", "a")])
    gt = GroundTruth(target_nodes=["a"], paths=[path])
    gte = GroundTruthEdge(edge_id="edge-001", source="a", relationship="DEPENDS_ON", target="h")

    with pytest.raises(Exception):
        Question(
            id="q-bad",
            scenario_id="s",
            dataset_id="d",
            text="Bad depth question.",
            family=QuestionFamily.ENDPOINT_IDENTIFICATION,
            source_node_id="h",
            target_type=NodeType.APPLICATION,
            ground_truth=gt,
            ground_truth_edges=[gte],
            depth=3,  # wrong: path depth is 1
        )


@pytest.mark.unit
def test_question_rejects_gt_edges_count_mismatch():
    """Question must reject when ground_truth_edges count != depth."""
    nodes = ["h", "a"]
    path = DependencyPath(nodes=nodes, edges=[("h", "D", "a")])
    gt = GroundTruth(target_nodes=["a"], paths=[path])

    with pytest.raises(Exception):
        Question(
            id="q-bad2",
            scenario_id="s",
            dataset_id="d",
            text="Bad edges question.",
            family=QuestionFamily.ENDPOINT_IDENTIFICATION,
            source_node_id="h",
            target_type=NodeType.APPLICATION,
            ground_truth=gt,
            ground_truth_edges=[],  # wrong: depth=1 needs 1 edge
            depth=1,
        )


# ---------------------------------------------------------------------------
# Scenario helpers
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_scenario_node_index():
    n1 = Node(id="n1", node_type=NodeType.HOST, name="H1", scenario_id="s")
    n2 = Node(id="n2", node_type=NodeType.APPLICATION, name="A1", scenario_id="s")
    s = Scenario(id="s", dataset_id="d", nodes=[n1, n2], edges=[], seed=0)
    idx = s.node_index
    assert idx["n1"] is n1
    assert idx["n2"] is n2


@pytest.mark.unit
def test_scenario_nodes_of_type():
    host = Node(id="h1", node_type=NodeType.HOST, name="H", scenario_id="s")
    app = Node(id="a1", node_type=NodeType.APPLICATION, name="A", scenario_id="s")
    s = Scenario(id="s", dataset_id="d", nodes=[host, app], edges=[], seed=0)
    assert s.nodes_of_type(NodeType.HOST) == [host]
    assert s.nodes_of_type(NodeType.APPLICATION) == [app]
    assert s.nodes_of_type(NodeType.MISSION) == []
