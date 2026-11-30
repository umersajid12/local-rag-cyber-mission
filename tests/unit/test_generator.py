"""Tests: test_generator_is_deterministic, test_graph_has_valid_edges (spec §78)."""

from __future__ import annotations

import pytest

from missionrag.datasets.generator import MissionGraphGenerator, build_edge_lookup
from missionrag.domain.models import NodeType, RelationshipType

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_gen(**kwargs) -> MissionGraphGenerator:
    defaults = dict(
        seed=42,
        missions=2,
        capabilities_per_mission=1,
        services_per_capability=1,
        applications_per_service=1,
        hosts_per_application=1,
        events_count=3,
        dataset_id="test-dataset",
        scenario_id="test-scenario",
    )
    defaults.update(kwargs)
    return MissionGraphGenerator(**defaults)


# ---------------------------------------------------------------------------
# test_generator_is_deterministic
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_generator_is_deterministic():
    """Same seed + config must always produce identical node/edge IDs."""
    s1 = _make_gen().generate()
    s2 = _make_gen().generate()

    assert [n.id for n in s1.nodes] == [n.id for n in s2.nodes]
    assert [e.id for e in s1.edges] == [e.id for e in s2.edges]
    assert [n.node_type for n in s1.nodes] == [n.node_type for n in s2.nodes]


@pytest.mark.unit
def test_different_seeds_produce_different_events():
    """Different seeds must attach CyberEvents to different hosts (probabilistically)."""
    s1 = _make_gen(seed=1, events_count=10, missions=3).generate()
    s2 = _make_gen(seed=99, events_count=10, missions=3).generate()

    def event_targets(scenario):
        return [
            e.target_id
            for e in scenario.edges
            if e.relationship_type == RelationshipType.AFFECTS
        ]

    # It is extremely unlikely that all 10 events land on the same hosts
    # across two different seeds with 3 hosts available.
    assert event_targets(s1) != event_targets(s2)


# ---------------------------------------------------------------------------
# test_graph_has_valid_edges
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_graph_has_valid_edges():
    """Every edge must reference nodes that exist in the scenario."""
    scenario = _make_gen(missions=3).generate()
    node_ids = {n.id for n in scenario.nodes}

    for edge in scenario.edges:
        assert edge.source_id in node_ids, (
            f"Edge {edge.id!r} has unknown source {edge.source_id!r}"
        )
        assert edge.target_id in node_ids, (
            f"Edge {edge.id!r} has unknown target {edge.target_id!r}"
        )


@pytest.mark.unit
def test_node_counts_match_config():
    """Node counts must match the configured graph parameters."""
    missions = 2
    caps = 1
    svcs = 1
    apps = 1
    hosts = 1
    events = 4

    scenario = _make_gen(
        missions=missions,
        capabilities_per_mission=caps,
        services_per_capability=svcs,
        applications_per_service=apps,
        hosts_per_application=hosts,
        events_count=events,
    ).generate()

    def count(nt: NodeType) -> int:
        return sum(1 for n in scenario.nodes if n.node_type == nt)

    # Six-level hierarchy: op_services_per_capability defaults to 1, and `svcs`
    # (via the services_per_capability alias) sets TechnicalServices per op-service.
    assert count(NodeType.MISSION) == missions
    assert count(NodeType.CAPABILITY) == missions * caps
    assert count(NodeType.OPERATIONAL_SERVICE) == missions * caps  # 1 op-svc per cap
    assert count(NodeType.TECHNICAL_SERVICE) == missions * caps * svcs
    assert count(NodeType.APPLICATION) == missions * caps * svcs * apps
    assert count(NodeType.HOST) == missions * caps * svcs * apps * hosts
    assert count(NodeType.CYBER_EVENT) == events


@pytest.mark.unit
def test_relationship_types_are_correct():
    """Hierarchy edges must use DEPENDS_ON; event edges must use AFFECTS."""
    scenario = _make_gen(events_count=2).generate()
    for edge in scenario.edges:
        src = next(n for n in scenario.nodes if n.id == edge.source_id)
        if src.node_type == NodeType.CYBER_EVENT:
            assert edge.relationship_type == RelationshipType.AFFECTS
        else:
            assert edge.relationship_type == RelationshipType.DEPENDS_ON


@pytest.mark.unit
def test_host_chains_are_populated():
    """get_host_chains() must return one chain per host, each length 5."""
    gen = _make_gen(missions=2)
    gen.generate()
    chains = gen.get_host_chains()

    assert len(chains) == 2  # 2 missions × 1 cap × 1 op-svc × 1 tech × 1 app × 1 host
    for host_id, chain_list in chains.items():
        assert len(chain_list) == 1
        chain = chain_list[0]
        # Six-level hierarchy: host, app, tech-service, op-service, capability, mission
        assert len(chain) == 6, f"Chain for {host_id!r} has length {len(chain)}, expected 6"
        assert chain[0] == host_id


@pytest.mark.unit
def test_edge_lookup_is_complete():
    """build_edge_lookup must contain an entry for every edge."""
    scenario = _make_gen().generate()
    lookup = build_edge_lookup(list(scenario.edges))
    assert len(lookup) == len(scenario.edges)
    for edge in scenario.edges:
        assert (edge.source_id, edge.target_id) in lookup
