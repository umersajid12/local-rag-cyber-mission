"""Deterministic synthetic mission-dependency graph generator.

Design principles
-----------------
* Given the same seed, config, and generator version the output is deterministic.
* Ground-truth paths are *derived* from the generated graph structure — never hard-coded.
* The generator records which hosts belong to which full chain so the question builder
  can ask for sub-chains of any depth 1–5.

Canonical hierarchy (Milestone 3 — six levels, five dependency hops)::

    Mission
      -[DEPENDS_ON]->  Capability
      -[DEPENDS_ON]->  OperationalService
      -[DEPENDS_ON]->  TechnicalService
      -[DEPENDS_ON]->  Application
      -[DEPENDS_ON]->  Host

Edges are stored with the *source* being the higher-level entity (Mission depends
on Capability, …, Application depends on Host). A CyberEvent AFFECTS a Host.

Reasoning from a Host up to a Mission therefore follows those edges in reverse
and spans five hops:

    Host → Application → TechnicalService → OperationalService → Capability → Mission
    depth   1             2                  3                    4            5

The chain list stored in ``host_chains`` is ordered leaf→root:
    [host, app, tech_service, op_service, capability, mission]

Complexity features (all deterministic, behind config flags)
------------------------------------------------------------
* **Distractor chains** — additional full hierarchies unrelated to any question's
  source host. They enlarge the corpus and add retrieval ambiguity without
  changing any evaluated question's ground truth.
* **Branching / shared dependencies** — a fraction of capabilities may share a
  single OperationalService, so one lower-level failure can reach multiple
  missions. Primary questions remain single-target (their host's own chain).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from missionrag.common.logging_setup import get_logger
from missionrag.domain.models import (
    Edge,
    Node,
    NodeType,
    RelationshipType,
    Scenario,
)

log = get_logger(__name__)

# Bump when the generation algorithm changes so config-hash-derived dataset IDs
# also change. v2.0.0: introduced the OperationalService layer (depths 1–5) plus
# configurable distractors and branching.
GENERATOR_VERSION = "2.0.0"

# Full chain length in nodes (Host..Mission) = 6, i.e. 5 dependency hops.
CHAIN_NODES = 6
MAX_DEPTH = CHAIN_NODES - 1  # 5


# ---------------------------------------------------------------------------
# Internal mutable builder
# ---------------------------------------------------------------------------


@dataclass
class _Builder:
    dataset_id: str
    scenario_id: str
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    _node_ctr: int = 0
    _edge_ctr: int = 0
    # host_id → list of chains, each chain = [host, app, tech, op, cap, mission]
    host_chains: dict[str, list[list[str]]] = field(default_factory=dict)
    # host_ids that belong to distractor subgraphs (never used as question sources)
    distractor_hosts: set[str] = field(default_factory=set)
    # host_ids belonging to primary mission_impact chains
    mission_impact_hosts: set[str] = field(default_factory=set)
    # Milestone 4 primary benchmark: depth (edge count) → list of leaf→root chains
    # [host, app, tech_N, …, tech_1, op_svc, cap, mission]. Kept separate from
    # host_chains so hierarchy-probe and mission-impact sources never mix.
    mission_impact_chains: dict[int, list[list[str]]] = field(default_factory=dict)

    def make_node(self, node_type: NodeType, name: str) -> Node:
        self._node_ctr += 1
        node_id = f"{node_type.value.lower()}-{self._node_ctr:03d}"
        n = Node(id=node_id, node_type=node_type, name=name, scenario_id=self.scenario_id)
        self.nodes.append(n)
        return n

    def make_edge(self, source: Node, target: Node, rel: RelationshipType) -> Edge:
        self._edge_ctr += 1
        edge_id = f"edge-{self._edge_ctr:03d}"
        e = Edge(
            id=edge_id,
            source_id=source.id,
            target_id=target.id,
            relationship_type=rel,
            scenario_id=self.scenario_id,
        )
        self.edges.append(e)
        return e


# ---------------------------------------------------------------------------
# Public generator
# ---------------------------------------------------------------------------


class MissionGraphGenerator:
    """Generate a deterministic synthetic mission-dependency scenario.

    Parameters
    ----------
    seed:
        Master random seed. Same seed + config → same output.
    missions, capabilities_per_mission, op_services_per_capability,
    services_per_op_service, applications_per_service, hosts_per_application:
        Fan-out at each level of the hierarchy. Defaults give one linear chain
        per mission (host→…→mission spans 5 hops).
    events_count:
        Number of CyberEvent nodes attached to randomly-chosen (non-distractor) hosts.
    distractor_chains:
        Number of extra full hierarchies with no question sources (noise).
    shared_op_service_probability:
        Probability that a capability reuses an existing OperationalService
        (branching / shared dependency) instead of creating its own.
    dataset_id, scenario_id:
        Identifiers.
    """

    def __init__(
        self,
        *,
        seed: int,
        missions: int = 3,
        capabilities_per_mission: int = 1,
        op_services_per_capability: int = 1,
        services_per_op_service: int | None = None,
        applications_per_service: int = 1,
        hosts_per_application: int = 1,
        events_count: int = 10,
        distractor_chains: int = 0,
        shared_op_service_probability: float = 0.0,
        mission_impact_depths: list[int] | None = None,
        chains_per_depth: int = 10,
        dataset_id: str = "dataset-000",
        scenario_id: str = "scenario-001",
        services_per_capability: int | None = None,  # deprecated alias
    ) -> None:
        self.seed = seed
        self.missions = missions
        self.capabilities_per_mission = capabilities_per_mission
        self.op_services_per_capability = op_services_per_capability
        # `services_per_capability` is the pre-Milestone-3 name for the number of
        # TechnicalServices beneath each OperationalService. Accept it as an alias.
        if services_per_op_service is None:
            services_per_op_service = (
                services_per_capability if services_per_capability is not None else 1
            )
        self.services_per_op_service = services_per_op_service
        self.applications_per_service = applications_per_service
        self.hosts_per_application = hosts_per_application
        self.events_count = events_count
        self.distractor_chains = distractor_chains
        self.shared_op_service_probability = shared_op_service_probability
        # Milestone 4: fixed-endpoint (Host→Mission) primary benchmark. Each
        # depth D (5–9) yields a linear chain with (D-4) chained TechnicalService
        # nodes so path length = D edges while endpoints stay Host and Mission.
        self.mission_impact_depths = mission_impact_depths or []
        self.chains_per_depth = chains_per_depth
        self.dataset_id = dataset_id
        self.scenario_id = scenario_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self) -> Scenario:
        rng = random.Random(self.seed)
        b = _Builder(dataset_id=self.dataset_id, scenario_id=self.scenario_id)

        self._shared_op_services: list[Node] = []
        # Primary fixed-endpoint chains first (if configured), then the
        # hierarchy-probe hierarchy, then distractors, then events.
        self._build_mission_impact(b, rng)
        self._build_hierarchy(b, rng)
        self._build_distractors(b, rng)
        self._attach_events(b, rng)

        scenario = Scenario(
            id=b.scenario_id,
            dataset_id=b.dataset_id,
            nodes=list(b.nodes),
            edges=list(b.edges),
            seed=self.seed,
        )
        log.debug(
            "Generated scenario %s: %d nodes, %d edges, %d question-source hosts, "
            "%d distractor hosts",
            scenario.id,
            len(scenario.nodes),
            len(scenario.edges),
            len(b.host_chains),
            len(b.distractor_hosts),
        )
        self._host_chains = b.host_chains
        self._mission_impact_chains = b.mission_impact_chains
        return scenario

    def get_host_chains(self) -> dict[str, list[list[str]]]:
        """Return {host_id: [chain,...]} for question-source hosts only.

        Each chain is ordered [host, app, tech_service, op_service, capability, mission].
        Distractor hosts are intentionally excluded so they are never chosen as
        question sources.
        """
        if not hasattr(self, "_host_chains"):
            raise RuntimeError("Call generate() before get_host_chains().")
        return dict(self._host_chains)

    def get_mission_impact_chains(self) -> dict[int, list[list[str]]]:
        """Return {depth: [chain,...]} for the primary fixed-endpoint benchmark.

        Each chain is ordered leaf→root:
        ``[host, app, tech_N, …, tech_1, op_service, capability, mission]`` and
        has exactly ``depth`` edges (``depth + 1`` nodes). Call :meth:`generate`
        first.
        """
        if not hasattr(self, "_mission_impact_chains"):
            raise RuntimeError("Call generate() before get_mission_impact_chains().")
        return dict(self._mission_impact_chains)

    def get_subchain(self, host_id: str, depth: int) -> list[str] | None:
        chains = self.get_host_chains().get(host_id)
        if not chains:
            return None
        chain = chains[0]
        needed = depth + 1
        if needed > len(chain):
            return None
        return chain[:needed]

    # ------------------------------------------------------------------
    # Hierarchy construction
    # ------------------------------------------------------------------

    def _build_chain_below_op_service(
        self, b: _Builder, op_svc: Node
    ) -> list[list[str]]:
        """Build TechnicalService→Application→Host beneath an OperationalService.

        Returns a list of partial chains, each ordered
        [host, app, tech_service, op_service].
        """
        partials: list[list[str]] = []
        for _ in range(self.services_per_op_service):
            tech = b.make_node(NodeType.TECHNICAL_SERVICE, f"TechService-{b._node_ctr}")
            b.make_edge(op_svc, tech, RelationshipType.DEPENDS_ON)
            for _ in range(self.applications_per_service):
                app = b.make_node(NodeType.APPLICATION, f"App-{b._node_ctr}")
                b.make_edge(tech, app, RelationshipType.DEPENDS_ON)
                for _ in range(self.hosts_per_application):
                    host = b.make_node(NodeType.HOST, f"Host-{b._node_ctr}")
                    b.make_edge(app, host, RelationshipType.DEPENDS_ON)
                    partials.append([host.id, app.id, tech.id, op_svc.id])
        return partials

    def _build_mission_impact(self, b: _Builder, rng: random.Random) -> None:
        """Build fixed-endpoint (Host→Mission) chains for the primary benchmark.

        For each configured depth D and each of ``chains_per_depth`` chains, build
        an independent linear path with exactly D edges::

            Mission -> Capability -> OperationalService
                    -> TechnicalService_1 -> ... -> TechnicalService_(D-4)
                    -> Application -> Host

        Endpoints are always Host (source) and Mission (target); only the number
        of chained TechnicalService nodes changes, so path length varies while
        the semantic task stays constant. Each chain is fully independent, so the
        primary ground truth is unambiguous and single-target.
        """
        for depth in self.mission_impact_depths:
            n_tech = depth - 4
            if n_tech < 1:
                raise ValueError(
                    f"mission_impact depth {depth} is too small; minimum is 5 "
                    "(one TechnicalService node)."
                )
            for _ in range(self.chains_per_depth):
                mission = b.make_node(NodeType.MISSION, f"Mission-{b._node_ctr}")
                cap = b.make_node(NodeType.CAPABILITY, f"Capability-{b._node_ctr}")
                b.make_edge(mission, cap, RelationshipType.DEPENDS_ON)
                op_svc = b.make_node(
                    NodeType.OPERATIONAL_SERVICE, f"OpService-{b._node_ctr}"
                )
                b.make_edge(cap, op_svc, RelationshipType.DEPENDS_ON)

                # Chain of N TechnicalService nodes: op_svc -> t1 -> t2 -> ... -> tN
                tech_nodes: list[Node] = []
                prev = op_svc
                for _t in range(n_tech):
                    tech = b.make_node(
                        NodeType.TECHNICAL_SERVICE, f"TechService-{b._node_ctr}"
                    )
                    b.make_edge(prev, tech, RelationshipType.DEPENDS_ON)
                    tech_nodes.append(tech)
                    prev = tech

                app = b.make_node(NodeType.APPLICATION, f"App-{b._node_ctr}")
                b.make_edge(prev, app, RelationshipType.DEPENDS_ON)  # last tech -> app
                host = b.make_node(NodeType.HOST, f"Host-{b._node_ctr}")
                b.make_edge(app, host, RelationshipType.DEPENDS_ON)  # app -> host

                # Leaf→root chain: host, app, tech_N ... tech_1, op_svc, cap, mission
                chain = [host.id, app.id]
                chain.extend(t.id for t in reversed(tech_nodes))
                chain.extend([op_svc.id, cap.id, mission.id])
                assert len(chain) == depth + 1, (
                    f"depth {depth}: expected {depth + 1} nodes, got {len(chain)}"
                )
                b.mission_impact_chains.setdefault(depth, []).append(chain)
                # Primary hosts are addressed by ID in the question text; they are
                # not hierarchy-probe sources and get no CyberEvent attached.
                b.mission_impact_hosts.add(host.id)

    def _build_hierarchy(self, b: _Builder, rng: random.Random) -> None:
        """Build Mission→Capability→OperationalService→TechnicalService→App→Host."""
        for m_idx in range(self.missions):
            mission = b.make_node(NodeType.MISSION, f"Mission-{chr(65 + m_idx)}")

            for _ in range(self.capabilities_per_mission):
                cap = b.make_node(NodeType.CAPABILITY, f"Capability-{b._node_ctr}")
                b.make_edge(mission, cap, RelationshipType.DEPENDS_ON)

                for _ in range(self.op_services_per_capability):
                    # Optionally reuse an existing OperationalService (branching).
                    reuse = (
                        self._shared_op_services
                        and rng.random() < self.shared_op_service_probability
                    )
                    if reuse:
                        op_svc = rng.choice(self._shared_op_services)
                        b.make_edge(cap, op_svc, RelationshipType.DEPENDS_ON)
                        # Reuse existing partial chains beneath this op-service.
                        partials = [
                            chain[:4]
                            for host_id, chains in b.host_chains.items()
                            for chain in chains
                            if chain[3] == op_svc.id
                        ]
                        # De-duplicate partials by host id
                        seen = set()
                        uniq_partials = []
                        for p in partials:
                            if p[0] not in seen:
                                seen.add(p[0])
                                uniq_partials.append(p)
                        partials = uniq_partials
                    else:
                        op_svc = b.make_node(
                            NodeType.OPERATIONAL_SERVICE, f"OpService-{b._node_ctr}"
                        )
                        b.make_edge(cap, op_svc, RelationshipType.DEPENDS_ON)
                        self._shared_op_services.append(op_svc)
                        partials = self._build_chain_below_op_service(b, op_svc)

                    # Complete each partial into a full leaf→root chain.
                    for partial in partials:
                        # partial = [host, app, tech, op_svc]
                        chain = [*partial, cap.id, mission.id]
                        b.host_chains.setdefault(partial[0], []).append(chain)

    def _build_distractors(self, b: _Builder, rng: random.Random) -> None:
        """Build distractor hierarchies with no question sources (noise)."""
        for _ in range(self.distractor_chains):
            mission = b.make_node(NodeType.MISSION, f"Mission-{b._node_ctr}")
            cap = b.make_node(NodeType.CAPABILITY, f"Capability-{b._node_ctr}")
            b.make_edge(mission, cap, RelationshipType.DEPENDS_ON)
            op_svc = b.make_node(NodeType.OPERATIONAL_SERVICE, f"OpService-{b._node_ctr}")
            b.make_edge(cap, op_svc, RelationshipType.DEPENDS_ON)
            tech = b.make_node(NodeType.TECHNICAL_SERVICE, f"TechService-{b._node_ctr}")
            b.make_edge(op_svc, tech, RelationshipType.DEPENDS_ON)
            app = b.make_node(NodeType.APPLICATION, f"App-{b._node_ctr}")
            b.make_edge(tech, app, RelationshipType.DEPENDS_ON)
            host = b.make_node(NodeType.HOST, f"Host-{b._node_ctr}")
            b.make_edge(app, host, RelationshipType.DEPENDS_ON)
            # Recorded as a distractor host so it is never a question source.
            b.distractor_hosts.add(host.id)

    def _attach_events(self, b: _Builder, rng: random.Random) -> None:
        """Attach CyberEvents to randomly-chosen question-source hosts."""
        source_hosts = [
            n
            for n in b.nodes
            if n.node_type == NodeType.HOST
            and n.id not in b.distractor_hosts
            and n.id not in b.mission_impact_hosts
        ]
        if not source_hosts:
            return
        for _ in range(self.events_count):
            target_host = rng.choice(source_hosts)
            event = b.make_node(NodeType.CYBER_EVENT, f"AvailabilityIncident-{b._node_ctr}")
            b.make_edge(event, target_host, RelationshipType.AFFECTS)


# ---------------------------------------------------------------------------
# Edge lookup helper
# ---------------------------------------------------------------------------


def build_edge_lookup(edges: list[Edge]) -> dict[tuple[str, str], str]:
    """Return ``{(source_id, target_id): relationship_type_value}``."""
    return {(e.source_id, e.target_id): e.relationship_type.value for e in edges}
