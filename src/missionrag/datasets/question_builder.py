"""Question builder for Milestone 1.

Generates :class:`~missionrag.domain.models.Question` objects from a
:class:`~missionrag.domain.models.Scenario` and the generator's host-chain
index.

Each question is derived programmatically from the graph — no free-text
generation — so ground truth is exact and verifiable.

Question families implemented (spec §19)
-----------------------------------------
* **endpoint_identification** (Family A):
    "Host H has suffered an availability incident. Which mission could
    ultimately be affected?"

* **dependency_explanation** (Family B):
    "Explain the dependency path that connects host H to the mission it
    ultimately supports."

Depths 1–5 are generated for each host that has a chain long enough.

depth=1  host → app              (answer type: Application)
depth=2  host → app → svc        (answer type: TechnicalService)
depth=3  host → app → svc → cap  (answer type: Capability)
depth=4  host → … → mission      (answer type: Mission)
depth=5  not reachable in the default linear 4-hop chain; only generated
         when the graph is extended with deeper hierarchies in later
         milestones.  The builder handles it gracefully (skipped if chain
         too short).

Ground-truth edges follow the Update-001 schema::

    [{"source": "app-001", "relationship": "DEPENDS_ON", "target": "host-001"}, …]

The edges are listed in ascending order (leaf → root) along the chain.
"""

from __future__ import annotations

import random

from missionrag.common.logging_setup import get_logger
from missionrag.datasets.generator import build_edge_lookup
from missionrag.domain.models import (
    DependencyPath,
    Edge,
    GroundTruth,
    GroundTruthEdge,
    Node,
    NodeType,
    Question,
    QuestionFamily,
    Scenario,
)

log = get_logger(__name__)

# Chain order (leaf→root):
#   [host, app, tech_service, op_service, capability, mission]
# All dependency edges are stored higher→lower (e.g. mission -[DEPENDS_ON]→ cap),
# so reasoning host→mission follows them in reverse.
_HOP_REL = "DEPENDS_ON"

# Target node type at each reasoning depth (number of hops from the host).
_DEPTH_TARGET_TYPE: dict[int, NodeType] = {
    1: NodeType.APPLICATION,
    2: NodeType.TECHNICAL_SERVICE,
    3: NodeType.OPERATIONAL_SERVICE,
    4: NodeType.CAPABILITY,
    5: NodeType.MISSION,
}

# Canonical question templates
_TEMPLATES: dict[QuestionFamily, list[str]] = {
    QuestionFamily.ENDPOINT_IDENTIFICATION: [
        "Host {src} has suffered an availability incident. Which {target_type} could "
        "ultimately be affected?",
        "{src} is unavailable. Which {target_type} could ultimately depend on it?",
        "An availability incident disables {src}. Identify the {target_type} that "
        "could be affected.",
    ],
    QuestionFamily.DEPENDENCY_EXPLANATION: [
        "Explain the dependency path that connects host {src} to the {target_type} "
        "it ultimately supports.",
        "Trace the dependency chain from {src} to the {target_type} it underpins.",
        "Describe how a failure at {src} could propagate to affect a {target_type}.",
    ],
}


class QuestionBuilder:
    """Build questions from a generated scenario's host-chain index.

    Parameters
    ----------
    scenario:
        The :class:`Scenario` to generate questions for.
    host_chains:
        Mapping returned by ``MissionGraphGenerator.get_host_chains``.
    depths:
        Which hop depths to generate questions for.
    families:
        Which question families to include.
    questions_per_depth:
        Maximum questions per (depth, family) combination.
    seed:
        Controls paraphrase template selection (reproducible).
    """

    def __init__(
        self,
        scenario: Scenario,
        host_chains: dict[str, list[list[str]]],
        depths: list[int],
        families: list[QuestionFamily],
        questions_per_depth: int = 5,
        seed: int = 42,
        mission_impact_chains: dict[int, list[list[str]]] | None = None,
    ) -> None:
        self._scenario = scenario
        self._host_chains = host_chains
        self._depths = sorted(set(depths))
        self._families = families
        self._questions_per_depth = questions_per_depth
        self._mission_impact_chains = mission_impact_chains or {}
        self._rng = random.Random(seed)
        self._edge_lookup = build_edge_lookup(list(scenario.edges))
        # (source_id, target_id) -> Edge, so we can recover the stable edge_id
        self._edge_by_pair: dict[tuple[str, str], Edge] = {
            (e.source_id, e.target_id): e for e in scenario.edges
        }
        self._node_index: dict[str, Node] = {n.id: n for n in scenario.nodes}
        self._q_ctr = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self) -> list[Question]:
        """Return all questions.

        Produces the primary ``mission_impact`` questions (fixed Host→Mission
        endpoints, path length varied) first, then any configured secondary
        hierarchy-probe questions.
        """
        questions: list[Question] = []
        questions.extend(self._build_mission_impact_questions())

        # Secondary hierarchy-probe questions (target type changes with depth).
        host_ids = list(self._host_chains.keys())
        self._rng.shuffle(host_ids)  # deterministic ordering

        for depth in self._depths:
            for family in self._families:
                count = 0
                for host_id in host_ids:
                    if count >= self._questions_per_depth:
                        break
                    q = self._make_question(host_id, depth, family)
                    if q is not None:
                        questions.append(q)
                        count += 1

        log.debug(
            "Built %d questions for scenario %s (%d mission_impact)",
            len(questions),
            self._scenario.id,
            sum(1 for q in questions if q.family is QuestionFamily.MISSION_IMPACT),
        )
        return questions

    # ------------------------------------------------------------------
    # Primary family: mission_impact (fixed Host→Mission endpoints)
    # ------------------------------------------------------------------

    def _build_mission_impact_questions(self) -> list[Question]:
        """Build the primary fixed-endpoint benchmark questions."""
        questions: list[Question] = []
        for depth in sorted(self._mission_impact_chains):
            for chain in self._mission_impact_chains[depth]:
                q = self._make_mission_impact_question(chain, depth)
                if q is not None:
                    questions.append(q)
        return questions

    def _make_mission_impact_question(
        self, chain: list[str], depth: int
    ) -> Question | None:
        """Build one Host→Mission question from a full primary chain."""
        if len(chain) != depth + 1:
            log.warning("mission_impact chain length %d != depth+1 %d", len(chain), depth + 1)
            return None
        host_id = chain[0]
        mission_id = chain[-1]

        dep_path = self._build_dependency_path(chain)
        if dep_path is None:
            return None
        gt_edges = self._build_gt_edges(chain)
        if len(gt_edges) != depth:
            log.warning(
                "mission_impact host=%s depth=%d: expected %d gt_edges, got %d",
                host_id, depth, depth, len(gt_edges),
            )
            return None

        ground_truth = GroundTruth(target_nodes=[mission_id], paths=[dep_path])
        # Frozen template for this milestone (single wording).
        text = (
            f"Host {host_id} has suffered an availability incident. "
            f"Which mission could ultimately be affected?"
        )
        self._q_ctr += 1
        q_id = f"q-{self._q_ctr:06d}"
        try:
            return Question(
                id=q_id,
                scenario_id=self._scenario.id,
                dataset_id=self._scenario.dataset_id,
                text=text,
                family=QuestionFamily.MISSION_IMPACT,
                source_node_id=host_id,
                source_type=NodeType.HOST,
                target_type=NodeType.MISSION,
                ground_truth=ground_truth,
                ground_truth_edges=gt_edges,
                depth=depth,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not build mission_impact question host=%s: %s", host_id, exc)
            return None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_question(
        self,
        host_id: str,
        depth: int,
        family: QuestionFamily,
    ) -> Question | None:
        """Construct one question, or return None if the chain is too short."""
        chains = self._host_chains.get(host_id)
        if not chains:
            return None

        chain = chains[0]
        needed = depth + 1  # number of nodes for `depth` hops
        if needed > len(chain):
            return None  # chain too short for this depth

        subchain = chain[:needed]
        target_id = subchain[-1]
        target_node = self._node_index.get(target_id)
        if target_node is None:
            return None

        target_type = _DEPTH_TARGET_TYPE.get(depth)
        if target_type is None:
            return None

        # Build the DependencyPath (nodes + edge triples)
        dep_path = self._build_dependency_path(subchain)
        if dep_path is None:
            return None

        # Build GroundTruthEdge list (Update-001 format)
        gt_edges = self._build_gt_edges(subchain)
        if len(gt_edges) != depth:
            log.warning(
                "Expected %d gt_edges for depth %d on host %s, got %d — skipping",
                depth,
                depth,
                host_id,
                len(gt_edges),
            )
            return None

        ground_truth = GroundTruth(
            target_nodes=[target_id],
            paths=[dep_path],
        )

        # Select question template (deterministic via seeded RNG)
        templates = _TEMPLATES.get(family, [])
        if not templates:
            return None
        template = self._rng.choice(templates)

        text = template.format(
            src=host_id,
            target_type=target_type.value.lower().replace("_", " "),
        )

        self._q_ctr += 1
        q_id = f"q-{self._q_ctr:06d}"

        try:
            return Question(
                id=q_id,
                scenario_id=self._scenario.id,
                dataset_id=self._scenario.dataset_id,
                text=text,
                family=family,
                source_node_id=host_id,
                source_type=NodeType.HOST,
                target_type=target_type,
                ground_truth=ground_truth,
                ground_truth_edges=gt_edges,
                depth=depth,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not build question for host=%s depth=%d: %s", host_id, depth, exc)
            return None

    def _build_dependency_path(self, subchain: list[str]) -> DependencyPath | None:
        """Build a DependencyPath from an ordered subchain of node ids."""
        edges: list[tuple[str, str, str]] = []
        for src_id, tgt_id in zip(subchain[:-1], subchain[1:]):
            # The chain goes host→app→svc→… but graph edges go app→host, svc→app, …
            # We look up both directions and record the actual graph edge direction.
            rel = self._edge_lookup.get((src_id, tgt_id)) or self._edge_lookup.get(
                (tgt_id, src_id)
            )
            if rel is None:
                log.warning(
                    "No edge found between %s and %s in scenario %s",
                    src_id,
                    tgt_id,
                    self._scenario.id,
                )
                return None
            # Store edge triple in chain traversal direction (host → app → …)
            edges.append((src_id, rel, tgt_id))
        try:
            return DependencyPath(nodes=list(subchain), edges=edges)
        except ValueError as exc:
            log.warning("DependencyPath construction failed: %s", exc)
            return None

    def _build_gt_edges(self, subchain: list[str]) -> list[GroundTruthEdge]:
        """Build the Update-001 GroundTruthEdge list from a subchain.

        Each entry records the actual graph edge (source, relationship, target)
        as stored in the scenario, so retrieval-recall evaluation can compare
        retrieved edges against these exactly.
        """
        result: list[GroundTruthEdge] = []
        for chain_src, chain_tgt in zip(subchain[:-1], subchain[1:]):
            # Find the actual directed graph edge. Edges in the graph go
            # app -[DEPENDS_ON]→ host, svc -[DEPENDS_ON]→ app, etc., so the
            # chain direction (host → app → …) is the reverse of the edge.
            edge = self._edge_by_pair.get((chain_src, chain_tgt)) or self._edge_by_pair.get(
                (chain_tgt, chain_src)
            )
            if edge is None:
                log.warning(
                    "No graph edge between %s and %s — ground_truth_edges will be incomplete",
                    chain_src,
                    chain_tgt,
                )
                continue
            # Store in graph (edge) direction so the edge_id and endpoints
            # match exactly what the loader/retriever will see.
            result.append(
                GroundTruthEdge(
                    edge_id=edge.id,
                    source=edge.source_id,
                    relationship=edge.relationship_type.value,
                    target=edge.target_id,
                )
            )
        return result
