"""Neo4j-backed graph repository and dataset loader.

Schema
------
Every graph node becomes a Neo4j node with two labels:

* ``:Entity`` (common label used for constraints/lookups), and
* a type label matching its ontological type (``:Host``, ``:Application``,
  ``:TechnicalService``, ``:Capability``, ``:Mission``, ``:CyberEvent``).

Node properties: ``id`` (unique), ``type``, ``name``, ``scenario_id``.

Relationships use the canonical relationship type as the Neo4j relationship
type (``DEPENDS_ON``, ``AFFECTS``, …) and carry properties ``edge_id`` and
``scenario_id``. **Edge direction matches the dataset exactly**: e.g.
``(:Mission)-[:DEPENDS_ON]->(:Capability)`` and
``(:CyberEvent)-[:AFFECTS]->(:Host)``.

Because dependency edges point from the higher-level entity *down* to the
lower-level one, reasoning from a Host up to a Mission means traversing those
edges in reverse — which is exactly what ``get_dependency_paths`` does.
"""

from __future__ import annotations

from missionrag.common.logging_setup import get_logger
from missionrag.common.settings import Neo4jSettings
from missionrag.domain.models import Scenario
from missionrag.graph.repository import RetrievedEdge, RetrievedPath

log = get_logger(__name__)

# Relationship types that represent dependency direction (higher → lower).
# Reasoning traverses these in reverse (lower → higher).
_DEPENDENCY_RELS = ("DEPENDS_ON", "RUNS_ON")


class Neo4jGraphRepository:
    """Concrete :class:`~missionrag.graph.repository.GraphRepository`.

    Wraps a ``neo4j`` driver. The ``neo4j`` package is imported lazily so the
    rest of the platform (and the unit tests) do not require it to be installed.
    """

    def __init__(self, settings: Neo4jSettings | None = None, driver=None) -> None:
        self._settings = settings or Neo4jSettings.from_env()
        self._driver = driver  # allow injection for testing

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        if self._driver is not None:
            return
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The 'neo4j' package is required. Install with: pip install '.[neo4j]'"
            ) from exc
        self._driver = GraphDatabase.driver(
            self._settings.uri,
            auth=(self._settings.user, self._settings.password),
        )
        log.info("Connected to Neo4j at %s", self._settings.uri)

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def __enter__(self) -> Neo4jGraphRepository:
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _session(self):
        if self._driver is None:
            self.connect()
        return self._driver.session(database=self._settings.database)

    def verify_connectivity(self) -> bool:
        """Return True if a trivial query succeeds."""
        try:
            with self._session() as s:
                return s.run("RETURN 1 AS ok").single()["ok"] == 1
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            log.error("Neo4j connectivity check failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def ensure_constraints(self) -> None:
        """Create uniqueness constraint on Entity.id (idempotent)."""
        with self._session() as s:
            s.run(
                "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
                "FOR (n:Entity) REQUIRE n.id IS UNIQUE"
            )
            s.run(
                "CREATE INDEX entity_scenario IF NOT EXISTS "
                "FOR (n:Entity) ON (n.scenario_id)"
            )
        log.info("Neo4j constraints/indexes ensured")

    # ------------------------------------------------------------------
    # Loading (idempotent)
    # ------------------------------------------------------------------

    def load_scenario(self, scenario: Scenario) -> tuple[int, int]:
        """Load a scenario into Neo4j idempotently. Returns (nodes, edges).

        Uses MERGE on stable ``id`` / ``edge_id`` so re-loading the same dataset
        never creates duplicates.
        """
        self.ensure_constraints()
        with self._session() as s:
            for node in scenario.nodes:
                # A node label cannot be parameterised, so it is validated
                # against the enum and inlined safely.
                label = node.node_type.value
                s.run(
                    f"MERGE (n:Entity {{id: $id}}) "
                    f"SET n:`{label}`, n.type = $type, n.name = $name, "
                    f"    n.scenario_id = $scenario_id",
                    id=node.id,
                    type=node.node_type.value,
                    name=node.name,
                    scenario_id=node.scenario_id,
                )
            for edge in scenario.edges:
                rel = edge.relationship_type.value
                s.run(
                    f"MATCH (a:Entity {{id: $source}}) "
                    f"MATCH (b:Entity {{id: $target}}) "
                    f"MERGE (a)-[r:`{rel}` {{edge_id: $edge_id}}]->(b) "
                    f"SET r.scenario_id = $scenario_id",
                    source=edge.source_id,
                    target=edge.target_id,
                    edge_id=edge.id,
                    scenario_id=edge.scenario_id,
                )
        log.info(
            "Loaded scenario %s: %d nodes, %d edges",
            scenario.id,
            len(scenario.nodes),
            len(scenario.edges),
        )
        return len(scenario.nodes), len(scenario.edges)

    # ------------------------------------------------------------------
    # Repository queries
    # ------------------------------------------------------------------

    def get_node(self, node_id: str, scenario_id: str | None = None) -> dict | None:
        cypher = "MATCH (n:Entity {id: $id}) RETURN n.id AS id, n.type AS type, " \
                 "n.name AS name, n.scenario_id AS scenario_id"
        with self._session() as s:
            rec = s.run(cypher, id=node_id).single()
            return dict(rec) if rec else None

    def node_count(self, scenario_id: str | None = None) -> int:
        with self._session() as s:
            if scenario_id:
                return s.run(
                    "MATCH (n:Entity {scenario_id: $sid}) RETURN count(n) AS c",
                    sid=scenario_id,
                ).single()["c"]
            return s.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]

    def edge_count(self, scenario_id: str | None = None) -> int:
        with self._session() as s:
            if scenario_id:
                return s.run(
                    "MATCH (:Entity)-[r {scenario_id: $sid}]->(:Entity) "
                    "RETURN count(r) AS c",
                    sid=scenario_id,
                ).single()["c"]
            return s.run(
                "MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS c"
            ).single()["c"]

    def get_dependency_paths(
        self,
        source_node_id: str,
        scenario_id: str,
        max_depth: int,
        target_types: set[str] | None = None,
    ) -> list[RetrievedPath]:
        """Traverse dependency edges upward from the source node.

        Follows ``DEPENDS_ON``/``RUNS_ON`` edges in the *reverse* direction
        (``<-``), i.e. from a Host toward the entities that depend on it.
        Never consults ground truth.
        """
        rel_pattern = "|".join(_DEPENDENCY_RELS)
        # Variable-length reverse traversal, bounded by max_depth.
        cypher = (
            f"MATCH p = (src:Entity {{id: $src, scenario_id: $sid}})"
            f"<-[:{rel_pattern}*1..{int(max_depth)}]-(tgt:Entity) "
            f"RETURN p ORDER BY length(p)"
        )
        results: list[RetrievedPath] = []
        with self._session() as s:
            for record in s.run(cypher, src=source_node_id, sid=scenario_id):
                path = record["p"]
                nodes = list(path.nodes)
                rels = list(path.relationships)

                endpoint_type = nodes[-1].get("type")
                if target_types is not None and endpoint_type not in target_types:
                    continue

                node_ids = [n.get("id") for n in nodes]
                edges = [
                    RetrievedEdge(
                        edge_id=r.get("edge_id"),
                        source_id=r.start_node.get("id"),
                        relationship=r.type,
                        target_id=r.end_node.get("id"),
                    )
                    for r in rels
                ]
                results.append(RetrievedPath(node_ids=node_ids, edges=edges))
        return results
