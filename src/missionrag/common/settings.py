"""Environment-driven settings (loaded from process env / .env).

Kept intentionally tiny: only the connection details needed by the graph
layer are exposed here. Secrets come from the environment, never from code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Neo4jSettings:
    """Neo4j connection settings resolved from environment variables."""

    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = "changeme"
    database: str = "neo4j"

    @classmethod
    def from_env(cls) -> Neo4jSettings:
        return cls(
            uri=os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            user=os.environ.get("NEO4J_USER", "neo4j"),
            password=os.environ.get("NEO4J_PASSWORD", "changeme"),
            database=os.environ.get("NEO4J_DATABASE", "neo4j"),
        )
