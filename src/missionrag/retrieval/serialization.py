"""Deterministic evidence serialization shared across retrieval methods.

All retrieval conditions (Graph, Oracle, Vector) serialize their evidence with
the *same* fact style so the only prompt difference across conditions is the set
of facts themselves — never the formatting. Similarity scores are intentionally
NOT included in the evidence text (they stay in retrieval metadata) so a score
string cannot become an accidental prompt difference (Milestone 5 §10).

Fact style (one relationship per line, in canonical graph direction)::

    RETRIEVED DEPENDENCY FACTS

    1. application-004 DEPENDS_ON host-001
    2. technicalservice-002 DEPENDS_ON application-004
"""

from __future__ import annotations

from collections.abc import Iterable

_HEADER = "RETRIEVED DEPENDENCY FACTS"


def serialize_facts(facts: Iterable[tuple[str, str, str]]) -> str:
    """Serialize (source, relationship, target) triples to the shared evidence block.

    Facts are rendered in the given order; callers are responsible for a
    deterministic order (e.g. sorted by edge id).
    """
    lines = [_HEADER, ""]
    for i, (src, rel, tgt) in enumerate(facts, start=1):
        lines.append(f"{i}. {src} {rel} {tgt}")
    return "\n".join(lines)
