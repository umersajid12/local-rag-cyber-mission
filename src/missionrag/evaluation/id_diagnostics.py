"""Exploratory near-match identifier diagnostic (Milestone 7 §20).

The Milestone 6 audit showed the quantized local model frequently produces
*near-miss* canonical entity IDs when reconstructing dependency paths (e.g. a
single dropped/added/substituted character). This module quantifies how often an
unsupported predicted identifier looks like a copy error of an identifier that
was actually present in the supplied evidence.

This is a **diagnostic only**. It NEVER:

* replaces or repairs a prediction;
* changes mission accuracy, path F1, unsupported-entity rate, unsupported-edge
  rate, or any other primary/secondary metric.

Primary scoring stays strict (exact canonical IDs). Callers use this purely to
report an exploratory `near_match_identifier_error` count/rate alongside — never
inside — the frozen metrics.

Rule (conservative, deterministic; Milestone 7 §20):

* candidate set = canonical entity IDs that appeared in the supplied evidence;
* an unsupported predicted ID is a probable copy error iff **exactly one**
  evidence candidate is within Levenshtein distance <= 1 (default);
* no semantic / embedding fuzzy matching.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


def levenshtein(a: str, b: str) -> int:
    """Standard Levenshtein edit distance (insertions/deletions/substitutions)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # Two-row dynamic programming; O(len(a) * len(b)) time, O(len(b)) space.
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[-1]


@dataclass(frozen=True)
class NearMatchResult:
    """Outcome of the near-match identifier diagnostic for one answer."""

    unsupported_ids: tuple[str, ...]
    near_match_ids: tuple[str, ...]           # unsupported IDs with exactly one close candidate
    near_match_pairs: tuple[tuple[str, str], ...]  # (predicted_id, unique_evidence_candidate)
    near_match_identifier_error_count: int
    unsupported_id_count: int
    near_match_identifier_error_rate: float   # count / unsupported_id_count (0.0 if none)

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_near_match_identifiers(
    *,
    predicted_ids: list[str],
    evidence_ids: list[str],
    valid_ids: set[str],
    max_edit_distance: int = 1,
) -> NearMatchResult:
    """Flag probable identifier-copy errors without altering any prediction.

    Parameters
    ----------
    predicted_ids:
        Entity IDs the model emitted (e.g. dependency_path + affected_missions).
    evidence_ids:
        Canonical entity IDs that appeared in the supplied evidence context. Only
        these are candidates for a near match.
    valid_ids:
        The set of canonical IDs that actually exist in the graph. An "unsupported"
        predicted ID is one not in this set. (Passing the scenario's node-id set
        keeps this consistent with ``GraphIndex.node_exists``.)
    max_edit_distance:
        Levenshtein threshold; default 1 (Milestone 7 §20).

    Returns
    -------
    NearMatchResult
        Diagnostic counts/pairs. Nothing here feeds back into scoring.
    """
    evidence_candidates = sorted(set(evidence_ids))
    unsupported = [pid for pid in predicted_ids if pid not in valid_ids]

    near_match_ids: list[str] = []
    near_match_pairs: list[tuple[str, str]] = []
    for pid in unsupported:
        close = [
            cand
            for cand in evidence_candidates
            if levenshtein(pid, cand) <= max_edit_distance
        ]
        # Probable copy error only when the mapping is unambiguous.
        if len(close) == 1:
            near_match_ids.append(pid)
            near_match_pairs.append((pid, close[0]))

    n_unsupported = len(unsupported)
    n_near = len(near_match_ids)
    rate = (n_near / n_unsupported) if n_unsupported > 0 else 0.0
    return NearMatchResult(
        unsupported_ids=tuple(unsupported),
        near_match_ids=tuple(near_match_ids),
        near_match_pairs=tuple(near_match_pairs),
        near_match_identifier_error_count=n_near,
        unsupported_id_count=n_unsupported,
        near_match_identifier_error_rate=rate,
    )
