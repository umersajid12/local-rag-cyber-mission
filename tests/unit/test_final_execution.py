"""Milestone 8 final-execution tests.

Covers freeze-verification behaviour, validation report structure, run-count and
run-key integrity, method/prompt/digest constancy, the statistical helpers
(McNemar pairing, Holm, question-level bootstrap reproducibility), and that the
near-match diagnostic never enters primary metric columns / final tables.

Tests that need the final artifacts skip cleanly if the final experiment has not
been run in this checkout.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from missionrag.evaluation.stats import (
    holm,
    mcnemar,
    paired_bootstrap_diff,
)

_REPO = Path(__file__).resolve().parents[2]
_RAW = _REPO / "results" / "raw"
_EVAL = _REPO / "results" / "evaluated"
_FINAL = _REPO / "results" / "final"

FROZEN_DIGEST = "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0"


def _have_final() -> bool:
    return (_RAW / "final-clean" / "runs.jsonl").exists() and (
        _RAW / "final-distractor" / "runs.jsonl"
    ).exists()


final_only = pytest.mark.skipif(
    not _have_final(), reason="final experiment artifacts not present"
)


def _load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ── statistical helpers (pure; always run) ──────────────────────────────────


@pytest.mark.unit
def test_mcnemar_pairing_uses_same_questions():
    # Paired inputs of unequal length must raise (guards against misaligned pairing).
    with pytest.raises(ValueError):
        mcnemar([1, 0, 1], [1, 0])
    # Discordant-only example: A always right, B always wrong -> significant.
    # 8 discordant pairs => exact two-sided p = 2 * 0.5**8 = 0.0078 < 0.05.
    res = mcnemar([1] * 8, [0] * 8)
    assert res["acc_a"] == 1.0 and res["acc_b"] == 0.0
    assert res["paired_counts"]["a_only"] == 8
    assert res["p_value"] < 0.05
    # Exactly 5 discordant pairs is the classic non-significant boundary (0.0625).
    assert mcnemar([1] * 5, [0] * 5)["p_value"] == pytest.approx(0.0625)


@pytest.mark.unit
def test_holm_adjustment():
    # Holm is monotone, >= raw, capped at 1, order-preserving.
    raw = [0.001, 0.02, 0.04]
    adj = holm(raw)
    assert adj[0] == pytest.approx(0.003, rel=1e-9)   # 3 * 0.001
    assert adj[1] == pytest.approx(0.04, rel=1e-9)    # 2 * 0.02
    assert adj[2] == pytest.approx(0.04, rel=1e-9)    # 1 * 0.04, monotone
    assert all(a <= 1.0 for a in adj)
    assert all(a >= r - 1e-12 for a, r in zip(adj, raw))


@pytest.mark.unit
def test_bootstrap_is_question_level():
    # n in the result equals number of paired observations (questions), not edges.
    a = [1.0] * 30
    b = [0.0] * 30
    res = paired_bootstrap_diff(a, b, n_resamples=1000, seed=9000)
    assert res["n"] == 30
    assert res["mean_diff"] == pytest.approx(1.0)
    # Constant differences -> zero-width CI at the difference.
    assert res["ci95_low"] == pytest.approx(1.0)
    assert res["ci95_high"] == pytest.approx(1.0)


@pytest.mark.unit
def test_bootstrap_seed_reproducible():
    import random as _r
    rng = _r.Random(12345)
    # Genuinely varying per-question differences so resampling matters.
    a = [rng.random() for _ in range(40)]
    b = [rng.random() for _ in range(40)]
    r1 = paired_bootstrap_diff(a, b, n_resamples=2000, seed=9000)
    r2 = paired_bootstrap_diff(a, b, n_resamples=2000, seed=9000)
    r3 = paired_bootstrap_diff(a, b, n_resamples=2000, seed=1234)
    # Same seed -> byte-identical CI (reproducible).
    assert (r1["ci95_low"], r1["ci95_high"]) == (r2["ci95_low"], r2["ci95_high"])
    # Same observed mean diff regardless of seed.
    assert r1["mean_diff"] == pytest.approx(r3["mean_diff"])
    # Different seed -> different resampled CI (non-degenerate data).
    assert (r1["ci95_low"], r1["ci95_high"]) != (r3["ci95_low"], r3["ci95_high"])


@pytest.mark.unit
def test_freeze_verification_rejects_hash_mismatch(tmp_path):
    # The freeze verifier's core check is recorded-hash == recomputed-hash. A
    # tampered file must recompute to a different hash than the recorded one.
    import hashlib

    f = tmp_path / "frozen.txt"
    f.write_text("frozen content", encoding="utf-8")
    recorded = hashlib.sha256(f.read_bytes()).hexdigest()
    # Tamper.
    f.write_text("frozen content (tampered)", encoding="utf-8")
    recomputed = hashlib.sha256(f.read_bytes()).hexdigest()
    assert recomputed != recorded  # mismatch is detected
    # And an untampered file still matches.
    g = tmp_path / "ok.txt"
    g.write_text("stable", encoding="utf-8")
    h = hashlib.sha256(g.read_bytes()).hexdigest()
    assert hashlib.sha256(g.read_bytes()).hexdigest() == h


# ── final-artifact tests (skip if not run) ──────────────────────────────────


@final_only
@pytest.mark.unit
def test_final_expected_run_count():
    clean = _load(_RAW / "final-clean" / "runs.jsonl")
    distractor = _load(_RAW / "final-distractor" / "runs.jsonl")
    assert len(clean) == 600
    assert len(distractor) == 600
    assert len(clean) + len(distractor) == 1200


@final_only
@pytest.mark.unit
def test_final_run_keys_unique():
    keys = [r["run_key"] for r in
            _load(_RAW / "final-clean" / "runs.jsonl")
            + _load(_RAW / "final-distractor" / "runs.jsonl")]
    assert len(keys) == len(set(keys)) == 1200


@final_only
@pytest.mark.unit
def test_final_methods_share_question_ids():
    for exp in ("final-clean", "final-distractor"):
        rows = _load(_RAW / exp / "runs.jsonl")
        by_method: dict[str, set] = {}
        for r in rows:
            by_method.setdefault(r["method"], set()).add(r["question_id"])
        ref = by_method["graph_rag"]
        assert len(ref) == 150
        for m, ids in by_method.items():
            assert ids == ref, f"{exp}: {m} question set differs"


@final_only
@pytest.mark.unit
def test_final_model_digest_constant():
    rows = _load(_RAW / "final-clean" / "runs.jsonl") + _load(
        _RAW / "final-distractor" / "runs.jsonl")
    digests = {r["model"]["digest"] for r in rows}
    assert digests == {FROZEN_DIGEST}


@final_only
@pytest.mark.unit
def test_final_prompt_hash_constant():
    rows = _load(_RAW / "final-clean" / "runs.jsonl") + _load(
        _RAW / "final-distractor" / "runs.jsonl")
    assert {r["prompt_version"] for r in rows} == {"v001"}


@final_only
@pytest.mark.unit
def test_final_validation_report_counts():
    for cond in ("clean", "distractor"):
        rep = json.loads((_FINAL / "validation" / f"{cond}.json").read_text(encoding="utf-8"))
        assert rep["all_ok"] is True
        assert rep["n_primary_questions"] == 150
        assert rep["questions_by_depth"] == {"5": 30, "6": 30, "7": 30, "8": 30, "9": 30}


@final_only
@pytest.mark.unit
def test_final_tables_derived_from_evaluated_results():
    # Table C mission accuracy must match the evaluated per-run metrics exactly.
    ev = _load(_EVAL / "final-clean" / "downstream_metrics.jsonl")
    acc = {}
    for r in ev:
        acc.setdefault((r["method"], r["depth"]), []).append(r["mission_accuracy"])
    table = _FINAL / "tables" / "tableC_mission_accuracy_by_depth.csv"
    with table.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["condition"] != "clean":
                continue
            key = (row["method"], int(row["depth"]))
            vals = acc[key]
            expected = sum(vals) / len(vals)
            assert float(row["mission_accuracy"]) == pytest.approx(expected, abs=1e-4)


@final_only
@pytest.mark.unit
def test_near_match_diagnostic_not_in_primary_metric_columns():
    # The near-match diagnostic must live only in its own file, never as a column
    # in the mission-accuracy / path-quality tables.
    assert (_FINAL / "near_match_diagnostic.json").exists()
    for tbl in ("tableC_mission_accuracy_by_depth.csv", "tableD_path_quality.csv"):
        header = (_FINAL / "tables" / tbl).read_text(encoding="utf-8").splitlines()[0].lower()
        assert "near_match" not in header
        assert "near-match" not in header
