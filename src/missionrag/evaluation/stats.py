"""Pre-specified statistical helpers (Milestone 8): exact McNemar, Holm, paired
bootstrap, Spearman. Pure functions, deterministic given a seed.

Frozen analysis parameters live in the protocol / experiment config; these
helpers implement the mechanics so they can be unit-tested independently.
"""

from __future__ import annotations

import math
import random


def binom_two_sided_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from discordant counts (null p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def mcnemar(a_correct: list[int], b_correct: list[int]) -> dict:
    """Exact McNemar for paired binary outcomes (same questions, same order)."""
    if len(a_correct) != len(b_correct):
        raise ValueError("paired inputs must have equal length")
    b = sum(1 for x, y in zip(a_correct, b_correct) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(a_correct, b_correct) if x == 0 and y == 1)
    both = sum(1 for x, y in zip(a_correct, b_correct) if x == 1 and y == 1)
    neither = sum(1 for x, y in zip(a_correct, b_correct) if x == 0 and y == 0)
    n = len(a_correct)
    acc_a = sum(a_correct) / n if n else 0.0
    acc_b = sum(b_correct) / n if n else 0.0
    return {
        "n": n,
        "acc_a": acc_a,
        "acc_b": acc_b,
        "acc_diff": acc_a - acc_b,
        "paired_counts": {"a_only": b, "b_only": c, "both": both, "neither": neither},
        "p_value": binom_two_sided_p(b, c),
    }


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, preserving input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def paired_bootstrap_diff(a_vals: list[float], b_vals: list[float], *,
                          n_resamples: int, seed: int) -> dict:
    """95% CI for mean(a - b), resampling paired observations with replacement."""
    if len(a_vals) != len(b_vals):
        raise ValueError("paired inputs must have equal length")
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    n = len(diffs)
    obs = sum(diffs) / n if n else 0.0
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples) - 1]
    return {"mean_diff": obs, "ci95_low": lo, "ci95_high": hi, "n": n,
            "n_resamples": n_resamples, "seed": seed}


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rho via Pearson correlation on average ranks."""
    def ranks(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    if n == 0:
        return 0.0
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return (num / (dx * dy)) if dx > 0 and dy > 0 else 0.0
