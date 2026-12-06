"""Ranking metrics with tie handling, and a paired bootstrap.

A patch team reads a list from the top. So the main measure is recall at a fixed workload: of all
the CVEs that went on to be exploited, what share were in the top x% of the list? When the cut-off
falls inside a group of tied scores (the CVSS models have only a few distinct scores), the tied
group counts in proportion to the slots left, which is the expected recall over random tie-breaks.
Without that, the answer would depend on row order.

Average precision (PR-AUC) treats tied scores as one threshold, as scikit-learn does.

The bootstrap is paired: each round draws one set of CVEs and scores every model on it, so the
interval on a difference between two models allows for them being tested on the same CVEs. Each
round is a vector of resampling counts (weights), so the ranking only needs sorting once.
"""

from dataclasses import dataclass, field

import numpy as np

from dap.common.seeds import SEED

N_BOOT = 1000


@dataclass
class Ranked:
    """A model's scores sorted once, with the start of each group of tied scores."""

    score: np.ndarray
    order: np.ndarray = field(init=False)
    starts: np.ndarray = field(init=False)

    def __post_init__(self):
        s = np.asarray(self.score, dtype=float)
        s = np.where(np.isnan(s), -np.inf, s)  # no score ranks last
        self.order = np.argsort(-s, kind="stable")
        ss = s[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(ss) != 0) + 1]

    def group_sums(self, w: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        wo = w[self.order]
        return np.add.reduceat(wo, self.starts), np.add.reduceat(wo * y[self.order], self.starts)


def _metrics(gw: np.ndarray, gp: np.ndarray, workloads: dict[str, float]) -> dict[str, float]:
    cw, cp = np.cumsum(gw), np.cumsum(gp)
    total, positives = cw[-1], cp[-1]
    out = {}
    if positives <= 0 or total <= 0:
        out["average_precision"] = np.nan
        for name in workloads:
            out[f"recall_{name}"] = np.nan
        return out
    precision = np.divide(cp, cw, out=np.zeros_like(cp), where=cw > 0)
    out["average_precision"] = float((gp * precision).sum() / positives)
    for name, frac in workloads.items():
        k = frac * total
        i = int(np.searchsorted(cw, k))
        i = min(i, len(cw) - 1)
        before_w = cw[i - 1] if i > 0 else 0.0
        before_p = cp[i - 1] if i > 0 else 0.0
        take = (k - before_w) / gw[i] if gw[i] > 0 else 0.0
        out[f"recall_{name}"] = float((before_p + gp[i] * min(max(take, 0.0), 1.0)) / positives)
    return out


def ranking(score, y, workloads: dict[str, float], w=None) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    return _metrics(*Ranked(score).group_sums(w, y), workloads)


def brier(p, y, w=None) -> float:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    w = np.ones_like(y) if w is None else w
    return float((w * (p - y) ** 2).sum() / w.sum())


def interval(estimate: float, draws: np.ndarray) -> dict[str, float]:
    draws = draws[np.isfinite(draws)]
    lo, hi = np.percentile(draws, [2.5, 97.5]) if len(draws) else (np.nan, np.nan)
    return {"estimate": float(estimate), "ci_low": float(lo), "ci_high": float(hi)}


def paired_bootstrap(
    y,
    scores: dict[str, np.ndarray],
    workloads: dict[str, float],
    probabilistic: set[str] = frozenset(),
    pairs: list[tuple[str, str]] = (),
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[dict, dict]:
    """Every metric for every model with a 95% interval, and intervals on the differences in
    `pairs` (first minus second)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    ranked = {m: Ranked(s) for m, s in scores.items()}
    ones = np.ones(n)
    point = {m: _metrics(*r.group_sums(ones, y), workloads) for m, r in ranked.items()}
    for m in probabilistic:
        point[m]["brier"] = brier(scores[m], y)
    keys = {m: list(point[m]) for m in scores}
    draws = {m: {k: np.empty(n_boot) for k in keys[m]} for m in scores}
    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for m, r in ranked.items():
            got = _metrics(*r.group_sums(w, y), workloads)
            if m in probabilistic:
                got["brier"] = brier(scores[m], y, w)
            for k in keys[m]:
                draws[m][k][b] = got[k]
    single = {m: {k: interval(point[m][k], draws[m][k]) for k in keys[m]} for m in scores}
    diffs = {}
    for a, c in pairs:
        diffs[f"{a} minus {c}"] = {
            k: interval(point[a][k] - point[c][k], draws[a][k] - draws[c][k])
            for k in keys[a]
            if k in keys[c] and k != "brier"
        }
    return single, diffs


def reliability(p, y, bins: int = 10) -> dict[str, list[float]]:
    """Mean predicted and observed rate in equal-count bins of the prediction."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    order = np.argsort(p, kind="stable")
    chunks = np.array_split(order, bins)
    return {
        "predicted": [float(p[c].mean()) for c in chunks],
        "observed": [float(y[c].mean()) for c in chunks],
        "n": [len(c) for c in chunks],
    }
