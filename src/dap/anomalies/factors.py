"""Factor proxies built from the same pinned OSAP release, so every number stays reproducible.

The Fama-French data library revises its own history from time to time, so I build stand-ins from
OSAP instead:

- market: the average of OSAP's two Size portfolios (small half and big half). That's roughly an
  equal-weighted market. OSAP has no risk-free rate, so it's a raw return, not an excess return;
  long-short anomalies have small market betas, so this moves their alphas very little;
- size, value, momentum, profitability and investment: the long-short returns of OSAP's Size, BM,
  Mom12m, OperProf and AssetGrowth signals.

These are proxies, not the official factors: they're sorted differently (mostly equal-weighted
deciles rather than Fama and French's value-weighted 2x3 sorts).
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

# factor name -> OSAP signal whose long-short return stands in for it
FACTOR_SIGNALS = {
    "size": "Size",
    "value": "BM",
    "momentum": "Mom12m",
    "profitability": "OperProf",
    "investment": "AssetGrowth",
}
FACTORS = ("market", *FACTOR_SIGNALS)


def build(size_legs: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """One row per month with every factor, keeping only months where all of them exist."""
    out = pd.DataFrame({"market": size_legs[["01", "02"]].mean(axis=1, skipna=False)})
    wide = returns.pivot(index="signal", columns="month", values="ret").T
    for name, signal in FACTOR_SIGNALS.items():
        out[name] = wide[signal]
    return out.dropna().sort_index()


def adjust(panel: pd.DataFrame, factors: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    """Each signal's return minus its own factor exposure, keeping its intercept and period shifts.

    For each signal: regress its return on a constant, the `extra` columns (the period dummies) and
    the factors, then subtract only the factor part. Including the dummies means a fall in the
    average return after publication can't leak into the factor loadings. A signal that is itself a
    factor proxy isn't regressed on its own return. Months without factor data are dropped.
    """
    own = {sig: name for name, sig in FACTOR_SIGNALS.items()}
    d = panel.join(factors, on="month", how="inner")
    parts = []
    for signal, g in d.groupby("signal", sort=True):
        use = [f for f in FACTORS if f != own.get(signal)]
        X = sm.add_constant(g[[*extra, *use]].to_numpy(dtype=float), has_constant="add")
        if len(g) <= X.shape[1] + 12:
            continue  # too few months to estimate the loadings
        beta = np.linalg.lstsq(X, g["ret"].to_numpy(dtype=float), rcond=None)[0]
        loadings = beta[1 + len(extra) :]
        g = g.copy()
        g["ret"] = g["ret"] - g[use].to_numpy(dtype=float) @ loadings
        parts.append(g)
    return pd.concat(parts, ignore_index=True)[panel.columns]
