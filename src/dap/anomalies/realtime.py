"""What an investor could really have earned, against what a hindsight backtest says they'd earn.

Three equal-weighted portfolios of anomaly long-short returns, rebalanced monthly:

- `hindsight`: every anomaly whose t-stat over the whole 1926-2025 sample is above 2, held from
  its first month of data. This is the classic overfit backtest: it picks winners using the
  future, and holds anomalies before anyone had written about them;
- `hindsight_published`: the same anomalies, but each held only after it was published. It still
  picks with the future, so the gap from `hindsight` is the cost of not knowing about anomalies
  early;
- `realtime`: each month, every anomaly that was already published (year > publication year) and
  whose t-stat on the months before this one is above 2. Nothing here uses information from this
  month or later, and nothing uses OSAP's after-the-fact replication labels.

A signal needs a return last month to be held this month. If it has no return this month (its data
stops), it's dropped and the rest are reweighted; that only uses whether the number exists, not
its value.
"""

import numpy as np
import pandas as pd

from dap.common.seeds import SEED

T_ENTRY = 2.0
MIN_HISTORY = 36  # months of returns before a trailing t-stat counts
MIN_SIGNALS = 10  # evaluation starts the first January the real-time portfolio holds this many
BLOCK = 12  # mean block length (months) for the stationary bootstrap
N_BOOT = 2000
PORTFOLIOS = ("hindsight", "hindsight_published", "realtime")


def wide(returns: pd.DataFrame) -> pd.DataFrame:
    """Months x signals, on a complete monthly index (gaps stay NaN)."""
    r = returns.pivot(index="month", columns="signal", values="ret").sort_index()
    full = pd.period_range(r.index.min(), r.index.max(), freq="M")
    return r.reindex(full)


def trailing_t(R: pd.DataFrame, min_history: int = MIN_HISTORY) -> pd.DataFrame:
    """At each month, each signal's t-stat over all earlier months (this month excluded)."""
    x = R.shift(1)
    n = x.notna().cumsum()
    s1 = x.fillna(0).cumsum()
    s2 = (x**2).fillna(0).cumsum()
    mean = s1 / n
    var = (s2 - n * mean**2) / (n - 1)
    t = mean / np.sqrt(var / n)
    return t.where(n >= min_history)


def published(R: pd.DataFrame, pub_year: pd.Series) -> pd.DataFrame:
    """True once the calendar year is after the publication year (the same rule as post_pub)."""
    years = np.asarray(R.index.year)[:, None]
    return pd.DataFrame(years > pub_year.reindex(R.columns).to_numpy()[None, :], R.index, R.columns)


def full_sample_t(R: pd.DataFrame) -> pd.Series:
    return R.mean() / (R.std(ddof=1) / np.sqrt(R.count()))


def holdings(R: pd.DataFrame, pub_year: pd.Series) -> dict[str, pd.DataFrame]:
    """Which signals each portfolio holds in each month (True/False)."""
    alive = R.shift(1).notna()
    pub = published(R, pub_year)
    picked = full_sample_t(R) > T_ENTRY
    hind = alive & picked.reindex(R.columns).to_numpy()[None, :]
    return {
        "hindsight": hind,
        "hindsight_published": hind & pub,
        "realtime": alive & pub & (trailing_t(R) > T_ENTRY),
    }


def portfolio_returns(R: pd.DataFrame, held: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Equal-weighted return (% a month) and the number of signals with a return that month."""
    r = R.where(held)
    return r.mean(axis=1), r.notna().sum(axis=1)


def window_start(count: pd.Series, min_signals: int = MIN_SIGNALS) -> pd.Period:
    """The first January on or after the real-time portfolio first holds enough signals."""
    first = count.index[count >= min_signals][0]
    return first if first.month == 1 else pd.Period(f"{first.year + 1}-01", "M")


def sharpe(x: np.ndarray) -> float:
    return float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(12))


def stationary_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """One Politis-Romano stationary bootstrap resample of 0..n-1 (blocks of random length)."""
    starts = rng.integers(0, n, size=n)
    new_block = rng.random(n) < 1 / block
    idx = np.empty(n, dtype=np.int64)
    idx[0] = starts[0]
    for i in range(1, n):
        idx[i] = starts[i] if new_block[i] else (idx[i - 1] + 1) % n
    return idx


def paired_bootstrap(
    series: pd.DataFrame, n_boot: int = N_BOOT, block: int = BLOCK, seed: int = SEED
) -> tuple[dict, dict]:
    """Sharpe ratio intervals for each column, and for each pairwise difference.

    Paired: every portfolio is resampled on the same blocks of months, so the interval on a
    difference reflects how the portfolios move together. Blocks keep runs of neighbouring months,
    because anomaly returns are autocorrelated.
    """
    rng = np.random.default_rng(seed)
    x = series.to_numpy(dtype=float)
    names = list(series.columns)
    boots = np.empty((n_boot, len(names)))
    for b in range(n_boot):
        s = x[stationary_indices(len(x), block, rng)]
        boots[b] = s.mean(axis=0) / s.std(axis=0, ddof=1) * np.sqrt(12)
    est = {n: sharpe(x[:, i]) for i, n in enumerate(names)}

    def interval(e, v):
        lo, hi = np.percentile(v, [2.5, 97.5])
        return {"estimate": e, "ci_low": float(lo), "ci_high": float(hi)}

    single = {n: interval(est[n], boots[:, i]) for i, n in enumerate(names)}
    diffs = {}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i < j:
                diffs[f"{a} minus {b}"] = interval(est[a] - est[b], boots[:, i] - boots[:, j])
    return single, diffs


def compare(returns: pd.DataFrame, pub_year: pd.Series) -> dict:
    """Run all three portfolios over the same window and summarise them."""
    R = wide(returns)
    held = holdings(R, pub_year)
    rets, counts = {}, {}
    for name in PORTFOLIOS:
        rets[name], counts[name] = portfolio_returns(R, held[name])
    start = window_start(counts["realtime"])
    series = pd.DataFrame(rets).loc[start:].dropna()
    single, diffs = paired_bootstrap(series)
    growth = (1 + series / 100).cumprod()
    year_end = growth[growth.index.month == 12]
    out = {
        "window": [str(series.index.min()), str(series.index.max())],
        "months": int(len(series)),
        "portfolios": {},
        "sharpe_differences": diffs,
        "growth_of_1": {
            "years": [int(y) for y in year_end.index.year],
            **{n: [float(v) for v in year_end[n]] for n in PORTFOLIOS},
        },
    }
    for name in PORTFOLIOS:
        s = series[name]
        c = counts[name].loc[series.index]
        out["portfolios"][name] = {
            "mean": float(s.mean()),
            "sd": float(s.std(ddof=1)),
            "sharpe": single[name],
            "signals_average": float(c.mean()),
            "signals_first_month": int(c.iloc[0]),
            "signals_last_month": int(c.iloc[-1]),
            "ever_held": int(held[name].loc[series.index].any().sum()),
        }
    return out
