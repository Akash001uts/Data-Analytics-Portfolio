"""The statistics: replication check, decay regressions, event-time averages and multiple testing.

Every function takes the tidy panel from `periods.assign` (one row per signal and month), so the
tests can feed it made-up signals with a known answer.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from dap.anomalies.periods import IN_SAMPLE, POST_PUB, POST_SAMPLE

HLZ_T = 3.0  # Harvey, Liu and Zhu (2016): the t-stat a new factor should clear after data mining
ALPHA = 0.05
DK_LAGS = 12  # Driscoll-Kraay: allow a year of serial correlation in the cross-month errors
EVENT_YEARS = (-10, 15)
ANALYSED = (IN_SAMPLE, POST_SAMPLE, POST_PUB)  # pre_sample months stay out of the decay analysis


def _t(x: pd.Series) -> float:
    n = x.count()
    if n < 2:
        return float("nan")
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(n)))


def by_period(panel: pd.DataFrame) -> pd.DataFrame:
    """Per signal: months, mean (% a month) and t-stat in each period, side by side."""
    g = panel.groupby(["signal", "period"], observed=False)["ret"]
    long = pd.DataFrame({"n": g.count(), "mean": g.mean(), "t": g.apply(_t)}).reset_index()
    wide = long.pivot(index="signal", columns="period", values=["n", "mean", "t"])
    wide.columns = [f"{stat}_{period}" for stat, period in wide.columns]
    for c in wide.columns:
        if c.startswith("n_"):
            wide[c] = wide[c].fillna(0).astype(int)
    return wide.sort_index()


def replication(doc: pd.DataFrame, stats: pd.DataFrame) -> dict:
    """How closely my in-sample mean and t-stat match what each paper reported."""
    both = doc[["paper_return", "paper_t"]].join(stats[["mean", "t"]], how="inner")
    ret = both.dropna(subset=["paper_return", "mean"])
    t = both.dropna(subset=["paper_t", "t"])
    return {
        "signals": int(len(both)),
        "with_paper_return": int(len(ret)),
        "with_paper_t": int(len(t)),
        "return_correlation": float(ret["paper_return"].corr(ret["mean"])),
        "t_correlation": float(t["paper_t"].corr(t["t"])),
        "median_return_ratio": float((ret["mean"] / ret["paper_return"]).median()),
        "median_t_ratio": float((t["t"] / t["paper_t"]).median()),
        "share_t_above_1_96": float((both["t"] > 1.96).mean()),
        "count_t_above_1_96": int((both["t"] > 1.96).sum()),
    }


def _month_codes(months: pd.Series) -> np.ndarray:
    """0, 1, 2, ... in calendar order (statsmodels needs non-negative group codes)."""
    codes, _ = pd.factorize(np.asarray(months.array.asi8), sort=True)
    return codes


def fe_ols(df: pd.DataFrame, y: str, xs: list[str], maxlags: int = DK_LAGS) -> dict:
    """OLS with signal fixed effects (by demeaning within signal), two kinds of standard error.

    - clustered by month, because anomalies move together in the same month;
    - Driscoll-Kraay (sum the scores within each month, then HAC across months), which also allows
      for errors that persist from one month to the next.

    statsmodels doesn't know about the absorbed fixed effects, so its degrees of freedom are off by
    the number of signals. With tens of thousands of rows that changes nothing at the precision
    I report.
    """
    d = df[["signal", "month", y, *xs]].dropna().sort_values(["month", "signal"])
    out = {"observations": int(len(d)), "signals": int(d["signal"].nunique())}
    if out["signals"] < 2:
        return out  # nothing to estimate (a robustness subset can come out empty)
    cols = [y, *xs]
    dm = d[cols] - d.groupby("signal")[cols].transform("mean")
    model = sm.OLS(dm[y].to_numpy(), dm[xs].to_numpy())
    month = _month_codes(d["month"])
    clustered = model.fit(cov_type="cluster", cov_kwds={"groups": month})
    dk = model.fit(cov_type="hac-groupsum", cov_kwds={"time": month, "maxlags": maxlags})
    for i, x in enumerate(xs):
        out[x] = {
            "coef": float(clustered.params[i]),
            "se_month_cluster": float(clustered.bse[i]),
            "t_month_cluster": float(clustered.tvalues[i]),
            "se_driscoll_kraay": float(dk.bse[i]),
            "t_driscoll_kraay": float(dk.tvalues[i]),
        }
    return out


def decay_frame(panel: pd.DataFrame, y: str = "ret") -> pd.DataFrame:
    d = panel[panel["period"].isin(ANALYSED)].copy()
    d["post_sample"] = (d["period"] == POST_SAMPLE).astype(float)
    d["post_pub"] = (d["period"] == POST_PUB).astype(float)
    # calendar time in decades, for the "is it just markets getting more efficient?" check
    d["decade"] = (d["month"].dt.year - 2000) / 10
    return d


def decay(panel: pd.DataFrame, y: str) -> dict:
    """Change in returns after the sample and after publication, relative to in-sample."""
    return fe_ols(decay_frame(panel), y, ["post_sample", "post_pub"])


def decay_with_trend(panel: pd.DataFrame, y: str) -> dict:
    return fe_ols(decay_frame(panel), y, ["post_sample", "post_pub", "decade"])


def event_time(scaled: pd.DataFrame, years: tuple[int, int] = EVENT_YEARS) -> list[dict]:
    """Average scaled return by years relative to publication, across signals.

    Each signal counts once per year (its mean over that year's months), so long-lived signals
    don't dominate. The interval is +/- 1.96 standard errors across signals.
    """
    d = scaled[scaled["period"].isin(ANALYSED)]
    d = d[d["event_year"].between(*years)]
    per = d.groupby(["event_year", "signal"])["ret_scaled"].mean()
    g = per.groupby(level="event_year")
    out = []
    for year, vals in g:
        se = vals.std(ddof=1) / np.sqrt(len(vals))
        out.append(
            {
                "event_year": int(year),
                "mean": float(vals.mean()),
                "ci_low": float(vals.mean() - 1.96 * se),
                "ci_high": float(vals.mean() + 1.96 * se),
                "signals": int(len(vals)),
            }
        )
    return out


def two_sided_p(t: pd.Series) -> np.ndarray:
    return 2 * norm.sf(np.abs(t.to_numpy(dtype=float)))


def multiple_testing(t: pd.Series, alpha: float = ALPHA) -> dict:
    """How many t-stats survive each bar. Uses a normal approximation (hundreds of months each)."""
    t = t.dropna()
    p = two_sided_p(t)
    out = {
        "signals": int(len(t)),
        "t_above_1_96": int((t > 1.96).sum()),
        "t_above_3": int((t > HLZ_T).sum()),
    }
    for method, name in (
        ("holm", "holm"),
        ("fdr_bh", "benjamini_hochberg"),
        ("fdr_by", "benjamini_yekutieli"),
    ):
        reject, *_ = multipletests(p, alpha=alpha, method=method)
        # a signal only counts if it's significant in its predicted (positive) direction
        out[name] = int((reject & (t.to_numpy() > 0)).sum())
    return out


def survival(per: pd.DataFrame, signals: pd.Index) -> dict:
    """For the scalable signals: how much of each in-sample return is left after publication."""
    s = per.loc[signals]
    has_post = s[s["n_post_pub"] >= 24]  # at least two years after publication
    retention = has_post["mean_post_pub"] / has_post["mean_in_sample"]
    return {
        "signals": int(len(s)),
        "with_two_years_post_publication": int(len(has_post)),
        "retention_median": float(retention.median()),
        "retention_quartiles": [float(retention.quantile(0.25)), float(retention.quantile(0.75))],
        "post_pub_mean_negative": int((has_post["mean_post_pub"] < 0).sum()),
        "post_pub_t_above_1_96": int((has_post["t_post_pub"] > 1.96).sum()),
        "post_sample_t_above_1_96": int((s["t_post_sample"] > 1.96).sum()),
        "average_in_sample_mean": float(has_post["mean_in_sample"].mean()),
        "average_post_pub_mean": float(has_post["mean_post_pub"].mean()),
    }
