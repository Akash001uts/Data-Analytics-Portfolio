"""Split each signal's history into the paper's sample, the gap before publication, and after it.

For a paper that used data from `sample_start` to `sample_end` and came out in `pub_year`:

- `in_sample`: years sample_start to sample_end (what the authors saw);
- `post_sample`: after sample_end, up to and including pub_year (out of sample, but nobody knew);
- `post_pub`: after pub_year (the anomaly is public);
- `pre_sample`: anything before sample_start (OSAP sometimes goes further back than the paper).

I work in whole years because the publication year is all SignalDoc gives. Counting the whole
publication year as "before publication" is the cautious choice: it can only make the drop after
publication look smaller.

Decay compares post_sample and post_pub with in_sample. If returns already fall in post_sample,
that's a sign the original result was partly luck or data mining; any extra fall in post_pub is
what's left for investors trading it away.
"""

import numpy as np
import pandas as pd

PRE_SAMPLE, IN_SAMPLE, POST_SAMPLE, POST_PUB = "pre_sample", "in_sample", "post_sample", "post_pub"
PERIODS = (PRE_SAMPLE, IN_SAMPLE, POST_SAMPLE, POST_PUB)


def assign(returns: pd.DataFrame, doc: pd.DataFrame) -> pd.DataFrame:
    """Add `year`, `event_year` (years since publication) and `period` to each signal-month row."""
    meta = doc.loc[returns["signal"], ["pub_year", "sample_start", "sample_end"]].to_numpy()
    pub, start, end = meta[:, 0], meta[:, 1], meta[:, 2]
    year = returns["month"].dt.year.to_numpy()
    period = np.select(
        [year < start, year <= end, year <= pub],
        [PRE_SAMPLE, IN_SAMPLE, POST_SAMPLE],
        default=POST_PUB,
    )
    out = returns.copy()
    out["year"] = year
    out["event_year"] = year - pub
    out["period"] = pd.Categorical(period, categories=PERIODS)
    return out


def in_sample_stats(panel: pd.DataFrame) -> pd.DataFrame:
    """Per signal: months, mean (% a month), standard deviation and t-stat in the paper's sample.

    Signals with no in-sample months (OSAP's data starts after the paper's sample ended) get n = 0
    and NaNs.
    """
    ins = panel[panel["period"] == IN_SAMPLE].groupby("signal")["ret"]
    stats = pd.DataFrame({"n": ins.size(), "mean": ins.mean(), "sd": ins.std(ddof=1)})
    stats = stats.reindex(panel["signal"].unique()).sort_index()
    stats["n"] = stats["n"].fillna(0).astype(int)
    stats["t"] = stats["mean"] / (stats["sd"] / np.sqrt(stats["n"]))
    return stats


def scalable(stats: pd.DataFrame, t_min: float = 1.96) -> pd.Index:
    """Signals whose in-sample mean is positive and significant, so scaling by it makes sense.

    Scaling by a mean near zero (or below it) would blow a signal's returns up and let it dominate
    the pooled estimate, so the scaled analysis only uses signals that clearly worked in the
    paper's own sample.
    """
    ok = (stats["n"] > 1) & (stats["mean"] > 0) & (stats["t"] > t_min)
    return stats.index[ok]


def scale(panel: pd.DataFrame, stats: pd.DataFrame, signals: pd.Index) -> pd.DataFrame:
    """Rows for `signals` only, with `ret_scaled` = return / that signal's in-sample mean.

    A value of 1 means "as good as in the paper's sample"; 0.4 means 60% of it is gone. Only
    in-sample months feed the denominator, so nothing after the paper's sample can leak into it.
    """
    out = panel[panel["signal"].isin(signals)].copy()
    out["ret_scaled"] = out["ret"] / out["signal"].map(stats["mean"])
    return out
