"""Tables and charts for the exploration notebook (01_explore.ipynb).

Anything that relates a feature to a label is meant to be run on the training split only, so the
exploration doesn't shape the models with the validate or test years.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dap.common import paths
from dap.common.plotting import BLUE_RAMP, CATEGORICAL, TEXT_SECONDARY
from dap.vuln import cna, labels

COLUMNS = [
    "cve",
    "source_format",
    "published",
    "date_public",
    "assigner",
    "cvss_version",
    "cvss_score",
    "cvss_vector",
    "cvss_v4_score",
    "split",
    "kev_eligible",
    "kev_date_added",
    "kev_lag_days",
    "kev_365",
    "kev_within_7d",
    "edb_eligible",
    "edb_first_date",
    "edb_lag_days",
    "edb_365",
    "edb_within_7d",
    "exploit_ref_at_publication",
]

# label key -> (eligible column, positive column, within-7-days column, display name)
LABELS = {
    "kev": ("kev_eligible", "kev_365", "kev_within_7d", "In KEV within a year"),
    "edb": ("edb_eligible", "edb_365", "edb_within_7d", "Exploit-DB entry within a year"),
}
SPLITS = ["train", "validate", "test"]
CVSS_BANDS = [(0.0, 4.0, "Low (under 4)"), (4.0, 7.0, "Medium (4-6.9)"), (7.0, 9.0, "High (7-8.9)")]
CVSS_BANDS += [(9.0, 10.01, "Critical (9-10)")]
LAG_BUCKETS = [
    (-10_000, -1, "Before publication"),
    (0, 0, "Same day"),
    (1, 7, "1-7 days"),
    (8, 30, "8-30 days"),
    (31, 90, "31-90 days"),
    (91, 365, "91-365 days"),
    (366, 100_000, "Over a year"),
]


def load(path: Path | None = None) -> pd.DataFrame:
    """The CVE table with only the columns the notebook needs, plus `cna` and `year`."""
    path = path or paths.processed_dir() / "vuln" / "cves.parquet"
    df = pd.read_parquet(path, columns=COLUMNS)
    df["cna"] = cna.normalise(df.assigner)
    df["year"] = df.published.str[:4]
    df["has_cvss"] = df.cvss_score.notna()
    return df


def eligible(df: pd.DataFrame, label: str, split: str | None = None) -> pd.DataFrame:
    out = df[df[LABELS[label][0]]]
    return out if split is None else out[out.split == split]


def per_1000(positives: int | float, n: int | float) -> float:
    return 1000 * positives / n if n else np.nan


def base_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Positives and rate per 1,000 CVEs by publication year, for each label."""
    rows = []
    for key, (elig, pos, fast, _) in LABELS.items():
        e = df[df[elig]]
        for year, g in e.groupby("year"):
            n, p = len(g), int(g[pos].sum())
            f = int((g[pos] & g[fast]).sum())
            rows.append(
                {
                    "label": key,
                    "year": year,
                    "cves": n,
                    "positives": p,
                    "within_7d": f,
                    "after_7d": p - f,
                    "per_1000": per_1000(p, n),
                    "after_7d_per_1000": per_1000(p - f, n - f),
                }
            )
    return pd.DataFrame(rows)


def base_rate_chart(rates: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, (key, (_, _, _, name)) in zip(axes, LABELS.items(), strict=True):
        r = rates[rates.label == key].set_index("year")
        x = np.arange(len(r))
        fast = 1000 * r.within_7d / r.cves
        slow = 1000 * r.after_7d / r.cves
        ax.bar(x, fast, color=BLUE_RAMP[5], label="Within 7 days of publication")
        ax.bar(x, slow, bottom=fast, color=BLUE_RAMP[2], label="After day 7")
        ax.set_xticks(x, [f"{y}*" if key == "kev" and y == "2021" else y for y in r.index])
        ax.set_title(name)
        ax.set_ylabel("Per 1,000 CVEs published")
        ax.grid(axis="x", visible=False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower right", ncol=2, bbox_to_anchor=(1, -0.06))
    fig.text(0.01, -0.04, "* KEV: November and December 2021 only", color=TEXT_SECONDARY)
    fig.tight_layout()
    return fig


def bucket_lags(lags: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=lags.index, dtype="object")
    for lo, hi, name in LAG_BUCKETS:
        out[lags.between(lo, hi)] = name
    return pd.Categorical(out, [b[2] for b in LAG_BUCKETS], ordered=True)


def kev_lag_table(df: pd.DataFrame) -> pd.DataFrame:
    """Every KEV-eligible CVE that's in KEV at all, by time from publication to KEV addition and
    by record format."""
    k = df[df.kev_eligible & df.kev_lag_days.notna()].copy()
    k["bucket"] = bucket_lags(k.kev_lag_days.astype(float))
    t = pd.crosstab(k.bucket, k.source_format, margins=True, margins_name="all")
    return t.drop(index="all")


def kev_lag_chart(table: pd.DataFrame) -> plt.Figure:
    shares = table.div(table.sum())
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(shares))
    h = 0.38
    for i, (fmt, name) in enumerate([("v4", "v4 records (2021-2023)"), ("v5", "v5 (2023 on)")]):
        if fmt in shares:
            ax.barh(y + (i - 0.5) * h, 100 * shares[fmt], h, color=CATEGORICAL[i], label=name)
    ax.set_yticks(y, shares.index)
    ax.invert_yaxis()
    ax.set_xlabel("Share of KEV entries (%)")
    ax.set_title("How long after publication did CISA add it to KEV?")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def known_at_disclosure(df: pd.DataFrame) -> pd.DataFrame:
    """For each label and split: positives, how many were already known within 7 days, and (for
    Exploit-DB) how many already linked to an exploit archive in the as-published record."""
    rows = []
    for key, (_, pos, fast, _) in LABELS.items():
        for split in SPLITS:
            e = eligible(df, key, split)
            p = e[e[pos]]
            row = {
                "label": key,
                "split": split,
                "positives": len(p),
                "within_7d": int(p[fast].sum()),
                "at_or_before_publication": int((p[f"{key}_lag_days"] <= 0).sum() if len(p) else 0),
            }
            if key == "edb":
                row["linked_at_publication"] = int(p.exploit_ref_at_publication.sum())
                row["either"] = int((p[fast] | p.exploit_ref_at_publication).sum())
            row["share_within_7d"] = row["within_7d"] / len(p) if len(p) else np.nan
            rows.append(row)
    return pd.DataFrame(rows).set_index(["label", "split"])


def edb_monthly(df: pd.DataFrame, start: str = "2020-01") -> pd.Series:
    """CVEs getting their first Exploit-DB entry, by month of that entry."""
    m = df.edb_first_date.dropna().str[:7]
    counts = m[m >= start].value_counts().sort_index()
    full = pd.period_range(counts.index.min(), counts.index.max(), freq="M").astype(str)
    return counts.reindex(full, fill_value=0)


def edb_monthly_chart(monthly: pd.Series) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    x = pd.PeriodIndex(monthly.index, freq="M").to_timestamp()
    ax.bar(x, monthly.values, width=25, color=BLUE_RAMP[4])
    spans = [
        ("2024-07-01", "2024-12-31", CATEGORICAL[1], "Validate (published)"),
        ("2025-01-01", labels.FOLLOW_UP_END, CATEGORICAL[2], "Test (published)"),
    ]
    for start, end, colour, name in spans:
        ax.axvspan(
            pd.Timestamp(start), pd.Timestamp(end), color=colour, alpha=0.15, lw=0, label=name
        )
    ax.legend(loc="upper right")
    ax.set_title("CVEs getting their first Exploit-DB entry, by month")
    ax.set_ylabel("CVEs")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def cvss_coverage_by_year(df: pd.DataFrame) -> pd.DataFrame:
    g = df[df.year >= "2020"].groupby("year")
    return pd.DataFrame(
        {
            "cves": g.size(),
            "any_cna_cvss": g.has_cvss.mean(),
            "v3": g.cvss_version.apply(lambda s: s.isin(["3.0", "3.1"]).mean()),
            "v4_only": g.cvss_version.apply(lambda s: s.eq("4.0").mean()),
            "any_v4_score": g.cvss_v4_score.apply(lambda s: s.notna().mean()),
        }
    )


def by_cna(d: pd.DataFrame, pos: str | None = None) -> pd.DataFrame:
    g = d.groupby("cna")
    out = pd.DataFrame({"cves": g.size(), "cvss_pct": 100 * g.has_cvss.mean()})
    if pos:
        out["positives"] = g[pos].sum().astype(int)
        out["per_1000"] = 1000 * out.positives / out.cves
    return out.sort_values("cves", ascending=False)


def concentration(train: pd.DataFrame, pos: str, top: int = 15) -> pd.DataFrame:
    """CNAs ranked by positives, with their share of positives and of all CVEs."""
    t = by_cna(train, pos).sort_values(["positives", "cves"], ascending=False)
    t["pct_of_positives"] = 100 * t.positives / t.positives.sum()
    t["pct_of_cves"] = 100 * t.cves / t.cves.sum()
    t["cumulative_pct_of_positives"] = t.pct_of_positives.cumsum()
    return t.head(top)


def concentration_chart(conc: pd.DataFrame, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(conc) + 1.2))
    y = np.arange(len(conc))
    h = 0.4
    ax.barh(y - h / 2, conc.pct_of_positives, h, color=CATEGORICAL[1], label="of positives")
    ax.barh(y + h / 2, conc.pct_of_cves, h, color=CATEGORICAL[0], label="of all CVEs")
    ax.set_yticks(y, conc.index)
    ax.invert_yaxis()
    ax.set_xlabel("Share in the training split (%)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def cvss_band(scores: pd.Series) -> pd.Series:
    out = pd.Series("No CNA score", index=scores.index, dtype="object")
    for lo, hi, name in CVSS_BANDS:
        out[(scores >= lo) & (scores < hi)] = name
    order = ["No CNA score", *[b[2] for b in CVSS_BANDS]]
    return pd.Categorical(out, order, ordered=True)


def rate_by_cvss(
    train: pd.DataFrame, pos: str, exclude_cnas: set[str] | None = None
) -> pd.DataFrame:
    d = train if not exclude_cnas else train[~train.cna.isin(exclude_cnas)]
    band = cvss_band(d.cvss_score)
    g = d.groupby(band, observed=False)[pos]
    out = pd.DataFrame({"cves": g.size(), "positives": g.sum().astype(int)})
    out["per_1000"] = 1000 * out.positives / out.cves
    out.index.name = "cvss"
    return out


def cvss_rate_chart(tables: dict[str, pd.DataFrame], title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    first = next(iter(tables.values()))
    x = np.arange(len(first))
    w = 0.8 / len(tables)
    for i, (name, t) in enumerate(tables.items()):
        ax.bar(x + (i - (len(tables) - 1) / 2) * w, t.per_1000, w, color=CATEGORICAL[i], label=name)
    ax.set_xticks(x, first.index)
    ax.set_ylabel("Positives per 1,000 CVEs")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def never_scoring_cnas(train: pd.DataFrame, min_cves: int = 200, max_pct: float = 5) -> set:
    t = by_cna(train)
    return set(t[(t.cves >= min_cves) & (t.cvss_pct <= max_pct)].index)


def temporal_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """CVSS vectors that carry exploit code maturity (`E:`) at publication, by CNA and format."""
    has_e = df.cvss_vector.fillna("").str.contains(r"/E:[^X]", regex=True)
    d = df[has_e]
    t = d.groupby(["source_format", "cna"]).size().rename("vectors_with_E").reset_index()
    return t.sort_values("vectors_with_E", ascending=False)


def exploit_maturity(train: pd.DataFrame, pos: str, cna_name: str = "microsoft") -> pd.DataFrame:
    """For one CNA in the training split: positives by the `E:` value in its vector."""
    d = train[train.cna == cna_name]
    e = d.cvss_vector.fillna("").str.extract(r"/E:([A-Z])")[0].fillna("none")
    g = d.groupby(e)[pos]
    out = pd.DataFrame({"cves": g.size(), "positives": g.sum().astype(int)})
    out["per_1000"] = 1000 * out.positives / out.cves
    out.index.name = "E"
    return out


def v4_publication_gap(df: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """For v4 records that carry the vendor's own disclosure date: days from that date to the CVE
    List publication, by CNA."""
    v4 = df[(df.source_format == "v4") & df.date_public.notna()].copy()
    v4["gap"] = (
        pd.to_datetime(v4.published) - pd.to_datetime(v4.date_public.str[:10], errors="coerce")
    ).dt.days
    v4 = v4.dropna(subset=["gap"])
    g = v4.groupby("cna").gap
    out = pd.DataFrame(
        {
            "records": g.size(),
            "median_days": g.median(),
            "pct_over_7_days": g.apply(lambda s: 100 * (s > 7).mean()),
            "pct_over_30_days": g.apply(lambda s: 100 * (s > 30).mean()),
        }
    )
    return out.sort_values("records", ascending=False).head(top)


def negative_kev_lags(df: pd.DataFrame) -> pd.DataFrame:
    """KEV-eligible CVEs that CISA listed before they were published in the CVE List."""
    k = df[df.kev_eligible & (df.kev_lag_days < 0)]
    t = k.groupby(["source_format", "cna"]).agg(
        cves=("cve", "size"), median_days_early=("kev_lag_days", lambda s: -s.median())
    )
    return t.sort_values("cves", ascending=False)


def edb_old_exploits(df: pd.DataFrame) -> pd.DataFrame:
    """Exploit-DB positives whose exploit was public before the CVE existed, by split. A CVE
    assigned years later to an old exploit counts as a positive under the 365-day rule."""
    rows = []
    for split in SPLITS:
        p = eligible(df, "edb", split)
        p = p[p.edb_365]
        old = p[p.edb_lag_days < -365]
        rows.append(
            {
                "split": split,
                "positives": len(p),
                "exploit_before_cve": int((p.edb_lag_days < 0).sum()),
                "over_a_year_before": len(old),
                "top_cna_of_those": old.cna.mode().iat[0] if len(old) else None,
                "top_cna_count": int(old.cna.value_counts().iat[0]) if len(old) else 0,
            }
        )
    return pd.DataFrame(rows).set_index("split")
