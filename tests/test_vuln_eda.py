"""Tests for the CNA name merge and the exploration notebook's tables, on small made-up frames."""

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from dap.vuln import eda
from dap.vuln.cna import normalise, normalise_cna


@pytest.mark.parametrize(
    "assigner, short",
    [
        ("secure@microsoft.com", "microsoft"),
        ("chrome-cve-admin@google.com", "chrome"),
        ("security@android.com", "google_android"),
        ("product-security@apple.com", "apple"),
        ("cve@mitre.org", "mitre"),
        ("psirt@us.ibm.com", "ibm"),
        ("vultures@jpcert.or.jp", "jpcert"),
        ("psirt@fortinet.com", "fortinet"),
        ("Microsoft", "microsoft"),
        ("@huntr_ai", "@huntr_ai"),
        (None, None),
        ("", None),
    ],
)
def test_normalise_cna(assigner, short):
    assert normalise_cna(assigner) == short


def test_v4_and_v5_names_merge():
    s = pd.Series(["secure@microsoft.com", "microsoft", None])
    assert normalise(s).tolist()[:2] == ["microsoft", "microsoft"]


def _frame():
    """Ten CVEs: train and test, both labels, one zero-day, one old exploit given a CVE late."""
    rows = [
        # cve, published, split, kev_lag, edb_lag, cvss, assigner, exploit_ref
        ("CVE-2023-0001", "2023-01-05", "train", 0, None, None, "apple", False),
        ("CVE-2023-0002", "2023-02-05", "train", 40, None, 9.8, "microsoft", False),
        ("CVE-2023-0003", "2023-03-05", "train", None, 3, 5.0, "cve@mitre.org", True),
        ("CVE-2023-0004", "2023-04-05", "train", None, 30, None, "mitre", False),
        ("CVE-2023-0005", "2023-05-05", "train", None, None, 7.5, "microsoft", False),
        ("CVE-2023-0006", "2023-06-05", "train", None, None, 2.0, "cisco", False),
        ("CVE-2025-0001", "2025-03-01", "test", -2, None, 9.1, "fortinet", False),
        ("CVE-2025-0002", "2025-03-01", "test", None, -4000, None, "vulncheck", False),
        ("CVE-2025-0003", "2025-04-01", "test", None, None, 4.0, "vulncheck", False),
        ("CVE-2025-0004", "2025-05-01", "test", 500, None, None, "apple", False),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "cve",
            "published",
            "split",
            "kev_lag_days",
            "edb_lag_days",
            "cvss_score",
            "assigner",
            "exploit_ref_at_publication",
        ],
    )
    df["kev_lag_days"] = df.kev_lag_days.astype("Int64")
    df["edb_lag_days"] = df.edb_lag_days.astype("Int64")
    df["kev_365"] = df.kev_lag_days.le(365).fillna(False).astype(bool)
    df["kev_within_7d"] = df.kev_lag_days.le(7).fillna(False).astype(bool)
    df["edb_365"] = df.edb_lag_days.le(365).fillna(False).astype(bool)
    df["edb_within_7d"] = df.edb_lag_days.le(7).fillna(False).astype(bool)
    df["kev_eligible"] = True
    df["edb_eligible"] = True
    df["cna"] = normalise(df.assigner)
    df["year"] = df.published.str[:4]
    df["has_cvss"] = df.cvss_score.notna()
    df["source_format"] = "v5"
    df["cvss_version"] = df.cvss_score.map(lambda s: None if pd.isna(s) else "3.1")
    df["cvss_v4_score"] = None
    df["edb_first_date"] = None
    return df


def test_base_rates_count_positives_and_fast_ones():
    r = eda.base_rates(_frame()).set_index(["label", "year"])
    assert r.loc[("kev", "2023"), "positives"] == 2
    assert r.loc[("kev", "2023"), "within_7d"] == 1
    assert r.loc[("kev", "2023"), "per_1000"] == pytest.approx(1000 * 2 / 6)
    # the KEV entry added after 500 days isn't a positive
    assert r.loc[("kev", "2025"), "positives"] == 1


def test_known_at_disclosure():
    k = eda.known_at_disclosure(_frame())
    assert k.loc[("kev", "train"), "within_7d"] == 1
    assert k.loc[("kev", "test"), "at_or_before_publication"] == 1
    assert k.loc[("edb", "train"), "linked_at_publication"] == 1
    assert k.loc[("edb", "train"), "either"] == 1


def test_old_exploits_given_a_cve_late_are_counted():
    o = eda.edb_old_exploits(_frame())
    assert o.loc["test", "over_a_year_before"] == 1
    assert o.loc["test", "top_cna_of_those"] == "vulncheck"
    assert o.loc["train", "over_a_year_before"] == 0


def test_cvss_bands_keep_no_score_as_a_band():
    train = _frame().query("split == 'train'")
    t = eda.rate_by_cvss(train, "kev_365")
    assert t.loc["No CNA score", "cves"] == 2
    assert t.loc["Critical (9-10)", "positives"] == 1
    assert t.loc["Low (under 4)", "cves"] == 1
    assert t.cves.sum() == len(train)


def test_concentration_merges_cna_names():
    train = _frame().query("split == 'train'")
    c = eda.concentration(train, "edb_365")
    assert c.loc["mitre", "cves"] == 2
    assert c.loc["mitre", "pct_of_positives"] == pytest.approx(100)


def test_lag_buckets_cover_every_lag():
    lags = pd.Series([-30, 0, 3, 20, 60, 200, 900], dtype=float)
    b = pd.Series(eda.bucket_lags(lags))
    assert b.notna().all()
    assert b.iloc[0] == "Before publication"
    assert b.iloc[-1] == "Over a year"


def test_charts_draw():
    df = _frame()
    eda.base_rate_chart(eda.base_rates(df))
    eda.concentration_chart(eda.concentration(df, "kev_365"), "t")
