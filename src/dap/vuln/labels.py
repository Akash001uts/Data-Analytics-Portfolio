"""The two labels and the time split.

- Exploited in the wild: added to CISA's KEV catalogue within 365 days of publication. KEV started
  in November 2021, so only CVEs published from KEV_START count; for earlier ones "not in KEV within
  a year" mostly means "KEV didn't exist yet".
- Public exploit code: an Exploit-DB entry within 365 days of publication, from EDB_START.

Every CVE needs a full year of follow-up, so nothing published after FOLLOW_UP_END is labelled.
"""

import json
from pathlib import Path

import pandas as pd

SNAPSHOT = "2026-12-05"  # the day the sources were pinned (see data/vuln_manifest.yaml)
WINDOW_DAYS = 365
FAST_DAYS = 7  # added to KEV within a week of publication: "already exploited when disclosed"
EDB_START = "2020-01-01"
KEV_START = "2021-11-01"
FOLLOW_UP_END = "2025-12-04"  # SNAPSHOT minus 366 days, so every labelled CVE has a full year
TRAIN_END = "2024-06-30"
VALIDATE_END = "2024-12-31"


def read_kev(path: Path) -> pd.DataFrame:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    df = pd.DataFrame(doc["vulnerabilities"])
    out = pd.DataFrame(
        {
            "cve": df.cveID.str.strip(),
            "kev_date_added": pd.to_datetime(df.dateAdded).dt.date.astype(str),
            "kev_ransomware": df.knownRansomwareCampaignUse.eq("Known"),
        }
    )
    return out.drop_duplicates("cve").sort_values("cve").reset_index(drop=True)


def read_exploitdb(path: Path) -> pd.DataFrame:
    """Earliest Exploit-DB publication date per CVE. One exploit can list several CVEs in
    `codes`."""
    df = pd.read_csv(path, usecols=["id", "codes", "date_published"], dtype=str)
    df = df.dropna(subset=["codes", "date_published"])
    df["cve"] = df.codes.str.split(";")
    df = df.explode("cve")
    df["cve"] = df.cve.str.strip().str.upper()
    df = df[df.cve.str.match(r"^CVE-\d{4}-\d{4,}$")]
    out = df.groupby("cve", as_index=False).date_published.min()
    return out.rename(columns={"date_published": "edb_first_date"}).sort_values("cve")


def _lag(later: pd.Series, published: pd.Series) -> pd.Series:
    return (pd.to_datetime(later) - pd.to_datetime(published)).dt.days.astype("Int64")


def split_for(published: pd.Series) -> pd.Series:
    p = published.astype(str)
    out = pd.Series("out", index=published.index)
    out[p <= TRAIN_END] = "train"
    out[(p > TRAIN_END) & (p <= VALIDATE_END)] = "validate"
    out[(p > VALIDATE_END) & (p <= FOLLOW_UP_END)] = "test"
    out[published.isna() | (p > FOLLOW_UP_END)] = "out"
    return out


def add_labels(cves: pd.DataFrame, kev: pd.DataFrame, edb: pd.DataFrame) -> pd.DataFrame:
    """`cves` needs `cve` and `published` (YYYY-MM-DD). Adds lags, labels, eligibility and split."""
    df = cves.merge(kev, on="cve", how="left").merge(edb, on="cve", how="left")
    df["kev_ransomware"] = df.kev_ransomware.fillna(False).astype(bool)
    df["kev_lag_days"] = _lag(df.kev_date_added, df.published)
    df["edb_lag_days"] = _lag(df.edb_first_date, df.published)
    df["kev_365"] = df.kev_lag_days.le(WINDOW_DAYS).fillna(False).astype(bool)
    df["kev_within_7d"] = df.kev_lag_days.le(FAST_DAYS).fillna(False).astype(bool)
    df["edb_365"] = df.edb_lag_days.le(WINDOW_DAYS).fillna(False).astype(bool)
    df["edb_within_7d"] = df.edb_lag_days.le(FAST_DAYS).fillna(False).astype(bool)
    p = df.published.astype(str)
    labelled = df.published.notna() & (p <= FOLLOW_UP_END)
    df["edb_eligible"] = labelled & (p >= EDB_START)
    df["kev_eligible"] = labelled & (p >= KEV_START)
    df["split"] = split_for(df.published)
    return df
