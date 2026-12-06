"""`dap vuln build`: one table of CVEs as first published, with labels, plus the EPSS history.

Reads only local files (`dap vuln fetch` downloads everything first). Writes:
- data/processed/vuln/cves.parquet: one row per CVE, features from the as-published record, labels,
  eligibility, split, and the first EPSS score before any KEV listing
- data/processed/vuln/epss/: the EPSS history as Parquet, partitioned by year and month
- reports/vuln/data_summary.json: counts by publication year and split (committed), also written
  into the generated block of projects/vulnerability-exploitation/data.md
"""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from dap.common import paths
from dap.common.manifest import load_manifest
from dap.vuln import datamd, epss, gitwalk, history, labels, records
from dap.vuln.fetch import history_path

log = logging.getLogger(__name__)

AS_PUBLISHED_DAYS = 7  # a v5 record first committed more than a week after publication is flagged
# Exploit archives: a link to one in the as-published record means the exploit was already public.
# Packet Storm moved to packetstorm.news in 2024, and its old file host is packetstormsecurity.net.
EXPLOIT_DOMAINS = (
    "exploit-db.com",
    "packetstormsecurity.com",
    "packetstormsecurity.net",
    "packetstorm.news",
)


def has_exploit_ref(domains) -> bool:
    return any(d == x or d.endswith("." + x) for d in domains for x in EXPLOIT_DOMAINS)


def _parse_all(repo: Path, chosen: pd.DataFrame, fmt: str) -> pd.DataFrame:
    rows = []
    by_blob = dict.fromkeys(chosen.blob)
    for oid, data in gitwalk.iter_blobs(repo, by_blob):
        by_blob[oid] = records.parse(data, fmt)
    for cve, blob in zip(chosen.cve, chosen.blob, strict=True):
        rows.append({"cve": cve, **by_blob[blob]})
    return pd.DataFrame(rows, columns=["cve", *records.FIELDS, "parse_error"])


def _year_summary(df: pd.DataFrame) -> dict[str, Any]:
    out = {}
    for year, g in df.groupby(df.published.str[:4]):
        if year < "2020":
            continue
        kev = g[g.kev_eligible]
        out[year] = {
            "cves": len(g),
            "from_v4": int((g.source_format == "v4").sum()),
            "from_v5": int((g.source_format == "v5").sum()),
            "cna_cvss_share": round(float(g.cvss_score.notna().mean()), 4),
            "cna_cwe_share": round(float(g.cwe.map(len).gt(0).mean()), 4),
            "edb_365": int(g.edb_365[g.edb_eligible].sum()),
            "edb_365_within_7d": int((g.edb_365 & g.edb_within_7d)[g.edb_eligible].sum()),
            "edb_365_with_exploit_ref": int(
                (g.edb_365 & g.exploit_ref_at_publication)[g.edb_eligible].sum()
            ),
            "kev_eligible": len(kev),
            "kev_365": int(kev.kev_365.sum()),
            "kev_within_7d": int(kev.kev_within_7d.sum()),
            "late_in_git": int((~g.as_published_ok).sum()),
            "epss_first_share": round(float(g.epss_first.notna().mean()), 4),
        }
    return out


def _split_summary(df: pd.DataFrame) -> dict[str, Any]:
    out = {}
    for split, g in df.groupby("split"):
        e, k = g[g.edb_eligible], g[g.kev_eligible]
        out[split] = {
            "cves": len(g),
            "edb_eligible": len(e),
            "edb_365": int(e.edb_365.sum()),
            "edb_365_after_7d": int((e.edb_365 & ~e.edb_within_7d).sum()),
            "edb_365_with_exploit_ref": int((e.edb_365 & e.exploit_ref_at_publication).sum()),
            "kev_eligible": len(k),
            "kev_365": int(k.kev_365.sum()),
            "kev_365_after_7d": int((k.kev_365 & ~k.kev_within_7d).sum()),
        }
    return out


def build(
    manifest_path: Path | None = None,
    raw_dir: Path | None = None,
    interim: Path | None = None,
    processed: Path | None = None,
    reports: Path | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path or paths.vuln_manifest_path())
    raw = Path(raw_dir) if raw_dir else paths.raw_dir()
    processed = Path(processed) if processed else paths.processed_dir() / "vuln"
    # Only a build into the repo's own reports folder rewrites the numbers in data.md
    update_doc = reports is None
    reports = Path(reports) if reports else paths.reports_dir() / "vuln"

    parts = []
    for sid in ("cvelist_v4", "cvelist_v5"):
        hp = history_path(sid, interim)
        if not hp.exists():
            raise FileNotFoundError(f"{hp} is missing; run `dap vuln fetch` first")
        parts.append(pd.read_parquet(hp))
    chosen = history.combine(*parts)
    log.info("%d CVEs with an as-published record", len(chosen))

    parsed = []
    for sid, fmt in (("cvelist_v4", "v4"), ("cvelist_v5", "v5")):
        repo = manifest.get(sid).path_in(raw)
        parsed.append(_parse_all(repo, chosen[chosen.source_format == fmt], fmt))
    df = chosen.merge(pd.concat(parsed, ignore_index=True), on="cve", how="left")
    df["published"] = df.date_published
    df["git_lag_days"] = history.git_lag_days(df).astype("Int64")
    df["as_published_ok"] = (df.source_format == "v4") | df.git_lag_days.abs().le(
        AS_PUBLISHED_DAYS
    ).fillna(False).astype(bool)

    kev = labels.read_kev(manifest.get("kev").path_in(raw))
    edb = labels.read_exploitdb(manifest.get("exploitdb").path_in(raw))
    df = labels.add_labels(df, kev, edb)
    df["exploit_ref_at_publication"] = df.reference_domains.map(has_exploit_ref)

    epss_dir = processed / "epss"
    epss_stats = epss.to_parquet(raw / "epss", epss_dir)
    first = epss.first_scores(epss_dir, df)
    df = df.merge(first, on="cve", how="left")
    df = df.sort_values("cve", kind="stable").reset_index(drop=True)

    processed.mkdir(parents=True, exist_ok=True)
    table = processed / "cves.parquet"
    df.to_parquet(table, index=False)

    v4 = df[(df.source_format == "v4") & df.date_public.notna()]
    v4_gap = (
        pd.to_datetime(v4.published) - pd.to_datetime(v4.date_public, errors="coerce")
    ).dt.days
    summary = {
        "snapshot": labels.SNAPSHOT,
        "history": {
            "v4_chosen": len(parts[0]),
            "v4_public": int((parts[0].state == "PUBLIC").sum()),
            "v5_first_added": len(parts[1]),
            "v5_published": int((parts[1].state == "PUBLISHED").sum()),
        },
        "cves_as_published": len(df),
        "records_not_parsed": int(df.parse_error.sum()),
        "kev_entries": len(kev),
        "exploitdb_cves": len(edb),
        "epss": epss_stats,
        "v4_commit_minus_date_public_days": {
            "n": int(v4_gap.notna().sum()),
            "median": float(v4_gap.median()) if v4_gap.notna().any() else None,
            "share_within_7": round(float(v4_gap.abs().le(7).mean()), 4) if len(v4) else None,
        },
        "by_year": _year_summary(df),
        "by_split": _split_summary(df),
    }
    reports.mkdir(parents=True, exist_ok=True)
    summary_path = reports / "data_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    if update_doc:
        datamd.update(summary)
    return {"table": table, "summary": summary_path, "epss": epss_dir, "stats": summary}
