"""Tests for the vulnerability project's fetch and build, on synthetic fixtures.

The fixture repos (tests/fixtures/make_vuln_fixtures.py) are built so that the easy mistakes give
the wrong answer: taking a CVE's current record instead of its first public one, reading CISA's adp
container, trusting the 2023 bulk import, or using an EPSS score from on or after the KEV date.
"""

import gzip
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from dap.common.manifest import ManifestError, ManifestMismatch, load_manifest
from dap.vuln import epss, labels, records
from dap.vuln.build import build
from dap.vuln.fetch import fetch_all, fetch_git, read_checksums

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REPO = Path(__file__).resolve().parent.parent


def _maker():
    spec = importlib.util.spec_from_file_location(
        "make_vuln_fixtures", FIXTURES / "make_vuln_fixtures.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("vuln")
    manifest = _maker().make(root / "src")
    dirs = {k: root / k for k in ("raw", "interim", "processed", "reports")}
    m = load_manifest(manifest)
    fetch_all(m, dirs["raw"], interim=dirs["interim"])
    out = build(
        manifest_path=manifest,
        raw_dir=dirs["raw"],
        interim=dirs["interim"],
        processed=dirs["processed"],
        reports=dirs["reports"],
    )
    table = pd.read_parquet(out["table"]).set_index("cve")
    return {"root": root, "manifest": manifest, "dirs": dirs, "out": out, "table": table}


# Manifest kinds


def _entry(**kw):
    base = {"id": "x", "url": "https://example.com", "file": "f", "licence": "l"}
    return {**base, **kw}


def _load(tmp_path, entry):
    import yaml

    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump({"sources": [entry]}), encoding="utf-8")
    return load_manifest(p)


def test_git_and_series_kinds_parse(tmp_path):
    g = _load(tmp_path, _entry(kind="git", commit="a" * 40, tree="b" * 40)).get("x")
    assert g.kind == "git" and g.extra["commit"] == "a" * 40
    s = _entry(
        kind="series",
        url_template="https://e/{date}.gz",
        start="2021-01-01",
        end="2021-01-02",
        checksums="c.csv",
    )
    assert _load(tmp_path, s).get("x").kind == "series"


@pytest.mark.parametrize(
    "entry, match",
    [
        (_entry(kind="git", commit="abc", tree="b" * 40), "commit"),
        (_entry(kind="git", commit="a" * 40), "tree"),
        (
            _entry(kind="series", url_template="https://e/x.gz", start="a", end="b", checksums="c"),
            "url_template",
        ),
        (_entry(kind="series", url_template="https://e/{date}", start="a", end="b"), "checksums"),
        (_entry(kind="zip"), "unknown kind"),
    ],
)
def test_bad_kinds_are_rejected(tmp_path, entry, match):
    with pytest.raises(ManifestError, match=match):
        _load(tmp_path, entry)


def test_other_projects_manifests_still_load():
    for name in ("manifest.yaml", "sentiment_manifest.yaml"):
        m = load_manifest(REPO / "data" / name)
        assert all(s.kind == "file" for s in m.sources)


# Fetch checks


def test_wrong_tree_is_an_upstream_change(built, tmp_path):
    m = load_manifest(built["manifest"])
    src = m.get("cvelist_v5")
    bad = replace(src, extra={**src.extra, "tree": "0" * 40})
    with pytest.raises(ManifestMismatch, match="tree"):
        fetch_git(bad, built["dirs"]["raw"], built["manifest"].parent, interim=tmp_path)


def test_changed_epss_day_is_quarantined(built, tmp_path):
    m = load_manifest(built["manifest"])
    day = "2024-08-02"
    target = built["manifest"].parent / "epss" / f"epss_scores-{day}.csv.gz"
    original = target.read_bytes()
    try:
        target.write_bytes(gzip.compress(b"cve,epss\nCVE-2024-0007,0.99\n", mtime=0))
        with pytest.raises(ManifestMismatch, match=day):
            fetch_all(m, tmp_path / "raw", only=["epss"])
        assert (tmp_path / "raw" / "epss" / f"epss_scores-{day}.csv.gz.mismatch").exists()
    finally:
        target.write_bytes(original)


def test_truncated_gzip_is_not_complete(tmp_path):
    from dap.vuln.fetch import _complete

    whole = gzip.compress(b"cve,epss" * 5000, mtime=0)
    (tmp_path / "a.csv.gz").write_bytes(whole)
    (tmp_path / "b.csv.gz").write_bytes(whole[: len(whole) // 2])
    assert _complete(tmp_path / "a.csv.gz")
    assert not _complete(tmp_path / "b.csv.gz")


def test_epss_checksum_list_matches_files(built):
    sums = read_checksums(built["manifest"].parent / "epss_checksums.csv")
    assert sorted(sums) == sorted(_maker().EPSS_DAYS)


# Leakage: the record as first published


def test_v4_record_is_the_first_public_version(built):
    row = built["table"].loc["CVE-2021-0001"]
    assert row.source_format == "v4"
    assert row.published == "2021-12-10"  # not the 2021-01-05 RESERVED stub
    assert row.description == "Buffer overflow in Foo Bar."
    assert "exploited" not in row.description.lower()


def test_v5_record_is_the_first_version_not_the_enriched_one(built):
    row = built["table"].loc["CVE-2024-0007"]
    assert row.source_format == "v5"
    assert "exploited" not in row.description.lower()
    assert pd.isna(row.cvss_score)  # the 9.9 from adp and the 8.8 added later are never used


def test_bulk_import_and_dropped_records_are_excluded(built):
    t = built["table"]
    assert "CVE-2022-0006" not in t.index  # in the 2023 bulk import, re-added in 2025
    assert "CVE-2019-0002" not in t.index  # public before the window
    assert "CVE-2022-0003" not in t.index  # rejected
    assert "CVE-2020-0004" not in t.index  # never published
    assert "CVE-2025-0009" not in t.index  # rejected in v5
    assert t.loc["CVE-2023-0005", "source_format"] == "v5"  # v4 only had the stub before the cutoff


def test_late_first_commit_is_flagged(built):
    t = built["table"]
    assert t.loc["CVE-2025-0008", "git_lag_days"] == 58
    assert not t.loc["CVE-2025-0008", "as_published_ok"]
    assert t.loc[["CVE-2021-0001", "CVE-2023-0005", "CVE-2024-0007"], "as_published_ok"].all()


def test_parsers_return_only_allowlisted_fields():
    m = _maker()
    v5 = m.v5_doc("CVE-2024-0007", "2024-08-01", "x", cvss=5.0, adp=True)
    v4 = m.v4_doc("CVE-2021-0001", "x", cvss={"baseScore": 5.0, "vectorString": "CVSS:3.1/AV:N"})
    assert tuple(records.parse_v5(v5)) == records.FIELDS
    assert tuple(records.parse_v4(v4)) == records.FIELDS


def test_adp_container_is_never_read():
    m = _maker()
    with_adp = m.v5_doc("CVE-2024-0007", "2024-08-01", "x", adp=True)
    without = m.v5_doc("CVE-2024-0007", "2024-08-01", "x", adp=False)
    assert records.parse_v5(with_adp) == records.parse_v5(without)


def test_v4_cvss_shapes():
    m = _maker()
    listed = m.v4_doc(
        "CVE-1", "x", cvss={"version": "3.1", "baseScore": 7.8, "vectorString": "CVSS:3.1/AV:L"}
    )
    assert records.parse_v4(listed)["cvss_score"] == 7.8
    doc = m.v4_doc("CVE-1", "x")
    doc["impact"] = [{"other": "critical"}]  # Log4Shell's shape: no numeric score
    assert records.parse_v4(doc)["cvss_score"] is None


# Labels and split


def test_labels(built):
    t = built["table"]
    a = t.loc["CVE-2021-0001"]
    assert (a.kev_lag_days, a.kev_365, a.kev_within_7d) == (2, True, True)
    assert a.edb_first_date == "2024-12-01" and not a.edb_365  # three years later
    b = t.loc["CVE-2024-0007"]
    assert b.edb_first_date == "2024-09-01" and b.edb_365  # the earlier of its two exploits
    c = t.loc["CVE-2025-0008"]
    assert (c.kev_lag_days, c.kev_365, c.kev_within_7d) == (77, True, False)
    assert not t.loc["CVE-2023-0005", "kev_365"]


def test_exploitdb_codes_are_split(built):
    edb = labels.read_exploitdb(built["manifest"].parent / "files_exploits.csv").set_index("cve")
    assert set(edb.index) == {"CVE-2023-0005", "CVE-2021-0001", "CVE-2024-0007"}


@pytest.mark.parametrize(
    "published, split",
    [
        ("2019-12-31", "train"),
        ("2024-06-30", "train"),
        ("2024-07-01", "validate"),
        ("2024-12-31", "validate"),
        ("2025-01-01", "test"),
        ("2025-12-04", "test"),
        ("2025-12-05", "out"),
        (None, "out"),
    ],
)
def test_split_boundaries(published, split):
    assert labels.split_for(pd.Series([published], dtype=object)).iloc[0] == split


def test_eligibility_dates():
    cves = pd.DataFrame(
        {
            "cve": ["A", "B", "C", "D"],
            "published": ["2019-12-31", "2020-01-01", "2021-11-01", "2025-12-05"],
        }
    )
    empty_kev = pd.DataFrame(columns=["cve", "kev_date_added", "kev_ransomware"])
    empty_edb = pd.DataFrame(columns=["cve", "edb_first_date"])
    df = labels.add_labels(cves, empty_kev, empty_edb).set_index("cve")
    assert df.edb_eligible.to_dict() == {"A": False, "B": True, "C": True, "D": False}
    assert df.kev_eligible.to_dict() == {"A": False, "B": False, "C": True, "D": False}


# EPSS


def test_epss_both_layouts(built):
    import duckdb

    ds = epss.dataset(built["dirs"]["processed"] / "epss")
    rows = duckdb.sql(f"SELECT cve, score_date, epss, percentile, model_version FROM {ds}").df()
    assert len(rows) == 7
    v1 = rows[rows.score_date.astype(str) == "2021-12-11"].iloc[0]
    assert v1.model_version == epss.V1 and pd.isna(v1.percentile)
    assert set(rows.model_version) == {epss.V1, "v2023.03.01"}
    late = rows[rows.score_date.astype(str) == "2021-12-10"].iloc[0]
    assert late.model_version == epss.V1 and late.percentile == 0.9


def test_first_epss_is_after_publication_and_before_kev(built):
    t = built["table"]
    row = t.loc["CVE-2024-0007"]
    # 2024-08-01 is publication day and 2024-08-05 is the KEV date: both excluded
    assert row.epss_first_date == "2024-08-02" and row.epss_first == 0.2
    assert t.loc["CVE-2023-0005", "epss_first"] == 0.1
    assert pd.isna(t.loc["CVE-2025-0008", "epss_first"])


# Build


def test_build_is_deterministic(built, tmp_path):
    d = built["dirs"]
    first = built["out"]["summary"].read_bytes()
    out = build(
        manifest_path=built["manifest"],
        raw_dir=d["raw"],
        interim=d["interim"],
        processed=tmp_path / "processed",
        reports=tmp_path / "reports",
    )
    assert out["summary"].read_bytes() == first
    a = pd.read_parquet(built["out"]["table"])
    b = pd.read_parquet(out["table"])
    pd.testing.assert_frame_equal(a, b)


def test_summary_counts(built):
    s = json.loads(built["out"]["summary"].read_text(encoding="utf-8"))
    assert s["cves_as_published"] == 4
    assert s["by_split"]["test"]["kev_365_after_7d"] == 1
    assert s["epss"] == {"files": 6, "days": 6, "rows": 7}


def test_build_without_fetch_says_what_to_run(tmp_path, built):
    with pytest.raises(FileNotFoundError, match="dap vuln fetch"):
        build(manifest_path=built["manifest"], raw_dir=tmp_path, interim=tmp_path / "none")


# Real data (skipped without `dap vuln fetch` and `dap vuln build`)

REAL = REPO / "data" / "processed" / "vuln" / "cves.parquet"


@pytest.mark.real_data
@pytest.mark.skipif(not REAL.exists(), reason="needs `dap vuln fetch` and `dap vuln build`")
def test_log4shell_as_published():
    t = pd.read_parquet(REAL).set_index("cve")
    row = t.loc["CVE-2021-44228"]
    assert row.source_format == "v4"
    assert row.published.startswith("2021-12")
    assert row.kev_365 and row.kev_eligible
    assert "exploited in the wild" not in row.description.lower()


def test_exploit_links_are_recognised():
    from dap.vuln.build import has_exploit_ref

    assert has_exploit_ref(["exploit-db.com"])
    assert has_exploit_ref(["example.com", "packetstormsecurity.com"])
    assert has_exploit_ref(["packetstorm.news"])
    assert has_exploit_ref(["dl.packetstormsecurity.net"])
    assert not has_exploit_ref(["notexploit-db.com", "github.com"])
    assert not has_exploit_ref([])


def test_public_exploit_fast_flag(built):
    t = built["table"]
    assert not t.loc["CVE-2024-0007", "edb_within_7d"]  # 31 days after publication
    assert not t.loc["CVE-2023-0005", "exploit_ref_at_publication"]


def test_data_md_block_matches_committed_summary():
    """The numbers in data.md come from reports/vuln/data_summary.json (rewritten by the build)."""
    from dap.vuln import datamd

    summary = json.loads(
        (REPO / "reports" / "vuln" / "data_summary.json").read_text(encoding="utf-8")
    )
    assert datamd.current_block() == datamd.render(summary)
