"""The benchmark: every engine gives the same answer, the as-of query matches the build's own
function, and the generated block in benchmarks.md matches the committed results."""

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from dap.common import generated
from dap.vuln import bench, epss


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A tiny EPSS dataset (Dec 2024 to Mar 2025, same layout as the real one) and CVE table."""
    root = tmp_path_factory.mktemp("bench")
    rng = np.random.default_rng(7)
    n = 40
    cves = [f"CVE-2024-{i:05d}" for i in range(n)]
    start = date(2024, 12, 1)
    published = [start + timedelta(days=int(d)) for d in rng.integers(-20, 100, n)]
    rows = []
    for cve, pub in zip(cves, published, strict=True):
        first = pub + timedelta(days=int(rng.integers(0, 4)))  # sometimes scored on day 0
        d = max(first, start)
        while d <= date(2025, 3, 31):
            if rng.random() > 0.1:  # a few missing days
                rows.append((cve, d, float(rng.random() ** 3)))
            d += timedelta(days=1)
    df = pd.DataFrame(rows, columns=["cve", "score_date", "epss"])
    df["percentile"] = 0.5
    df["model_version"] = "v2023.03.01"
    epss_dir = root / "epss"
    for (y, m), part in df.groupby(
        [df.score_date.map(lambda x: x.year), df.score_date.map(lambda x: x.month)]
    ):
        out = epss_dir / f"year={y}" / f"month={m}"
        out.mkdir(parents=True)
        part.to_parquet(out / "part.parquet", index=False)

    kev = [None] * n
    kev[3] = (published[3] + timedelta(days=5)).isoformat()  # inside the 30-day window
    kev[5] = published[5].isoformat()  # listed on day 0: no score allowed
    pubs = [p.isoformat() for p in published]
    pubs[7] = None  # no publication date: never joins
    table = pd.DataFrame({"cve": cves, "published": pubs, "kev_date_added": kev})
    path = root / "cves.parquet"
    table.to_parquet(path, index=False)
    return epss_dir, path, table


SMALL = {
    "all": {},
    "quarter": {"year": 2025, "month": [1, 2, 3]},
    "month": {"year": 2025, "month": 3},
}


@pytest.mark.parametrize("scope", list(SMALL))
@pytest.mark.parametrize("query", bench.QUERIES)
def test_engines_agree(data, query, scope):
    epss_dir, cves, _ = data
    con = bench.connect_duckdb(1, 1.0)
    answers = {
        e: bench.digest(query, bench.run_query(e, query, epss_dir, cves, SMALL[scope], con))
        for e in bench.ENGINES
    }
    assert bench.same(answers["pandas"], answers["polars"]), answers
    assert bench.same(answers["pandas"], answers["duckdb"]), answers
    if query == "monthly":
        assert sum(m[2] for m in answers["pandas"]["months"]) > 0
    else:
        assert answers["pandas"]["cves"] > 0


def test_asof_matches_the_build(data):
    """On the whole dataset the as-of query is the same as `epss.first_scores`, which the build
    used to write `epss_first` for each CVE."""
    epss_dir, cves, table = data
    built = epss.first_scores(epss_dir, table)
    expected = bench.digest(
        "asof", built.rename(columns={"epss_first_date": "score_date", "epss_first": "epss"})
    )
    con = bench.connect_duckdb(1, 1.0)
    for e in bench.ENGINES:
        got = bench.digest("asof", bench.run_query(e, "asof", epss_dir, cves, {}, con))
        assert bench.same(got, expected), e
    # the CVE listed in KEV on day 0 and the one with no date get no score
    assert not built.cve.isin(["CVE-2024-00005", "CVE-2024-00007"]).any()


def test_same_tolerates_float_noise_only():
    assert bench.same({"a": 1.0, "b": [1, 2]}, {"a": 1.0 + 1e-12, "b": [1, 2]})
    assert not bench.same({"a": 1.0}, {"a": 1.001})
    assert not bench.same({"n": 3}, {"n": 4})


def _fake_results():
    cells = []
    for q in bench.QUERIES:
        for e in bench.ENGINES:
            cells.append(
                {
                    "engine": e,
                    "query": q,
                    "scope": "month",
                    "rows": 100,
                    "status": "ok",
                    "median_seconds": 1.234,
                    "peak_bytes": 2 * bench.GB,
                }
            )
            if e == "pandas":
                cells.append(
                    {
                        "engine": e,
                        "query": q,
                        "scope": "all",
                        "rows": 1000,
                        "status": "skipped",
                        "reason": "projected",
                        "projected_bytes": 20 * bench.GB,
                    }
                )
            else:
                cells.append(
                    {"engine": e, "query": q, "scope": "all", "rows": 1000, "status": "over_cap"}
                )
    return {
        "settings": {"repeats": 3, "memory_cap_gb": 6.0, "duckdb_memory_limit_gb": 3.0},
        "machine": {
            "os": "Windows 11",
            "cpu": "CPU",
            "logical_cores": 8,
            "ram_gb": 32,
            "python": "3.12",
            "versions": {"pandas": "3", "polars": "2", "duckdb": "2", "pyarrow": "26"},
            "threads": 4,
        },
        "scope_rows": {"month": 100, "all": 1000},
        "cells": cells,
        "checks": [{"query": "asof", "scope": "all", "agree": True, "matches_build": True}],
    }


def test_render_shows_skips_and_caps():
    text = bench.render(_fake_results())
    assert text.startswith(bench.START) and text.endswith(bench.END)
    assert "1.23 s, 2.0 GB" in text
    assert "skipped (projected 20.0 GB)" in text
    assert "stopped at the 6 GB cap" in text
    assert "matches the first EPSS scores" in text
    assert "—" not in text and "–" not in text


def test_block_matches_committed_results():
    path = bench.results_path()
    if not path.exists():
        pytest.skip("no committed benchmark results yet")
    r = json.loads(path.read_text(encoding="utf-8"))
    assert generated.current_block(bench.doc_path(), bench.START, bench.END) == bench.render(r)
