"""The EPSS history: one gzipped CSV per day since 2021-04-14, about 480 million rows in all.

That is too big to load into pandas on a laptop, so DuckDB reads the CSVs straight off disk and
writes a Parquet dataset partitioned by year and month. Queries then only read the months they need.

The files come in two layouts. v1 files (2021 to early 2022) are `cve,epss`. From v2 on, the first
line is a comment such as `#model_version:v2023.03.01,score_date:2023-03-07T00:00:00+0000`, then
`cve,epss,percentile`.
"""

import gzip
import re
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

FILE = re.compile(r"epss_scores-(\d{4}-\d{2}-\d{2})\.csv\.gz$")
_MODEL = re.compile(r"model_version:([^,\s]+)")
V1 = "v2021.04.14"  # the v1 files carry no version line


def file_date(path: Path) -> str:
    m = FILE.search(Path(path).name)
    if not m:
        raise ValueError(f"{path} is not an EPSS daily file")
    return m.group(1)


def layout(path: Path) -> tuple[str, bool, bool]:
    """(model version, has a comment line, has a percentile column), from the first two lines."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        first = f.readline()
        header = f.readline() if first.startswith("#") else first
    m = _MODEL.search(first) if first.startswith("#") else None
    return (m.group(1) if m else V1), first.startswith("#"), "percentile" in header


def model_version(path: Path) -> str:
    return layout(path)[0]


def daily_files(raw_dir: Path) -> list[Path]:
    return sorted(p for p in Path(raw_dir).glob("epss_scores-*.csv.gz") if FILE.search(p.name))


def _connect(threads: int | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = false")
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    return con


def _sql_list(paths: list[Path]) -> str:
    return "[" + ", ".join("'" + p.as_posix().replace("'", "''") + "'" for p in paths) + "]"


def to_parquet(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    """Write `out_dir/year=YYYY/month=MM/*.parquet` with columns
    cve, score_date, epss, percentile (null in v1), model_version."""
    files = daily_files(raw_dir)
    if not files:
        raise FileNotFoundError(f"no EPSS files in {raw_dir}; run `dap vuln fetch` first")
    layouts = [layout(p) for p in files]
    versions = pd.DataFrame(
        {
            "filename": [p.as_posix() for p in files],
            "score_date": pd.to_datetime([file_date(p) for p in files]).date,
            "model_version": [x[0] for x in layouts],
        }
    )
    months: dict[str, list[tuple[Path, bool, bool]]] = {}
    for p, (_, comment, pct) in zip(files, layouts, strict=True):
        months.setdefault(file_date(p)[:7], []).append((p, comment, pct))
    out_dir = Path(out_dir)
    if out_dir.exists():
        for f in sorted(out_dir.rglob("*.parquet"), reverse=True):
            f.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    con = _connect()
    con.register("versions", versions)
    # One month at a time, sorted by CVE then date: memory stays flat, every file comes out the
    # same on every run, and sorting lets zstd compress the dataset about five times smaller.
    for month, entries in sorted(months.items()):
        part = out_dir / f"year={int(month[:4])}" / f"month={int(month[5:])}" / "part.parquet"
        part.parent.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"""
            COPY (
                SELECT r.cve, v.score_date, r.epss, r.percentile, v.model_version
                FROM ({_read_month(entries)}) r
                JOIN versions v ON r.filename = v.filename
                ORDER BY r.cve, v.score_date
            ) TO '{part.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
            """
        )
    rows, days = con.execute(
        f"SELECT count(*), count(DISTINCT score_date) FROM {dataset(out_dir)}"
    ).fetchone()
    return {"files": len(files), "days": int(days), "rows": int(rows)}


def _read_month(entries: list[tuple[Path, bool, bool]]) -> str:
    """A UNION ALL over one month's files. There are three layouts: `cve,epss` (2021),
    `cve,epss,percentile` (late 2021), and from v2 on a `#model_version` comment line before
    `cve,epss,percentile`."""
    groups: dict[tuple[bool, bool], list[Path]] = {}
    for p, comment, pct in entries:
        groups.setdefault((comment, pct), []).append(p)
    parts = []
    for (comment, pct), group in sorted(groups.items()):
        cols = "{'cve': 'VARCHAR', 'epss': 'DOUBLE'" + (", 'percentile': 'DOUBLE'}" if pct else "}")
        select = "percentile" if pct else "NULL::DOUBLE AS percentile"
        parts.append(
            f"SELECT cve, epss, {select}, filename FROM read_csv({_sql_list(group)},"
            f" skip = {1 if comment else 0}, header = true, filename = true, columns = {cols})"
        )
    return " UNION ALL ".join(parts)


def dataset(out_dir: Path) -> str:
    """A DuckDB table expression for the Parquet dataset."""
    return f"read_parquet('{Path(out_dir).as_posix()}/**/*.parquet', hive_partitioning = true)"


def first_scores(out_dir: Path, cves: pd.DataFrame, max_days: int = 30) -> pd.DataFrame:
    """For each CVE: the first EPSS score dated strictly after publication, strictly before its KEV
    date (if any), and at most `max_days` after publication. `cves` needs cve, published and
    kev_date_added. Scores on or after the KEV date are never used: they may already reflect it."""
    con = _connect()
    con.register("c", cves[["cve", "published", "kev_date_added"]])
    df = con.execute(
        f"""
        SELECT c.cve,
               min(e.score_date) AS epss_first_date,
               arg_min(e.epss, e.score_date) AS epss_first,
               arg_min(e.percentile, e.score_date) AS epss_first_percentile,
               arg_min(e.model_version, e.score_date) AS epss_first_model
        FROM c JOIN {dataset(out_dir)} e
          ON e.cve = c.cve
         AND e.score_date > CAST(c.published AS DATE)
         AND e.score_date <= CAST(c.published AS DATE) + {int(max_days)}
         AND (c.kev_date_added IS NULL OR e.score_date < CAST(c.kev_date_added AS DATE))
        GROUP BY c.cve
        ORDER BY c.cve
        """
    ).df()
    df["epss_first_date"] = pd.to_datetime(df.epss_first_date).dt.date.astype(str)
    return df


def date_range(start: str, end: str) -> list[str]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    return [date.fromordinal(o).isoformat() for o in range(d0.toordinal(), d1.toordinal() + 1)]
