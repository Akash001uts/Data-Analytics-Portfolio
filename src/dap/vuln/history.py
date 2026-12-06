"""Find each CVE's record as it was first published, from the git history of the two CVE List repos.

This is the main leakage guard of the project. CVE records keep changing after publication: vendors
add "exploited in the wild" to descriptions, CISA's ADP container adds KEV status, scores get filled
in. A model trained on today's records would learn from things nobody knew on the day. So every
feature comes from the first public version of the record, never from a later one.

- CVE List v5 (JSON 5): on 2023-03-28 one commit imported 211,148 records at once, so a first
  version committed before V5_CUTOFF says nothing about publication day. I use v5 only for CVEs
  first added on or after V5_CUTOFF (and not in the tree just before it), taking the first added
  version.
- CVE List v4 (JSON 4, history from 2017): IDs were often committed as `** RESERVED **` stubs, then
  filled in when published. I take the first version whose state is PUBLIC, committed before
  V5_CUTOFF. JSON 4 has no reliable publication date, so the commit date of that version stands in.
"""

import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from dap.vuln.gitwalk import Version, git, iter_blobs, versions
from dap.vuln.records import load_json

log = logging.getLogger(__name__)

V5_CUTOFF = "2023-03-29"  # first day after the bulk import commit of 2023-03-28
V4_START = "2019-12-01"  # a CVE already public by this date is outside the study window (2020 on)
V4_YEARS = tuple(str(y) for y in range(2018, 2024))  # ID years walked in v4 (see data.md)

COLUMNS = [
    "cve",
    "source_format",
    "path",
    "commit",
    "git_date",
    "blob",
    "state",
    "date_published",
]

Ensure = Callable[[Iterable[str]], object] | None


def _day(iso: str) -> str:
    return iso[:10]


def _ensure(ensure: Ensure, oids: Iterable[str]) -> None:
    if ensure is not None:
        ensure(list(oids))


def v4_state(data: bytes) -> str:
    """PUBLIC, RESERVED or REJECT for a JSON 4 record (descriptions are checked too: some stubs
    carry the placeholder text without the matching STATE)."""
    try:
        doc = load_json(data)
    except ValueError:
        return "INVALID"  # treated like a stub: the next version is tried
    if not isinstance(doc, dict):
        return "INVALID"
    meta = doc.get("CVE_data_meta")
    state = str(meta.get("STATE", "") if isinstance(meta, dict) else "").upper()
    desc = doc.get("description")
    items = desc.get("description_data", []) if isinstance(desc, dict) else []
    texts = [d.get("value", "") if isinstance(d, dict) else str(d) for d in items or []]
    first = str(texts[0] if texts else "").lstrip()
    if first.startswith("** RESERVED **"):
        return "RESERVED"
    if first.startswith("** REJECT **") or state == "REJECT":
        return "REJECT"
    return state or "UNKNOWN"


def _states(repo: Path, chosen: dict[str, Version], ensure: Ensure) -> dict[str, str]:
    _ensure(ensure, (v.blob for v in chosen.values()))
    by_blob = dict(iter_blobs(repo, {v.blob for v in chosen.values()}))
    return {cve: v4_state(by_blob[v.blob]) for cve, v in chosen.items()}


def select_v4(repo: Path, commit: str, ensure: Ensure = None) -> pd.DataFrame:
    before: dict[str, Version] = {}  # last version before V4_START
    after: dict[str, list[Version]] = {}  # versions from V4_START up to V5_CUTOFF, oldest first
    for v in versions(repo, commit, V4_YEARS):
        day = _day(v.date)
        if day < V4_START:
            before[v.cve] = v
        elif day < V5_CUTOFF:
            after.setdefault(v.cve, []).append(v)
    log.info("v4: %d CVE files changed in the window", len(after))

    # Already public (or rejected) by V4_START means published before the window: drop it.
    known = {c: before[c] for c in after if c in before}
    old = _states(repo, known, ensure)
    pending = {c: 0 for c in after if old.get(c, "RESERVED") == "RESERVED"}
    log.info("v4: %d dropped as public before %s", len(after) - len(pending), V4_START)

    rows = []
    rounds = 0
    while pending:
        rounds += 1
        current = {c: after[c][i] for c, i in pending.items()}
        states = _states(repo, current, ensure)
        nxt = {}
        for c, i in pending.items():
            st = states[c]
            if st in ("PUBLIC", "REJECT"):
                v = current[c]
                rows.append([c, "v4", v.path, v.commit, v.date, v.blob, st, _day(v.date)])
            elif i + 1 < len(after[c]):
                nxt[c] = i + 1
        pending = nxt
    log.info("v4: %d records chosen after %d rounds", len(rows), rounds)
    return _frame(rows)


def _tree_paths(repo: Path, commit: str) -> set[str]:
    out = git(repo, "ls-tree", "-r", "--name-only", commit, "--", "cves")
    return {p.rsplit("/", 1)[-1].removesuffix(".json") for p in out.decode().splitlines()}


def select_v5(repo: Path, commit: str, ensure: Ensure = None) -> pd.DataFrame:
    first: dict[str, Version] = {}
    for v in versions(repo, commit, ["cves"], since=V5_CUTOFF, added_only=True):
        if _day(v.date) >= V5_CUTOFF:
            first.setdefault(v.cve, v)
    # CVEs in the bulk import that were deleted and re-added later are not "first published" then
    base = git(repo, "rev-list", "-1", f"--before={V5_CUTOFF}T00:00:00Z", commit).decode().strip()
    if base:
        imported = _tree_paths(repo, base)
        first = {c: v for c, v in first.items() if c not in imported}
    _ensure(ensure, (v.blob for v in first.values()))
    by_blob = dict(iter_blobs(repo, {v.blob for v in first.values()}))
    rows = []
    for c, v in first.items():
        try:
            meta = load_json(by_blob[v.blob]).get("cveMetadata", {})
        except (ValueError, AttributeError):
            meta = {"state": "INVALID"}
        published = str(meta.get("datePublished") or "")[:10] or None
        rows.append([c, "v5", v.path, v.commit, v.date, v.blob, meta.get("state"), published])
    log.info("v5: %d records first added from %s", len(rows), V5_CUTOFF)
    return _frame(rows)


def _frame(rows: list[list]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.sort_values("cve", kind="stable").reset_index(drop=True)


def combine(v4: pd.DataFrame, v5: pd.DataFrame) -> pd.DataFrame:
    """One as-published version per CVE. A CVE public in v4 before V5_CUTOFF keeps its v4
    version."""
    v4 = v4[v4.state == "PUBLIC"]
    v5 = v5[(v5.state == "PUBLISHED") & ~v5.cve.isin(v4.cve)]
    out = pd.concat([v4, v5], ignore_index=True)
    return out.sort_values("cve", kind="stable").reset_index(drop=True)


def git_lag_days(df: pd.DataFrame) -> pd.Series:
    """Days between publication and the commit the record was taken from. Zero for v4 by
    construction; for v5 a large lag means the first copy in git may already have been edited."""
    pub = pd.to_datetime(df.date_published, errors="coerce")
    seen = pd.to_datetime(df.git_date.str[:10])
    return (seen - pub).dt.days
