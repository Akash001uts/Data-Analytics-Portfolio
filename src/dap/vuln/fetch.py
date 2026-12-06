"""`dap vuln fetch`: download every source in data/vuln_manifest.yaml and check it.

- file sources (KEV, Exploit-DB) are pinned by size and SHA256, like the health project's.
- git sources (the two CVE List repos) are blobless clones pinned to a commit, checked by the
  commit's tree hash. After cloning, the history is walked to find each CVE's as-published version
  (dap.vuln.history), and only those file versions are downloaded. The chosen versions are saved to
  data/interim/vuln so `dap vuln build` doesn't walk the history again.
- series sources (EPSS) are one file per day, each checked against a committed checksum list.
"""

import csv
import gzip
import logging
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError

from dap.common import paths
from dap.common.manifest import (
    Manifest,
    ManifestMismatch,
    Source,
    download,
    resolve_url,
    sha256_file,
)
from dap.health.fetch import fetch_source as fetch_file
from dap.vuln import gitwalk, history

log = logging.getLogger(__name__)

RETRIES = 4


def history_path(source_id: str, interim: Path | None = None) -> Path:
    return (interim or paths.interim_dir() / "vuln") / f"history_{source_id}.parquet"


def fetch_git(source: Source, raw_dir: Path, base_dir: Path, interim: Path | None = None) -> Path:
    repo = source.path_in(raw_dir)
    commit, tree = source.extra["commit"], source.extra["tree"]
    if not (repo / ".git").exists() and not (repo / "HEAD").exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        log.info("cloning %s (blobless)", source.id)
        gitwalk.git(
            None,
            "clone",
            "--filter=blob:none",
            "--no-checkout",
            resolve_url(source.url, base_dir),
            str(repo),
        )
    if not gitwalk.has_commit(repo, commit):
        log.info("%s: fetching to reach the pinned commit", source.id)
        gitwalk.git(repo, "fetch", "-q", "--filter=blob:none", "origin")
    if not gitwalk.has_commit(repo, commit):
        raise ManifestMismatch(f"upstream changed: {source.id} has no commit {commit}")
    got = gitwalk.tree_of(repo, commit)
    if got != tree:
        raise ManifestMismatch(f"upstream changed: {source.id} tree is {got}, manifest says {tree}")

    out = history_path(source.id, interim)
    out.parent.mkdir(parents=True, exist_ok=True)
    select = history.select_v4 if source.extra.get("format") == "v4" else history.select_v5

    def ensure(oids: Iterable[str]) -> None:
        n = gitwalk.fetch_blobs(repo, oids)
        if n:
            log.info("%s: downloaded %d record versions", source.id, n)

    df = select(repo, commit, ensure=ensure)
    df.to_parquet(out, index=False)
    log.info("%s: %d as-published versions saved to %s", source.id, len(df), out)
    return repo


def read_checksums(path: Path) -> dict[str, tuple[int, str]]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return {r["date"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(f)}


def write_checksums(path: Path, rows: dict[str, tuple[int, str]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        f.write("date,bytes,sha256\n")
        for d in sorted(rows):
            f.write(f"{d},{rows[d][0]},{rows[d][1]}\n")


def _series_file(source: Source, raw_dir: Path, day: str) -> Path:
    return Path(raw_dir) / source.id / source.file.format(date=day)


def _get_day(source: Source, raw_dir: Path, base_dir: Path, day: str, expect, force: bool):
    dest = _series_file(source, raw_dir, day)
    if dest.exists() and not force:
        if expect is not None and _matches(dest, expect):
            return day, dest, False
        if expect is None and _complete(dest):
            return day, dest, False
    url = resolve_url(source.extra["url_template"].format(date=day), base_dir)
    for attempt in range(RETRIES):
        try:
            download(url, dest, timeout=120)
        except HTTPError as e:
            # The EPSS host is an object store: a missing day answers 403, not 404
            if e.code in (403, 404) and expect is None:
                return day, None, True  # not published that day
            raise
        # A dropped connection can end a download early without an error, so check the gzip
        # is whole before trusting (or, in record mode, checksumming) it
        if _complete(dest):
            break
        log.warning("%s %s arrived truncated; downloading again", source.id, day)
        time.sleep(2 * (attempt + 1))
    else:
        raise ManifestMismatch(f"{source.id} {day} kept arriving truncated ({url})")
    if expect and not _matches(dest, expect):
        bad = dest.with_name(dest.name + ".mismatch")
        dest.replace(bad)
        raise ManifestMismatch(f"upstream changed: {source.id} {day} (kept at {bad})")
    return day, dest, True


def _complete(path: Path) -> bool:
    """True if a .gz file decompresses to the end (other files are taken as they are)."""
    if not path.name.endswith(".gz"):
        return True
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return True
    except (OSError, EOFError):
        return False


def _matches(path: Path, expect: tuple[int, str]) -> bool:
    return path.stat().st_size == expect[0] and sha256_file(path) == expect[1]


def fetch_series(
    source: Source, raw_dir: Path, base_dir: Path, force: bool = False, record: bool = False
) -> Path:
    """Download every day in the checksum list. With `record` (maintainer only), try every day from
    start to end instead and write the checksum list from what was downloaded."""
    from dap.vuln.epss import date_range

    checksums = Path(base_dir) / source.extra["checksums"]
    if record:
        days = date_range(str(source.extra["start"]), str(source.extra["end"]))
        expected: dict[str, tuple[int, str] | None] = dict.fromkeys(days)
    else:
        expected = dict(read_checksums(checksums))
    workers = int(source.extra.get("workers", 8))
    got: dict[str, tuple[int, str]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(_get_day, source, raw_dir, base_dir, d, e, force)
            for d, e in expected.items()
        ]
        for i, job in enumerate(jobs, 1):
            day, path, new = job.result()
            if path is not None and record:
                got[day] = (path.stat().st_size, sha256_file(path))
            if i % 200 == 0:
                log.info("%s: %d of %d days", source.id, i, len(jobs))
    if record:
        write_checksums(checksums, got)
        log.info("%s: wrote %d checksums to %s", source.id, len(got), checksums)
    return Path(raw_dir) / source.id


def fetch_all(
    manifest: Manifest,
    raw_dir: Path,
    only: Iterable[str] | None = None,
    force: bool = False,
    record_checksums: bool = False,
    interim: Path | None = None,
) -> dict[str, Path]:
    wanted = list(only) if only else manifest.ids
    unknown = sorted(set(wanted) - set(manifest.ids))
    if unknown:
        raise KeyError(f"unknown source ids: {unknown}")
    base = manifest.path.parent
    done = {}
    for sid in wanted:
        s = manifest.get(sid)
        if s.kind == "git":
            done[sid] = fetch_git(s, raw_dir, base, interim=interim)
        elif s.kind == "series":
            done[sid] = fetch_series(s, raw_dir, base, force=force, record=record_checksums)
        else:
            done[sid] = fetch_file(s, raw_dir, base, force=force)
    return done
