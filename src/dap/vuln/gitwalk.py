"""Thin wrappers around the git command line, for reading a CVE List repository's history.

The repositories are blobless clones (`--filter=blob:none`): commits and trees are local, file
contents are fetched on demand. Every call here runs with GIT_NO_LAZY_FETCH=1, so a missing blob is
an error instead of a silent download. Only `fetch_blobs` goes to the network, and only
`dap vuln fetch` calls it.
"""

import logging
import os
import subprocess
import tempfile
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

BATCH = 400  # object ids per `git fetch`; keeps the command line short on Windows
RETRIES = 4  # GitHub sometimes resets a long run of fetches

log = logging.getLogger(__name__)


class GitError(RuntimeError):
    pass


def _env() -> dict[str, str]:
    return {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"}


def git(repo: Path | None, *args: str, data: bytes | None = None) -> bytes:
    cmd = ["git", *(["-C", str(repo)] if repo else []), *args]
    p = subprocess.run(cmd, input=data, capture_output=True, env=_env())
    if p.returncode != 0:
        err = p.stderr.decode("utf-8", "replace").strip()
        raise GitError(f"`git {' '.join(args[:3])} ...` failed: {err}")
    return p.stdout


def tree_of(repo: Path, commit: str) -> str:
    return git(repo, "rev-parse", f"{commit}^{{tree}}").decode().strip()


def has_commit(repo: Path, commit: str) -> bool:
    try:
        git(repo, "cat-file", "-e", f"{commit}^{{commit}}")
        return True
    except GitError:
        return False


@dataclass(frozen=True)
class Version:
    """One state of one CVE file: the commit that wrote it, when, and the blob it wrote."""

    cve: str
    path: str
    date: str  # committer date, ISO 8601 with offset
    commit: str
    blob: str


def cve_from_path(path: str) -> str:
    return path.rsplit("/", 1)[-1].removesuffix(".json")


def versions(
    repo: Path,
    commit: str,
    pathspec: Iterable[str],
    since: str | None = None,
    added_only: bool = False,
) -> Iterator[Version]:
    """Every add or modify of a CVE-*.json file reachable from `commit`, oldest first.

    Deletes are skipped. With `added_only`, only the commits that add a file are listed.
    """
    args = ["log", "--reverse", "--raw", "--no-abbrev", "--no-renames", "--format=C %H %cI"]
    args.append("--diff-filter=A" if added_only else "--diff-filter=AM")
    if since:
        args.append(f"--since={since}")
    args += [commit, "--", *pathspec]
    # Streamed: the v4 history runs to millions of lines
    with (
        tempfile.TemporaryFile() as errfile,
        subprocess.Popen(
            ["git", "-C", str(repo), *args], stdout=subprocess.PIPE, stderr=errfile, env=_env()
        ) as p,
    ):
        sha = date = ""
        for raw in p.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("C "):
                _, sha, date = line.split()
            elif line.startswith(":"):
                meta, path = line.split("\t", 1)
                name = path.rsplit("/", 1)[-1]
                if name.startswith("CVE-") and name.endswith(".json"):
                    yield Version(cve_from_path(path), path, date, sha, meta.split()[3])
        p.wait()
        errfile.seek(0)
        err = errfile.read().decode("utf-8", "replace").strip()
    if p.returncode != 0:
        raise GitError(f"`git log` failed: {err}")


def missing_blobs(repo: Path, oids: Iterable[str]) -> list[str]:
    wanted = sorted(set(oids))
    if not wanted:
        return []
    out = git(repo, "cat-file", "--batch-check", data=("\n".join(wanted) + "\n").encode())
    return [ln.split()[0] for ln in out.decode().splitlines() if ln.endswith(" missing")]


def fetch_blobs(repo: Path, oids: Iterable[str]) -> int:
    """Download the blobs not already present, BATCH at a time. Returns how many were fetched."""
    todo = missing_blobs(repo, oids)
    for i in range(0, len(todo), BATCH):
        for attempt in range(RETRIES):
            try:
                git(
                    repo,
                    "-c",
                    "fetch.negotiationAlgorithm=noop",
                    "fetch",
                    "-q",
                    "--no-tags",
                    "--no-write-fetch-head",
                    "--filter=blob:none",
                    "origin",
                    *todo[i : i + BATCH],
                )
                break
            except GitError as e:
                if attempt == RETRIES - 1:
                    raise
                log.warning("blob fetch failed (%s); retrying", str(e).splitlines()[-1])
                time.sleep(5 * 2**attempt)
        done = min(i + BATCH, len(todo))
        if done % 20000 < BATCH:
            log.info("%s: %d of %d blobs", repo.parent.name, done, len(todo))
    return len(todo)


def iter_blobs(repo: Path, oids: Iterable[str], chunk: int = 5000) -> Iterator[tuple[str, bytes]]:
    """(oid, contents) for each blob, `chunk` at a time so memory stays flat."""
    wanted = sorted(set(oids))
    for i in range(0, len(wanted), chunk):
        yield from read_blobs(repo, wanted[i : i + chunk]).items()


def read_blobs(repo: Path, oids: Iterable[str]) -> dict[str, bytes]:
    """Contents of each blob, from one `git cat-file --batch`. Raises if any blob is not local."""
    wanted = sorted(set(oids))
    if not wanted:
        return {}
    out = git(repo, "cat-file", "--batch", data=("\n".join(wanted) + "\n").encode())
    blobs: dict[str, bytes] = {}
    i = 0
    for oid in wanted:
        j = out.index(b"\n", i)
        header = out[i:j].split()
        if header[-1] == b"missing":
            raise GitError(f"blob {oid} is not in {repo}; run `dap vuln fetch` first")
        size = int(header[2])
        blobs[oid] = out[j + 1 : j + 1 + size]
        i = j + 1 + size + 1
    return blobs
