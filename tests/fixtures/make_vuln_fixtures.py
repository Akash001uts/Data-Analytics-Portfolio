"""Build synthetic fixtures for the vulnerability project: two tiny CVE List git repos (JSON 4 and
JSON 5), a KEV file, an Exploit-DB CSV, a few EPSS days and a manifest pointing at all of them.

The repos are made at test time (a .git folder can't be committed), with fixed dates and author so
every commit hash is the same on every machine. Each CVE is a scenario:

v4 repo
- CVE-2021-0001: RESERVED stub, then published 2021-12-10 (CVSS 9.8), then edited in 2022 to say
  "exploited in the wild". The build must keep the 2021-12-10 text.
- CVE-2019-0002: public in May 2019, before the window. Dropped.
- CVE-2022-0003: RESERVED, then rejected. Dropped.
- CVE-2020-0004: RESERVED and never published. Dropped.
- CVE-2023-0005: RESERVED in v4, published after the v5 cutoff, so it comes from v5.

v5 repo
- 2023-03-28: bulk import of CVE-2021-0001 (today's edited copy, with an adp container) and
  CVE-2022-0006. Neither may be used from v5.
- CVE-2023-0005: published 2023-06-01 with a CNA CVSS 7.5 and CWE-79.
- CVE-2024-0007: published 2024-08-01 with no CVSS; a later commit adds an adp container with KEV
  data, a CVSS score and exploited wording. The build must keep the first version.
- CVE-2025-0008: datePublished 2025-01-02 but first committed 2025-03-01, so flagged late_in_git.
- CVE-2022-0006: deleted and re-added in 2025. Still excluded (it was in the bulk import).
- CVE-2025-0009: added as REJECTED. Dropped.

Run `python tests/fixtures/make_vuln_fixtures.py DEST` to build them into DEST (used by CI).
"""

import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

RESERVED = (
    "** RESERVED ** This candidate has been reserved by an organization or individual that will "
    "use it when announcing a new security problem."
)
EPSS_DAYS = {
    # day: (header comment or None for the v1 layout, rows)
    "2021-12-11": (None, [("CVE-2021-0001", 0.5)]),
    # late 2021: still no comment line, but a percentile column (publication day: never used)
    "2021-12-10": ("", [("CVE-2021-0001", 0.4, 0.9)]),
    "2023-06-02": (
        "#model_version:v2023.03.01,score_date:2023-06-02T00:00:00+0000",
        [
            ("CVE-2023-0005", 0.1, 0.8),
        ],
    ),
    "2024-08-01": (
        "#model_version:v2023.03.01,score_date:2024-08-01T00:00:00+0000",
        [
            ("CVE-2024-0007", 0.9, 0.99),  # same day as publication: never used
        ],
    ),
    "2024-08-02": (
        "#model_version:v2023.03.01,score_date:2024-08-02T00:00:00+0000",
        [
            ("CVE-2024-0007", 0.2, 0.9),
            ("CVE-2023-0005", 0.3, 0.95),
        ],
    ),
    "2024-08-05": (
        "#model_version:v2023.03.01,score_date:2024-08-05T00:00:00+0000",
        [
            ("CVE-2024-0007", 0.7, 0.99),  # the KEV date: never used
        ],
    ),
}


def _git(repo: Path, *args: str, date: str = "2020-01-01T00:00:00+00:00") -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "fixture",
        "GIT_AUTHOR_EMAIL": "fixture@example.com",
        "GIT_COMMITTER_NAME": "fixture",
        "GIT_COMMITTER_EMAIL": "fixture@example.com",
        "GIT_AUTHOR_DATE": date,
        "GIT_COMMITTER_DATE": date,
    }
    p = subprocess.run(
        ["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return p.stdout.strip()


def _init(repo: Path) -> None:
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    # Let blobless clones fetch single blobs from this repo, as GitHub does
    _git(repo, "config", "uploadpack.allowFilter", "true")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")


def _write(repo: Path, rel: str, doc: dict) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")


def _commit(repo: Path, date: str, message: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message, date=f"{date}T12:00:00+00:00")


def v4_doc(cve: str, text: str, state: str = "PUBLIC", cvss: dict | None = None) -> dict:
    doc = {
        "data_type": "CVE",
        "data_format": "MITRE",
        "data_version": "4.0",
        "CVE_data_meta": {"ID": cve, "ASSIGNER": "secure@example.com", "STATE": state},
        "description": {"description_data": [{"lang": "eng", "value": text}]},
    }
    if state == "PUBLIC":
        doc["problemtype"] = {
            "problemtype_data": [{"description": [{"lang": "eng", "value": "CWE-787"}]}]
        }
        doc["references"] = {
            "reference_data": [
                {"url": "https://example.com/advisory", "refsource": "MISC"},
                {"url": "https://github.com/foo/bar/commit/abc123", "refsource": "MISC"},
            ]
        }
        doc["affects"] = {
            "vendor": {
                "vendor_data": [
                    {"vendor_name": "Foo", "product": {"product_data": [{"product_name": "Bar"}]}}
                ]
            }
        }
    if cvss:
        doc["impact"] = {"cvss": [cvss]}
    return doc


def v5_doc(
    cve: str,
    published: str,
    text: str,
    state: str = "PUBLISHED",
    cvss: float | None = None,
    cwe: str | None = None,
    adp: bool = False,
) -> dict:
    cna: dict = {
        "descriptions": [{"lang": "en", "value": text}],
        "affected": [{"vendor": "Acme", "product": "Widget"}],
        "references": [{"url": "https://www.acme.example/sec", "tags": ["vendor-advisory"]}],
    }
    if cvss is not None:
        cna["metrics"] = [
            {
                "cvssV3_1": {
                    "baseScore": cvss,
                    "vectorString": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
                }
            }
        ]
    if cwe:
        cna["problemTypes"] = [{"descriptions": [{"cweId": cwe, "lang": "en", "type": "CWE"}]}]
    doc = {
        "dataType": "CVE_RECORD",
        "dataVersion": "5.1",
        "cveMetadata": {
            "cveId": cve,
            "state": state,
            "assignerShortName": "Acme",
            "datePublished": f"{published}T10:00:00.000Z",
        },
        "containers": {"cna": cna},
    }
    if adp:
        doc["containers"]["adp"] = [
            {
                "title": "CISA ADP Vulnrichment",
                "metrics": [
                    {"cvssV3_1": {"baseScore": 9.9, "vectorString": "CVSS:3.1/AV:N"}},
                    {"other": {"type": "kev", "content": {"dateAdded": "2024-08-05"}}},
                ],
            }
        ]
    return doc


def _v4_path(cve: str) -> str:
    year, num = cve.split("-")[1:]
    return f"{year}/{num[:-3]}xxx/{cve}.json"


def _v5_path(cve: str) -> str:
    return "cves/" + _v4_path(cve)


def make_v4(repo: Path) -> None:
    _init(repo)
    w = lambda cve, doc: _write(repo, _v4_path(cve), doc)  # noqa: E731
    w("CVE-2019-0002", v4_doc("CVE-2019-0002", "Old bug in Foo."))
    _commit(repo, "2019-05-01", "2019 publication")
    w("CVE-2021-0001", v4_doc("CVE-2021-0001", RESERVED, state="RESERVED"))
    w("CVE-2022-0003", v4_doc("CVE-2022-0003", RESERVED, state="RESERVED"))
    w("CVE-2020-0004", v4_doc("CVE-2020-0004", RESERVED, state="RESERVED"))
    _commit(repo, "2021-01-05", "reserve")
    cvss = {
        "version": "3.1",
        "baseScore": 9.8,
        "vectorString": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
    }
    w("CVE-2021-0001", v4_doc("CVE-2021-0001", "Buffer overflow in Foo Bar.", cvss=cvss))
    _commit(repo, "2021-12-10", "publish CVE-2021-0001")
    w(
        "CVE-2021-0001",
        v4_doc(
            "CVE-2021-0001",
            "Buffer overflow in Foo Bar. It has been exploited in the wild.",
            cvss=cvss,
        ),
    )
    w("CVE-2022-0003", v4_doc("CVE-2022-0003", "** REJECT ** Duplicate.", state="REJECT"))
    _commit(repo, "2022-03-01", "edit and reject")
    w("CVE-2023-0005", v4_doc("CVE-2023-0005", RESERVED, state="RESERVED"))
    _commit(repo, "2022-12-01", "reserve 2023")
    w("CVE-2023-0005", v4_doc("CVE-2023-0005", "Cross-site scripting in Widget."))
    _commit(repo, "2023-06-01", "publish after the v5 cutoff")


def make_v5(repo: Path) -> None:
    _init(repo)
    w = lambda cve, doc: _write(repo, _v5_path(cve), doc)  # noqa: E731
    edited = "Buffer overflow in Foo Bar. It has been exploited in the wild."
    w("CVE-2021-0001", v5_doc("CVE-2021-0001", "2021-12-10", edited, cvss=9.8, adp=True))
    w("CVE-2022-0006", v5_doc("CVE-2022-0006", "2022-05-05", "Imported in bulk."))
    _commit(repo, "2023-03-28", "bulk import")
    w(
        "CVE-2023-0005",
        v5_doc(
            "CVE-2023-0005", "2023-06-01", "Cross-site scripting in Widget.", cvss=7.5, cwe="CWE-79"
        ),
    )
    _commit(repo, "2023-06-01", "publish CVE-2023-0005")
    w("CVE-2024-0007", v5_doc("CVE-2024-0007", "2024-08-01", "Path traversal in Widget."))
    _commit(repo, "2024-08-01", "publish CVE-2024-0007")
    w(
        "CVE-2024-0007",
        v5_doc(
            "CVE-2024-0007",
            "2024-08-01",
            "Path traversal in Widget, exploited in the wild.",
            cvss=8.8,
            adp=True,
        ),
    )
    _commit(repo, "2024-09-01", "enrich CVE-2024-0007")
    w("CVE-2025-0008", v5_doc("CVE-2025-0008", "2025-01-02", "SQL injection in Gadget.", cvss=6.1))
    _commit(repo, "2025-03-01", "late first commit")
    (repo / _v5_path("CVE-2022-0006")).unlink()
    _commit(repo, "2025-04-01", "delete")
    w("CVE-2022-0006", v5_doc("CVE-2022-0006", "2022-05-05", "Imported in bulk."))
    _commit(repo, "2025-05-01", "re-add")
    w("CVE-2025-0009", v5_doc("CVE-2025-0009", "2025-06-01", "Rejected.", state="REJECTED"))
    _commit(repo, "2025-06-01", "rejected")


def make_epss(folder: Path) -> dict[str, tuple[int, str]]:
    folder.mkdir(parents=True)
    sums = {}
    for day, (comment, rows) in EPSS_DAYS.items():
        text = io.StringIO()
        if comment is not None:
            if comment:
                text.write(comment + "\n")
            text.write("cve,epss,percentile\n")
            for cve, score, pct in rows:
                text.write(f"{cve},{score},{pct}\n")
        else:
            text.write("cve,epss\n")
            for cve, score in rows:
                text.write(f"{cve},{score}\n")
        data = gzip.compress(text.getvalue().encode(), mtime=0)
        (folder / f"epss_scores-{day}.csv.gz").write_bytes(data)
        sums[day] = (len(data), hashlib.sha256(data).hexdigest())
    return sums


def _sha(path: Path) -> tuple[int, str]:
    data = path.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def make(dest: Path) -> Path:
    """Build everything into `dest` and return the manifest path."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    make_v4(dest / "src_v4")
    make_v5(dest / "src_v5")
    kev = {
        "catalogVersion": "fixture",
        "count": 3,
        "vulnerabilities": [
            {
                "cveID": "CVE-2021-0001",
                "dateAdded": "2021-12-12",
                "knownRansomwareCampaignUse": "Known",
            },
            {
                "cveID": "CVE-2024-0007",
                "dateAdded": "2024-08-05",
                "knownRansomwareCampaignUse": "Unknown",
            },
            {
                "cveID": "CVE-2025-0008",
                "dateAdded": "2025-03-20",
                "knownRansomwareCampaignUse": "Unknown",
            },
        ],
    }
    (dest / "kev.json").write_text(json.dumps(kev, indent=2) + "\n", encoding="utf-8", newline="\n")
    edb = (
        "id,file,description,date_published,author,type,platform,port,date_added,date_updated,"
        "verified,codes,tags,aliases,screenshot_url,application_url,source_url\n"
        '1,e/a,"XSS",2023-07-01,x,web,php,,2023-07-01,,0,CVE-2023-0005;OSVDB-1,,,,,\n'
        '2,e/b,"Both",2024-12-01,x,rem,lin,,2024-12-01,,0,CVE-2021-0001;CVE-2024-0007,,,,,\n'
        '3,e/c,"PT",2024-09-01,x,web,php,,2024-09-01,,0,CVE-2024-0007,,,,,\n'
        '4,e/d,"None",2024-09-01,x,dos,linux,,2024-09-01,,0,,,,,,\n'
    )
    (dest / "files_exploits.csv").write_text(edb, encoding="utf-8", newline="\n")
    sums = make_epss(dest / "epss")
    with (dest / "epss_checksums.csv").open("w", encoding="utf-8", newline="\n") as f:
        f.write("date,bytes,sha256\n")
        for day in sorted(sums):
            f.write(f"{day},{sums[day][0]},{sums[day][1]}\n")

    def head(repo: str) -> tuple[str, str]:
        return _git(dest / repo, "rev-parse", "HEAD"), _git(dest / repo, "rev-parse", "HEAD^{tree}")

    (c4, t4), (c5, t5) = head("src_v4"), head("src_v5")
    kb, ks = _sha(dest / "kev.json")
    eb, es = _sha(dest / "files_exploits.csv")
    manifest = f"""# Fixture manifest for the vulnerability project (made by make_vuln_fixtures.py)
version: 1
sources:
  - id: cvelist_v4
    kind: git
    format: v4
    url: file:src_v4
    file: repo
    commit: {c4}
    tree: {t4}
    licence: synthetic
  - id: cvelist_v5
    kind: git
    format: v5
    url: file:src_v5
    file: repo
    commit: {c5}
    tree: {t5}
    licence: synthetic
  - id: kev
    url: file:kev.json
    file: known_exploited_vulnerabilities.json
    bytes: {kb}
    sha256: {ks}
    licence: synthetic
  - id: exploitdb
    url: file:files_exploits.csv
    file: files_exploits.csv
    bytes: {eb}
    sha256: {es}
    licence: synthetic
  - id: epss
    kind: series
    url: file:epss
    url_template: file:epss/epss_scores-{{date}}.csv.gz
    file: epss_scores-{{date}}.csv.gz
    start: "2021-12-10"
    end: "2024-08-05"
    checksums: epss_checksums.csv
    workers: 2
    licence: synthetic
"""
    path = dest / "vuln_manifest.yaml"
    path.write_text(manifest, encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    print(make(Path(sys.argv[1])))
