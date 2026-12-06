"""Turn an as-published CVE record (JSON 4 or JSON 5) into one row of features.

Only what the CNA published on the day is read: the `cna` container in JSON 5, and the core fields
in JSON 4. The `adp` containers (CISA's KEV status, Vulnrichment scores, SSVC) and anything from NVD
are never read, because they are added later and some of them are the label itself.
"""

import json
import re
from typing import Any
from urllib.parse import urlparse

# Every column a parsed record can have. A test checks parse_v4 and parse_v5 return exactly these.
FIELDS = (
    "description",
    "assigner",
    "cwe",
    "cvss_version",
    "cvss_score",
    "cvss_vector",
    "cvss_v4_score",
    "n_references",
    "reference_domains",
    "reference_tags",
    "has_patch_ref",
    "vendor",
    "product",
    "date_public",
)
# parse() adds one more column, parse_error, for records that don't follow their schema

_CWE = re.compile(r"CWE-\d+")
_PATCH = re.compile(r"(/commit/|/commits/|/pull/|patch|/security/advisories/|/releases/)", re.I)


def load_json(data: bytes) -> Any:
    """Parse a record from git. A few hand-edited records hold Windows-1252 bytes or raw control
    characters, which strict UTF-8 JSON rejects; read them leniently instead of crashing."""
    return json.loads(data.decode("utf-8", errors="replace"), strict=False)


def _english(items: list[dict[str, Any]]) -> str:
    texts = [d.get("value", "") for d in items if str(d.get("lang", "en")).lower().startswith("en")]
    return " ".join(t.strip() for t in texts if t).strip()


def _domain(url: str) -> str:
    host = urlparse(url.strip()).netloc.lower()
    return host.removeprefix("www.")


def _refs(urls: list[str], tags: list[str]) -> dict[str, Any]:
    domains = sorted({d for d in (_domain(u) for u in urls) if d})
    return {
        "n_references": len(urls),
        "reference_domains": domains,
        "reference_tags": sorted({t.lower() for t in tags}),
        "has_patch_ref": any(_PATCH.search(u) for u in urls)
        or "patch" in {t.lower() for t in tags},
    }


def _version_of(vector: str, fallback: str | None) -> str | None:
    m = re.match(r"CVSS:(\d\.\d)", vector or "")
    return m.group(1) if m else fallback


def parse_v5(doc: dict[str, Any]) -> dict[str, Any]:
    meta = doc.get("cveMetadata", {})
    cna = doc.get("containers", {}).get("cna", {})  # never containers["adp"]
    cwes = sorted(
        {
            m
            for pt in cna.get("problemTypes", [])
            for d in pt.get("descriptions", [])
            for m in _CWE.findall(f"{d.get('cweId', '')} {d.get('description', '')}")
        }
    )
    scores: dict[str, dict[str, Any]] = {}
    for m in cna.get("metrics", []):
        for key in ("cvssV3_1", "cvssV3_0", "cvssV4_0", "cvssV2_0"):
            if key in m and key not in scores:
                scores[key] = m[key]
    main = next((scores[k] for k in ("cvssV3_1", "cvssV3_0", "cvssV2_0") if k in scores), None)
    if main is None:
        main = scores.get("cvssV4_0")
    refs = cna.get("references", [])
    affected = cna.get("affected", [{}]) or [{}]
    return {
        "description": _english(cna.get("descriptions", [])),
        "assigner": str(meta.get("assignerShortName") or "").lower() or None,
        "cwe": cwes,
        "cvss_version": main and _version_of(main.get("vectorString", ""), main.get("version")),
        "cvss_score": main and main.get("baseScore"),
        "cvss_vector": main and main.get("vectorString"),
        "cvss_v4_score": scores.get("cvssV4_0", {}).get("baseScore"),
        **_refs([r.get("url", "") for r in refs], [t for r in refs for t in r.get("tags", [])]),
        "vendor": affected[0].get("vendor"),
        "product": affected[0].get("product"),
        "date_public": str(meta.get("datePublished") or "")[:10] or None,
    }


def _find_cvss(node: Any) -> list[dict[str, Any]]:
    """JSON 4 puts scores in many shapes (dict, list, nested); collect every dict with a score."""
    found = []
    if isinstance(node, dict):
        if "baseScore" in node or "vectorString" in node:
            found.append(node)
        for v in node.values():
            found += _find_cvss(v)
    elif isinstance(node, list):
        for v in node:
            found += _find_cvss(v)
    return found


def _score(x: Any) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_v4(doc: dict[str, Any]) -> dict[str, Any]:
    meta = doc.get("CVE_data_meta", {})
    cwes = sorted(
        {
            m
            for pt in doc.get("problemtype", {}).get("problemtype_data", [])
            for d in pt.get("description", [])
            for m in _CWE.findall(str(d.get("value", "")))
        }
    )
    cvss = _find_cvss(doc.get("impact"))
    # Prefer a v3 vector, then anything with a numeric score
    cvss.sort(key=lambda c: (not str(c.get("vectorString", "")).startswith("CVSS:3"),))
    main = next((c for c in cvss if _score(c.get("baseScore")) is not None), None)
    refs = doc.get("references", {}).get("reference_data", [])
    vendors = doc.get("affects", {}).get("vendor", {}).get("vendor_data", [{}]) or [{}]
    products = vendors[0].get("product", {}).get("product_data", [{}]) or [{}]
    assigner = str(meta.get("ASSIGNER") or "").lower()
    return {
        "description": _english(doc.get("description", {}).get("description_data", [])),
        "assigner": assigner or None,
        "cwe": cwes,
        "cvss_version": main and _version_of(main.get("vectorString", ""), main.get("version")),
        "cvss_score": main and _score(main.get("baseScore")),
        "cvss_vector": main and main.get("vectorString"),
        "cvss_v4_score": None,
        **_refs([r.get("url", "") for r in refs], [t for r in refs for t in r.get("tags", [])]),
        "vendor": vendors[0].get("vendor_name"),
        "product": products[0].get("product_name"),
        "date_public": str(meta.get("DATE_PUBLIC") or "")[:10] or None,
    }


def parse(data: bytes, source_format: str) -> dict[str, Any]:
    try:
        doc = load_json(data)
        row = parse_v5(doc) if source_format == "v5" else parse_v4(doc)
        row["parse_error"] = False
    except (ValueError, AttributeError, TypeError, KeyError, IndexError):
        # A handful of hand-edited records break the schema; keep the CVE, with no features
        row = dict.fromkeys(FIELDS)
        row.update(cwe=[], reference_domains=[], reference_tags=[], n_references=0)
        row["has_patch_ref"] = False
        row["parse_error"] = True
    for k in ("cvss_version", "cvss_score", "cvss_vector"):
        if row[k] in (False, "", {}):
            row[k] = None
    return row
