"""Model inputs: only what a team could see in the CVE record on the day it was published.

Every input comes from the CNA's as-published record (see `records.FIELDS`). Nothing from the
labels, EPSS, the split, git timing or dates goes in. `ALLOWED_SOURCE_COLUMNS` lists every column
the feature code may read, and a test checks it.

Encoders (top CNAs, top CWEs, the word vocabulary, scaling) are fitted inside the model pipeline on
training rows only.
"""

import re

import numpy as np
import pandas as pd

# The only columns of cves.parquet the features may read
ALLOWED_SOURCE_COLUMNS = (
    "assigner",
    "source_format",
    "cvss_version",
    "cvss_score",
    "cvss_vector",
    "cwe",
    "n_references",
    "reference_domains",
    "reference_tags",
    "has_patch_ref",
    "exploit_ref_at_publication",
    "description",
)
# Columns that must never reach a model, whatever happens to the code above
FORBIDDEN_PREFIXES = (
    "kev_",
    "edb_",
    "epss_",
    "split",
    "git_",
    "as_published",
    "date_",
    "published",
)

VECTOR_PARTS = ("AV", "AC", "PR", "UI", "S", "C", "I", "A")
TAGS = (
    "exploit",
    "patch",
    "vendor-advisory",
    "third-party-advisory",
    "technical-description",
    "issue-tracking",
    "vdb-entry",
    "mitigation",
    "release-notes",
)
CATEGORICAL = ("cna", "cwe_first", "cvss_version", "source_format", "exploit_maturity")
CATEGORICAL += tuple(f"cvss_{p}" for p in VECTOR_PARTS)
NUMERIC = (
    "has_cvss",
    "cvss_score",
    "n_references",
    "n_domains",
    "n_cwe",
    "has_patch_ref",
    "exploit_ref_at_publication",
    "has_github_ref",
    "description_words",
)
NUMERIC += tuple(f"tag_{t.replace('-', '_')}" for t in TAGS)
TEXT = "description"
FEATURES = (*CATEGORICAL, *NUMERIC, TEXT)

# The CVSS group, for the "with and without CVSS" comparison
CVSS_FEATURES = (
    "has_cvss",
    "cvss_score",
    "cvss_version",
    "exploit_maturity",
    *(f"cvss_{p}" for p in VECTOR_PARTS),
)
# v4.0 vectors name the impact metrics differently
_V4_NAMES = {"VC": "C", "VI": "I", "VA": "A"}
_PART = re.compile(r"(?:^|/)([A-Za-z]+):([A-Za-z])")


def parse_vector(vector: str | None) -> dict[str, str]:
    """Base metrics plus exploit code maturity (`E`) from a v2, v3 or v4 vector string."""
    out = {}
    if not vector:
        return out
    for key, value in _PART.findall(str(vector)):
        key = _V4_NAMES.get(key, key)
        if key == "Au":  # v2's authentication is the closest thing to privileges required
            key = "PR"
        if key in VECTOR_PARTS or key == "E":
            out.setdefault(key, value.upper())
    return out


def _tag(tags, name: str) -> bool:
    return any(t == name or t == f"x_refsource_{name}" for t in tags)


def build(df: pd.DataFrame) -> pd.DataFrame:
    """One row of model inputs per CVE. Reads only ALLOWED_SOURCE_COLUMNS."""
    from dap.vuln.cna import normalise

    src = df[list(ALLOWED_SOURCE_COLUMNS)]
    vec = src.cvss_vector.map(parse_vector)
    out = pd.DataFrame(index=df.index)
    out["cna"] = normalise(src.assigner).fillna("unknown")
    out["cwe_first"] = src.cwe.map(lambda c: c[0] if len(c) else "none")
    out["cvss_version"] = src.cvss_version.fillna("none")
    out["source_format"] = src.source_format
    out["exploit_maturity"] = vec.map(lambda v: v.get("E", "none"))
    for p in VECTOR_PARTS:
        out[f"cvss_{p}"] = vec.map(lambda v, p=p: v.get(p, "none"))
    out["has_cvss"] = src.cvss_score.notna().astype(float)
    out["cvss_score"] = src.cvss_score.fillna(0.0)
    out["n_references"] = np.log1p(src.n_references.astype(float))
    out["n_domains"] = src.reference_domains.map(len).astype(float)
    out["n_cwe"] = src.cwe.map(len).astype(float)
    out["has_patch_ref"] = src.has_patch_ref.astype(float)
    out["exploit_ref_at_publication"] = src.exploit_ref_at_publication.astype(float)
    out["has_github_ref"] = src.reference_domains.map(
        lambda ds: any(d == "github.com" for d in ds)
    ).astype(float)
    text = src.description.fillna("")
    out["description_words"] = np.log1p(text.str.split().str.len().astype(float))
    for t in TAGS:
        out[f"tag_{t.replace('-', '_')}"] = src.reference_tags.map(
            lambda tags, t=t: _tag(tags, t)
        ).astype(float)
    out[TEXT] = text
    return out[list(FEATURES)]


def without(features: tuple[str, ...], drop) -> tuple[str, ...]:
    drop = set(drop)
    return tuple(f for f in features if f not in drop)
