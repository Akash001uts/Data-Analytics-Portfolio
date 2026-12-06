"""Tests for the vulnerability models: the input allowlist, the ranking metrics and a small
end-to-end training run on made-up CVEs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from dap.vuln import evaluate as E
from dap.vuln import features as F
from dap.vuln import labels, readme
from dap.vuln import models as M

REPO = Path(__file__).resolve().parent.parent
WORDS = [
    "remote",
    "code",
    "execution",
    "buffer",
    "overflow",
    "sql",
    "injection",
    "cross",
    "site",
    "scripting",
    "plugin",
    "router",
]


def _records(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.to_datetime("2021-11-01") + pd.to_timedelta(rng.integers(0, 1490, n), unit="D")
    scored = rng.random(n) < 0.6
    score = np.where(scored, rng.uniform(2, 10, n).round(1), np.nan)
    cna = rng.choice(["microsoft", "secure@microsoft.com", "apple", "mitre", "cisco"], n)
    vector = np.where(scored, "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H/E:U", None)
    risk = 0.01 + 0.08 * (np.nan_to_num(score) >= 9) + 0.04 * (cna == "apple")
    kev = rng.random(n) < risk
    edb = rng.random(n) < risk * 2
    df = pd.DataFrame(
        {
            "cve": [f"CVE-2024-{i:05d}" for i in range(n)],
            "published": days.strftime("%Y-%m-%d"),
            "assigner": cna,
            "source_format": np.where(days < "2023-04-01", "v4", "v5"),
            "cvss_version": np.where(scored, "3.1", None),
            "cvss_score": score,
            "cvss_vector": vector,
            "cwe": [["CWE-79"] if i % 3 else [] for i in range(n)],
            "n_references": rng.integers(1, 8, n),
            "reference_domains": [["github.com"] if i % 2 else ["example.com"] for i in range(n)],
            "reference_tags": [["patch"] if i % 4 else [] for i in range(n)],
            "has_patch_ref": rng.random(n) < 0.3,
            "exploit_ref_at_publication": rng.random(n) < 0.02,
            "description": [" ".join(rng.choice(WORDS, 8)) for _ in range(n)],
            "kev_365": kev,
            "kev_within_7d": kev & (rng.random(n) < 0.5),
            "edb_365": edb,
            "edb_within_7d": edb & (rng.random(n) < 0.5),
            "epss_first": rng.uniform(0, 0.1, n),
            "epss_first_model": "v2023.03.01",
        }
    )
    df["split"] = labels.split_for(df.published)
    df["kev_eligible"] = df.published <= labels.FOLLOW_UP_END
    df["edb_eligible"] = df.kev_eligible
    return df


def test_features_read_only_the_allowlist():
    df = _records(200)
    only_allowed = df[list(F.ALLOWED_SOURCE_COLUMNS)]
    X = F.build(only_allowed)  # would raise if it needed anything else
    assert tuple(X.columns) == F.FEATURES
    assert not any(c.startswith(F.FORBIDDEN_PREFIXES) for c in F.FEATURES)
    assert not any(c.startswith(F.FORBIDDEN_PREFIXES) for c in F.ALLOWED_SOURCE_COLUMNS)


def test_features_ignore_the_labels():
    df = _records(300)
    flipped = df.assign(kev_365=~df.kev_365, edb_365=~df.edb_365, epss_first=1.0, split="test")
    pd.testing.assert_frame_equal(F.build(df), F.build(flipped))


def test_cvss_features_are_model_inputs():
    assert set(F.CVSS_FEATURES) <= set(F.FEATURES)
    assert "has_cvss" not in F.without(F.FEATURES, F.CVSS_FEATURES)


@pytest.mark.parametrize(
    "vector, expected",
    [
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:U/C:H/I:H/A:H/E:F", {"AV": "N", "UI": "R", "E": "F"}),
        ("CVSS:4.0/AV:L/AC:L/AT:N/PR:L/UI:N/VC:H/VI:L/VA:N", {"AV": "L", "C": "H", "I": "L"}),
        ("AV:N/AC:L/Au:N/C:P/I:P/A:P", {"PR": "N", "C": "P"}),
        (None, {}),
    ],
)
def test_parse_vector(vector, expected):
    got = F.parse_vector(vector)
    assert {k: got.get(k) for k in expected} == expected


def test_average_precision_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.random(500) < 0.1
    for s in (rng.random(500), rng.integers(0, 4, 500).astype(float)):  # untied, then tied
        assert E.ranking(s, y, {})["average_precision"] == pytest.approx(
            average_precision_score(y, s)
        )


def test_recall_splits_tied_groups_fairly():
    # Four tied at the top with two positives among them; a workload of two takes half the group
    s = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=float)
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    assert E.ranking(s, y, {"w": 0.2})["recall_w"] == pytest.approx(0.5)
    # Row order mustn't matter
    perm = np.array([3, 1, 0, 2, 4, 5, 6, 7, 8, 9])
    assert E.ranking(s[perm], y[perm], {"w": 0.2})["recall_w"] == pytest.approx(0.5)
    assert E.ranking(s, y, {"w": 0.4})["recall_w"] == pytest.approx(1.0)


def test_missing_scores_rank_last():
    s = np.array([np.nan, 0.2, 0.1])
    y = np.array([1, 0, 0])
    assert E.ranking(s, y, {"w": 2 / 3})["recall_w"] == 0


def test_paired_bootstrap_difference_of_a_model_with_itself_is_zero():
    rng = np.random.default_rng(2)
    y = rng.random(400) < 0.1
    s = rng.random(400)
    single, diffs = E.paired_bootstrap(
        y, {"a": s, "b": s.copy()}, {"top": 0.1}, pairs=[("a", "b")], n_boot=50
    )
    d = diffs["a minus b"]["average_precision"]
    assert d["estimate"] == d["ci_low"] == d["ci_high"] == 0
    x = single["a"]["recall_top"]
    assert x["ci_low"] <= x["estimate"] <= x["ci_high"]


def test_cvss_bands_learn_training_rates():
    X = F.build(_records(1000))
    y = (X.cvss_score >= 9).to_numpy(dtype=int)
    p = M.CvssBands().fit(X, y).predict_proba(X)[:, 1]
    assert p[(X.cvss_score >= 9).to_numpy()].min() == 1
    assert p[(X.has_cvss == 0).to_numpy()].max() == 0


def test_cna_names_merge_before_encoding():
    X = F.build(_records(200))
    assert "secure@microsoft.com" not in set(X.cna)


def test_train_end_to_end(tmp_path, monkeypatch):
    from dap.vuln import train as T

    monkeypatch.setattr(M, "LOGISTIC_C", (0.1,))
    monkeypatch.setattr(
        M, "LGBM_GRID", [{"num_leaves": 7, "min_child_samples": 20, "n_estimators": 50}]
    )
    table = tmp_path / "cves.parquet"
    _records().to_parquet(table)
    out = T.train(table=table, out_dir=tmp_path / "reports", n_boot=20)
    r = json.loads(out["results"].read_text(encoding="utf-8"))
    for key in ("kev", "edb"):
        lab = r["labels"][key]
        assert set(lab["test"]) == set(T.SLICES)
        assert lab["tuning"]["main"] in ("logistic", "lightgbm")
        assert lab["counts"]["test"]["positives"] > 0
        assert "logistic minus logistic_no_cvss" in lab["test"]["scored"]["differences"]
    assert all(Path(f).exists() for f in out["figures"])
    assert readme.START in readme.render(r)


def test_readme_block_matches_committed_results():
    results = REPO / "reports" / "vuln" / "results.json"
    if not results.exists():
        pytest.skip("no committed results yet")
    from dap.common import generated

    r = json.loads(results.read_text(encoding="utf-8"))
    block = generated.current_block(readme.readme_path(), readme.START, readme.END)
    assert block == readme.render(r)
