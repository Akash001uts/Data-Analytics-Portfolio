"""`dap vuln train`: fit every model for both labels, score the test year, write results.json.

Order of work, the same for both labels:
1. Hyperparameters are picked on the validation half-year (average precision), never on test.
2. Every model is fitted on the training split only (no refit on train + validate). Nothing is
   chosen using the test year.
3. Both model types are also refitted without the CVSS inputs and without exploit code maturity
   (`E:`), for the comparisons. The "main" model (whichever type did better on validation) is
   only used for the calibration chart and the EPSS comparison.

Everything the README quotes comes from reports/vuln/results.json.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from dap.common import paths
from dap.common.io import sig, write_json
from dap.common.seeds import SEED, set_seed
from dap.vuln import evaluate as E
from dap.vuln import features as F
from dap.vuln import labels
from dap.vuln import models as M

log = logging.getLogger(__name__)

LABELS = {
    "kev": {
        "eligible": "kev_eligible",
        "y": "kev_365",
        "fast": "kev_within_7d",
        "name": "Exploited in the wild (CISA KEV within 365 days)",
    },
    "edb": {
        "eligible": "edb_eligible",
        "y": "edb_365",
        "fast": "edb_within_7d",
        "name": "Public exploit (Exploit-DB within 365 days)",
    },
}
TOP_SHARE = 0.01  # the fixed workload: review the top 1% of new CVEs
LABEL_COLUMNS = ["split", "kev_eligible", "kev_365", "kev_within_7d", "edb_eligible", "edb_365"]
LABEL_COLUMNS += ["edb_within_7d", "epss_first", "epss_first_model", "published"]
MODEL_NAMES = {
    "cvss_rule": "CVSS rule (CNA score 9 or more)",
    "cvss_bands": "CVSS bands (training rate per band)",
    "logistic": "Logistic regression, all day-one inputs",
    "lightgbm": "LightGBM, all day-one inputs",
    "logistic_no_cvss": "Logistic regression without CVSS inputs",
    "lightgbm_no_cvss": "LightGBM without CVSS inputs",
    "logistic_no_e": "Logistic regression without exploit code maturity (E:)",
    "lightgbm_no_e": "LightGBM without exploit code maturity (E:)",
    "epss": "EPSS, first daily score after publication",
}
PROBABILISTIC = {"cvss_bands", "logistic", "lightgbm"}
PROBABILISTIC |= {f"{m}_no_{x}" for m in ("logistic", "lightgbm") for x in ("cvss", "e")}
SLICES = {
    "all": "All CVEs",
    "after_7d": "Not positive within 7 days",
    "scored": "CNA gave a CVSS score",
    "scored_after_7d": "CNA gave a score, not positive within 7 days",
    "unscored": "No CNA score",
}
PAIRS = [
    ("main", "cvss_bands"),
    ("main", "cvss_rule"),
    ("logistic", "logistic_no_cvss"),
    ("lightgbm", "lightgbm_no_cvss"),
    ("logistic", "logistic_no_e"),
    ("lightgbm", "lightgbm_no_e"),
    ("lightgbm", "logistic"),
    ("cvss_bands", "logistic_no_cvss"),
    ("cvss_bands", "lightgbm_no_cvss"),
    ("logistic", "epss"),
    ("lightgbm", "epss"),
    ("main", "epss"),
]


def table_path() -> Path:
    return paths.processed_dir() / "vuln" / "cves.parquet"


def reports_dir() -> Path:
    return paths.reports_dir() / "vuln"


def load(path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labels and split (kept apart) and the model inputs, row for row."""
    cols = list(dict.fromkeys(LABEL_COLUMNS + list(F.ALLOWED_SOURCE_COLUMNS)))
    df = pd.read_parquet(path or table_path(), columns=cols)
    return df[LABEL_COLUMNS].copy(), F.build(df)


def _ap(score, y) -> float:
    return E.ranking(score, y, {})["average_precision"]


def tune(Xtr, ytr, Xva, yva) -> dict:
    search = {"logistic": [], "lightgbm": []}
    for C in M.LOGISTIC_C:
        pipe = M.logistic(C=C).fit(Xtr, ytr)
        search["logistic"].append({"C": C, "validate_ap": _ap(pipe.predict_proba(Xva)[:, 1], yva)})
        log.info("logistic C=%s: validate AP %.4f", C, search["logistic"][-1]["validate_ap"])
    for params in M.LGBM_GRID:
        pipe = M.lightgbm(**params).fit(Xtr, ytr)
        ap = _ap(pipe.predict_proba(Xva)[:, 1], yva)
        search["lightgbm"].append(params | {"validate_ap": ap})
        log.info("lightgbm %s: validate AP %.4f", params, ap)
    best = {k: max(v, key=lambda r: r["validate_ap"]) for k, v in search.items()}
    main = max(best, key=lambda k: best[k]["validate_ap"])
    return {"search": search, "chosen": best, "main": main}


def _params(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "validate_ap"}


def fit_all(Xtr, ytr, tuning: dict) -> dict:
    lr_c = tuning["chosen"]["logistic"]["C"]
    gbm = _params(tuning["chosen"]["lightgbm"])
    fitted = {
        "cvss_bands": M.CvssBands().fit(Xtr, ytr),
        "logistic": M.logistic(C=lr_c).fit(Xtr, ytr),
        "lightgbm": M.lightgbm(**gbm).fit(Xtr, ytr),
    }
    drops = {"cvss": F.CVSS_FEATURES, "e": ["exploit_maturity"]}
    for x, drop in drops.items():
        feats = F.without(F.FEATURES, drop)
        fitted[f"logistic_no_{x}"] = M.logistic(feats, C=lr_c).fit(Xtr, ytr)
        fitted[f"lightgbm_no_{x}"] = M.lightgbm(feats, **gbm).fit(Xtr, ytr)
    return fitted


def predict(fitted: dict, X: pd.DataFrame, lab: pd.DataFrame, main: str) -> dict[str, np.ndarray]:
    out = {"cvss_rule": M.cvss_rule(X)}
    for name, model in fitted.items():
        out[name] = model.predict_proba(X)[:, 1]
    out["main"] = out[main]
    out["epss"] = lab.epss_first.to_numpy(dtype=float)
    return out


def slice_masks(lab: pd.DataFrame, X: pd.DataFrame, setup: dict) -> dict[str, np.ndarray]:
    fast = (lab[setup["y"]] & lab[setup["fast"]]).to_numpy()
    scored = X.has_cvss.to_numpy() > 0
    return {
        "all": np.ones(len(lab), dtype=bool),
        "after_7d": ~fast,
        "scored": scored,
        "scored_after_7d": scored & ~fast,
        "unscored": ~scored,
    }


def score_slices(lab, X, setup, preds, n_boot=E.N_BOOT) -> dict:
    y_all = lab[setup["y"]].to_numpy(dtype=float)
    out = {}
    for name, mask in slice_masks(lab, X, setup).items():
        y = y_all[mask]
        rule_share = float(preds["cvss_rule"][mask].mean())
        workloads = {"top_1pct": TOP_SHARE}
        if rule_share > 0:
            workloads["rule_workload"] = rule_share
        scores = {m: p[mask] for m, p in preds.items() if m != "main"}
        scores["main"] = preds["main"][mask]
        pairs = PAIRS if name != "unscored" else [p for p in PAIRS if "cvss_rule" not in p]
        single, diffs = E.paired_bootstrap(
            y, scores, workloads, PROBABILISTIC | {"main"}, pairs, n_boot=n_boot
        )
        out[name] = {
            "cves": int(mask.sum()),
            "positives": int(y.sum()),
            "workloads": workloads,
            "epss_coverage": float(np.isfinite(scores["epss"]).mean()),
            "mean_predicted": {m: float(scores[m].mean()) for m in PROBABILISTIC | {"main"}},
            "observed_rate": float(y.mean()),
            "models": single,
            "differences": diffs,
        }
        log.info("%s: %d CVEs, %d positives", name, mask.sum(), y.sum())
    return out


def validate_scores(lab, X, setup, preds) -> dict:
    y_all = lab[setup["y"]].to_numpy(dtype=float)
    out = {}
    for name in ("all", "after_7d"):
        mask = slice_masks(lab, X, setup)[name]
        out[name] = {
            m: E.ranking(p[mask], y_all[mask], {"top_1pct": TOP_SHARE})
            for m, p in preds.items()
            if m != "main"
        }
    return out


def no_score_check(Xtr, Xva, yva, min_cves: int = 200, max_share: float = 0.05) -> dict:
    """The exploration notebook's hint, checked on validation: is a missing score from a CNA that
    usually scores a warning sign? 'Usually scores' is decided on training rows."""
    t = Xtr.groupby("cna").has_cvss.agg(["size", "mean"])
    never = set(t[(t["size"] >= min_cves) & (t["mean"] <= max_share)].index)
    usual = ~Xva.cna.isin(never).to_numpy()
    scored = Xva.has_cvss.to_numpy() > 0
    y = np.asarray(yva, dtype=float)
    groups = {
        "usually_scoring_cna_no_score": usual & ~scored,
        "usually_scoring_cna_scored": usual & scored,
        "never_scoring_cna": ~usual,
    }
    return {
        k: {
            "cves": int(m.sum()),
            "positives": int(y[m].sum()),
            "per_1000": 1000 * float(y[m].mean()) if m.any() else None,
        }
        for k, m in groups.items()
    }


def run_label(key: str, lab: pd.DataFrame, X: pd.DataFrame, n_boot: int = E.N_BOOT) -> dict:
    setup = LABELS[key]
    elig = lab[setup["eligible"]].to_numpy()
    part = {s: elig & (lab.split == s).to_numpy() for s in ("train", "validate", "test")}
    tr, va, te = part["train"], part["validate"], part["test"]
    y = lab[setup["y"]].to_numpy(dtype=int)
    log.info("%s: tuning on %d training and %d validation CVEs", key, tr.sum(), va.sum())
    tuning = tune(X[tr], y[tr], X[va], y[va])
    fitted = fit_all(X[tr], y[tr], tuning)
    main = tuning["main"]
    val_preds = predict(fitted, X[va], lab[va], main)
    test_preds = predict(fitted, X[te], lab[te], main)
    epss_models = lab[te].epss_first_model.value_counts().sort_index()
    return {
        "name": setup["name"],
        "counts": {
            s: {"cves": int(m.sum()), "positives": int(y[m].sum())} for s, m in part.items()
        },
        "tuning": tuning,
        "validate": validate_scores(lab[va], X[va], setup, val_preds),
        "no_score_check_validate": no_score_check(X[tr], X[va], y[va]),
        "test": score_slices(lab[te], X[te], setup, test_preds, n_boot=n_boot),
        "calibration_test": E.reliability(test_preds["main"], y[te]),
        "epss_models_test": {str(k): int(v) for k, v in epss_models.items()},
        "explain": {
            "logistic_weights": M.logistic_weights(fitted["logistic"]),
            "lightgbm_importance": M.lightgbm_importance(fitted["lightgbm"]),
        },
    }


def train(table: Path | None = None, out_dir: Path | None = None, n_boot: int = E.N_BOOT) -> dict:
    from dap.vuln import figures, readme

    set_seed()
    lab, X = load(table)
    results = {
        "settings": {
            "seed": SEED,
            "bootstrap_resamples": n_boot,
            "top_share": TOP_SHARE,
            "refit": "training split only; validation picks hyperparameters and the main model",
            "after_first_test_run": [
                "widened the logistic regression C grid (best was on its edge on validation)",
                "fixed exploit links to include packetstorm.news and packetstormsecurity.net, "
                "and rebuilt",
                "added the without-CVSS and without-E fits for both model types, not only the "
                "main one",
            ],
            "lightgbm_grid_note": "best settings sit at grid corners for both labels; left as "
            "is because validation differences are within noise",
            "split": {
                "train_end": labels.TRAIN_END,
                "validate_end": labels.VALIDATE_END,
                "test_end": labels.FOLLOW_UP_END,
            },
            "features": list(F.FEATURES),
            "cvss_features": list(F.CVSS_FEATURES),
            "min_category_count": M.MIN_CATEGORY_COUNT,
            "text_vocab": M.TEXT_VOCAB,
            "rule_threshold": M.RULE_THRESHOLD,
            "model_names": MODEL_NAMES,
            "slice_names": SLICES,
        },
        "labels": {key: run_label(key, lab, X, n_boot=n_boot) for key in LABELS},
    }
    results = sig(results)
    out = Path(out_dir or reports_dir())
    path = out / "results.json"
    write_json(path, results)
    if out_dir is None:
        readme.update(results)
    figs = figures.make_all(results, out / "figures")
    return {"results": path, "figures": figs, "stats": results}
