"""The models, from the simplest rule up.

- CVSS rule: flag every CVE the CNA scored 9 or more. A yes/no list, no ranking inside it.
- CVSS bands: the training rate of the CVE's CVSS band, with "no CNA score" as its own band.
- Logistic regression and LightGBM on every day-one input (features.FEATURES), with the record's
  description as TF-IDF words.

Every encoder sits inside the pipeline, so it's fitted on the training rows only.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dap.common.seeds import SEED
from dap.vuln import features as F

RULE_THRESHOLD = 9.0
BAND_EDGES = (4.0, 7.0, 9.0)
LOGISTIC_C = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
LGBM_GRID = [
    {"num_leaves": leaves, "min_child_samples": child, "n_estimators": trees}
    for leaves in (7, 31)
    for child in (20, 100)
    for trees in (200, 600)
]
MIN_CATEGORY_COUNT = 30  # CNAs, CWEs and so on with fewer training rows share one "other" column
TEXT_VOCAB = {"logistic": 20_000, "lightgbm": 2_000}


def cvss_rule(X: pd.DataFrame) -> np.ndarray:
    return ((X.has_cvss > 0) & (X.cvss_score >= RULE_THRESHOLD)).to_numpy(dtype=float)


def cvss_band(X: pd.DataFrame) -> np.ndarray:
    band = np.digitize(X.cvss_score.to_numpy(), BAND_EDGES) + 1
    return np.where(X.has_cvss.to_numpy() > 0, band, 0)


class CvssBands:
    """Each CVE gets its CVSS band's rate in the training data."""

    def fit(self, X: pd.DataFrame, y) -> "CvssBands":
        b = pd.Series(cvss_band(X))
        self.rates_ = pd.Series(np.asarray(y, dtype=float)).groupby(b).mean().to_dict()
        self.base_ = float(np.mean(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.array([self.rates_.get(b, self.base_) for b in cvss_band(X)])
        return np.c_[1 - p, p]


def _columns(features: tuple[str, ...], kind: str) -> ColumnTransformer:
    cats = [c for c in F.CATEGORICAL if c in features]
    nums = [c for c in F.NUMERIC if c in features]
    parts = [
        (
            "categories",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=MIN_CATEGORY_COUNT,
                sparse_output=True,
            ),
            cats,
        ),
        ("numbers", StandardScaler() if kind == "logistic" else "passthrough", nums),
    ]
    if F.TEXT in features:
        words = TfidfVectorizer(
            min_df=20,
            max_df=0.5,
            max_features=TEXT_VOCAB[kind],
            ngram_range=(1, 2),
            sublinear_tf=True,
            dtype=np.float32,
        )
        parts.append(("words", words, F.TEXT))
    return ColumnTransformer(parts, sparse_threshold=1.0)


def logistic(features: tuple[str, ...] = F.FEATURES, C: float = 0.1) -> Pipeline:
    model = LogisticRegression(C=C, max_iter=3000, solver="lbfgs")
    return Pipeline([("inputs", _columns(features, "logistic")), ("model", model)])


def lightgbm(features: tuple[str, ...] = F.FEATURES, **params) -> Pipeline:
    model = LGBMClassifier(
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=1.0,
        random_state=SEED,
        deterministic=True,
        force_row_wise=True,
        n_jobs=4,
        verbose=-1,
        **params,
    )
    return Pipeline([("inputs", _columns(features, "lightgbm")), ("model", model)])


def logistic_weights(pipe: Pipeline, top: int = 15) -> dict[str, list]:
    names = pipe.named_steps["inputs"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_[0]
    order = np.argsort(coef)
    return {
        "highest": [[str(names[i]), float(coef[i])] for i in order[::-1][:top]],
        "lowest": [[str(names[i]), float(coef[i])] for i in order[:top]],
    }


def lightgbm_importance(pipe: Pipeline, top: int = 15) -> list:
    names = pipe.named_steps["inputs"].get_feature_names_out()
    gain = pipe.named_steps["model"].booster_.feature_importance("gain")
    share = gain / gain.sum() if gain.sum() else gain
    order = np.argsort(-share, kind="stable")[:top]
    return [[str(names[i]), float(share[i])] for i in order]
