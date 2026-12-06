"""`dap anomalies train`: run every analysis and write reports/anomalies/results.json.

The per-signal numbers go to reports/anomalies/signals.csv (summary statistics only; the monthly
returns stay in data/raw). Figures are drawn from those two files.
"""

import logging
from pathlib import Path

import pandas as pd

from dap.anomalies import evaluate as E
from dap.anomalies import factors as F
from dap.anomalies import periods as P
from dap.anomalies import realtime as RT
from dap.anomalies.data import PREDICTOR_ID, load, raw_path, read_portfolio_legs
from dap.common import paths
from dap.common.io import sig, write_json

log = logging.getLogger(__name__)

SIGNAL_COLUMNS = [
    "kind",
    "osap_class",
    "authors",
    "pub_year",
    "journal",
    "sample_start",
    "sample_end",
    "paper_return",
    "paper_t",
    "cat_data",
    "cat_economic",
]


THIN_PORTFOLIO = 20  # median stocks in the smaller leg; below this a portfolio is mostly noise


def reports_dir() -> Path:
    return paths.reports_dir() / "anomalies"


def signals_table(doc: pd.DataFrame, panel: pd.DataFrame, scalable: pd.Index) -> pd.DataFrame:
    per = E.by_period(panel)
    first = panel.groupby("signal")["month"].min().astype(str).rename("first_month")
    last = panel.groupby("signal")["month"].max().astype(str).rename("last_month")
    legs = panel.assign(leg=panel[["n_long", "n_short"]].min(axis=1))
    stocks = legs.groupby("signal")["leg"].median().rename("median_stocks_smaller_leg")
    out = doc[SIGNAL_COLUMNS].join([first, last, stocks, per], how="inner")
    out["scalable"] = out.index.isin(scalable)
    out["retention"] = (out["mean_post_pub"] / out["mean_in_sample"]).where(out["scalable"])
    return out


def write_signals(table: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, float_format="%.6g", lineterminator="\n", index_label="signal")
    return path


def factor_adjusted(panel: pd.DataFrame, factors: pd.DataFrame) -> dict:
    """The decay analysis again, on returns with each signal's factor exposure taken out."""
    frame = E.decay_frame(panel)
    adjusted = F.adjust(frame, factors, ["post_sample", "post_pub"])
    stats = P.in_sample_stats(adjusted)
    ok = P.scalable(stats)
    scaled = P.scale(adjusted, stats, ok)
    return {
        "factors": list(F.FACTORS),
        "factor_signals": F.FACTOR_SIGNALS,
        "months": [str(factors.index.min()), str(factors.index.max())],
        "signals": int(adjusted["signal"].nunique()),
        "scalable": int(len(ok)),
        "in_sample_alpha_mean": float(stats.loc[ok, "mean"].mean()),
        "scaled": E.decay(scaled, "ret_scaled"),
        "unscaled": E.decay(adjusted, "ret"),
    }


def analyse(
    doc: pd.DataFrame, returns: pd.DataFrame, factors: pd.DataFrame | None = None
) -> tuple[dict, pd.DataFrame]:
    """Every analysis. `factors` (from factors.build) is optional so tests can skip that part."""
    predictors = doc[doc["kind"] == "predictor"]
    panel = P.assign(returns[returns["kind"] == "predictor"], doc)
    stats = P.in_sample_stats(panel)
    ok = P.scalable(stats)
    scaled = P.scale(panel, stats, ok)
    placebo_panel = P.assign(returns[returns["kind"] == "placebo"], doc)
    placebo_stats = P.in_sample_stats(placebo_panel)
    table = signals_table(doc, pd.concat([panel, placebo_panel], ignore_index=True), ok)
    pred_table = table[table["kind"] == "predictor"]

    strong = ok[stats.loc[ok, "t"] >= E.HLZ_T]
    weak = ok.difference(strong)
    thin = pred_table.index[pred_table["median_stocks_smaller_leg"] < THIN_PORTFOLIO]
    clear = ok.intersection(predictors.index[predictors["osap_class"] == "1_clear"])
    first = pd.to_datetime(pred_table["first_month"]).dt.year
    log.info("decay regressions on %d scalable signals", len(ok))

    results = {
        "data": {
            "predictors": int(len(predictors)),
            "placebos": int((doc["kind"] == "placebo").sum()),
            "first_month": str(returns["month"].min()),
            "last_month": str(returns["month"].max()),
            "predictor_months": int(len(panel)),
            "scalable_predictors": int(len(ok)),
            "thin_portfolios": sorted(thin),
            "data_starts_after_paper_sample": int((first > pred_table["sample_start"]).sum()),
            "data_ends_before_2025": int(
                (pd.to_datetime(pred_table["last_month"]).dt.year < 2025).sum()
            ),
            "publication_years": [
                int(predictors["pub_year"].min()),
                int(predictors["pub_year"].max()),
            ],
        },
        "replication": E.replication(predictors, stats),
        "decay": {
            "scaled": E.decay(scaled, "ret_scaled"),
            "scaled_with_trend": E.decay_with_trend(scaled, "ret_scaled"),
            "scaled_1_clear": E.decay(scaled[scaled["signal"].isin(clear)], "ret_scaled"),
            "scaled_before_2020": E.decay(scaled[scaled["month"].dt.year < 2020], "ret_scaled"),
            "scaled_t_below_3": E.decay(scaled[scaled["signal"].isin(weak)], "ret_scaled"),
            "scaled_t_3_or_more": E.decay(scaled[scaled["signal"].isin(strong)], "ret_scaled"),
            "scaled_without_thin_portfolios": E.decay(
                scaled[~scaled["signal"].isin(thin)], "ret_scaled"
            ),
            "unscaled_all_predictors": E.decay(panel, "ret"),
        },
        "survival": E.survival(pred_table, ok),
        "multiple_testing": {
            "predictors_in_sample": E.multiple_testing(stats["t"]),
            "predictors_post_publication": E.multiple_testing(pred_table["t_post_pub"]),
            "placebos_in_sample": E.multiple_testing(placebo_stats["t"]),
        },
        "event_time": E.event_time(scaled),
        "realtime": RT.compare(returns[returns["kind"] == "predictor"], predictors["pub_year"]),
        "settings": {
            "scalable_rule": "in-sample mean > 0 and in-sample t > 1.96",
            "publication_year": "counts as before publication (post_pub starts the next January)",
            "standard_errors": "clustered by month; Driscoll-Kraay as a check",
            "driscoll_kraay_lags": E.DK_LAGS,
            "multiple_testing_alpha": E.ALPHA,
            "hlz_t": E.HLZ_T,
            "survival_min_post_pub_months": 24,
            "thin_portfolio_stocks": THIN_PORTFOLIO,
            "osap_release": "2026.10",
            "realtime_entry_t": RT.T_ENTRY,
            "realtime_min_history_months": RT.MIN_HISTORY,
            "realtime_min_signals": RT.MIN_SIGNALS,
            "bootstrap": "paired stationary bootstrap over months",
            "bootstrap_mean_block_months": RT.BLOCK,
            "bootstrap_resamples": RT.N_BOOT,
            "seed": RT.SEED,
        },
    }
    if factors is not None:
        log.info("factor-adjusted decay")
        results["factor_adjusted"] = factor_adjusted(panel, factors)
    return sig(results), table


def load_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(doc, returns, factors) from the verified raw files."""
    doc, returns = load()
    size_legs = read_portfolio_legs(raw_path(PREDICTOR_ID), F.FACTOR_SIGNALS["size"])
    return doc, returns, F.build(size_legs, returns)


def train(out_dir: Path | None = None) -> dict:
    from dap.anomalies import figures, readme

    results, table = analyse(*load_all())
    out = Path(out_dir or reports_dir())
    results_path = out / "results.json"
    write_json(results_path, results)
    if out_dir is None:
        readme.update(results)
    signals_path = write_signals(table, out / "signals.csv")
    figs = figures.make_all(results, table, out / "figures")
    return {"results": results_path, "signals": signals_path, "figures": figs, "stats": results}
