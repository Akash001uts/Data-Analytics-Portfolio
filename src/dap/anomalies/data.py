"""Load the verified Open Source Asset Pricing files: the signal list and monthly returns.

Everything comes out in two tidy tables:

- `doc`: one row per signal (predictors and placebos), with its publication year and the paper's
  sample window;
- `returns`: one row per signal and month, with the long-short return in percent, signed so the
  paper's predicted direction is positive.
"""

from pathlib import Path

import pandas as pd

from dap.common import paths
from dap.common.manifest import load_manifest, verify

DOC_ID = "osap_signal_doc"
PREDICTOR_ID = "osap_predictor_ports"
PLACEBO_ID = "osap_placebo_ports"

# SignalDoc column -> my name. `osap_class` and `rep_quality` are OSAP's verdicts on how well each
# signal replicates, made with hindsight, so nothing that simulates a real-time investor may use
# them.
DOC_COLUMNS = {
    "Acronym": "signal",
    "Cat.Signal": "kind",
    "Predictability in OP": "osap_class",
    "Signal Rep Quality": "rep_quality",
    "Authors": "authors",
    "Year": "pub_year",
    "Journal": "journal",
    "SampleStartYear": "sample_start",
    "SampleEndYear": "sample_end",
    "Return": "paper_return",
    "T-Stat": "paper_t",
    "Cat.Data": "cat_data",
    "Cat.Economic": "cat_economic",
    "Cat.Form": "cat_form",
    "LongDescription": "description",
}
KINDS = ("predictor", "placebo")


def raw_path(source_id: str, raw_dir: Path | None = None, manifest: Path | None = None) -> Path:
    source = load_manifest(manifest or paths.anomalies_manifest_path()).get(source_id)
    path = source.path_in(Path(raw_dir or paths.raw_dir()))
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `dap anomalies fetch` first")
    verify(source, path)  # never analyse a file that has drifted from the manifest
    return path


def read_signal_doc(path: Path) -> pd.DataFrame:
    """Predictors and placebos (OSAP's five dropped signals are left out), indexed by signal."""
    raw = pd.read_csv(path)
    missing = sorted(set(DOC_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    doc = raw[list(DOC_COLUMNS)].rename(columns=DOC_COLUMNS)
    doc["kind"] = doc["kind"].str.lower()
    doc = doc[doc["kind"].isin(KINDS)].copy()
    for col in ("pub_year", "sample_start", "sample_end"):
        doc[col] = doc[col].astype(int)
    if doc["signal"].duplicated().any():
        raise ValueError(f"{path} lists a signal twice")
    bad = doc[doc["sample_end"] < doc["sample_start"]]
    if len(bad):
        raise ValueError(f"sample ends before it starts for {list(bad.signal)}")
    return doc.set_index("signal").sort_index()


def read_long_short(path: Path) -> pd.DataFrame:
    """The 'LS' portfolio from a PortsFull file: signal, month, ret (%), n_long, n_short."""
    raw = pd.read_parquet(
        path,
        columns=["signalname", "port", "date", "ret", "Nlong", "Nshort"],
        filters=[("port", "==", "LS")],
    )
    out = pd.DataFrame(
        {
            "signal": raw["signalname"].astype(str),
            "month": pd.PeriodIndex(pd.to_datetime(raw["date"]), freq="M"),
            "ret": raw["ret"].astype(float),
            "n_long": raw["Nlong"].astype(int),
            "n_short": raw["Nshort"].astype(int),
        }
    )
    out = out.dropna(subset=["ret"])
    if out.duplicated(["signal", "month"]).any():
        raise ValueError(f"{path} has more than one LS return for a signal and month")
    return out.sort_values(["signal", "month"], ignore_index=True)


def combine(doc: pd.DataFrame, predictors: pd.DataFrame, placebos: pd.DataFrame) -> pd.DataFrame:
    """Stack the two return files, keep only signals in `doc`, and check each one has returns."""
    returns = pd.concat([predictors, placebos], ignore_index=True)
    returns = returns[returns["signal"].isin(doc.index)]
    without = sorted(set(doc.index) - set(returns["signal"]))
    if without:
        raise ValueError(f"no returns for {without}")
    returns["kind"] = returns["signal"].map(doc["kind"])
    return returns.sort_values(["signal", "month"], ignore_index=True)


def load(
    raw_dir: Path | None = None, manifest: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(doc, returns) from the verified raw files."""
    doc = read_signal_doc(raw_path(DOC_ID, raw_dir, manifest))
    predictors = read_long_short(raw_path(PREDICTOR_ID, raw_dir, manifest))
    placebos = read_long_short(raw_path(PLACEBO_ID, raw_dir, manifest))
    return doc, combine(doc, predictors, placebos)


def read_portfolio_legs(path: Path, signal: str) -> pd.DataFrame:
    """Every portfolio of one signal, wide: one column per port ('01', ..., 'LS'), by month."""
    raw = pd.read_parquet(
        path, columns=["signalname", "port", "date", "ret"], filters=[("signalname", "==", signal)]
    )
    if raw.empty:
        raise ValueError(f"{path} has no portfolios for {signal}")
    raw["month"] = pd.PeriodIndex(pd.to_datetime(raw["date"]), freq="M")
    return raw.pivot(index="month", columns="port", values="ret").sort_index()
