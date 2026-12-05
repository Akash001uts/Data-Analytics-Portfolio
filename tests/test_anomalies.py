"""Anomaly decay checks on small made-up signals. Needs no data; real-data checks skip."""

import hashlib

import numpy as np
import pandas as pd
import pytest
import yaml

from dap.anomalies import data as D
from dap.anomalies import periods as P
from dap.cli import main
from dap.common import paths
from dap.common.manifest import load_manifest

COMMIT = "dd1054254c4501776432caa6d7ce5ecd9586f6a9"


def doc_row(signal, kind="Predictor", year=1998, start=1990, end=1995, cls="1_clear"):
    return {
        "Acronym": signal,
        "Cat.Signal": kind,
        "Predictability in OP": cls,
        "Signal Rep Quality": "1_good",
        "Authors": "Someone",
        "Year": year,
        "Journal": "JF",
        "SampleStartYear": start,
        "SampleEndYear": end,
        "Return": 1.0,
        "T-Stat": 3.0,
        "Cat.Data": "Accounting",
        "Cat.Economic": "value",
        "Cat.Form": "continuous",
        "LongDescription": f"Made-up signal {signal}",
    }


def months(first, last):
    return pd.period_range(first, last, freq="M")


def ports_frame(rets: dict[str, pd.Series]) -> pd.DataFrame:
    """A PortsFull-style table: an LS row per month plus decile rows that must be ignored."""
    rows = []
    for signal, s in rets.items():
        for m, r in s.items():
            date = m.to_timestamp(how="end").date()
            rows.append((signal, "LS", date, r, 0.5, 100, 100))
            rows.append((signal, "01", date, -99.0, 0.5, 100, 0))
    return pd.DataFrame(
        rows, columns=["signalname", "port", "date", "ret", "signallag", "Nlong", "Nshort"]
    )


@pytest.fixture
def raw_files(tmp_path):
    """Three files laid out like the real release, plus a manifest that points at them."""
    src = tmp_path / "upstream"
    src.mkdir()
    doc = pd.DataFrame(
        [
            doc_row("Alpha"),
            doc_row("Beta", year=2001, start=1985, end=1999),
            doc_row("Gone", kind="Drop"),
            doc_row("PlaceboA", kind="Placebo", cls="indirect"),
        ]
    )
    doc.to_csv(src / "SignalDoc.csv", index=False)
    rng = np.random.default_rng(0)
    span = months("1988-01", "2003-12")
    pred = {s: pd.Series(rng.normal(0.5, 2, len(span)), index=span) for s in ("Alpha", "Beta")}
    pred["Alpha"].iloc[3] = np.nan  # missing months are dropped
    ports_frame(pred).to_parquet(src / "PredictorPortsFull.parquet")
    plc = {"PlaceboA": pd.Series(rng.normal(0, 2, len(span)), index=span)}
    ports_frame(plc).to_parquet(src / "PlaceboPortsFull.parquet")

    sources = []
    for sid, name in (
        (D.DOC_ID, "SignalDoc.csv"),
        (D.PREDICTOR_ID, "PredictorPortsFull.parquet"),
        (D.PLACEBO_ID, "PlaceboPortsFull.parquet"),
    ):
        body = (src / name).read_bytes()
        sources.append(
            {
                "id": sid,
                "url": f"file:upstream/{name}",
                "file": name,
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
                "licence": "made up",
            }
        )
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump({"version": 1, "sources": sources}), encoding="utf-8")
    return manifest, tmp_path / "raw"


def test_fetch_then_load(raw_files, capsys):
    manifest, raw = raw_files
    assert main(["anomalies", "fetch", "--manifest", str(manifest), "--raw-dir", str(raw)]) == 0
    assert "osap_predictor_ports" in capsys.readouterr().out
    doc, returns = D.load(raw_dir=raw, manifest=manifest)
    # the dropped signal is gone, kinds are lower case
    assert list(doc.index) == ["Alpha", "Beta", "PlaceboA"]
    assert doc.loc["PlaceboA", "kind"] == "placebo"
    # only the long-short leg is kept, and the missing month is gone
    assert returns["ret"].gt(-99).all()
    assert returns.groupby("signal").size().to_dict() == {
        "Alpha": 191,
        "Beta": 192,
        "PlaceboA": 192,
    }
    assert str(returns["month"].dtype) == "period[M]"
    assert returns.loc[returns.signal == "Beta", "month"].min() == pd.Period("1988-01", "M")


def test_load_refuses_a_changed_file(raw_files):
    manifest, raw = raw_files
    main(["anomalies", "fetch", "--manifest", str(manifest), "--raw-dir", str(raw)])
    path = load_manifest(manifest).get(D.DOC_ID).path_in(raw)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(Exception, match="upstream changed"):
        D.load(raw_dir=raw, manifest=manifest)


def test_combine_needs_returns_for_every_signal():
    doc = pd.DataFrame({"kind": ["predictor", "predictor"]}, index=["A", "B"])
    rets = pd.DataFrame({"signal": ["A", "Z"], "month": months("2000-01", "2000-02"), "ret": 1.0})
    with pytest.raises(ValueError, match="no returns for \\['B'\\]"):
        D.combine(doc, rets, rets.iloc[:0])


def make_panel(signals: dict[str, tuple[int, int, int]], rets: dict[str, pd.Series]):
    doc = pd.DataFrame(
        [
            {"signal": s, "pub_year": y, "sample_start": a, "sample_end": b, "kind": "predictor"}
            for s, (a, b, y) in signals.items()
        ]
    ).set_index("signal")
    returns = pd.concat(
        [
            pd.DataFrame({"signal": s, "month": r.index, "ret": r.to_numpy()})
            for s, r in rets.items()
        ],
        ignore_index=True,
    )
    return doc, returns


def test_period_boundaries():
    span = months("1989-01", "1999-12")
    doc, returns = make_panel({"A": (1990, 1995, 1998)}, {"A": pd.Series(1.0, index=span)})
    panel = P.assign(returns, doc).set_index("month")
    expect = {
        "1989-12": ("pre_sample", -9),
        "1990-01": ("in_sample", -8),
        "1995-12": ("in_sample", -3),
        "1996-01": ("post_sample", -2),
        "1998-12": ("post_sample", 0),  # the publication year counts as before publication
        "1999-01": ("post_pub", 1),
    }
    for m, (period, event) in expect.items():
        row = panel.loc[pd.Period(m, "M")]
        assert (row["period"], row["event_year"]) == (period, event), m


def test_periods_follow_each_signals_own_dates():
    span = months("2000-01", "2000-12")
    doc, returns = make_panel(
        {"Early": (1990, 1995, 1999), "Late": (1995, 2005, 2008)},
        {"Early": pd.Series(1.0, index=span), "Late": pd.Series(1.0, index=span)},
    )
    panel = P.assign(returns, doc)
    assert set(panel.loc[panel.signal == "Early", "period"]) == {"post_pub"}
    assert set(panel.loc[panel.signal == "Late", "period"]) == {"in_sample"}


def test_in_sample_stats_and_scaling():
    rng = np.random.default_rng(1)
    span = months("1990-01", "2009-12")
    signals = {
        "Good": (1990, 1999, 2002),
        "Weak": (1990, 1999, 2002),
        "Negative": (1990, 1999, 2002),
        "TooLate": (1980, 1985, 1988),
    }
    rets = {
        "Good": pd.Series(rng.normal(1.0, 1, len(span)), index=span),
        "Weak": pd.Series(rng.normal(0.0, 3, len(span)), index=span),
        "Negative": pd.Series(rng.normal(-1.0, 1, len(span)), index=span),
        "TooLate": pd.Series(rng.normal(1.0, 1, len(span)), index=span),  # no in-sample months
    }
    doc, returns = make_panel(signals, rets)
    panel = P.assign(returns, doc)
    stats = P.in_sample_stats(panel)

    good = rets["Good"][rets["Good"].index.year <= 1999]
    assert stats.loc["Good", "n"] == 120
    assert stats.loc["Good", "mean"] == pytest.approx(good.mean())
    assert stats.loc["Good", "t"] == pytest.approx(good.mean() / good.std() * np.sqrt(120))
    assert stats.loc["TooLate", "n"] == 0 and np.isnan(stats.loc["TooLate", "mean"])
    assert list(P.scalable(stats)) == ["Good"]

    scaled = P.scale(panel, stats, P.scalable(stats))
    assert set(scaled.signal) == {"Good"}
    ins = scaled[scaled.period == "in_sample"]
    assert ins["ret_scaled"].mean() == pytest.approx(1.0)


def test_scaling_never_sees_returns_after_the_sample():
    """Changing every return after the paper's sample must not move the in-sample mean or t-stat."""
    rng = np.random.default_rng(2)
    span = months("1990-01", "2009-12")
    base = pd.Series(rng.normal(1.0, 1, len(span)), index=span)
    doc, returns = make_panel({"A": (1990, 1999, 2002)}, {"A": base})
    shocked = base.copy()
    shocked[shocked.index.year > 1999] += 50.0
    _, returns2 = make_panel({"A": (1990, 1999, 2002)}, {"A": shocked})

    s1 = P.in_sample_stats(P.assign(returns, doc))
    s2 = P.in_sample_stats(P.assign(returns2, doc))
    pd.testing.assert_frame_equal(s1, s2)
    a = P.scale(P.assign(returns, doc), s1, P.scalable(s1))
    b = P.scale(P.assign(returns2, doc), s2, P.scalable(s2))
    ins = a.period == "in_sample"
    np.testing.assert_allclose(a.loc[ins, "ret_scaled"], b.loc[ins, "ret_scaled"])


def test_manifest_pins_one_release_commit():
    manifest = load_manifest(paths.anomalies_manifest_path())
    assert manifest.ids == [D.DOC_ID, D.PREDICTOR_ID, D.PLACEBO_ID]
    for s in manifest.sources:
        assert f"/resolve/{COMMIT}/" in s.url and not s.volatile
        assert s.licence == "CC BY 4.0"


_real = paths.raw_dir() / D.PREDICTOR_ID / "PredictorPortsFull.parquet"


@pytest.mark.real_data
@pytest.mark.skipif(not _real.exists(), reason="run `dap anomalies fetch` first")
def test_real_data_shape():
    doc, returns = D.load()
    assert doc.kind.value_counts().to_dict() == {"predictor": 212, "placebo": 114}
    assert returns.month.max() == pd.Period("2025-12", "M")
    assert returns.signal.nunique() == 326
    # every paper's sample ends before it was published, so every signal has a pre-publication gap
    assert (doc.sample_end < doc.pub_year).all()
    panel = P.assign(returns[returns.kind == "predictor"], doc)
    stats = P.in_sample_stats(panel)
    assert stats["n"].gt(0).all()
    assert P.scalable(stats).size > 150
