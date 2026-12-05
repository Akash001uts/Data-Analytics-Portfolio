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


# --- Phase 2: the statistics -------------------------------------------------------------------


def synthetic_market(n_signals=40, seed=3, keep=(1.0, 0.75, 0.5)):
    """Signals whose true mean is 1% in sample, then keep[1] and keep[2] of that afterwards."""
    from dap.anomalies.periods import IN_SAMPLE, POST_PUB, POST_SAMPLE

    rng = np.random.default_rng(seed)
    span = months("1960-01", "2020-12")
    rows, rets = [], []
    for i in range(n_signals):
        pub = int(rng.integers(1985, 2006))
        end = pub - int(rng.integers(2, 5))
        start = end - int(rng.integers(15, 25))
        name = f"S{i:02d}"
        rows.append(
            {
                "signal": name,
                "kind": "predictor",
                "pub_year": pub,
                "sample_start": start,
                "sample_end": end,
                "osap_class": "1_clear",
                "paper_return": 1.0 + rng.normal(0, 0.2),
                "paper_t": 4.0 + rng.normal(0, 1),
            }
        )
        year = span.year
        mean = np.where(year <= end, keep[0], np.where(year <= pub, keep[1], keep[2]))
        mean = np.where(year < start, keep[0], mean)
        rets.append(
            pd.DataFrame(
                {
                    "signal": name,
                    "month": span,
                    "ret": mean + rng.normal(0, 2, len(span)),
                    "n_long": 100,
                    "n_short": 100,
                }
            )
        )
    doc = pd.DataFrame(rows).set_index("signal")
    returns = pd.concat(rets, ignore_index=True).assign(kind="predictor")
    _ = (IN_SAMPLE, POST_SAMPLE, POST_PUB)
    return doc, returns


def test_decay_regression_recovers_a_known_drop():
    from dap.anomalies import evaluate as E

    doc, returns = synthetic_market()
    panel = P.assign(returns, doc)
    stats = P.in_sample_stats(panel)
    scaled = P.scale(panel, stats, P.scalable(stats))
    fit = E.decay(scaled, "ret_scaled")
    # true values: -0.25 and -0.5 of the in-sample mean (which is about 1, but estimated)
    assert fit["post_sample"]["coef"] == pytest.approx(-0.25, abs=0.08)
    assert fit["post_pub"]["coef"] == pytest.approx(-0.5, abs=0.08)
    assert fit["post_pub"]["t_month_cluster"] < -5
    assert fit["post_pub"]["se_driscoll_kraay"] > 0
    raw = E.decay(panel, "ret")
    assert raw["post_pub"]["coef"] == pytest.approx(-0.5, abs=0.08)


def test_no_decay_means_no_coefficient():
    from dap.anomalies import evaluate as E

    doc, returns = synthetic_market(keep=(1.0, 1.0, 1.0), seed=4)
    panel = P.assign(returns, doc)
    fit = E.decay(panel, "ret")
    for x in ("post_sample", "post_pub"):
        assert abs(fit[x]["t_month_cluster"]) < 3


def test_multiple_testing_counts():
    from dap.anomalies import evaluate as E

    t = pd.Series([10.0, 6.0, 3.5, 2.5, 2.0, 0.5, -0.2, -4.0])
    out = E.multiple_testing(t)
    assert out["t_above_1_96"] == 5 and out["t_above_3"] == 3
    # stricter corrections never pass more signals than looser ones
    # Benjamini-Yekutieli is stricter than Benjamini-Hochberg, and Holm is stricter still than BH
    assert out["benjamini_yekutieli"] <= out["benjamini_hochberg"] <= 5
    assert out["holm"] <= out["benjamini_hochberg"]
    assert out["holm"] >= 3
    # the strongly negative one is significant, but in the wrong direction, so it never counts
    assert E.multiple_testing(pd.Series([-10.0]))["benjamini_hochberg"] == 0


def test_event_time_counts_each_signal_once_per_year():
    from dap.anomalies import evaluate as E

    span = months("1999-01", "2001-12")
    doc, returns = make_panel(
        {"A": (1990, 1995, 2000), "B": (1990, 1995, 2000)},
        {"A": pd.Series(2.0, index=span), "B": pd.Series(0.0, index=span)},
    )
    panel = P.assign(returns, doc)
    panel["ret_scaled"] = panel["ret"]
    ev = {e["event_year"]: e for e in E.event_time(panel)}
    assert sorted(ev) == [-1, 0, 1]
    assert ev[0]["mean"] == pytest.approx(1.0) and ev[0]["signals"] == 2


def test_analyse_runs_end_to_end_and_repeats_exactly():
    from dap.anomalies.train import analyse

    doc, returns = synthetic_market(n_signals=30, seed=5)
    pdoc, preturns = synthetic_market(n_signals=6, seed=6, keep=(0.0, 0.0, 0.0))
    pdoc.index = [f"P{i}" for i in range(len(pdoc))]
    preturns["signal"] = preturns["signal"].map(
        dict(zip(sorted(preturns.signal.unique()), pdoc.index, strict=True))
    )
    pdoc["kind"], preturns["kind"] = "placebo", "placebo"
    full_doc = pd.concat([doc, pdoc]).assign(
        authors="x", journal="x", cat_data="x", cat_economic="x"
    )
    all_returns = pd.concat([returns, preturns], ignore_index=True)

    r1, table = analyse(full_doc, all_returns)
    r2, _ = analyse(full_doc, all_returns)
    assert r1 == r2
    assert r1["data"]["predictors"] == 30 and r1["data"]["placebos"] == 6
    assert r1["decay"]["scaled"]["post_pub"]["coef"] == pytest.approx(-0.5, abs=0.1)
    assert set(table.kind) == {"predictor", "placebo"}
    assert not table.loc[table.kind == "placebo", "scalable"].any()


@pytest.mark.real_data
@pytest.mark.skipif(not _real.exists(), reason="run `dap anomalies fetch` first")
def test_committed_results_match_a_fresh_run():
    from dap.anomalies.train import analyse, load_all, reports_dir
    from dap.common.io import read_json

    results, _ = analyse(*load_all())
    committed = read_json(reports_dir() / "results.json")
    assert results == committed


# --- Phase 3: factor adjustment and the real-time portfolio ------------------------------------


def wide_returns(values: dict[str, np.ndarray], first="1980-01"):
    span = pd.period_range(first, periods=len(next(iter(values.values()))), freq="M")
    return pd.concat(
        [pd.DataFrame({"signal": s, "month": span, "ret": v}) for s, v in values.items()],
        ignore_index=True,
    )


def test_trailing_t_uses_only_earlier_months():
    from dap.anomalies import realtime as RT

    rng = np.random.default_rng(7)
    x = rng.normal(0.5, 1, 120)
    R = RT.wide(wide_returns({"A": x}))
    t = RT.trailing_t(R, min_history=36)["A"]
    assert t.iloc[:36].isna().all()  # fewer than 36 earlier months
    k = 80
    past = x[:k]
    assert t.iloc[k] == pytest.approx(past.mean() / (past.std(ddof=1) / np.sqrt(k)))


def test_realtime_holds_nothing_before_publication():
    from dap.anomalies import realtime as RT

    rng = np.random.default_rng(8)
    R = RT.wide(wide_returns({s: rng.normal(1, 1, 480) for s in "ABC"}))
    pub = pd.Series({"A": 1985, "B": 1995, "C": 2005})
    held = RT.holdings(R, pub)
    for name in ("hindsight_published", "realtime"):
        for s, y in pub.items():
            assert not held[name].loc[R.index.year <= y, s].any(), (name, s)
        assert held[name]["C"].loc[R.index.year > 2005].any()
    assert held["hindsight"]["C"].loc[R.index.year <= 2005].any()  # hindsight ignores publication


def test_realtime_never_looks_ahead():
    """Changing every return from month t on must not change what is held up to and including t."""
    from dap.anomalies import realtime as RT

    rng = np.random.default_rng(9)
    vals = {s: rng.normal(0.3, 1, 480) for s in "ABCDE"}
    pub = pd.Series({"A": 1982, "B": 1984, "C": 1986, "D": 1990, "E": 1995})
    R = RT.wide(wide_returns(vals))
    cut = pd.Period("2000-06", "M")
    shocked = R.copy()
    shocked.loc[shocked.index >= cut] = -400.0  # enough to sink any t-stat that sees it
    a, b = RT.holdings(R, pub)["realtime"], RT.holdings(shocked, pub)["realtime"]
    pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut])  # this month's return isn't used
    ra, _ = RT.portfolio_returns(R, a)
    rb, _ = RT.portfolio_returns(shocked, b)
    pd.testing.assert_series_equal(ra.loc[: cut - 1], rb.loc[: cut - 1])
    # the hindsight portfolio, by design, does change: it picks with the full sample
    assert not RT.full_sample_t(R).equals(RT.full_sample_t(shocked))


def test_replication_labels_never_reach_the_realtime_portfolio():
    from dap.anomalies.train import analyse

    doc, returns = synthetic_market(n_signals=20, seed=10)
    doc = doc.assign(authors="x", journal="x", cat_data="x", cat_economic="x")
    relabelled = doc.assign(osap_class="4_not", paper_t=99.0, paper_return=-5.0)
    a, _ = analyse(doc, returns)
    b, _ = analyse(relabelled, returns)
    assert a["realtime"] == b["realtime"]


def test_stationary_bootstrap():
    from dap.anomalies import realtime as RT

    idx = RT.stationary_indices(500, 12, np.random.default_rng(0))
    assert idx.min() >= 0 and idx.max() < 500
    steps = np.diff(idx) % 500
    assert 0.85 < (steps == 1).mean() < 0.97  # mostly runs of consecutive months (1 - 1/12)
    again = RT.stationary_indices(500, 12, np.random.default_rng(0))
    np.testing.assert_array_equal(idx, again)


def test_paired_bootstrap_difference_of_identical_series_is_zero():
    from dap.anomalies import realtime as RT

    x = np.random.default_rng(1).normal(0.5, 1, 300)
    single, diffs = RT.paired_bootstrap(pd.DataFrame({"a": x, "b": x}), n_boot=200)
    d = diffs["a minus b"]
    assert d["estimate"] == d["ci_low"] == d["ci_high"] == 0
    assert single["a"]["ci_low"] < single["a"]["estimate"] < single["a"]["ci_high"]


def test_window_starts_in_january():
    from dap.anomalies import realtime as RT

    idx = pd.period_range("1980-01", periods=36, freq="M")
    count = pd.Series(np.arange(36), index=idx)
    assert RT.window_start(count, 10) == pd.Period("1981-01", "M")
    assert RT.window_start(count, 12) == pd.Period("1981-01", "M")


def test_factor_adjustment_removes_exposure_but_keeps_the_decay():
    from dap.anomalies import evaluate as E
    from dap.anomalies import factors as F

    rng = np.random.default_rng(11)
    span = months("1965-01", "2020-12")
    fac = pd.DataFrame({f: rng.normal(0.5, 3, len(span)) for f in F.FACTORS}, index=span)
    doc, returns = synthetic_market(n_signals=20, seed=12)
    returns = returns[returns.month >= span[0]].copy()
    beta = dict(zip(doc.index, rng.normal(0.8, 0.3, len(doc)), strict=True))
    loading = returns["signal"].map(beta).to_numpy()
    returns["ret"] = returns["ret"] + loading * returns["month"].map(fac["value"]).to_numpy()

    frame = E.decay_frame(P.assign(returns, doc))
    adjusted = F.adjust(frame, fac, ["post_sample", "post_pub"])
    joined = adjusted.join(fac, on="month")
    assert abs(joined["ret"].corr(joined["value"])) < 0.05
    fit = E.decay(adjusted, "ret")
    assert fit["post_pub"]["coef"] == pytest.approx(-0.5, abs=0.1)


def test_a_factor_signal_is_not_regressed_on_itself():
    from dap.anomalies import factors as F

    span = months("1990-01", "2010-12")
    rng = np.random.default_rng(13)
    fac = pd.DataFrame({f: rng.normal(0, 1, len(span)) for f in F.FACTORS}, index=span)
    panel = pd.DataFrame(
        {
            "signal": "Size",
            "month": span,
            "ret": fac["size"].to_numpy() + 1.0,
            "post_sample": 0.0,
            "post_pub": 0.0,
        }
    )
    out = F.adjust(panel, fac, ["post_sample", "post_pub"])
    # Size against the other five factors keeps its own variation
    assert out["ret"].std() == pytest.approx(panel["ret"].std(), rel=0.1)
