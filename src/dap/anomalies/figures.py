"""Figures for the anomaly decay write-up, drawn from results.json and signals.csv only."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dap.common.plotting import (
    BLUE_RAMP,
    CATEGORICAL,
    GRID,
    NEUTRAL,
    TEXT_SECONDARY,
    save,
    use_style,
)


def replication_chart(table: pd.DataFrame) -> plt.Figure:
    d = table[table["kind"] == "predictor"].dropna(subset=["paper_t", "t_in_sample"])
    fig, ax = plt.subplots(figsize=(6, 5.2))
    top = float(np.ceil(max(d["paper_t"].max(), d["t_in_sample"].max())))
    ax.plot([0, top], [0, top], color=GRID, lw=1.5, zorder=1)
    ax.axhline(1.96, color=TEXT_SECONDARY, lw=1, ls=":", zorder=1)
    ax.scatter(
        d["paper_t"],
        d["t_in_sample"],
        s=22,
        color=CATEGORICAL[0],
        alpha=0.75,
        edgecolor="white",
        linewidth=0.5,
        zorder=2,
    )
    ax.annotate(
        "same as the paper",
        (top * 0.72, top * 0.72),
        xytext=(6, -14),
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=9,
    )
    ax.annotate(
        "t = 1.96",
        (top, 1.96),
        xytext=(-40, 4),
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=9,
    )
    ax.set_xlim(0, top)
    ax.set_ylim(min(0, d["t_in_sample"].min() - 0.5), top)
    ax.set_xlabel("t-stat the paper reported")
    ax.set_ylabel("t-stat I get over the paper's own sample years")
    ax.set_title(f"My t-stats against the papers' ({len(d)} anomalies that report one)")
    return fig


def event_time_chart(results: dict) -> plt.Figure:
    ev = pd.DataFrame(results["event_time"])
    dec = results["decay"]["scaled"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axvspan(ev["event_year"].min() - 0.5, 0.5, color=NEUTRAL, zorder=0)
    ax.axhline(0, color=GRID, lw=1.2)
    ax.axhline(1, color=TEXT_SECONDARY, lw=1, ls=":")
    ax.fill_between(ev["event_year"], ev["ci_low"], ev["ci_high"], color=BLUE_RAMP[0], lw=0)
    ax.plot(ev["event_year"], ev["mean"], color=CATEGORICAL[0], marker="o", ms=4)
    after = 1 + dec["post_pub"]["coef"]
    ax.hlines(after, 1, ev["event_year"].max(), color=CATEGORICAL[1], lw=2)
    ax.annotate(
        f"regression estimate over every year after publication: {after:.0%}",
        (ev["event_year"].max(), after),
        xytext=(0, -16),
        textcoords="offset points",
        ha="right",
        color=CATEGORICAL[1],
        fontsize=9,
    )
    ax.annotate(
        "before publication",
        (ev["event_year"].min(), ax.get_ylim()[1]),
        xytext=(2, -14),
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=9,
    )
    ax.set_xlabel("Years since the paper was published (0 = publication year)")
    ax.set_ylabel("Return as a share of the in-sample return")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(f"What happens to {dec['signals']} anomalies around publication")
    return fig


def t_stat_chart(table: pd.DataFrame) -> plt.Figure:
    pred = table[table["kind"] == "predictor"]
    placebo = table[table["kind"] == "placebo"]
    series = [
        ("Anomalies, in the paper's sample", pred["t_in_sample"], CATEGORICAL[0]),
        ("Anomalies, after publication", pred["t_post_pub"], CATEGORICAL[1]),
        ("Placebos, in the paper's sample", placebo["t_in_sample"], CATEGORICAL[2]),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(-4, 15.5, 0.5)
    for label, t, colour in series:
        t = t.dropna().clip(bins[0], bins[-1])
        ax.hist(t, bins=bins, histtype="step", lw=2, color=colour, label=f"{label} ({len(t)})")
    for x, name, dx, ha in ((1.96, "1.96", -3, "right"), (3.0, "3.0", 3, "left")):
        ax.axvline(x, color=TEXT_SECONDARY, lw=1, ls=":")
        ax.annotate(
            f"t = {name}",
            (x, ax.get_ylim()[1]),
            xytext=(dx, -12),
            ha=ha,
            textcoords="offset points",
            color=TEXT_SECONDARY,
            fontsize=9,
        )
    ax.set_xlabel("t-stat of the long-short return (values past the ends are piled at the edge)")
    ax.set_ylabel("Number of anomalies")
    ax.legend(loc="upper right")
    ax.set_title("Strong in the original sample, much weaker once published")
    return fig


def before_after_chart(table: pd.DataFrame) -> plt.Figure:
    d = table[table["scalable"] & (table["n_post_pub"] >= 24)]
    fig, ax = plt.subplots(figsize=(6, 5.2))
    top = float(np.ceil(d["mean_in_sample"].max() * 2) / 2)
    low = float(np.floor(d["mean_post_pub"].min() * 2) / 2)
    ax.plot([0, top], [0, top], color=GRID, lw=1.5)
    ax.axhline(0, color=GRID, lw=1.2)
    inside = d[d["mean_post_pub"] <= top]
    ax.scatter(
        inside["mean_in_sample"],
        inside["mean_post_pub"],
        s=22,
        color=CATEGORICAL[0],
        alpha=0.75,
        edgecolor="white",
        linewidth=0.5,
    )
    # anything off the top (a thin, noisy portfolio) sits on the edge with its value written in
    for name, row in d[d["mean_post_pub"] > top].iterrows():
        ax.scatter(
            row["mean_in_sample"], top, marker="^", s=40, color=CATEGORICAL[1], clip_on=False
        )
        ax.annotate(
            f"{name}: {row['mean_post_pub']:.1f}% a month\n"
            f"(about {row['median_stocks_smaller_leg']:.0f} stocks a side)",
            (row["mean_in_sample"], top),
            xytext=(-8, -24),
            textcoords="offset points",
            ha="right",
            color=CATEGORICAL[1],
            fontsize=9,
        )
    ax.annotate(
        "no change",
        (top * 0.75, top * 0.75),
        xytext=(6, -14),
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=9,
    )
    ax.set_xlim(0, top)
    ax.set_ylim(low, top)
    ax.set_xlabel("Average long-short return in the paper's sample (% a month)")
    ax.set_ylabel("Average after publication (% a month)")
    ax.set_title(f"Each dot is one anomaly ({len(d)})")
    return fig


REALTIME_LABELS = {
    "hindsight": "Hindsight: best anomalies picked with the full sample, held from day one",
    "hindsight_published": "Same picks, but each held only after it was published",
    "realtime": "Real time: published anomalies with a trailing t-stat above 2",
}
REALTIME_COLOURS = {
    "hindsight": BLUE_RAMP[2],
    "hindsight_published": CATEGORICAL[0],
    "realtime": CATEGORICAL[1],
}


def realtime_chart(results: dict) -> plt.Figure:
    rt = results["realtime"]
    g = rt["growth_of_1"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name, label in REALTIME_LABELS.items():
        s = rt["portfolios"][name]["sharpe"]
        ax.plot(
            g["years"],
            g[name],
            color=REALTIME_COLOURS[name],
            label=f"{label} (Sharpe {s['estimate']:.2f})",
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_xlabel(f"Year end ({rt['window'][0][:4]} to {rt['window'][1][:4]})")
    ax.set_ylabel("Growth of $1 (log scale, before trading costs)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("A backtest that knows the future looks much better than real time")
    return fig


def make_all(results: dict, table: pd.DataFrame, out: Path) -> list[Path]:
    use_style()
    out = Path(out)
    made = []
    for name, fig in (
        ("01_replication.png", replication_chart(table)),
        ("02_event_time.png", event_time_chart(results)),
        ("03_t_stats.png", t_stat_chart(table)),
        ("04_before_after.png", before_after_chart(table)),
        ("05_realtime.png", realtime_chart(results)),
    ):
        made.append(save(fig, out / name))
        plt.close(fig)
    return made
