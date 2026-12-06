"""Charts for the model results, drawn from results.json only."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dap.common.plotting import CATEGORICAL, GRID, TEXT_SECONDARY, save, use_style  # noqa: E402

ORDER = ("cvss_rule", "cvss_bands", "logistic", "lightgbm", "epss")
SHORT = {
    "cvss_rule": "CVSS 9+ rule",
    "cvss_bands": "CVSS bands",
    "logistic": "Logistic regression",
    "lightgbm": "LightGBM",
    "epss": "EPSS (first score)",
}


def recall_chart(results: dict) -> plt.Figure:
    labels = results["labels"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, (key, r) in zip(axes, [(k, labels[k]) for k in ("kev", "edb")], strict=True):
        y = np.arange(len(ORDER))
        for j, (slice_name, colour, name) in enumerate(
            [("all", CATEGORICAL[0], "All CVEs"), ("after_7d", CATEGORICAL[1], "After day 7")]
        ):
            models = r["test"][slice_name]["models"]
            est = [100 * models[m]["recall_top_1pct"]["estimate"] for m in ORDER]
            lo = [100 * models[m]["recall_top_1pct"]["ci_low"] for m in ORDER]
            hi = [100 * models[m]["recall_top_1pct"]["ci_high"] for m in ORDER]
            yy = y + (j - 0.5) * 0.3
            ax.errorbar(
                est,
                yy,
                xerr=[np.subtract(est, lo), np.subtract(hi, est)],
                fmt="o",
                color=colour,
                ecolor=colour,
                elinewidth=1.5,
                capsize=0,
                label=name,
            )
        ax.set_yticks(y, [SHORT[m] for m in ORDER])
        ax.invert_yaxis()
        ax.set_title("KEV" if key == "kev" else "Exploit-DB")
        ax.set_xlabel("Positives caught in the top 1% (%)")
        ax.axvline(1, color=GRID, lw=1.5, ls="--")
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower right")
    fig.text(
        0.01,
        -0.03,
        "Test year, 95% bootstrap intervals. Dashed line: random order (1%).",
        color=TEXT_SECONDARY,
    )
    fig.tight_layout()
    return fig


def calibration_chart(results: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 4))
    top = 0.0
    for i, (key, r) in enumerate((k, results["labels"][k]) for k in ("kev", "edb")):
        c = r["calibration_test"]
        pred, obs = 100 * np.array(c["predicted"]), 100 * np.array(c["observed"])
        top = max(top, pred.max(), obs.max())
        name = "KEV" if key == "kev" else "Exploit-DB"
        ax.plot(pred, obs, "o-", color=CATEGORICAL[i], label=name)
    ax.plot([0, top], [0, top], color=GRID, lw=1.5, ls="--")
    ax.set_xlabel("Predicted rate (%)")
    ax.set_ylabel("Observed rate (%)")
    ax.set_title("Main model calibration, test year")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def make_all(results: dict, out_dir: Path) -> list[Path]:
    use_style()
    out_dir = Path(out_dir)
    paths = [
        save(recall_chart(results), out_dir / "02_recall_top_1pct.png"),
        save(calibration_chart(results), out_dir / "02_calibration.png"),
    ]
    plt.close("all")
    return paths
