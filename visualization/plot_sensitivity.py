"""
Sensitivity of the random convex MDTs to the diffusion time t (appendix figure ``fig:ch_score``): mean AMI (left
axis) and mean CH index (right axis) over the 100 random MDTs of each t, with one standard deviation as a band,
and the diffusion time selected by the SE elbow as a dashed line.

Run from the repository root, after ``experiments/sensitivity_analysis.py``:

    python visualization/plot_sensitivity.py            # the six datasets of the paper
    python visualization/plot_sensitivity.py yale msrc  # some datasets

Figures are saved to ``figures/sensitivity_analysis/sensitivity_analysis_{dataset}.pdf``.
"""

import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATASETS = ["leaves", "msrc", "yale", "multiple_feat", "isolet_lindenbaum", "caltech101-7"]
METHOD = "Random Convex MDT"
TABLE_DIR = "tables/sensitivity_analysis"
FIG_DIR = "figures/sensitivity_analysis"
AMI_COLOR, CH_COLOR = "#2851CC", "#F96C39"


def summary(dataset, method=METHOD):
    """Mean and standard deviation of AMI and CH for each t."""
    df = pd.read_csv(os.path.join(TABLE_DIR, f"{dataset}.csv"))
    pattern = re.compile(rf"^{re.escape(method)}_t(\d+)$")
    df = df[df["method"].str.match(pattern)].copy()
    df["t"] = df["method"].str.extract(pattern)[0].astype(int)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # repeats that failed have error rows and no score
    df = df.dropna(subset=["value"])
    out = df[df["metric"].isin(["ami", "chs"])].groupby(["metric", "t"])["value"].agg(["mean", "std"])
    return out.loc["ami"], out.loc["chs"]


def diffusion_time(dataset):
    times = pd.read_csv("tables/singular_entropy/diffusion_times.csv", index_col=0)
    return int(times.loc[dataset, "diffusion_time"])


def plot(dataset):
    plt.rcParams["text.usetex"] = True
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsfonts}"
    ami, ch = summary(dataset)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax2 = ax.twinx()
    for axis, s, color, label in [(ax, ami, AMI_COLOR, "AMI Mean"), (ax2, ch, CH_COLOR, "CH Mean")]:
        axis.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], color=color, alpha=0.25, lw=0)
        axis.plot(s.index, s["mean"], "o-", color=color, ms=5)
        axis.set_ylabel(label, color=color)
        axis.tick_params(axis="y", colors=color)
    ax.axvline(diffusion_time(dataset), color="gray", ls="--", lw=1)
    ax.set_xlabel(r"Diffusion Time ($t$)")
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, f"sensitivity_analysis_{dataset}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    for d in sys.argv[1:] or DATASETS:
        plot(d)
