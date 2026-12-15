"""
PRR index of each diffusion-based method (figure ``fig:perf_index``): mean AMI of the method divided by the mean AMI
of the discrete random MDT, averaged over the nine datasets of the clustering benchmark (datasets where a method has
no result are skipped, e.g. the 3-view datasets for Composite Diffusion Maps).

Run from the repository root, after ``format_results`` has written ``tables/benchmark_results/``:

    python visualization/plot_prr.py

The figure is saved to ``figures/mean_ratio_comparison.pdf``.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from visualization.style import get_color_method  # noqa: E402

FILES = ["mnist_kuchroo_noise_0.50", "mnist_lindenbaum_noise_0.50", "olivetti", "yale", "leaves",
         "isolet_lindenbaum", "msrc", "multiple_feat", "caltech101-7"]
METHODS = ["Direct MDT", "Beam-Search MDT", "Random Convex MDT", "Random MDT", "Alternating Diffusion",
           "Composite Diffusion Maps", "Powered Alternating Diffusion", "Cross Diffusion Maps",
           "Integrated Diffusion Maps", "Multi-view Diffusion Maps"]
REFERENCE = "Random MDT"


def prr(metric="ami", table_dir="tables/benchmark_results"):
    ratios = []
    for f in FILES:
        df = pd.read_csv(os.path.join(table_dir, f"{f}.csv"))
        mean = df[df["metric"] == metric].set_index("method")["mean"]
        ratios.append(mean.reindex(METHODS) / mean[REFERENCE])
    return pd.concat(ratios, axis=1).mean(axis=1, skipna=True).sort_values(ascending=False)


def plot(path="figures/mean_ratio_comparison.pdf"):
    r = prr()
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.bar(r.index, r.values, color=[get_color_method(m) for m in r.index])
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.set_ylim(0.7, 1.1)
    ax.set_xlabel("Method")
    ax.set_ylabel(f"Mean Ratio vs {REFERENCE}")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(r.round(4).to_string())
    print(f"Saved {path}")


if __name__ == "__main__":
    plot()
