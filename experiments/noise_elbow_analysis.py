"""
Analysis of ``noise_elbow.py``: does the SE elbow still select a good diffusion time t when
the noise factor s increases?

For every (dataset, method, s), compares the AMI at the SE elbow (``tables/singular_entropy/
diffusion_times.csv``) with the AMI at the best t. The best t is cross-fitted (chosen on one
half of the repeats and scored on the other half), and the regret is AMI(best t) - AMI(t_SE).

Run from the repository root:

    python experiments/noise_elbow_analysis.py

Writes ``tables/noise_elbow/summary.csv`` and the figures ``noise_elbow.{pdf,png}`` and
``se_curves_vs_noise.png`` in ``figures/noise_elbow/``.
"""

import os
import re
import sys
import glob

if __package__ in (None, ""):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
else:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

sys.path.insert(0, os.path.join(project_root, "visualization"))
from style import get_col_list, get_cmap, get_marker_list
from reduced_name import reduced_name

TABLES = os.path.join(project_root, "tables")
RES_DIR = os.path.join(TABLES, "noise_elbow")
FIG_DIR = os.path.join(project_root, "figures", "noise_elbow")
NAMES = {"mnist_kuchroo": "K-MvMNIST", "mnist_lindenbaum": "L-MvMNIST"}
METHODS = ("Random Convex MDT", "Random MDT")


def load_results(res_dir=RES_DIR):
    """AMI of every repeat, with columns dataset, s, method, t, repeat, ami."""
    frames = []
    for path in sorted(glob.glob(os.path.join(res_dir, "*_noise_*.csv"))):
        match = re.match(r"^(.+)_noise_([\d.]+)\.csv$", os.path.basename(path))
        df = pd.read_csv(path)
        df = df[df["metric"] == "ami"]
        parts = df["method"].str.extract(r"^(.*)_t(\d+)$")
        frames.append(
            pd.DataFrame(
                {
                    "dataset": match.group(1),
                    "s": round(float(match.group(2)), 2),
                    "method": parts[0],
                    "t": parts[1].astype(int),
                    "repeat": df["repeat"],
                    "ami": df["value"],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def summarize(res, diffusion_times):
    rows, curves = [], {}
    for (ds, method, s), g in res.groupby(["dataset", "method", "s"]):
        n_rep = g.groupby("t")["repeat"].nunique().min()  # complete repeats available at every t
        M = g[g["repeat"] < n_rep].pivot(index="repeat", columns="t", values="ami")
        mean, se = M.mean(axis=0), M.std(axis=0, ddof=1) / np.sqrt(len(M))
        curves[(ds, method, s)] = (mean, se, len(M))
        t_se = int(diffusion_times.loc[f"{ds}_noise_{s:.2f}", "diffusion_time"])

        # best t, cross-fitted: chosen on one half of the repeats, scored on the other half
        even, odd = M.iloc[0::2], M.iloc[1::2]
        oracle_cf = float(np.mean([ev[sel.mean(axis=0).idxmax()].mean() for sel, ev in ((even, odd), (odd, even))]))
        t_star = int(mean.idxmax())
        # t within one standard error (of the difference) of the best, and within 0.01 AMI of it
        near = [t for t in mean.index if mean[t_star] - mean[t] <= np.sqrt(se[t_star] ** 2 + se[t] ** 2)]
        plateau = [t for t in mean.index if mean[t_star] - mean[t] <= 0.01]

        bench = np.nan
        bench_path = os.path.join(TABLES, "benchmark_results", f"{ds}_noise_{s:.2f}.csv")
        if os.path.exists(bench_path):
            b = pd.read_csv(bench_path)
            b = b[(b["method"] == method) & (b["metric"] == "ami")]
            bench = float(b["mean"].iloc[0]) if len(b) else np.nan

        rows.append(
            dict(
                dataset=NAMES[ds], method=method, s=s, n_rep=len(M), t_SE=t_se, t_star=t_star,
                near_opt_lo=min(near), near_opt_hi=max(near), SE_in_1se_set=t_se in near,
                plateau_lo=min(plateau), plateau_hi=max(plateau),
                SE_in_plateau_range=min(plateau) <= t_se <= max(plateau),
                AMI_at_tSE=mean[t_se], se_AMI_tSE=se[t_se], bench_AMI_at_tSE=bench,
                AMI_oracle_cf=oracle_cf, AMI_max_raw=float(mean[t_star]),
                regret=oracle_cf - mean[t_se], regret_se=float(np.sqrt(se[t_se] ** 2 + se[t_star] ** 2)),
            )
        )
    return pd.DataFrame(rows).sort_values(["dataset", "method", "s"]), curves


def print_report(summ):
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(summ.drop(columns=["AMI_max_raw", "se_AMI_tSE", "regret_se"]).round(3).to_string(index=False))

    print("\nAMI loss relative to the lowest noise level s0, split into the loss of the best t (noise alone)")
    print("and the change in the quality of the SE choice (regret(s) - regret(s0)).")
    for (ds, method), g in summ.groupby(["dataset", "method"]):
        g = g.set_index("s")
        s0 = g.index.min()
        for s in g.index:
            total = g.loc[s0, "AMI_at_tSE"] - g.loc[s, "AMI_at_tSE"]
            noise_only = g.loc[s0, "AMI_oracle_cf"] - g.loc[s, "AMI_oracle_cf"]
            print(f"  {ds:10s} {method:18s} s={s:.2f}: total {total:+.3f} = noise only {noise_only:+.3f} "
                  f"+ SE choice {total - noise_only:+.3f} | regret {g.loc[s, 'regret']:+.3f} (se {g.loc[s, 'regret_se']:.3f})")

    print("\nTrend of the regret with s (weighted least squares slope, per +0.1 of s):")
    for (ds, method), g in summ.groupby(["dataset", "method"]):
        x, y = g["s"].values, g["regret"].values
        w = 1 / np.maximum(g["regret_se"].values, 1e-4) ** 2
        A = np.vstack([np.ones_like(x), x]).T
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        beta = cov @ (A.T @ (w * y))
        print(f"  {ds:10s} {method:18s}: slope {0.1 * beta[1]:+.4f} (se {0.1 * np.sqrt(cov[1, 1]):.4f}) | "
              f"mean regret {y.mean():+.4f} | max regret {y.max():+.4f} at s={x[y.argmax()]:.2f}")

    print(f"\nOverall: mean regret {summ['regret'].mean():.4f}, max {summ['regret'].max():.4f}, "
          f"SE elbow within the plateau in {summ['SE_in_plateau_range'].mean():.0%} of the cells.")
    print("\nCross-check with the benchmark tables (same method at the SE elbow):")
    print(summ[["dataset", "method", "s", "AMI_at_tSE", "se_AMI_tSE", "bench_AMI_at_tSE"]]
          .assign(diff=lambda d: d["AMI_at_tSE"] - d["bench_AMI_at_tSE"]).round(3).to_string(index=False))


def plot_summary(res, summ, curves, diffusion_times, out_dir=FIG_DIR):
    """Figures with the colors and markers of ``visualization/style.py``."""
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                         "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
    cmap = get_cmap("two_tone")
    color_elbow, color_best = get_col_list()[0], get_col_list()[1]
    markers = get_marker_list()
    short = {"Random Convex MDT": "Cvx", "Random MDT": "Rand"}
    t_se = lambda ds, s: int(diffusion_times.loc[f"{ds}_noise_{s:.2f}", "diffusion_time"])
    s_grid, t_grid = sorted(res["s"].unique()), sorted(res["t"].unique())
    s_norm = Normalize(vmin=min(s_grid), vmax=max(s_grid))

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.8), constrained_layout=True)
    for r, ds in enumerate(NAMES):
        # (a) AMI as a function of (s, t) with the SE elbow and the best t
        ax, meth = axes[r, 0], "Random Convex MDT"
        H = np.array([[curves[(ds, meth, s)][0].get(t, np.nan) for s in s_grid] for t in t_grid])
        im = ax.imshow(H, origin="lower", aspect="auto", cmap=cmap.reversed())  # high AMI in blue, as in (c)
        ax.set_xticks(range(len(s_grid)), [f"{s:g}" for s in s_grid], rotation=60)
        yticks = [t for t in (1, 5, 10, 15, 20, 25) if t in t_grid]
        ax.set_yticks([t_grid.index(t) for t in yticks], yticks)
        ax.set_xlabel("Noise Factor")
        ax.set_ylabel("Time $t$")
        for j, s in enumerate(s_grid):
            ax.plot(j, t_grid.index(t_se(ds, s)), "o", color="white", mec="k", ms=5, mew=0.8,
                    label="SE elbow" if j == 0 else None)
            ax.plot(j, t_grid.index(int(curves[(ds, meth, s)][0].idxmax())), "X", color="white", mec="k", ms=6, mew=0.8,
                    label="Best $t$" if j == 0 else None)
        ax.set_title(f"{NAMES[ds]}: AMI of {reduced_name(meth)}")
        if r == 0:
            ax.legend(loc="upper right", framealpha=0.9)
        fig.colorbar(im, ax=ax, shrink=0.85, label="AMI")

        # (b) AMI at the SE elbow vs at the best t
        ax = axes[r, 1]
        for k, meth in enumerate(METHODS):
            g = summ[(summ["dataset"] == NAMES[ds]) & (summ["method"] == meth)]
            ax.errorbar(g["s"], g["AMI_at_tSE"], yerr=g["se_AMI_tSE"], color=color_elbow, ls="-", lw=1, marker=markers[k],
                        ms=4, capsize=1.5, label=f"{short[meth]}, SE elbow")
            ax.plot(g["s"], g["AMI_oracle_cf"], color=color_best, ls="--", lw=1, marker=markers[k], ms=4,
                    label=f"{short[meth]}, best $t$")
        ax.set_xlabel("Noise Factor")
        ax.set_ylabel("AMI")
        ax.set_title(f"{NAMES[ds]}: elbow vs best $t$")
        ax.legend(loc="lower left")
        ax.grid(alpha=0.3)

        # (c) AMI as a function of t at every noise level, with the SE elbow marked
        ax = axes[r, 2]
        for s in s_grid:
            mean = curves[(ds, "Random Convex MDT", s)][0]
            ax.plot(mean.index, mean.values, color=cmap(s_norm(s)), lw=1)
            ax.plot(t_se(ds, s), mean[t_se(ds, s)], "o", color=cmap(s_norm(s)), mec="k", ms=4, mew=0.6)
        ax.set_xlabel("Time $t$")
        ax.set_ylabel("AMI")
        ax.set_title(f"{NAMES[ds]}: AMI vs $t$ (dots: SE elbow)")
        ax.grid(alpha=0.3)
        fig.colorbar(ScalarMappable(norm=s_norm, cmap=cmap), ax=ax, shrink=0.85, label="Noise Factor")
    fig.savefig(os.path.join(out_dir, "noise_elbow.pdf"))
    fig.savefig(os.path.join(out_dir, "noise_elbow.png"), dpi=150)
    plt.close(fig)

    # SE curves over the whole cached noise grid
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    full = np.round(np.arange(0.05, 1.0, 0.05), 2)
    full_norm = Normalize(vmin=full.min(), vmax=full.max())
    for ax, ds in zip(axes, NAMES):
        for s in full:
            path = os.path.join(TABLES, "singular_entropy", f"{ds}_noise{s:.2f}.csv")
            y = pd.read_csv(path)["singular_entropy"].values[:30]
            ax.plot(range(1, len(y) + 1), y, color=cmap(full_norm(s)), lw=1)
            ax.plot(t_se(ds, s), y[t_se(ds, s) - 1], "o", color=cmap(full_norm(s)), mec="k", ms=3, mew=0.5)
        ax.set_yscale("log")
        ax.set_xlabel("Time $t$")
        ax.set_ylabel("Singular Entropy")
        ax.set_title(NAMES[ds])
        fig.colorbar(ScalarMappable(norm=full_norm, cmap=cmap), ax=ax, label="Noise Factor")
    fig.savefig(os.path.join(out_dir, "se_curves_vs_noise.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    res = load_results()
    diffusion_times = pd.read_csv(os.path.join(TABLES, "singular_entropy", "diffusion_times.csv"), index_col=0)
    summ, curves = summarize(res, diffusion_times)
    summ.to_csv(os.path.join(RES_DIR, "summary.csv"), index=False, float_format="%.4f")
    print_report(summ)
    plot_summary(res, summ, curves, diffusion_times)
    print(f"\nSummary saved to {os.path.join(RES_DIR, 'summary.csv')}, figures to {FIG_DIR}")
