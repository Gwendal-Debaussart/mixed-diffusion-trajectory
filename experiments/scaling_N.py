"""
Scaling of random MDTs and of other multi-view diffusion methods with the number N of datapoints.

K-MvMNIST and L-MvMNIST (noise factor s = 0.5) are generated with the first N images of MNIST, N going
from 1000 to 70000 (all the images). For each N the views are turned into sparse kNN kernels
(``benchmarks.utilities.get_sparse_kernel_matrix``, same kernels as in the other experiments) and the
methods below are run, their embedding (10 dimensions) is clustered with k-means and compared with the labels.

  - "Random MDT" and "Random Convex MDT": the lazy MDT operator (never formed as a dense N x N matrix), with the
    diffusion time at the elbow of the singular entropy computed on a random subsample of 1000 points
    (``utilities.entropy_approx``). Each repeat draws a new subsample and a new trajectory.
  - "Alternating Diffusion": product of the two sparse kernels, kept sparse.
  - "Integrated Diffusion Maps" and "Multi-view Diffusion Maps": the lazy implementations of ``competitors``
    (``integrated_diffusion(..., lazy=True)`` and ``multiview_diffusion(..., lazy=True)``), which give the same
    operators as the dense ones. The diffusion time of each view in Integrated Diffusion needs the full spectrum
    of the view operator, so it is selected on a random subsample of 2000 points (new draw at each repeat).
  - "Integrated Diffusion Maps (dense)" and "Multi-view Diffusion Maps (dense)": the dense reference
    implementations, run up to the largest N for which they are tractable (MAX_N).
  - "Single-view Diffusion Maps (view v)": references.

Run from the repository root, alone on the machine if the times are to be used.

    python experiments/scaling_N.py run                       # both datasets, all sizes (resumable)
    python experiments/scaling_N.py run --dataset kuchroo --sizes 1000 2000 --repeats 3
    python experiments/scaling_N.py summarize                 # mean and std of AMI and time per N and method
    python experiments/scaling_N.py plot                      # figures/scaling_N/scaling_N.{pdf,png}
    python experiments/scaling_N.py table                     # tables/scaling_N/scaling_N.tex

Results are appended to tables/scaling_N/<dataset>.csv, one row per (N, method, repeat). The time of the kernels
(shared by all the methods) is stored in ``kernel_seconds``. For the deterministic methods the operator and the
embedding are computed once and their time is repeated on every row.
"""

import argparse
import gc
import os
import sys
import time
import traceback

if __package__ in (None, ""):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

import numpy as np
import pandas as pd

from benchmarks.mnist_kuchroo import mnist_kuchroo
from benchmarks.mnist_lindenbaum import mnist_lindenbaum
from benchmarks.utilities import get_sparse_kernel_matrix
from competitors.alternating_diffusion import alternating_diffusion
from competitors.integrated_diffusion import integrated_diffusion
from competitors.multiview_diffusion import multiview_diffusion
from mdt.random_mdt import random_mdt_operator
from utilities.entropy_approx import elbow, subsample_entropy_curve, subsample_spectral_entropy_times
from utilities.evaluate import evaluate_labels, get_clustering, get_embedding

DATASETS = {"mnist_kuchroo": mnist_kuchroo, "mnist_lindenbaum": mnist_lindenbaum}
NOISE = 0.5
SIZES = [1000, 2000, 4000, 6000, 10000, 20000, 70000]
REPEATS = 10
SE_SUBSAMPLE = 1000  # points used to compute the singular entropy curve
ID_SUBSAMPLE = 2000  # points used to select the diffusion time of each view in Integrated Diffusion
SE_T_MAX = 50
N_CLUSTERS = 10
TABLE_DIR = "tables/scaling_N"
FIGURE_DIR = "figures/scaling_N"

# Largest N for which each method is run. The dense implementations of Integrated Diffusion (eigenvalues of
# the N x N operators) and of Multi-view Diffusion Maps (2N x 2N operator) are cubic or quadratic in memory.
MAX_N = {
    "Random MDT": 70000,
    "Random Convex MDT": 70000,
    "Alternating Diffusion": 70000,
    "Integrated Diffusion Maps": 70000,
    "Multi-view Diffusion Maps": 70000,
    "Single-view Diffusion Maps (view 1)": 70000,
    "Single-view Diffusion Maps (view 2)": 70000,
    "Integrated Diffusion Maps (dense)": 6000,
    "Multi-view Diffusion Maps (dense)": 10000,
}
COLUMNS = [
    "dataset", "N", "method", "repeat", "ami", "ari", "t",
    "kernel_seconds", "select_seconds", "operator_seconds", "embedding_seconds", "kmeans_seconds",
]


def _timed(f, *args, **kwargs):
    start = time.perf_counter()
    out = f(*args, **kwargs)
    return out, time.perf_counter() - start


def _scores(Y, labels):
    s = evaluate_labels(Y, None, labels, metric=["ami", "ari"])
    return s["ami"], s["ari"]


def _row(ctx, method, repeat, labels, t, select=0.0, operator=0.0, embedding=0.0, kmeans=0.0):
    ami, ari = _scores(ctx["Y"], labels)
    return {
        "dataset": ctx["dataset"], "N": ctx["N"], "method": method, "repeat": repeat, "ami": ami, "ari": ari,
        "t": t, "kernel_seconds": ctx["kernel_seconds"], "select_seconds": select,
        "operator_seconds": operator, "embedding_seconds": embedding, "kmeans_seconds": kmeans,
    }


def run_random_mdt(ctx, repeats, convex):
    """Lazy random MDT, with the diffusion time selected on a random subsample (new draw at each repeat)."""
    name = "Random Convex MDT" if convex else "Random MDT"
    rows = []
    for r in range(repeats):
        seed = 1000 * r + 17
        np.random.seed(seed)
        curve, t_select = _timed(
            subsample_entropy_curve, ctx["X"], min(SE_SUBSAMPLE, ctx["N"]), t_max=SE_T_MAX, rng=seed
        )
        t = elbow(curve)
        W, t_op = _timed(
            random_mdt_operator, ctx["P"], t, convex=convex, distribution="pseudo-uniform"
        )
        emb, t_emb = _timed(get_embedding, W, N_CLUSTERS, "mdt_svd")
        labels, t_km = _timed(get_clustering, emb, N_CLUSTERS)
        rows.append(_row(ctx, name, r, labels, t, t_select, t_op, t_emb, t_km))
    return rows


def run_integrated_lazy(ctx, repeats):
    """Lazy Integrated Diffusion, with the time of each view selected on a random subsample (new draw at each repeat)."""
    rows = []
    for r in range(repeats):
        seed = 1000 * r + 17
        np.random.seed(seed)
        times, t_select = _timed(
            subsample_spectral_entropy_times, ctx["X"], min(ID_SUBSAMPLE, ctx["N"]), rng=seed
        )
        W, t_op = _timed(integrated_diffusion, ctx["P"], lazy=True, times=[int(t) for t in times])
        emb, t_emb = _timed(get_embedding, W, N_CLUSTERS, "svd")
        labels, t_km = _timed(get_clustering, emb, N_CLUSTERS)
        rows.append(_row(ctx, "Integrated Diffusion Maps", r, labels, float(sum(times)), t_select, t_op, t_emb, t_km))
    return rows


def _deterministic(ctx, name, repeats, build_operator, decomp):
    """Operator and embedding computed once, k-means repeated."""
    operator, t_op = _timed(build_operator)
    emb, t_emb = _timed(get_embedding, operator, N_CLUSTERS, decomp)
    emb = emb[: ctx["N"]]
    del operator
    rows = []
    for r in range(repeats):
        np.random.seed(1000 * r + 17)
        labels, t_km = _timed(get_clustering, emb, N_CLUSTERS)
        rows.append(_row(ctx, name, r, labels, np.nan, 0.0, t_op, t_emb, t_km))
    return rows


def run_method(ctx, method, repeats):
    if method == "Random MDT":
        return run_random_mdt(ctx, repeats, convex=False)
    if method == "Random Convex MDT":
        return run_random_mdt(ctx, repeats, convex=True)
    if method == "Alternating Diffusion":
        return _deterministic(ctx, method, repeats, lambda: alternating_diffusion(ctx["P"]), "svd")
    if method == "Integrated Diffusion Maps":
        return run_integrated_lazy(ctx, repeats)
    if method == "Integrated Diffusion Maps (dense)":
        # dense reference implementation, the conversion to dense arrays is part of its cost
        return _deterministic(
            ctx, method, repeats, lambda: integrated_diffusion([p.toarray() for p in ctx["P"]]), "svd"
        )
    if method == "Multi-view Diffusion Maps":
        def build():
            kernels = [get_sparse_kernel_matrix(x, normalize=False) for x in ctx["X"]]
            return multiview_diffusion(kernels, lazy=True)
        return _deterministic(ctx, method, repeats, build, "eigen")
    if method == "Multi-view Diffusion Maps (dense)":
        def build():
            kernels = [get_sparse_kernel_matrix(x, normalize=False).toarray() for x in ctx["X"]]
            return multiview_diffusion(kernels)
        return _deterministic(ctx, method, repeats, build, "eigen")
    if method.startswith("Single-view Diffusion Maps"):
        v = int(method.rsplit("view ", 1)[1].rstrip(")")) - 1
        return _deterministic(ctx, method, repeats, lambda: ctx["P"][v], "eigen")
    raise ValueError(method)


def _path(dataset):
    return os.path.join(TABLE_DIR, f"{dataset}.csv")


def _done(dataset):
    path = _path(dataset)
    if not os.path.exists(path):
        return {}
    return pd.read_csv(path).groupby(["N", "method"]).size().to_dict()


def _append(dataset, rows):
    os.makedirs(TABLE_DIR, exist_ok=True)
    path = _path(dataset)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(
        path, mode="a", header=not os.path.exists(path), index=False
    )


def _log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def run(datasets, sizes, repeats, methods):
    for dataset in datasets:
        done = _done(dataset)
        for N in sizes:
            todo = [m for m in methods if N <= MAX_N[m] and done.get((N, m), 0) < repeats]
            if not todo:
                continue
            X, Y = DATASETS[dataset](noise_factor=NOISE, num_samples=N)
            P, kernel_seconds = _timed(lambda: [get_sparse_kernel_matrix(x) for x in X])
            ctx = {"dataset": dataset, "N": N, "X": X, "Y": Y, "P": P, "kernel_seconds": kernel_seconds}
            _log(f"[{dataset}] N={N}: kernels in {kernel_seconds:.1f}s, running {len(todo)} methods")
            for method in todo:
                try:
                    rows, seconds = _timed(run_method, ctx, method, repeats)
                except Exception as exc:
                    _log(f"[{dataset}] N={N} {method}: FAILED ({type(exc).__name__}: {exc})")
                    traceback.print_exc()
                    continue
                _append(dataset, rows)
                ami = np.mean([r["ami"] for r in rows])
                _log(f"[{dataset}] N={N} {method}: AMI={ami:.3f} (wall {seconds:.1f}s)")
                gc.collect()


def load_results():
    frames = [pd.read_csv(_path(d)) for d in DATASETS if os.path.exists(_path(d))]
    df = pd.concat(frames, ignore_index=True)
    df["seconds"] = (
        df.kernel_seconds + df.select_seconds + df.operator_seconds + df.embedding_seconds + df.kmeans_seconds
    )
    return df


def summarize():
    df = load_results()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    for dataset, d in df.groupby("dataset"):
        g = d.groupby(["method", "N"]).agg(
            runs=("ami", "size"), ami=("ami", "mean"), ami_std=("ami", "std"), t=("t", "mean"),
            seconds=("seconds", "mean"), seconds_std=("seconds", "std"),
        )
        print(f"\n== {dataset}")
        print(g.round(3).to_string())


PLOT_METHODS = [
    "Random Convex MDT", "Random MDT", "Alternating Diffusion", "Integrated Diffusion Maps",
    "Multi-view Diffusion Maps",
]
SHORT = {
    "Random Convex MDT": "MDT-Cvx-Rand", "Random MDT": "MDT-Rand", "Alternating Diffusion": "AD",
    "Integrated Diffusion Maps": "ID", "Multi-view Diffusion Maps": "MVD",
    "Single-view Diffusion Maps (view 1)": "DM (view 1)", "Single-view Diffusion Maps (view 2)": "DM (view 2)",
}
TITLE = {"mnist_kuchroo": "K-MvMNIST", "mnist_lindenbaum": "L-MvMNIST"}


def plot():
    import matplotlib.pyplot as plt
    from visualization.style import get_color_method, get_marker_list

    df = load_results()
    markers = get_marker_list()
    refs = [m for m in MAX_N if m.startswith("Single-view")]
    style = {}
    for i, m in enumerate(PLOT_METHODS):
        style[m] = dict(color=get_color_method(m), marker=markers[i], ls="-", lw=1.3, ms=4)
    for i, m in enumerate(refs):
        style[m] = dict(color=["#555555", "#999999"][i], marker=".", ls="--", lw=1.0, ms=4)
    datasets = [d for d in DATASETS if d in set(df.dataset)]
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 8})
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.5, 2.3))  # one column
    for ax, dataset in zip(axes, datasets):
        d = df[df.dataset == dataset]
        for m in PLOT_METHODS + refs:
            g = d[d.method == m].groupby("N").ami.agg(["mean", "std"]).fillna(0)
            ax.plot(g.index, g["mean"], label=SHORT[m], **{**style[m], "lw": 1.0, "ms": 3})
            if m in ("Random MDT", "Random Convex MDT"):
                ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=style[m]["color"],
                                alpha=0.15, lw=0)
        ax.set_xticks([0, 20000, 40000, 60000])
        ax.set_xticklabels(["0", "20k", "40k", "60k"])
        ax.set_xlabel("$N$")
        ax.set_title(TITLE[dataset])
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("AMI")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [0, 4, 1, 5, 2, 6, 3]  # four columns filled column by column, read row by row
    order = [i for i in order if i < len(labels)]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=4, fontsize=6,
               frameon=False, handlelength=1.5, columnspacing=0.9, labelspacing=0.3)
    fig.tight_layout(rect=(0, 0.15, 1, 1), w_pad=0.8)
    os.makedirs(FIGURE_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGURE_DIR, f"scaling_N.{ext}"), dpi=200)
    _log(f"figure written to {FIGURE_DIR}")


TEX_NAMES = {
    "Random Convex MDT": r"\MDTcvx", "Random MDT": r"\MDTrand", "Alternating Diffusion": r"\ADM",
    "Integrated Diffusion Maps": r"\IDM", "Multi-view Diffusion Maps": r"\MVDM",
    "Single-view Diffusion Maps (view 1)": "DM (view 1)", "Single-view Diffusion Maps (view 2)": "DM (view 2)",
}
TABLE_SIZES = [1000, 6000, 20000, 70000]


def table():
    """LaTeX table of the AMI (mean and standard deviation) and of the total time at some values of N."""
    df = load_results()
    datasets = [d for d in DATASETS if d in set(df.dataset)]
    stat = df.groupby(["dataset", "method", "N"]).agg(
        ami=("ami", "mean"), std=("ami", "std"), seconds=("seconds", "mean")
    )
    methods = PLOT_METHODS + [m for m in MAX_N if m.startswith("Single-view")]
    ncols = len(TABLE_SIZES) * len(datasets)
    lines = [
        r"\begin{tabular}{l" + "r" * ncols + "}",
        r"\Xhline{1pt}",
        " & " + " & ".join(
            rf"\multicolumn{{{len(TABLE_SIZES)}}}{{c}}{{\textbf{{\textsc{{{TITLE[d]}}}}}}}" for d in datasets
        ) + r" \\",
        "".join(rf"\cline{{{2 + i * len(TABLE_SIZES)}-{1 + (i + 1) * len(TABLE_SIZES)}}}" for i in range(len(datasets))),
        r"\textbf{Methods} & " + " & ".join(str(n) for _ in datasets for n in TABLE_SIZES) + r" \\",
    ]
    for title, key in (("AMI", "ami"), ("Total time (s)", "seconds")):
        lines += [r"\Xhline{0.75pt}", rf"\multicolumn{{{ncols + 1}}}{{l}}{{\textit{{{title}}}}} \\"]
        for m in methods:
            if m.startswith("Single-view"):
                if m.endswith("(view 1)"):
                    lines.append(r"\Xhline{0.25pt}")
            cells = []
            for d in datasets:
                for n in TABLE_SIZES:
                    if (d, m, n) not in stat.index:
                        cells.append("--")
                        continue
                    row = stat.loc[(d, m, n)]
                    if key == "ami":
                        best = max(
                            stat.loc[(d, mm, n), "ami"] for mm in PLOT_METHODS if (d, mm, n) in stat.index
                        )
                        txt = f"{row['ami']:.3f}"
                        if m in PLOT_METHODS and row["ami"] == best:
                            txt = rf"\textbf{{{txt}}}"
                        cells.append(txt)
                    else:
                        cells.append(f"{row['seconds']:.1f}" if row["seconds"] >= 10 else f"{row['seconds']:.2f}")
            lines.append(f"{TEX_NAMES[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\Xhline{1pt}", r"\end{tabular}"]
    os.makedirs(TABLE_DIR, exist_ok=True)
    path = os.path.join(TABLE_DIR, "scaling_N.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    _log(f"table written to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--dataset", choices=["kuchroo", "lindenbaum", "both"], default="both")
    p_run.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    p_run.add_argument("--repeats", type=int, default=REPEATS)
    p_run.add_argument("--methods", nargs="+", default=list(MAX_N), choices=list(MAX_N))
    sub.add_parser("summarize")
    sub.add_parser("plot")
    sub.add_parser("table")
    args = parser.parse_args()

    if args.command == "run":
        names = ["mnist_kuchroo", "mnist_lindenbaum"] if args.dataset == "both" else [f"mnist_{args.dataset}"]
        run(names, args.sizes, args.repeats, args.methods)
    elif args.command == "summarize":
        summarize()
    elif args.command == "table":
        table()
    else:
        plot()
