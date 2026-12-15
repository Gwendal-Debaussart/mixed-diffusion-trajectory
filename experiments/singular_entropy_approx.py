"""
Cheaper selection of the diffusion time t at the elbow of the singular-entropy (SE) curve.

The exact SE curve needs one full SVD of Pbar^t for every t (``experiment_utils/compute_entropy.py``).
This script computes the curve on a random subsample of n = 1000 points (``utilities/entropy_approx.py``),
and compares its elbow with the exact elbow stored in ``tables/singular_entropy/``, for K/L-MvMNIST
at every noise factor and for deformed_plane. Run from the repository root.

    python experiments/singular_entropy_approx.py sweep       # 3 random subsamples for each condition
    python experiments/singular_entropy_approx.py summarize   # accuracy of the elbow and AMI cost
    python experiments/singular_entropy_approx.py sizes       # same for n = 500, 1000, 2000, 4000 (5 noise factors)
    python experiments/singular_entropy_approx.py cost        # time of the curve on n = 500, ..., 6000 points
    python experiments/singular_entropy_approx.py plot        # figures in figures/singular_entropy_approx/

Results are written to ``tables/singular_entropy_approx/``. The times in ``elbow_subsample.csv`` and
``elbow_vs_size.csv`` are measured while other work may be running and are only indicative, use ``cost``
for timings.
"""

import os
import sys
import time
import argparse
import warnings

if __package__ in (None, ""):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
else:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from benchmarks.load_dataset import load_preprocessed_dataset
from utilities.entropy import entropy_from_values
from utilities.entropy_approx import elbow, singular_values_gram, subsample_entropy_curve, subsample_mean_operator

TABLES = os.path.join(project_root, "tables")
OUT_DIR = os.path.join(TABLES, "singular_entropy_approx")
SWEEP_CSV = os.path.join(OUT_DIR, "elbow_subsample.csv")
COST_CSV = os.path.join(OUT_DIR, "cost.csv")
COST_SIZES = [500, 1000, 2000, 4000, 6000]
SIZES_CSV = os.path.join(OUT_DIR, "elbow_vs_size.csv")
SIZES = {500: 3, 1000: 3, 2000: 3, 4000: 1}  # subsample size -> number of random subsamples
SIZES_NOISE = [0.1, 0.3, 0.5, 0.7, 0.9]
T_MAX = 50
N_SUBSAMPLE = 1000
MVMNIST = ["mnist_kuchroo", "mnist_lindenbaum"]
NOISE_FACTORS = [round(s, 2) for s in np.arange(0.05, 1.0, 0.05)]
CONDITIONS = [(d, s) for d in MVMNIST for s in NOISE_FACTORS] + [("deformed_plane", None)]
AMI_METHODS = ("Random MDT", "Random Convex MDT")


def exact_se_curve(name, noise=None):
    """Exact SE curve for t = 1, ..., T_MAX, as cached by ``experiment_utils.compute_entropy``."""
    fname = name if noise is None else f"{name}_noise{noise:.2f}"
    path = os.path.join(TABLES, "singular_entropy", f"{fname}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found, compute it first with experiment_utils.compute_entropy.")
    return pd.read_csv(path)["singular_entropy"].values[:T_MAX]


def sweep_condition(name, noise, seeds=3, n=N_SUBSAMPLE):
    warnings.filterwarnings("ignore")
    elbow_exact = elbow(exact_se_curve(name, noise))
    kwargs = {} if noise is None else {"noise_factor": noise}
    _, X_views, Y = load_preprocessed_dataset(name, return_views=True, **kwargs)
    rows = []
    for seed in range(seeds):
        start = time.time()
        curve = subsample_entropy_curve(X_views, n, T_MAX, rng=200 + seed)
        rows.append(dict(dataset=name, noise_factor=noise, N=len(Y), n_subsample=n, seed=seed,
                         elbow_exact=elbow_exact, elbow=elbow(curve), seconds=time.time() - start))
    return rows


def run_sweep(n_jobs=6, seeds=3):
    os.makedirs(OUT_DIR, exist_ok=True)
    done = set()
    if os.path.exists(SWEEP_CSV):
        old = pd.read_csv(SWEEP_CSV).drop_duplicates(["dataset", "noise_factor"])
        done = {(r.dataset, None if pd.isna(r.noise_factor) else round(r.noise_factor, 2)) for r in old.itertuples()}
    todo = [c for c in CONDITIONS if c not in done]
    results = Parallel(n_jobs=n_jobs, return_as="generator")(delayed(sweep_condition)(name, noise, seeds) for name, noise in todo)
    for rows in results:
        pd.DataFrame(rows).to_csv(SWEEP_CSV, mode="a", header=not os.path.exists(SWEEP_CSV), index=False)
        r = rows[0]
        tag = r["dataset"] if pd.isna(r["noise_factor"]) else f"{r['dataset']}_noise_{r['noise_factor']:.2f}"
        print(f"{tag}: exact elbow {r['elbow_exact']} | subsample elbows {[x['elbow'] for x in rows]}", flush=True)


def sweep_sizes_condition(name, noise):
    warnings.filterwarnings("ignore")
    elbow_exact = elbow(exact_se_curve(name, noise))
    _, X_views, Y = load_preprocessed_dataset(name, return_views=True, noise_factor=noise)
    rows = []
    for n, seeds in SIZES.items():
        for seed in range(seeds):
            start = time.time()
            curve = subsample_entropy_curve(X_views, n, T_MAX, rng=200 + seed)
            rows.append(dict(dataset=name, noise_factor=noise, N=len(Y), n_subsample=n, seed=seed,
                             elbow_exact=elbow_exact, elbow=elbow(curve), seconds=time.time() - start))
    return rows


def run_sizes(n_jobs=1):
    """Elbow of the subsampled curve for each subsample size in ``SIZES``, on K/L-MvMNIST. Resumable."""
    os.makedirs(OUT_DIR, exist_ok=True)
    done = set()
    if os.path.exists(SIZES_CSV):
        old = pd.read_csv(SIZES_CSV).drop_duplicates(["dataset", "noise_factor"])
        done = {(r.dataset, round(r.noise_factor, 2)) for r in old.itertuples()}
    todo = [(d, s) for d in MVMNIST for s in SIZES_NOISE if (d, s) not in done]
    results = Parallel(n_jobs=n_jobs, return_as="generator")(delayed(sweep_sizes_condition)(d, s) for d, s in todo)
    for rows in results:
        pd.DataFrame(rows).to_csv(SIZES_CSV, mode="a", header=not os.path.exists(SIZES_CSV), index=False)
        r = rows[0]
        summary = {n: [x["elbow"] for x in rows if x["n_subsample"] == n] for n in SIZES}
        print(f"{r['dataset']}_noise_{r['noise_factor']:.2f}: exact elbow {r['elbow_exact']} | {summary}", flush=True)


def _ami_curves(name, noise):
    """Mean AMI of each random MDT as a function of t, from tables/noise_elbow or tables/sensitivity_analysis."""
    candidates = []
    if noise is not None:
        candidates += [os.path.join(TABLES, "noise_elbow", f"{name}_noise_{noise:.2f}.csv"),
                       os.path.join(TABLES, "sensitivity_analysis", f"{name}_noise_{noise:.2f}.csv")]
    else:
        candidates += [os.path.join(TABLES, "sensitivity_analysis", f"{name}.csv")]
    for path in candidates:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df = df[df["metric"] == "ami"]
            parts = df["method"].str.extract(r"^(.*)_t(\d+)$")
            df = df.assign(base=parts[0], t=parts[1].astype(float)).dropna(subset=["t"])
            return {m: g.groupby(g["t"].astype(int))["value"].mean() for m, g in df.groupby("base") if m in AMI_METHODS}
    return {}


def summarize():
    df = pd.read_csv(SWEEP_CSV)
    df["error"] = df["elbow"] - df["elbow_exact"]

    # AMI lost by using the subsample elbow instead of the exact one, for each random MDT with a known AMI curve
    losses = []
    for r in df.itertuples():
        noise = None if pd.isna(r.noise_factor) else round(r.noise_factor, 2)
        for curve in _ami_curves(r.dataset, noise).values():
            if r.elbow_exact in curve.index and r.elbow in curve.index:
                losses.append((r.dataset, curve[r.elbow_exact] - curve[r.elbow]))
    losses = pd.DataFrame(losses, columns=["dataset", "ami_loss"])

    rows = []
    for name, g in list(df.groupby("dataset")) + [("all", df)]:
        e = g["error"].abs()
        loss = losses["ami_loss"] if name == "all" else losses[losses["dataset"] == name]["ami_loss"]
        rows.append(dict(dataset=name, n=len(g), mean_abs_error=e.mean(), bias=g["error"].mean(),
                         within_1=(e <= 1).mean(), within_2=(e <= 2).mean(), max_abs_error=e.max(),
                         seconds_per_curve=g["seconds"].mean(), mean_ami_loss=loss.mean(),
                         max_ami_loss=loss.max(), n_ami=len(loss)))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(OUT_DIR, "elbow_subsample_summary.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(summ.round(3).to_string(index=False))
    if os.path.exists(SIZES_CSV):
        summarize_sizes()


def summarize_sizes():
    """Accuracy of the subsampled elbow for each subsample size (``elbow_vs_size.csv``)."""
    df = pd.read_csv(SIZES_CSV)
    df["error"] = df["elbow"] - df["elbow_exact"]
    rows = []
    for n, g in df.groupby("n_subsample"):
        e = g["error"].abs()
        rows.append(dict(n_subsample=n, runs=len(g), mean_abs_error=e.mean(), bias=g["error"].mean(),
                         exact=(e == 0).mean(), within_1=(e <= 1).mean(), within_2=(e <= 2).mean(),
                         max_abs_error=e.max()))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(OUT_DIR, "elbow_vs_size_summary.csv"), index=False, float_format="%.4f")
    print(summ.round(3).to_string(index=False))


def _seconds_per_step(K, steps, gram):
    """
    Mean time of one step of the exact SE curve on the dense operator K: singular values of A = Pbar^t
    (full SVD, or Gram matrix) followed by the dense product A @ K, as in ``compute_entropy``.
    """
    A = np.array(K)
    seconds = []
    for _ in range(steps):
        start = time.perf_counter()
        values = singular_values_gram(A) if gram else np.linalg.svd(A, compute_uv=False)
        entropy_from_values(np.abs(values))
        A = A @ K
        seconds.append(time.perf_counter() - start)
    return float(np.mean(seconds))


def run_cost(steps=3, repeats=3, example=("mnist_kuchroo", 0.5), t_max=T_MAX):
    """
    Cost of the SE curve as a function of the number n of points on which it is computed, on K-MvMNIST
    (N = 6000). n = N is the exact curve, n < N is the subsampled one. The time of a curve is
    ``t_max`` times the time of one step, measured on the first ``steps`` steps (the cost of a step does
    not depend on t), and does not include the construction of the kernels. The subsampled pipeline
    (kernels rebuilt on the subsample + ``t_max`` steps with the Gram matrix) is also run end to end.
    Nothing else should be running during the measurement.
    """
    warnings.filterwarnings("ignore")
    name, noise = example
    _, X_views, Y = load_preprocessed_dataset(name, return_views=True, noise_factor=noise)
    N = len(Y)
    np.linalg.svd(np.random.default_rng(0).random((200, 200)), compute_uv=False)  # BLAS warm-up
    rows = []
    for n in COST_SIZES:
        K = subsample_mean_operator(X_views, min(n, N), rng=200)
        for method, gram in (("svd", False), ("gram", True)):
            per_step = _seconds_per_step(K, steps, gram)
            rows.append(dict(dataset=name, noise_factor=noise, N=N, n=n, method=method, repeat=0,
                             seconds_per_step=per_step, seconds_curve=t_max * per_step,
                             matrix_mb=8 * n * n / 1e6, measured="extrapolated"))
            print(f"n={n} {method}: {per_step:.2f} s/step, {t_max * per_step:.0f} s per curve", flush=True)
        if n < N:
            for repeat in range(repeats):
                start = time.perf_counter()
                subsample_entropy_curve(X_views, n, t_max, rng=200 + repeat)
                seconds = time.perf_counter() - start
                rows.append(dict(dataset=name, noise_factor=noise, N=N, n=n, method="pipeline", repeat=repeat,
                                 seconds_per_step=seconds / t_max, seconds_curve=seconds,
                                 matrix_mb=8 * n * n / 1e6, measured="end-to-end"))
            print(f"n={n} pipeline: {np.mean([r['seconds_curve'] for r in rows[-repeats:]]):.1f} s per curve", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(COST_CSV, index=False, float_format="%.4f")
    print(f"Saved to {COST_CSV}")


def plot(example=("mnist_kuchroo", 0.5)):
    """
    Figure ``figures/singular_entropy_approx/elbow_subsample.{pdf,png}``. Left, exact and subsampled SE
    curves of ``example`` (normalized by their value at t = 1) with their elbows. Middle and right, exact
    elbow and elbows of the subsampled curves as a function of the noise factor. Colors and markers
    are those of ``visualization/style.py``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # style.py only needs matplotlib, unlike the visualization package whose __init__ imports every module
    sys.path.insert(0, os.path.join(project_root, "visualization"))
    from style import get_col_list, get_marker_list

    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                         "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
    color_exact, color_sub = get_col_list()[0], get_col_list()[1]
    marker_exact, marker_sub = get_marker_list()[0], get_marker_list()[1]
    names = {"mnist_kuchroo": "K-MvMNIST", "mnist_lindenbaum": "L-MvMNIST"}
    df = pd.read_csv(SWEEP_CSV)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), constrained_layout=True)
    # (a) SE curves of one example
    name, noise = example
    exact = exact_se_curve(name, noise)
    _, X_views, _ = load_preprocessed_dataset(name, return_views=True, noise_factor=noise)
    approx = subsample_entropy_curve(X_views, N_SUBSAMPLE, T_MAX, rng=200)
    t = np.arange(1, T_MAX + 1)
    ax = axes[0]
    ax.plot(t, exact / exact[0], color=color_exact, lw=1.2, label="Exact")
    ax.plot(t, approx / approx[0], color=color_sub, lw=1.2, ls="--", label=f"Subsample ($m={N_SUBSAMPLE}$)")
    ax.axvline(elbow(exact), color=color_exact, lw=0.8, ls=":")
    ax.axvline(elbow(approx), color=color_sub, lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Singular Entropy (normalized)")
    ax.set_title(f"{names[name]}, $s = {noise:g}$")
    ax.legend()
    ax.grid(alpha=0.3)

    # (b), (c) elbows as a function of the noise factor
    for ax, name in zip(axes[1:], MVMNIST):
        g = df[df["dataset"] == name]
        exact_elbow = g.groupby("noise_factor")["elbow_exact"].first()
        ax.plot(exact_elbow.index, exact_elbow.values, color=color_exact, lw=1, marker=marker_exact, ms=5, label="Exact")
        seeds = sorted(g["seed"].unique())
        for k, seed in enumerate(seeds):
            gs = g[g["seed"] == seed].sort_values("noise_factor")
            ax.plot(gs["noise_factor"] + 0.006 * (k - (len(seeds) - 1) / 2), gs["elbow"], ls="", color=color_sub,
                    marker=marker_sub, ms=4, alpha=0.8, label="Subsample" if k == 0 else None)
        ax.set_xlabel("Noise Factor")
        ax.set_ylabel("Elbow time $t$")
        ax.set_title(names[name])
        ax.set_yticks(range(int(g["elbow"].min()) - 1, int(g["elbow"].max()) + 2))
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)

    out_dir = os.path.join(project_root, "figures", "singular_entropy_approx")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, "elbow_subsample.pdf"))
    fig.savefig(os.path.join(out_dir, "elbow_subsample.png"), dpi=150)
    plt.close(fig)
    print(f"Figure saved to {out_dir}")


def plot_cost():
    """
    Figure ``figures/singular_entropy_approx/cost.{pdf,png}``. Left, time of the SE curve (``cost.csv``) as a
    function of the number n of points, with the full SVD and with the Gram matrix (dashed, n^3 slope).
    Right, difference between the elbow of the subsampled curve and the exact elbow for each run of
    ``elbow_vs_size.csv``, and its mean.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, os.path.join(project_root, "visualization"))
    from style import get_col_list, get_marker_list

    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                         "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10})
    cols, marks = get_col_list(), get_marker_list()
    df = pd.read_csv(COST_CSV)
    curve = df[df["method"].isin(["svd", "gram"])].pivot_table(index="n", columns="method", values="seconds_curve")
    n = curve.index.values.astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True, sharex=True)
    ax = axes[0]
    ax.plot(n, curve["svd"], color=cols[0], marker=marks[0], lw=1.2, ms=5, label="SVD")
    ax.plot(n, curve["gram"], color=cols[1], marker=marks[1], lw=1.2, ms=5, label="Gram matrix")
    ref = curve.loc[1000, "svd"] * (n / 1000) ** 3
    ax.plot(n, ref, color="gray", ls="--", lw=0.8, label="$n^3$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of points $n$")
    ax.set_ylabel("Time of the SE curve (s)")
    ax.set_xticks(n)
    ax.set_xticklabels([f"{int(v)}" for v in n], fontsize=9)
    ax.minorticks_off()
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1]
    sizes = pd.read_csv(SIZES_CSV)
    sizes["error"] = sizes["elbow"] - sizes["elbow_exact"]
    jitter = np.random.default_rng(0)
    ax.scatter(sizes["n_subsample"] * 10 ** jitter.uniform(-0.03, 0.03, len(sizes)),
               sizes["error"] + jitter.uniform(-0.12, 0.12, len(sizes)), s=14, color=cols[1], marker=marks[1],
               alpha=0.6, linewidths=0, label="Runs")
    mean = sizes.groupby("n_subsample")["error"].mean()
    ax.plot(mean.index, mean.values, color=cols[2], marker=marks[3], lw=1.2, ms=5, label="Mean")
    ax.axhline(0, color="gray", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Number of points $n$")
    ax.set_ylabel("Elbow minus exact elbow")
    ax.set_xticks(n)
    ax.set_xticklabels([f"{int(v)}" for v in n], fontsize=9)
    ax.minorticks_off()
    lim = int(sizes["error"].abs().max())
    ax.set_yticks(range(-lim, lim + 1))
    ax.set_ylim(-lim - 0.6, lim + 0.6)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    out_dir = os.path.join(project_root, "figures", "singular_entropy_approx")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, "cost.pdf"))
    fig.savefig(os.path.join(out_dir, "cost.png"), dpi=150)
    plt.close(fig)
    print(f"Figure saved to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sweep")
    p.add_argument("--n-jobs", type=int, default=6)
    p.add_argument("--seeds", type=int, default=3)
    sub.add_parser("summarize")
    sub.add_parser("sizes")
    sub.add_parser("plot")
    p = sub.add_parser("cost")
    p.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()

    if args.command == "sweep":
        run_sweep(args.n_jobs, args.seeds)
    elif args.command == "sizes":
        run_sizes()
    elif args.command == "cost":
        run_cost(args.steps)
    elif args.command == "plot":
        plot()
        if os.path.exists(COST_CSV) and os.path.exists(SIZES_CSV):
            plot_cost()
    else:
        summarize()
