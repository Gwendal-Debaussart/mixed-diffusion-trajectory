"""
Rerun the MDT results with the trajectory-dependent diffusion map of Definition 4 of the paper
(``decomp_method="mdt_svd"``, SVD of Pi^{1/2} W Pi^{-1/2}), instead of the SVD of W.

Only the rows of the MDT methods are removed from the result files, the other methods are kept as they
are (their embedding is unchanged). A copy of the previous tables is saved once in ``tables/_backup_svd/``.

Run from the repository root, with the stages in this order by default:

    python experiments/rerun_mdt_svd.py                       # all stages
    python experiments/rerun_mdt_svd.py clustering sensitivity

Stages:
    backup       copy of the tables that are rewritten
    clustering   clustering benchmark (Table 5, PRR, criterion tables), real datasets and MvMNIST s = 0.5
    sensitivity  AMI of random MDTs as a function of t (sensitivity analysis)
    noise_elbow  AMI of random MDTs vs t for each noise factor, elbow analysis and AMI cost of the subsample
    scaling      larger datasets, random MDTs only
    noise_mnist  clustering benchmark on MvMNIST for all the other noise factors (robustness to noise)
"""

import os
import re
import sys
import shutil
import subprocess

if __package__ in (None, ""):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiment_utils.method_list import method_list
from experiment_utils.run_benchmark import run_benchmark_for_dataset
from experiment_utils.save_results import format_results
from experiment_utils.get_diffusion_time import get_diffusion_time
from benchmarks.load_dataset import get_num_clusters, get_true_labels
from mdt.mdt_direct import mdt_direct
from mdt.mdt_contrastive import mdt_contrastive

PY = sys.executable
RAW = "tables/clustering_benchmark_raw/"
BACKUP = "tables/_backup_svd/"
BACKED_UP = [
    "clustering_benchmark_raw", "benchmark_results", "sensitivity_analysis", "noise_elbow",
    "scaling_N", "singular_entropy_approx",
]
REAL_DATASETS = ["isolet_lindenbaum", "multiple_feat", "olivetti", "caltech101-7", "leaves", "yale", "msrc"]
NOISES = [round(s, 2) for s in np.arange(0.05, 1, 0.05)]


def mdt_methods():
    """MDT methods of the benchmark, with the diffusion map of Definition 4."""
    methods = [dict(m) for m in method_list() if "MDT" in m["name"]]
    methods.append({
        "name": "Contrastive MDT", "func": mdt_contrastive, "input_type": "preprocessed",
        "params": lambda dn: {"t": get_diffusion_time(dn)},
    })
    for metric in ["dbs", "sil", "ami"]:
        methods.append({
            "name": f"Direct MDT ({metric.upper()})", "func": mdt_direct, "input_type": "preprocessed",
            "params": lambda dn, metric=metric: {
                "t": get_diffusion_time(dn), "k": get_num_clusters(dn), "metric": metric,
                **({"true_labels": get_true_labels(dn)} if metric == "ami" else {}),
            },
        })
    for m in methods:
        m["decomp_method"] = "mdt_svd"
    return methods


def _raw_path(dataset):
    fname = dataset["name"] + (f"_noise_{dataset['noise_factor']:.2f}" if "noise_factor" in dataset else "")
    return os.path.join(RAW, f"{fname}.csv")


def _remove_rows(path, keep):
    """Keep the rows of ``path`` for which ``keep(method)`` is True. Returns the removed method names."""
    if not os.path.exists(path):
        return set()
    df = pd.read_csv(path)
    mask = df["method"].map(keep)
    removed = set(df.loc[~mask, "method"])
    df[mask].to_csv(path, index=False)
    return removed


def backup():
    os.makedirs(BACKUP, exist_ok=True)
    for name in BACKED_UP:
        src, dst = os.path.join("tables", name), os.path.join(BACKUP, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copytree(src, dst)
            print(f"backup: {src} -> {dst}", flush=True)


STATE_DIR = "tables/_rerun_state"
OLD = "tables/_backup_eigen/clustering_benchmark_raw/"  # raw results before the reruns of the noisy MNIST


def _mark(key):
    os.makedirs(STATE_DIR, exist_ok=True)
    open(os.path.join(STATE_DIR, key.replace("/", "_")), "w").close()


def _has(key):
    return os.path.exists(os.path.join(STATE_DIR, key.replace("/", "_")))


def _resume_dataset(dataset, methods, selected, stage):
    """
    Rerun the methods ``selected(name)`` of a dataset, so that a stopped rerun can be resumed. The methods to
    run are those of the results before the reruns (``OLD``). If the current rows of these methods are still
    the old ones, they are removed first. Otherwise the rerun had started: the rows are kept, and only the
    missing repeats are computed (``run_benchmark_for_dataset`` skips the methods that have them all).
    """
    key = f"{stage}_{os.path.basename(_raw_path(dataset))}"
    if _has(key + ".done"):
        return
    old = pd.read_csv(os.path.join(OLD, os.path.basename(_raw_path(dataset))))
    old = old[old["method"].map(selected)]
    names = set(old["method"])
    cur = pd.read_csv(_raw_path(dataset))
    cur = cur[cur["method"].map(selected)]
    same = len(cur) == len(old) and cur.reset_index(drop=True).equals(old.reset_index(drop=True))
    if same and not _has(key + ".started"):
        _remove_rows(_raw_path(dataset), lambda m: not selected(m))
    _mark(key + ".started")
    todo = [m for m in methods if m["name"] in names or any(n.startswith(m["name"] + " (view") for n in names)]
    print(f"[{dataset}] {stage}: {'rerunning' if same else 'resuming'} {[m['name'] for m in todo]}", flush=True)
    run_benchmark_for_dataset(dataset, todo, num_repeats=100, save_dir=RAW)
    format_results(dataset["name"], dataset.get("noise_factor"))
    _mark(key + ".done")


def _rerun_clustering_dataset(dataset):
    """Remove the MDT rows of the dataset and recompute the methods that were there."""
    methods = mdt_methods()
    names = {m["name"] for m in methods}
    removed = _remove_rows(_raw_path(dataset), lambda m: m not in names)
    todo = [m for m in methods if m["name"] in removed]
    print(f"[{dataset}] rerunning {[m['name'] for m in todo]}", flush=True)
    run_benchmark_for_dataset(dataset, todo, num_repeats=100, save_dir=RAW)
    format_results(dataset["name"], dataset.get("noise_factor"))


def clustering(datasets=None, n_jobs=2):
    if datasets is None:
        datasets = [{"name": n} for n in REAL_DATASETS]
        datasets += [{"name": f"mnist_{n}", "noise_factor": 0.5} for n in ["lindenbaum", "kuchroo"]]
    Parallel(n_jobs=n_jobs)(delayed(_rerun_clustering_dataset)(d) for d in datasets)


def _rerun_cst_dataset(dataset):
    """Recompute the rows of the MDT optimized for CST, after the change of its loss (Eq. 22)."""
    methods = [m for m in mdt_methods() if m["name"] == "Contrastive MDT"]
    removed = _remove_rows(_raw_path(dataset), lambda m: m != "Contrastive MDT")
    if not removed:
        return
    print(f"[{dataset}] rerunning Contrastive MDT", flush=True)
    run_benchmark_for_dataset(dataset, methods, num_repeats=100, save_dir=RAW)
    format_results(dataset["name"], dataset.get("noise_factor"))


def cst_clustering(n_jobs=2):
    Parallel(n_jobs=n_jobs)(delayed(_rerun_cst_dataset)({"name": n}) for n in REAL_DATASETS)


EIGEN_METHODS = ("Multi-view Diffusion Maps", "Single-view Diffusion Maps")


def _is_eigen_method(name):
    return any(name == m or name.startswith(m + " (view") for m in EIGEN_METHODS)


def _rerun_eigen_dataset(dataset):
    """Recompute the rows of the methods embedded with "eigen" (MVD, single-view diffusion maps), after the
    change to the exact eigenvectors of their reversible operator."""
    methods = [dict(m) for m in method_list() if m["name"] in EIGEN_METHODS]
    removed = _remove_rows(_raw_path(dataset), lambda m: not _is_eigen_method(m))
    if not removed:
        return
    print(f"[{dataset}] rerunning {sorted(removed)}", flush=True)
    run_benchmark_for_dataset(dataset, methods, num_repeats=100, save_dir=RAW)
    format_results(dataset["name"], dataset.get("noise_factor"))


def eigen_real(n_jobs=2):
    Parallel(n_jobs=n_jobs)(delayed(_rerun_eigen_dataset)({"name": n}) for n in REAL_DATASETS)


def eigen_mnist(n_jobs=2, noises=NOISES):
    datasets = [{"name": f"mnist_{n}", "noise_factor": s} for s in noises for n in ["lindenbaum", "kuchroo"]]
    methods = [dict(m) for m in method_list() if m["name"] in EIGEN_METHODS]
    Parallel(n_jobs=n_jobs)(delayed(_resume_dataset)(d, methods, _is_eigen_method, "eigen_mnist") for d in datasets)


def eigen_scaling():
    names = ["Multi-view Diffusion Maps", "Multi-view Diffusion Maps (dense)",
             "Single-view Diffusion Maps (view 1)", "Single-view Diffusion Maps (view 2)"]
    if not _has("eigen_scaling.cleared"):
        for f in os.listdir("tables/scaling_N"):
            if f.endswith(".csv"):
                _remove_rows(os.path.join("tables/scaling_N", f), lambda m: m not in names)
        _mark("eigen_scaling.cleared")
    subprocess.run([PY, "experiments/scaling_N.py", "run", "--methods", *names], check=True)
    for cmd in ["summarize", "plot", "table"]:
        subprocess.run([PY, "experiments/scaling_N.py", cmd], check=True)


def noise_mnist(n_jobs=2):
    datasets = [{"name": f"mnist_{n}", "noise_factor": s} for s in NOISES if s != 0.5 for n in ["lindenbaum", "kuchroo"]]
    methods = mdt_methods()
    names = {m["name"] for m in methods}
    Parallel(n_jobs=n_jobs)(
        delayed(_resume_dataset)(d, methods, lambda m: m in names, "noise_mnist") for d in datasets
    )


def sensitivity():
    pattern = re.compile(r"^Random (Convex )?MDT_t\d+$")
    for f in os.listdir("tables/sensitivity_analysis"):
        if f.endswith(".csv") and not f.endswith("_corr.csv"):
            _remove_rows(os.path.join("tables/sensitivity_analysis", f), lambda m: not pattern.match(m))
    subprocess.run([PY, "experiments/sensitivity_analysis.py"], check=True)


def noise_elbow():
    if not _has("noise_elbow.cleared"):
        for f in os.listdir("tables/noise_elbow"):
            if f.startswith("mnist_") and f.endswith(".csv"):
                os.remove(os.path.join("tables/noise_elbow", f))
        _mark("noise_elbow.cleared")
    subprocess.run([PY, "experiments/noise_elbow.py", "--n-jobs", os.environ.get("OUTER_N_JOBS", "6"),
                    "--repeats", os.environ.get("NOISE_ELBOW_REPEATS", "30")], check=True)
    subprocess.run([PY, "experiments/noise_elbow_analysis.py"], check=True)
    subprocess.run([PY, "experiments/singular_entropy_approx.py", "summarize"], check=True)


def scaling():
    mdt = ["Random MDT", "Random Convex MDT"]
    if not _has("scaling.cleared"):
        for f in os.listdir("tables/scaling_N"):
            if f.endswith(".csv"):
                _remove_rows(os.path.join("tables/scaling_N", f), lambda m: m not in mdt)
        _mark("scaling.cleared")
    subprocess.run([PY, "experiments/scaling_N.py", "run", "--methods", *mdt], check=True)
    for cmd in ["summarize", "plot", "table"]:
        subprocess.run([PY, "experiments/scaling_N.py", cmd], check=True)


STAGES = {
    "backup": backup, "clustering": clustering, "sensitivity": sensitivity,
    "noise_elbow": noise_elbow, "scaling": scaling, "noise_mnist": noise_mnist,
    # only after the changes of the CST loss and of the "eigen" embedding, not part of the default run
    "cst_clustering": cst_clustering, "eigen_real": eigen_real, "eigen_mnist": eigen_mnist,
    "eigen_scaling": eigen_scaling,
}
EXTRA_STAGES = ("cst_clustering", "eigen_real", "eigen_mnist", "eigen_scaling")

if __name__ == "__main__":
    stages = sys.argv[1:] or [s for s in STAGES if s not in EXTRA_STAGES]
    if "backup" not in stages:
        backup()
    for stage in stages:
        print(f"\n===== stage {stage} =====", flush=True)
        STAGES[stage]()
        print(f"===== stage {stage} done =====", flush=True)
