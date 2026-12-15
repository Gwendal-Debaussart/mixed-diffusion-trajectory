"""
Noise level vs. diffusion time selected by the singular-entropy (SE) elbow.

For each MvMNIST dataset and noise factor s, this script measures the clustering
performance (AMI) of random MDTs (``Random MDT`` and ``Random Convex MDT``) as a
function of the trajectory length t. The SE elbow itself comes from
``tables/singular_entropy/`` (see ``experiment_utils/get_diffusion_time.py``) and
the comparison with the best t is done by ``noise_elbow_analysis.py``.

Run from the repository root. Examples:

    python experiments/noise_elbow.py                       # full study, 30 repeats
    python experiments/noise_elbow.py --datasets mnist_kuchroo --noise 0.5 --repeats 5 --n-jobs 1

Results are appended to ``tables/noise_elbow/{dataset}_noise_{s}.csv``, with the same
layout as ``tables/sensitivity_analysis/`` (columns method, repeat, metric, value, and
methods named ``Random MDT_t{t}``). Runs are resumable, and each repeat is seeded from
(dataset, s, method, t, repeat), so that results are reproducible.

The operator W^(t) of a random trajectory is the lazy ``mdt.MDTProduct`` returned by
``mdt.random_mdt.random_mdt_operator`` (product of sparse step operators), since only
products with thin matrices are needed by the truncated SVD. Forming the dense (N x N)
product would cost t dense matrix products per repeat.
"""

import os
import sys
import csv
import zlib
import argparse
import warnings

if __package__ in (None, ""):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

import numpy as np
from joblib import Parallel, delayed

from benchmarks.load_dataset import load_preprocessed_dataset
from mdt.mdt_utils import as_operand
from mdt.random_mdt import random_mdt_operator
from experiment_utils.run_benchmark import get_existing_repeats
from utilities.evaluate import get_embedding, get_clustering, evaluate_labels

DATASETS = ["mnist_kuchroo", "mnist_lindenbaum"]
NOISE_FACTORS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
T_VALUES = list(range(1, 21)) + [25]

# method name -> (convex, key used in the seed). The keys are those of the original
# runs, kept so that the stored results can be reproduced exactly.
METHODS = {
    "Random MDT": (False, "MDT-Rand"),
    "Random Convex MDT": (True, "MDT-Cvx-Rand"),
}


def _embedding(W, k):
    try:
        return get_embedding(W, k, "mdt_svd")
    except Exception:
        # ARPACK failed, retry with the dense matrix
        return get_embedding(W.toarray(), k, "mdt_svd")


def _append_rows(path, rows):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["method", "repeat", "metric", "value"])
        writer.writerows(rows)


def run_noise_elbow(name, noise_factor, num_repeats=30, t_values=T_VALUES, save_dir="tables/noise_elbow/"):
    """AMI of random MDTs for t in ``t_values``, on dataset ``name`` with noise factor ``noise_factor``."""
    warnings.filterwarnings("ignore")
    os.makedirs(save_dir, exist_ok=True)
    dataset = {"name": name, "noise_factor": noise_factor}
    path = os.path.join(save_dir, f"{name}_noise_{noise_factor:.2f}.csv")

    X_preprocessed, _, Y = load_preprocessed_dataset(name, return_views=True, noise_factor=noise_factor)
    views = [as_operand(x) for x in X_preprocessed]  # converted once, not at each of the random MDTs
    num_clusters = len(np.unique(Y))

    # Each repeat round is saved at once, so that all (method, t) have the same number of repeats.
    first = get_existing_repeats(dataset, f"{next(iter(METHODS))}_t{t_values[0]}", save_dir=save_dir)
    for repeat in range(first, num_repeats):
        rows = []
        for t in t_values:
            for method, (convex, key) in METHODS.items():
                seed = zlib.crc32(f"{name}|{noise_factor:.2f}|{key}|{t}|{repeat}".encode()) % (2**31)
                np.random.seed(seed)
                W = random_mdt_operator(views, t, convex, distribution="pseudo-uniform")
                labels = get_clustering(_embedding(W, num_clusters), num_clusters)
                ami = evaluate_labels(Y, X_preprocessed, labels, metric=["ami"])["ami"]
                rows.append([f"{method}_t{t}", repeat, "ami", ami])
        _append_rows(path, rows)
        print(f"[{name} s={noise_factor:.2f}] repeat {repeat + 1}/{num_repeats} done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--noise", nargs="+", type=float, default=NOISE_FACTORS, help="noise factors s")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=6, help="one (dataset, s) per job")
    parser.add_argument("--save-dir", default="tables/noise_elbow/")
    args = parser.parse_args()

    Parallel(n_jobs=args.n_jobs)(
        delayed(run_noise_elbow)(name, round(s, 2), args.repeats, T_VALUES, args.save_dir)
        for name in args.datasets
        for s in args.noise
    )
