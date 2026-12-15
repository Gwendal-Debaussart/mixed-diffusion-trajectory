"""
Manifold learning results of the paper (Section 5.2): trustworthiness and continuity of the 2D embeddings on
Deformed-Plane, Helix-A and Helix-B (Table 4), and the embeddings of the MDT variants (Figures 3 to 5).

This script gathers the cells of ``_mixed_diffusion.ipynb`` (metrics on Helix-A and LaTeX table) and extends
them to the three datasets. The MDT operators are embedded with the trajectory-dependent diffusion map of
Definition 4 (``get_embedding(..., "mdt_svd")``), the other methods as before ("svd"), except MVD, which is embedded with the exact eigenvectors of its
operator ("eigen"). Every ARPACK call uses a fixed start vector, so that all scores are reproducible.

Run from the repository root:

    python experiments/manifold_learning.py run      # scores and figures
    python experiments/manifold_learning.py competitors  # scores and figures of AD, ID and MVD only
    python experiments/manifold_learning.py cst          # scores and figures of the MDT optimized for CST only
    python experiments/manifold_learning.py table    # tables/tex/trust_cont_three_datasets.tex

Scores are saved to ``tables/manifold_learning/scores.csv`` (one row per dataset, method and run), and the
figures to ``figures/embeddings/manifold/``, with the file names used in the paper.
"""

import os
import sys
import argparse

if __package__ in (None, ""):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.manifold import trustworthiness
from matplotlib.colors import LinearSegmentedColormap

from benchmarks.helix_a import helix_a
from benchmarks.helix_b import helix_b
from benchmarks.deformed_plane import deformed_plane
from benchmarks.utilities import get_kernel_matrix
from experiment_utils.get_diffusion_time import get_diffusion_time
from mdt.random_mdt import random_mdt_operator
from mdt.mdt_contrastive import mdt_contrastive
from competitors.integrated_diffusion import integrated_diffusion
from competitors.alternating_diffusion import alternating_diffusion
from competitors.multiview_diffusion import multiview_diffusion
from utilities.evaluate import get_embedding
from visualization.plot_embedding import plot_embedding

DATASETS = ["deformed_plane", "helix_a", "helix_b"]
FIG_PREFIX = {"deformed_plane": "deformed_planes", "helix_a": "helix_a", "helix_b": "helix_b"}
N_RUNS = 20  # runs of the random MDTs, averaged in the table
N_FIG = 4  # random MDT embeddings shown in the figures
TABLE_DIR = "tables/manifold_learning"
FIG_DIR = "figures/embeddings/manifold"

METHOD_ORDER = [
    "random_mdt_nonconvex", "random_mdt", "mdt_contrastive",
    "integrated_diffusion", "alternating_diffusion", "multiview_diffusion",
]
METHOD_LABELS = {
    "random_mdt_nonconvex": "Random MDT (Nonconvex)",
    "random_mdt": "Random MDT (Convex)",
    "mdt_contrastive": "MDT Contrastive",
    "integrated_diffusion": "Integrated Diffusion",
    "alternating_diffusion": "Alternating Diffusion",
    "multiview_diffusion": "Multi-view Diffusion",
}


def continuity(X, X_embedded, k=10):
    n = X.shape[0]
    nn_X = np.argsort(pairwise_distances(X), axis=1)
    nn_emb = np.argsort(pairwise_distances(X_embedded), axis=1)
    rank_emb = np.argsort(nn_emb, axis=1) - 1  # rank matrix, self excluded
    cont_sum = 0.0
    for i in range(n):
        missing = set(nn_X[i, 1:k + 1]) - set(nn_emb[i, 1:k + 1])
        for j in missing:
            cont_sum += rank_emb[i, j] - k
    return 1 - (2 / (n * k * (2 * n - 3 * k - 1))) * cont_sum


def build_dataset_latent(dataset_name):
    """Views, labels, latent coordinates and number of neighbors of the quality indices."""
    if dataset_name == "helix_a":
        Xv, y = helix_a(num_samples=1500)
        latent = np.column_stack((np.cos(y), np.sin(y)))
    elif dataset_name == "helix_b":
        Xv, y = helix_b(num_samples=1500)
        latent = np.column_stack((np.cos(y), np.sin(y)))
    elif dataset_name == "deformed_plane":
        n_samples, random_state = 3000, 42
        Xv, y = deformed_plane(n_samples=n_samples, random_state=random_state)
        rng = np.random.RandomState(random_state)
        t = 1.5 * np.pi * (1 + 2 * rng.rand(n_samples))
        h = 21 * rng.rand(n_samples)
        latent = np.column_stack((t, h))
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return Xv, y, latent, int(np.log2(latent.shape[0]))


def _scores(latent, emb, k):
    return trustworthiness(latent, emb, n_neighbors=k), continuity(latent, emb, k=k)


# colormap of the figures of the paper (``two_tone`` of visualization/style.py before June 2026), so that the
# MDT embeddings match the figures of the other methods
PAPER_CMAP = LinearSegmentedColormap.from_list("", ["#2851CC", "#9A44C5", "#F96C39"])


def _plot(emb, y, name):
    plot_embedding(emb, y, type="manifold", name=name, save_dir=FIG_DIR, show=False, cmap=PAPER_CMAP)
    import matplotlib.pyplot as plt
    plt.close("all")


def run():
    os.makedirs(TABLE_DIR, exist_ok=True)
    rows = []
    for name in DATASETS:
        Xv, y, latent, k = build_dataset_latent(name)
        n = latent.shape[0]
        Xp = [get_kernel_matrix(x, normalize=True) for x in Xv]
        Xk_raw = [get_kernel_matrix(x, normalize=False) for x in Xv]
        t = int(get_diffusion_time(name))
        prefix = FIG_PREFIX[name]
        print(f"[{name}] n = {n}, t = {t}, k = {k}", flush=True)

        # Random MDTs, averaged over N_RUNS runs, the first N_FIG non-convex ones are plotted
        for method, convex in [("random_mdt", True), ("random_mdt_nonconvex", False)]:
            for r in range(N_RUNS):
                np.random.seed(1000 * r + (1 if convex else 2))
                emb = get_embedding(random_mdt_operator(Xp, t=t, convex=convex), 2, "mdt_svd")[:n]
                rows.append((name, method, r, *_scores(latent, emb, k)))
                if not convex and r < N_FIG:
                    _plot(emb, y, f"{prefix}_RMDT{r}")
            print(f"[{name}] {method} done", flush=True)

        rows += _cst_rows(name, Xp, y, latent, k, t)

        rows += _competitor_rows(name, Xp, Xk_raw, y, latent, k)
        pd.DataFrame(rows, columns=["dataset", "method", "run", "trust", "cont"]).to_csv(
            os.path.join(TABLE_DIR, "scores.csv"), index=False
        )
    table()


def _cst_rows(name, Xp, y, latent, k, t):
    """MDT optimized for the contrastive criterion (Eq. 22): scores and figures (Deformed-Plane also at t = 1)."""
    import torch
    n, prefix = latent.shape[0], FIG_PREFIX[name]
    torch.manual_seed(0)
    np.random.seed(0)
    emb = get_embedding(mdt_contrastive(Xp, t=t), 2, "mdt_svd")[:n]
    _plot(emb, y, f"{prefix}_MDTCST_svd" + (f"_{t}" if name == "deformed_plane" else ""))
    if name == "deformed_plane":  # the paper also shows t = 1
        torch.manual_seed(0)
        np.random.seed(0)
        _plot(get_embedding(mdt_contrastive(Xp, t=1), 2, "mdt_svd")[:n], y, f"{prefix}_MDTCST_svd_1")
    print(f"[{name}] mdt_contrastive done", flush=True)
    return [(name, "mdt_contrastive", 0, *_scores(latent, emb, k))]


def run_cst():
    """Recompute the scores and figures of the MDT optimized for CST only, and replace its rows in scores.csv."""
    path = os.path.join(TABLE_DIR, "scores.csv")
    df = pd.read_csv(path)
    df = df[df["method"] != "mdt_contrastive"]
    rows = []
    for name in DATASETS:
        Xv, y, latent, k = build_dataset_latent(name)
        Xp = [get_kernel_matrix(x, normalize=True) for x in Xv]
        rows += _cst_rows(name, Xp, y, latent, k, int(get_diffusion_time(name)))
    new = pd.DataFrame(rows, columns=["dataset", "method", "run", "trust", "cont"])
    pd.concat([df, new], ignore_index=True).to_csv(path, index=False)
    table()


# competitors: operator, embedding method of ``get_embedding`` and figure suffix. MVD is embedded with the exact
# eigenvectors of its (reversible) operator, and the first view of its embedding is shown (rows 1 to N)
COMPETITORS = [
    ("integrated_diffusion", lambda Xp, Xk: integrated_diffusion(Xp), "svd", "ID"),
    ("alternating_diffusion", lambda Xp, Xk: alternating_diffusion(Xp), "svd", "AD"),
    ("multiview_diffusion", lambda Xp, Xk: multiview_diffusion(Xk), "eigen", "MVDM_eigen"),
]


def _competitor_rows(name, Xp, Xk_raw, y, latent, k):
    rows, n = [], latent.shape[0]
    for method, build, decomp, suffix in COMPETITORS:
        emb = get_embedding(build(Xp, Xk_raw), 2, decomp)[:n]
        rows.append((name, method, 0, *_scores(latent, emb, k)))
        _plot(emb, y, f"{FIG_PREFIX[name]}_{suffix}")
        print(f"[{name}] {method} done", flush=True)
    return rows


def run_competitors():
    """Recompute the scores and figures of the competitors only, and replace their rows in scores.csv."""
    path = os.path.join(TABLE_DIR, "scores.csv")
    df = pd.read_csv(path)
    df = df[~df["method"].isin([c[0] for c in COMPETITORS])]
    rows = []
    for name in DATASETS:
        Xv, y, latent, k = build_dataset_latent(name)
        Xp = [get_kernel_matrix(x, normalize=True) for x in Xv]
        Xk_raw = [get_kernel_matrix(x, normalize=False) for x in Xv]
        rows += _competitor_rows(name, Xp, Xk_raw, y, latent, k)
    new = pd.DataFrame(rows, columns=["dataset", "method", "run", "trust", "cont"])
    pd.concat([df, new], ignore_index=True).to_csv(path, index=False)
    table()


def table():
    """LaTeX table of the mean scores (in %), best in bold and second underlined, and PRR to MDT-Rand."""
    df = pd.read_csv(os.path.join(TABLE_DIR, "scores.csv"))
    mean = df.groupby(["method", "dataset"])[["trust", "cont"]].mean()

    def fmt(v, best=False, second=False):
        text = f"{100 * v:.2f}"
        return f"\\mybest{{{text}}}" if best else f"\\mysecond{{{text}}}" if second else text

    lines = []
    for method in METHOD_ORDER:
        cells = [METHOD_LABELS[method]]
        prr = {"trust": [], "cont": []}
        for name in DATASETS:
            for metric in ["trust", "cont"]:
                col = (100 * mean[metric].xs(name, level="dataset")).round(2) / 100
                levels = sorted(col.unique(), reverse=True)  # ties share the same rank, as in the paper
                cells.append(fmt(col[method], col[method] == levels[0], len(levels) > 1 and col[method] == levels[1]))
                prr[metric].append(col[method] / col["random_mdt_nonconvex"])
        cells += [f"{np.mean(prr['trust']):.2f}", f"{np.mean(prr['cont']):.2f}"]
        lines.append(" & ".join(cells) + r" \\")
    body = "\n".join(lines)
    os.makedirs("tables/tex", exist_ok=True)
    path = "tables/tex/trust_cont_three_datasets.tex"
    with open(path, "w") as f:
        f.write("% columns: " + ", ".join(f"{d} trust, {d} cont" for d in DATASETS) + ", PRR trust, PRR cont\n")
        f.write(body + "\n")
    print(body)
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "competitors", "cst", "table"])
    args = parser.parse_args()
    {"run": run, "competitors": run_competitors, "cst": run_cst, "table": table}[args.command]()
