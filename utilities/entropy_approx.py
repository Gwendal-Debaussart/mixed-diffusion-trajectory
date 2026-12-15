"""
Cheaper computation of the diffusion time selected at the elbow of the singular-entropy (SE)
curve of the expected MDT operator E[W^(t)] = Pbar^t, where Pbar is the mean of the view operators.

The exact curve (``experiment_utils.compute_entropy``) needs one full SVD of the N x N matrix
Pbar^t for every t. Here, the SE curve is computed exactly on a random subsample of the points
(the kernels, the mean operator and its powers are rebuilt on the subsample), and the singular
values are obtained from the eigenvalues of the Gram matrix A^T A, which is cheaper than an SVD.
"""

import numpy as np
import scipy.sparse as sp
from kneed import KneeLocator

from .entropy import entropy_from_values


def elbow(curve, grid=None):
    """
    Elbow of a decreasing convex SE curve, with the same rule as
    ``experiment_utils.get_diffusion_time`` (returns 1 when no elbow is found).

    ``grid`` gives the values of t at which ``curve`` is sampled (default 1, 2, ...).
    """
    grid = list(range(1, len(curve) + 1)) if grid is None else list(grid)
    knee = KneeLocator(grid, list(curve), curve="convex", direction="decreasing").knee
    return 1 if knee is None else int(knee)


def singular_values_gram(A):
    """
    Singular values of A from the eigenvalues of the Gram matrix A^T A. On the matrices
    considered here the resulting SE differs from the SVD one by less than 1e-4.
    """
    return np.sqrt(np.maximum(np.linalg.eigvalsh(A.T @ A), 0))


def subsample_mean_operator(X_views, n, rng=0):
    """
    Mean of the view operators rebuilt on a random subsample of n points (all the points if n = N).

    ``X_views`` are the raw views, as returned by ``load_preprocessed_dataset(..., return_views=True)``.
    The kernels are rebuilt with ``get_kernel_matrix``, so this does not apply to datasets whose
    views are already operators (e.g. isolet_lindenbaum). ``rng`` is a seed or a numpy Generator.
    """
    from benchmarks.utilities import get_kernel_matrix

    rng = np.random.default_rng(rng)
    idx = np.sort(rng.choice(len(X_views[0]), n, replace=False))
    return np.mean([get_kernel_matrix(x[idx], normalize=True) for x in X_views], axis=0)


def subsample_entropy_curve(X_views, n, t_max=50, rng=0):
    """
    SE of the expected MDT operator for t = 1, ..., t_max, computed on a random subsample of n points
    (see ``subsample_mean_operator``).
    """
    K = subsample_mean_operator(X_views, n, rng)
    Ks = sp.csr_matrix(K)
    A = np.array(K)  # Pbar^t, starting at t = 1
    curve = []
    for _ in range(t_max):
        curve.append(entropy_from_values(singular_values_gram(A)))
        A = np.asarray(A @ Ks)
    return np.array(curve)


def subsample_spectral_entropy_times(X_views, n, rng=0, time_range=range(1, 50)):
    """
    Diffusion time of each view in Integrated Diffusion, selected on a random subsample of n points.

    Integrated Diffusion takes, for each view, the elbow of the spectral entropy of P_v^t, which needs the full
    spectrum of the (N, N) operator. Here the kernels are rebuilt on a random subsample of n points (the same for
    all the views) and the elbows are those of the subsample, as done for the singular entropy of the expected
    MDT operator. ``X_views`` are the raw views, and ``rng`` is a seed or a numpy Generator.
    """
    from benchmarks.utilities import get_kernel_matrix
    from competitors.integrated_diffusion import spectral_entropy_elbow

    rng = np.random.default_rng(rng)
    idx = np.sort(rng.choice(len(X_views[0]), n, replace=False))
    return [
        spectral_entropy_elbow(get_kernel_matrix(x[idx], normalize=True), time_range, view=i)
        for i, x in enumerate(X_views)
    ]
