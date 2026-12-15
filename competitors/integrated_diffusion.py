from kneed import KneeLocator
import numpy as np
import scipy.sparse as sp
from functools import reduce
from utilities.entropy import entropy_from_values


def spectral_entropy_elbow(P, time_range=range(1, 50), view=None):
    """
    Diffusion time of one view in Integrated Diffusion: elbow of the spectral entropy of P^t.

    Parameters:
    ---------
    P: np.ndarray or scipy sparse matrix
        Transition matrix of the view. Its full spectrum is computed, which costs O(N^3).
    time_range: iterable of int
        Values of t at which the entropy is evaluated.
    view: int, optional
        Index of the view, only used in the message printed when no elbow is found.

    Returns:
    -------
    int
        The elbow of the entropy curve, or 1 when there is none.
    """
    P = P.toarray() if sp.issparse(P) else np.asarray(P)
    eigvals = np.linalg.eigvals(P)
    spectral_entropies = [entropy_from_values(np.power(eigvals, t)) for t in time_range]
    knee_locator = KneeLocator(
        time_range, spectral_entropies, curve="convex", direction="decreasing"
    )
    optimal_time = knee_locator.elbow
    if optimal_time is None:
        print(f"No elbow found for view {view}, setting time to 1")
        optimal_time = 1
    return optimal_time


def integrated_diffusion(X, lazy=False, times=None):
    """
    Implementation of the Integrated Diffusion algorithm. (Kuchroo et al., 2022)

    Each view is first diffused for its own time t_v, selected at the elbow of the spectral entropy of its
    operator, and the powered operators are then multiplied, K_id = P_1^{t_1} P_2^{t_2} ... P_V^{t_V}.

    Parameters:
    ---------
    X: list of np.ndarray or scipy sparse matrices
        List of kernel matrices representing different views of the data.
    lazy: bool, optional
        If True, the product is not formed and an ``mdt.mdt_utils.MDTProduct`` is returned. Its t_1 + ... + t_V
        steps are applied to thin matrices only, as needed by ``utilities.evaluate.get_embedding``, and the views
        are kept sparse when they are sparse enough, so that the operator applies to datasets with tens of
        thousands of points. Default is False (dense matrix).
    times: list of int, optional
        Diffusion time of each view. By default they are selected with ``spectral_entropy_elbow``, which needs
        the full spectrum of each view operator and is cubic in N. For large N, the times can be selected on a
        subsample of the points with ``utilities.entropy_approx.subsample_spectral_entropy_times``.

    Returns:
    -------
    K_id: np.ndarray, or MDTProduct if ``lazy``
        The combined kernel matrix after applying Integrated Diffusion.
    """
    if times is None:
        times = [spectral_entropy_elbow(x, view=i) for i, x in enumerate(X)]
    if lazy:
        from mdt.mdt_utils import MDTProduct, as_operand

        views = [as_operand(x) for x in X]
        # steps are applied in order, and P_1^{t_1} ... P_V^{t_V} applies the last view first
        steps = [v for v, t in zip(reversed(views), reversed(times)) for _ in range(t)]
        return MDTProduct(steps)
    X = [x.toarray() if sp.issparse(x) else x for x in X]
    X_powered = [np.linalg.matrix_power(X[i], times[i]) for i in range(len(X))]
    return reduce(lambda a, b: a @ b, X_powered)
