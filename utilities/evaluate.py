from sklearn.decomposition import TruncatedSVD
import numpy as np
from sklearn.cluster import KMeans
from .internal_criterions import (
    supervised_metric_list,
    unsupervised_metric_list,
    metric_functions,
)
from scipy.sparse.linalg import svds, eigsh, ArpackNoConvergence, LinearOperator
from sklearn.utils.extmath import randomized_svd


def arpack_start_vector(n, seed=0):
    """Fixed start vector for ARPACK (svds, eigsh, eigs), whose default is a random vector, so that the
    decompositions, and the embeddings of degenerate spectra in particular, are reproducible."""
    return np.random.default_rng(seed).standard_normal(n)

def reversible_diffusion_map(P, n_components, pi=None):
    """
    Diffusion map of a reversible row-stochastic operator P = D^{-1} B, with B symmetric (single-view diffusion
    maps, Multi-view Diffusion). P is not symmetric, so that ``eigsh`` cannot be applied to it directly. Its
    eigenvectors are those of the symmetric matrix S = Pi^{1/2} P Pi^{-1/2}, with pi proportional to the row
    sums of B, scaled by Pi^{-1/2} (Coifman and Lafon, 2006). The eigenvalues are sorted in decreasing order
    (largest algebraic), the first one (1, constant eigenvector) is dropped and the next ``n_components``
    eigenvectors, multiplied by their eigenvalues, are returned.

    ``pi`` is read from ``P.inv_sums`` for a ``MultiviewDiffusionOperator``, and otherwise computed from the
    detailed balance pi_i P_ij = pi_j P_ji along a spanning tree of the graph of P.
    """
    n = P.shape[0]
    if pi is None:
        if hasattr(P, "inv_sums"):
            pi = 1.0 / P.inv_sums
        else:
            pi = _reversible_stationary_distribution(P.toarray() if isinstance(P, LinearOperator) else P)
    pi = np.asarray(pi, dtype=float)
    pi = pi / pi.sum()
    s = np.sqrt(pi)[:, None]
    op = P if isinstance(P, LinearOperator) else None

    def apply(X):
        X = np.asarray(X) / s
        return s * (op.matmat(X) if op is not None else P @ X)

    S = LinearOperator(shape=(n, n), dtype=np.float64, matvec=lambda x: apply(x.reshape(-1, 1)).ravel(),
                       matmat=apply)
    k = min(n_components + 1, n - 1)
    try:
        eigvals, eigvecs = eigsh(S, k=k, which="LA", v0=arpack_start_vector(n))
    except ArpackNoConvergence:
        if n > 20000:  # no dense fallback for large operators (n x n matrix), retry with more Lanczos vectors
            eigvals, eigvecs = eigsh(S, k=k, which="LA", v0=arpack_start_vector(n), ncv=min(n - 1, 4 * k + 40),
                                     maxiter=50 * n)
        else:
            eigvals, eigvecs = None, None
    except (RuntimeError, ValueError):
        eigvals, eigvecs = None, None
    if eigvals is None:
        if n > 20000:
            raise RuntimeError(f"eigsh failed on an operator of size {n}, too large for a dense fallback")
        S_dense = apply(np.eye(n))
        eigvals, eigvecs = np.linalg.eigh(0.5 * (S_dense + S_dense.T))
    idx = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
    embedding = eigvecs[:, 1 : n_components + 1] * eigvals[1 : n_components + 1] / s
    if embedding.shape[1] == 0:
        return np.zeros((n, 1), dtype=float)
    return embedding


def _entries(M, rows, cols):
    """Entries M[rows[k], cols[k]] of a sparse matrix, as a flat array."""
    import scipy.sparse as sp

    x = M[rows, cols]
    return np.asarray(x.toarray() if sp.issparse(x) else x, dtype=float).ravel()


def _reversible_stationary_distribution(P):
    """Stationary distribution of a reversible operator P, from pi_j = pi_i P_ij / P_ji along a breadth-first
    spanning tree of each connected component (each component gets the same total mass)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import breadth_first_order, connected_components

    P = sp.csr_matrix(P)
    n_comp, comp = connected_components(P, directed=False)
    log_pi = np.zeros(P.shape[0])
    PT = P.T.tocsr()
    for c in range(n_comp):
        root = np.flatnonzero(comp == c)[0]
        order, pred = breadth_first_order(P, root, directed=False)
        child = order[1:]
        if len(child) == 0:  # isolated point
            continue
        parent = pred[child]
        step = np.log(_entries(P, parent, child)) - np.log(_entries(PT, parent, child))
        step = dict(zip(child.tolist(), step.tolist()))
        for j, i in zip(child.tolist(), parent.tolist()):  # BFS order, so that the parent is set before the child
            log_pi[j] = log_pi[i] + step[j]
        members = comp == c
        log_pi[members] -= log_pi[members].max()
        w = np.exp(log_pi[members])
        log_pi[members] = np.log(w / w.sum())
    pi = np.exp(log_pi)
    return pi / pi.sum()


def get_embedding(P: np.ndarray, n_components: int, method: str = "svd"):
    """
    Obtain the embedding of the given matrix using the specified method.

    Parameters:
    -----------
    P : np.ndarray or scipy.sparse.linalg.LinearOperator
        Matrix to embed (e.g., operator or affinity matrix). A lazy operator such as ``mdt.MDTProduct`` is
        used as is by "svd", and one that is applied to vectors such as ``MultiviewDiffusionOperator`` is
        used as is by "eigen" (both are converted to a dense array if the decomposition does not converge).
        The other methods convert it to a dense array.
    n_components : int
        Number of components for the embedding.
    method : str, optional
        Embedding method to use (default: "svd").
          - "svd": Use Singular Value Decomposition (SVD) to obtain the embedding.
          - "mdt_svd": Trajectory-dependent diffusion map of an MDT operator (Definition 4 of the paper),
            from the SVD of Pi^{1/2} W Pi^{-1/2} with pi the stationary distribution of W. Lazy operators
            such as ``mdt.MDTProduct`` are used as is.
          - "eigen": Diffusion map of a reversible operator (single-view diffusion maps, Multi-view Diffusion),
            from the eigendecomposition of its symmetric conjugate, see ``reversible_diffusion_map``.
          - "truncated_svd": Use Truncated SVD for dimensionality reduction.
          - "precomputed": Return the input matrix P as the embedding without modification. (Used for methods that produce embeddings for consistency in the evaluation pipeline.)

    Returns:
    --------
    np.ndarray
        Embedded representation of the input matrix.
    """
    if method not in ("svd", "mdt_svd", "eigen", "eigen_nonsym_legacy") and isinstance(P, LinearOperator):
        P = P.toarray()

    if method == "mdt_svd":
        from mdt.mdt_utils import trajectory_diffusion_map

        return trajectory_diffusion_map(P, n_components)

    if method == "svd":
        max_rank = min(P.shape)
        k = min(n_components + 1, max_rank)
        try:
            U, s, _ = svds(P, k=k, v0=arpack_start_vector(min(P.shape)))
            if U is None or s is None:
                raise RuntimeError("svds returned incomplete factors")
            U, s = U[:, ::-1], s[::-1]
        except (ArpackNoConvergence, RuntimeError):
            # Fallback to dense SVD when ARPACK does not converge.
            U, s, _ = np.linalg.svd(P.toarray() if isinstance(P, LinearOperator) else P, full_matrices=False)
        embedding = U[:, 1 : n_components + 1] * s[1 : n_components + 1]
        if embedding.shape[1] == 0:
            return np.zeros((P.shape[0], 1), dtype=float)
        return embedding

    elif method == "eigen":
        # P is a reversible row-stochastic operator (symmetric kernel normalized by its row sums), which is not
        # symmetric: eigsh cannot be applied to P itself (it then returns vectors that are not eigenvectors,
        # and that depend on its random start vector), but to its symmetric conjugate.
        return reversible_diffusion_map(P, n_components)

    elif method == "eigen_nonsym_legacy":
        # former "eigen" method (eigsh applied to the non-symmetric P), kept for reference only
        max_rank = min(P.shape)
        k = min(n_components + 1, max_rank)
        try:
            eigvals, eigvecs = eigsh(P, k=k, which='LM', v0=arpack_start_vector(P.shape[0]))
            if eigvals is None or eigvecs is None:
                raise RuntimeError("eigsh returned incomplete factors")
            idx = np.argsort(eigvals)[::-1]
            eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
        except (ArpackNoConvergence, RuntimeError):
            # Fallback to dense eigendecomposition when ARPACK does not converge.
            if hasattr(P, "toarray"):
                P = P.toarray()
            P_sym = 0.5 * (P + P.T)
            eigvals, eigvecs = np.linalg.eigh(P_sym)
            idx = np.argsort(eigvals)[::-1]
            eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
        embedding = np.real(eigvecs[:, 1 : n_components + 1] * eigvals[1 : n_components + 1])
        if embedding.shape[1] == 0:
            return np.zeros((P.shape[0], 1), dtype=float)
        return embedding

    elif method == "truncated_svd":
        U, s, _ = randomized_svd(P, n_components=n_components, random_state=0)
        return U * s
    elif method == "precomputed":
        return P
    else:
        raise ValueError(f"Decomposition method '{method}' not recognized.")



def get_clustering(P, num_clusters: int):
    """
    Obtain the clustering of the given matrix using the specified method.

    Parameters:
    -----------
    P : np.ndarray
        Matrix to cluster (e.g., operator or embedding).
    k : int
        Number of clusters.

    Returns:
    --------
    np.ndarray
        Cluster labels for each sample.
    """
    Y = KMeans(n_clusters=num_clusters).fit(P)
    return Y.labels_


def evaluate_operator(
    operator,
    X_views,
    true_labels,
    metric: str,
    n_clusters,
    method="svd",
    n_components=10,
):
    """
    Evaluates the given operator on the dataset using the specified metric function.

    Parameters:
    -----------
    operator : np.ndarray
        The operator matrix to evaluate.
    dataset : list of np.ndarray
        The multi-view dataset.
    true_labels : np.ndarray
        The ground truth labels for the data points.
    metric : str
        The metric function to use for evaluation.
    n_clusters : int
        The number of clusters to form.
    method : str, optional
        The embedding method to use if not embedded. Default is "svd".
    n_components : int, optional
        The number of components for the embedding if decomposition is needed. Default is 10.

    Returns:
    --------
    float
        The evaluation score from the metric function.

    Note:
    -----
    This function is *not* used in the main benchmark loop. It is provided for easy evaluation of operators during development and debugging.
    """

    embedding = get_embedding(operator, n_components=n_components, method=method)
    k = n_clusters

    # Ensure embedding has the same number of samples as true_labels and X_views (For MVDM)
    n_samples = len(X_views[0])
    if isinstance(embedding, np.ndarray) and embedding.shape[0] > n_samples:
        embedding = embedding[:n_samples, :]

    y_pred = get_clustering(embedding, k)
    return evaluate_labels(true_labels, X_views, y_pred, metric)


def evaluate_labels(true_labels, X_views, pred_labels, metric):
    """
    Evaluate the given labels using the specified metric.

    Parameters:
    -----------
    true_labels: np.ndarray
        The ground truth labels for the data points.
    X_views: list of np.ndarray
        The multi-view dataset, used for unsupervised metrics.
    pred_labels: np.ndarray
        The predicted labels to evaluate.
    metric: str or list of str
        The metric(s) to use for evaluation. Can be a single metric or a list of metrics. Supported metrics are defined in supervised_metric_list() and unsupervised_metric_list().

    Returns:
    --------
    dict or float
        If metric is a list, returns a dictionary with metric names as keys and their corresponding scores as values. If metric is a single string, returns the score for that metric.
    """
    if type(metric) == list:
        scores = {}
        for m in metric:
            if m in supervised_metric_list():
                scores[m] = metric_functions(m)(true_labels, pred_labels)
            elif m in unsupervised_metric_list():
                eval = [metric_functions(m)(x, pred_labels) for x in X_views]
                scores[m] = np.mean(eval)
        return scores
    # If metric is a single string, return the score directly.
    if metric in supervised_metric_list():
        return metric_functions(metric)(true_labels, pred_labels)
    elif metric in unsupervised_metric_list():
        eval = [metric_functions(metric)(x, pred_labels) for x in X_views]
        return np.mean(eval)
