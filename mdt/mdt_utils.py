import numpy as np
import scipy.sparse as sp
from functools import reduce
from operator import add
from scipy.sparse.linalg import LinearOperator


def as_operand(x, density=0.25):
    """
    CSR matrix if the view is sparse enough (so that products cost O(nnz)), dense array otherwise.
    Sparse inputs are converted to CSR.
    """
    if sp.issparse(x):
        return x.tocsr()
    x = np.asarray(x, dtype=float)
    return sp.csr_matrix(x) if np.count_nonzero(x) <= density * x.size else x


class MDTProduct(LinearOperator):
    """
    MDT operator W = S_{t-1} @ ... @ S_0 kept in factored form, with S_i the step operators of the
    trajectory (weighted sums of the views). The (n, n) matrix W is never formed.

    A product W @ X with a thin matrix X costs t (sparse) products instead of the t dense (n, n) products
    needed to build W, and the memory is that of the steps only. This is all that is needed by truncated
    decompositions such as ``scipy.sparse.linalg.svds``. Use ``toarray()`` to get the dense matrix.
    """

    def __init__(self, steps):
        n = steps[0].shape[0]
        super().__init__(dtype=np.float64, shape=(n, n))
        self.steps = steps

    @classmethod
    def from_trajectory(cls, trajectory, X):
        """
        Steps of the trajectory (array of shape (T, k) of weights) over the k views X. Views that are
        sparse enough are stored as CSR (``as_operand``), and may also be given as scipy sparse matrices.
        Pass views already converted with ``as_operand`` to avoid converting them at each call.
        """
        views = [as_operand(x) for x in X]
        steps = []
        for weights in np.asarray(trajectory, dtype=float):
            active = [(w, v) for w, v in zip(weights, views) if w != 0]
            if not active:
                steps.append(sp.csr_matrix(views[0].shape))
            elif len(active) == 1 and active[0][0] == 1:
                steps.append(active[0][1])
            else:
                step = reduce(add, [w * v for w, v in active])
                steps.append(step.tocsr() if sp.issparse(step) else np.asarray(step))
        return cls(steps)

    def _matmat(self, X):
        for S in self.steps:
            X = S @ X
        return np.asarray(X)

    def _rmatmat(self, X):
        for S in reversed(self.steps):
            X = S.T @ X
        return np.asarray(X)

    def _matvec(self, x):
        return self._matmat(np.asarray(x).reshape(-1, 1)).ravel()

    def _rmatvec(self, x):
        return self._rmatmat(np.asarray(x).reshape(-1, 1)).ravel()

    def toarray(self):
        """
        Dense (n, n) matrix W. Starts from the first step and applies the other ones, so that the products
        with sparse steps cost O(nnz * n) and only two dense (n, n) matrices are held at a time.
        """
        first = self.steps[0]
        W = first.toarray() if sp.issparse(first) else np.array(first, dtype=np.float64)
        for S in self.steps[1:]:
            W = np.asarray(S @ W)
        return W


def mdt_operator(trajectory, X, lazy=False):
    """
    Constructs the mixed-view diffusion trajectory operator from a given trajectory.

    Parameters:
    -----------
    trajectory: np.ndarray of shape (T, k)
        The trajectory of weights for each view at each time step.
    X: list of np.ndarray of shape (n, n)
        List of kernel matrices for each view.
    lazy: bool, optional
        If True, returns an ``MDTProduct`` (the product of the steps is not formed) instead of the dense
        matrix. Default is False.

    Returns:
    --------
    W: np.ndarray of shape (n, n), or MDTProduct if ``lazy``
        The resulting operator after applying the mixed diffusion process.
    """
    if lazy:
        return MDTProduct.from_trajectory(trajectory, X)

    # Pre-stack X into a 3D array: shape (num_matrices, n, n)
    X_stack = np.stack(X, axis=0)  # (k, n, n)

    # trajectory: (t, k) — weighted sum at each step: (k,) · (k, n, n) -> (n, n)
    # Compute all weighted sums at once: shape (t, n, n)
    weighted = np.einsum('tk,knm->tnm', trajectory, X_stack)

    W = weighted[0]
    for i in range(1, len(weighted)):
        W = weighted[i] @ W
    return W


def stationary_distribution(W, tol=1e-10, maxiter=None):
    """
    Stationary distribution pi of a row-stochastic operator W, i.e. pi^T W = pi^T with sum(pi) = 1.

    W may be a dense array, a sparse matrix or a ``LinearOperator`` such as ``MDTProduct``, which is only
    accessed through products with W^T (t sparse products each). The leading left eigenvector is computed
    with ARPACK, and with power iterations if ARPACK fails or the matrix is too small for it.
    """
    from scipy.sparse.linalg import aslinearoperator, eigs, ArpackNoConvergence

    op = aslinearoperator(W)
    n = op.shape[0]
    v0 = np.full(n, 1.0 / n)
    pi = None
    if n > 2:
        try:
            _, vecs = eigs(op.H, k=1, which="LM", v0=v0, tol=tol, maxiter=maxiter)
            pi = np.real(vecs[:, 0])
        except (ArpackNoConvergence, RuntimeError, ValueError):
            pi = None
    if pi is None:
        # power iterations on pi^T <- pi^T W
        pi = v0
        for _ in range(maxiter or 10000):
            new = op.rmatvec(pi)
            new = new / new.sum()
            if np.abs(new - pi).sum() < tol:
                pi = new
                break
            pi = new
    # pi has full support for an irreducible operator: fix the sign and clip the numerical noise around zero
    pi = pi * np.sign(pi.sum())
    pi = np.clip(pi, np.finfo(float).tiny, None)
    return pi / pi.sum()


def trajectory_diffusion_map(W, n_components, pi=None):
    """
    Trajectory-dependent diffusion map of an MDT operator W (Definition 4 of the paper).

    The SVD is that of the normalized operator A = Pi^{1/2} W Pi^{-1/2}, with Pi = diag(pi) and pi the
    stationary distribution of W, and the embedding is Psi = Pi^{-1/2} U Sigma. The first coordinate,
    which is constant (left singular vector pi^{1/2}, singular value 1), is dropped and the next
    ``n_components`` ones are returned.

    W may be a ``LinearOperator`` such as ``MDTProduct``: A is applied through products with W and W^T,
    and is never formed.
    """
    from scipy.sparse.linalg import aslinearoperator, svds, ArpackNoConvergence

    op = aslinearoperator(W)
    n = op.shape[0]
    if pi is None:
        pi = stationary_distribution(W)
    s = np.sqrt(pi)[:, None]

    A = LinearOperator(
        shape=(n, n),
        dtype=np.float64,
        matvec=lambda x: (s * op.matmat(np.asarray(x).reshape(-1, 1) / s)).ravel(),
        rmatvec=lambda x: (op.rmatmat(s * np.asarray(x).reshape(-1, 1)) / s).ravel(),
        matmat=lambda X: s * op.matmat(np.asarray(X) / s),
        rmatmat=lambda X: op.rmatmat(s * np.asarray(X)) / s,
    )

    k = min(n_components + 1, n - 1)
    try:
        v0 = np.random.default_rng(0).standard_normal(n)  # fixed ARPACK start vector, for reproducibility
        U, sig, _ = svds(A, k=k, v0=v0)
        if U is None or sig is None:
            raise RuntimeError("svds returned incomplete factors")
        order = np.argsort(sig)[::-1]
        U, sig = U[:, order], sig[order]
    except (ArpackNoConvergence, RuntimeError, ValueError):
        # dense SVD when ARPACK does not converge or the matrix is too small
        A_dense = A.matmat(np.eye(n))
        U, sig, _ = np.linalg.svd(A_dense, full_matrices=False)

    embedding = (U[:, 1 : n_components + 1] * sig[1 : n_components + 1]) / s
    if embedding.shape[1] == 0:
        return np.zeros((n, 1), dtype=float)
    return embedding
