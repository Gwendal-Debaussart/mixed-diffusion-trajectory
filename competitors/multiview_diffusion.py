import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator


class MultiviewDiffusionOperator(LinearOperator):
    """
    Operator of Multi-View Diffusion (Lindenbaum et al., 2020) kept in factored form.

    It is the row-normalization of the (V*N, V*N) block matrix whose block (i, j), for i < j, is X_i X_j and
    whose block (j, i) is its transpose. The blocks, which are products of two kernels, and the block matrix are
    never formed. Products with thin matrices need two products with a kernel for each block, which are cheap
    when the kernels are sparse. ``toarray()`` returns the dense matrix of ``multiview_diffusion``.
    """

    def __init__(self, X):
        self.X = [x.tocsr() if sp.issparse(x) else np.asarray(x, dtype=float) for x in X]
        n_views, m = len(X), X[0].shape[0]
        super().__init__(dtype=np.float64, shape=(n_views * m, n_views * m))
        self.m = m
        # row sums of the block matrix, with the blocks applied to the vector of ones
        ones = np.ones(m)
        right = [x @ ones for x in self.X]  # X_j 1
        left = [x.T @ ones for x in self.X]  # X_j^T 1
        sums = []
        for i in range(n_views):
            s = np.zeros(m)
            for j in range(n_views):
                if j > i:
                    s += self.X[i] @ right[j]
                elif j < i:
                    s += self.X[i].T @ left[j]
            sums.append(s)
        sums = np.concatenate(sums)
        sums[sums == 0] = 1  # avoid division by zero
        self.inv_sums = 1.0 / sums

    def _matmat(self, B):
        B = np.asarray(B)
        m, n_views = self.m, len(self.X)
        parts = [B[j * m:(j + 1) * m] for j in range(n_views)]
        out = []
        for i in range(n_views):
            acc = np.zeros((m, B.shape[1]))
            for j in range(n_views):
                if j > i:
                    acc += self.X[i] @ (self.X[j] @ parts[j])  # block (i, j) = X_i X_j
                elif j < i:
                    acc += self.X[i].T @ (self.X[j].T @ parts[j])  # block (i, j) = (X_j X_i)^T
            out.append(acc)
        return self.inv_sums[:, None] * np.vstack(out)

    def _matvec(self, x):
        return self._matmat(np.asarray(x).reshape(-1, 1)).ravel()

    def _rmatmat(self, B):
        # M = D^-1 B with B symmetric, so that M^T = B D^-1 = D M D^-1
        scaled = self.inv_sums[:, None] * np.asarray(B)
        return (1.0 / self.inv_sums)[:, None] * self._matmat(scaled)

    def _rmatvec(self, x):
        return self._rmatmat(np.asarray(x).reshape(-1, 1)).ravel()

    def toarray(self):
        """Dense (V*N, V*N) matrix, identical to the output of ``multiview_diffusion(X)``."""
        return self._matmat(np.eye(self.shape[1]))


def multiview_diffusion(X, lazy=False):
    """
    Implementation of the Multi-View Diffusion algorithm. (Lindenbaum et al., 2020)

    Parameters:
    ---------
    X: list of np.ndarray or scipy sparse matrices
        List of *unnormalized* kernel matrices representing different views of the data.
    lazy: bool, optional
        If True, a ``MultiviewDiffusionOperator`` is returned instead of the dense matrix. The (V*N, V*N) matrix
        and the products of kernels are never formed, which makes the method applicable to datasets with tens of
        thousands of points when the kernels are sparse. Default is False (dense matrix).
    Returns:
    -------
    K_mv: np.ndarray, or MultiviewDiffusionOperator if ``lazy``
        The combined kernel matrix after applying Multi-View Diffusion.
    """
    if lazy:
        return MultiviewDiffusionOperator(X)

    X = [x.toarray() if sp.issparse(x) else x for x in X]
    n = len(X)
    m = X[0].shape[0]
    multiview_operator = np.zeros((n*m, n*m))

    for i in range(n):
        for j in range(i + 1, n):
            block = X[i] @ X[j]
            multiview_operator[i*m:(i+1)*m, j*m:(j+1)*m] = block
            multiview_operator[j*m:(j+1)*m, i*m:(i+1)*m] = block.T

    row_sums = multiview_operator.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid division by zero
    multiview_operator /= row_sums
    return multiview_operator
