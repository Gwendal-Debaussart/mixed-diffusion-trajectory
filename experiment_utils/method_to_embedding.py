import numpy as np
from utilities.evaluate import get_embedding

def method_to_embedding(operator, X_views, method, dim_embedd=10):
    """
    Convert the operator to an embedding depending on the method type.

    Multi-view Diffusion builds an operator on the V*N points of all the views: as in ``run_one_repeat``, the
    embedding of the first view (its first N rows) is kept, so that it matches the N labels.
    """
    decomp = method.get("decomp_method", "svd")
    embedding = get_embedding(operator, dim_embedd, decomp)

    n_samples = X_views[0].shape[0]
    if isinstance(embedding, np.ndarray) and embedding.shape[0] > n_samples:
        embedding = embedding[:n_samples]
    return embedding
