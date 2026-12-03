"""PCA-specific linear algebra backends.

Only the operations that need to know about the PCA data layout belong here.
The rest of the PCA implementation remains in :mod:`factominepy.PCA`.
"""

from __future__ import annotations

import numpy as np

from ._common import gpu_svd


def svd(
    matrix: np.ndarray,
    *,
    gpu: bool,
    device: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``U, s, V`` for the weighted PCA matrix.

    This mirrors the orientation used by ``FactoMineR:::svd.triplet``: ``V``
    is returned as a ``p x k`` matrix (not as ``Vh``).
    """
    if gpu:
        return gpu_svd(matrix, device=device)

    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    return u, s, vh.T
