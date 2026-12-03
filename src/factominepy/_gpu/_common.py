"""GPU backend discovery and shared array helpers.

The heavy dependencies (PyTorch, CuPy) are imported lazily so that importing
FactoMinePy never requires a GPU stack.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any, Literal

import numpy as np

BackendName = Literal["torch", "cupy"]


def has_module(name: str) -> bool:
    """Return True when an optional module can be imported."""
    return importlib.util.find_spec(name) is not None


def available_backends() -> tuple[BackendName, ...]:
    """Return the GPU backends installed in the current environment."""
    backends: list[BackendName] = []
    if has_module("torch"):
        backends.append("torch")
    if has_module("cupy"):
        backends.append("cupy")
    return tuple(backends)


def selected_backend() -> BackendName:
    """Return the preferred available backend, raising a helpful error."""
    backends = available_backends()
    if not backends:
        raise ImportError(
            "gpu=True requires either PyTorch or CuPy. Install one of them, "
            "for example `pip install torch`, or call PCA(..., gpu=False)."
        )
    return backends[0]


def _load(name: str) -> Any:
    return importlib.import_module(name)


def _resolve_torch_device(torch: Any, device: str | None) -> str:
    if device is None:
        if torch.cuda.is_available():
            return "cuda"
        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return "mps"
        raise RuntimeError(
            "gpu=True was requested but PyTorch cannot find a CUDA or MPS "
            "device. Set gpu=False or pass a valid device=..."
        )
    if str(device).startswith("cpu"):
        raise RuntimeError(
            "gpu=True was requested but device='cpu' would run on the CPU; "
            "use gpu=False for the CPU backend"
        )
    return str(device)


def _gpu_svd_torch(
    matrix: np.ndarray,
    device: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    torch = _load("torch")
    target = _resolve_torch_device(torch, device)
    tensor = torch.as_tensor(
        np.ascontiguousarray(matrix),
        dtype=torch.float64,
        device=target,
    )
    u, s, vh = torch.linalg.svd(tensor, full_matrices=False)
    return (
        u.detach().cpu().numpy(),
        s.detach().cpu().numpy(),
        vh.detach().cpu().numpy().T,
    )


def _gpu_svd_cupy(
    matrix: np.ndarray,
    device: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if device is not None and str(device).startswith("cpu"):
        raise RuntimeError(
            "gpu=True was requested but device='cpu' would run on the CPU; "
            "use gpu=False for the CPU backend"
        )
    cupy = _load("cupy")
    array = cupy.asarray(matrix, dtype=cupy.float64)
    u, s, vh = cupy.linalg.svd(array, full_matrices=False)
    return cupy.asnumpy(u), cupy.asnumpy(s), cupy.asnumpy(vh).T


def gpu_svd(
    matrix: np.ndarray,
    *,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a thin SVD on the GPU and return ``U, s, V`` as NumPy arrays.

    PyTorch is preferred because it supports CUDA and Apple MPS; CuPy is used
    as a fallback.  The returned singular vectors use the same orientation as
    NumPy's ``vh.T`` and FactoMineR's ``svd.triplet``.
    """
    backend = selected_backend()
    if backend == "torch":
        return _gpu_svd_torch(matrix, device)
    return _gpu_svd_cupy(matrix, device)
