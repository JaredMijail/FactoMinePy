"""Internal GPU acceleration layer.

This package is deliberately private: it is not part of the public API.

The code is split in two levels:

* ``_common`` contains the backend plumbing (PyTorch/CuPy discovery, device
  selection and generic GPU helpers);
* one module per analysis (``pca``, and in the future ``mca``, ``ca``, ...)
  contains the operations that are specific to that analysis.

Keeping the analysis-specific code here avoids mixing GPU/device concerns with
the statistical implementation in the public modules.
"""

from __future__ import annotations

__all__: list[str] = []
