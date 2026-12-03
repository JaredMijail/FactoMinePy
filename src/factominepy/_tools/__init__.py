"""Internal utilities shared by the FactoMineR analyses.

Nothing in this package is part of the public API.  The code is grouped by
concern so that PCA, MCA, MFA, CA and the other analyses can reuse the same
input handling, weights, categorical helpers and result containers.
"""

from __future__ import annotations

from .categorical import (
    PreparedLevels,
    category_barycentres,
    eta2,
    prepare_levels,
)
from .frames import (
    as_polars,
    is_null,
    level_label,
    make_frame,
    make_series,
    resolve_columns,
    resolve_rows,
    set_index,
    slice_rows,
)
from .results import FactorMap
from .weights import coerce_weights, to_float_array

__all__ = [
    "FactorMap",
    "PreparedLevels",
    "as_polars",
    "category_barycentres",
    "coerce_weights",
    "eta2",
    "is_null",
    "level_label",
    "make_frame",
    "make_series",
    "prepare_levels",
    "resolve_columns",
    "resolve_rows",
    "set_index",
    "slice_rows",
    "to_float_array",
]
