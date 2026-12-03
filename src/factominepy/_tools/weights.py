"""Weight coercion helpers shared by all analyses."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl


def to_float_array(values: Any, argument: str) -> np.ndarray:
    """Convert a numeric sequence or Polars series to a float array."""
    if isinstance(values, pl.Series):
        return values.cast(pl.Float64, strict=False).to_numpy().astype(float)
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{argument} must be a numeric sequence") from exc


def coerce_weights(
    values: Any,
    n_target: int,
    n_total: int,
    removed: Sequence[int],
    argument: str,
) -> np.ndarray:
    """Validate and reshape row/column weights for an analysis.

    ``n_target`` is the number of active elements and ``n_total`` the number
    before removing supplementary elements.  A full-length vector is accepted
    for convenience and the supplementary positions are then dropped.
    """
    if values is None:
        return np.ones(n_target, dtype=float)

    array = to_float_array(values, argument)
    if array.ndim != 1:
        raise ValueError(f"{argument} must be one-dimensional")
    if array.size == n_target:
        return array
    if removed and array.size == n_total:
        return np.delete(array, list(removed))
    raise ValueError(
        f"{argument} must contain {n_target} values for the active rows"
        + (
            f" (or {n_total} values before removing supplementary rows)"
            if removed
            else ""
        )
    )
