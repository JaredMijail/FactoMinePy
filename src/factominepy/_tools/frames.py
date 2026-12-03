"""Polars-oriented input, selector and result-table helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl


def is_null(value: Any) -> bool:
    """Return True for None, NaN and Polars-style missing values."""
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(math.isnan(float(value)))
    return False


def level_label(value: Any) -> str:
    """Format a category the way R's ``as.character`` usually does."""
    if isinstance(value, (np.floating, float)) and math.isfinite(float(value)):
        value = float(value)
        if value.is_integer():
            return str(int(value))
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    return str(value)


def as_polars(data: Any) -> pl.DataFrame:
    """Convert the supported input flavours to a Polars DataFrame."""
    if isinstance(data, pl.DataFrame):
        return data.clone()
    if isinstance(data, pl.LazyFrame):
        return data.collect()
    if isinstance(data, Mapping):
        return pl.DataFrame(data)

    # pandas is optional: use it when the user explicitly passes a DataFrame.
    module = type(data).__module__.split(".", 1)[0]
    if module == "pandas" and hasattr(data, "columns"):
        return pl.from_pandas(data)

    return pl.DataFrame(data)


def resolve_columns(
    selector: Any,
    names: Sequence[str],
    argument: str,
) -> list[int]:
    """Resolve column names, 0-based positions or a boolean mask."""
    if selector is None:
        return []

    if isinstance(selector, (str, int, np.integer)):
        selector = [selector]
    else:
        try:
            sequence = list(selector)
        except TypeError as exc:  # pragma: no cover - defensive
            raise TypeError(
                f"{argument} must be a column name, an integer position, "
                "a sequence of names/positions or a boolean mask"
            ) from exc

        if len(sequence) == len(names) and all(
            isinstance(value, (bool, np.bool_)) for value in sequence
        ):
            return [i for i, value in enumerate(sequence) if bool(value)]

        selector = sequence

    positions: list[int] = []
    for value in selector:
        if isinstance(value, str):
            if value not in names:
                raise KeyError(f"Unknown column for {argument}: {value!r}")
            position = names.index(value)
        elif isinstance(value, (bool, np.bool_)):
            raise TypeError(
                f"Boolean masks for {argument} must have one value per column"
            )
        elif isinstance(value, (int, np.integer)):
            position = int(value)
            if position < 0:
                position += len(names)
            if not 0 <= position < len(names):
                raise IndexError(
                    f"Column position {value!r} is out of range for {argument}"
                )
        else:
            raise TypeError(
                f"Unsupported selector {value!r} for {argument}; "
                "use column names or 0-based integer positions"
            )

        if position not in positions:
            positions.append(position)

    return positions


def resolve_rows(
    selector: Any,
    labels: Sequence[str],
    argument: str,
) -> list[int]:
    """Resolve row names, 0-based positions or a boolean mask."""
    if selector is None:
        return []

    if isinstance(selector, (str, int, np.integer)):
        selector = [selector]
    else:
        try:
            sequence = list(selector)
        except TypeError as exc:  # pragma: no cover - defensive
            raise TypeError(
                f"{argument} must be a row name, an integer position, "
                "a sequence of names/positions or a boolean mask"
            ) from exc

        if len(sequence) == len(labels) and all(
            isinstance(value, (bool, np.bool_)) for value in sequence
        ):
            return [i for i, value in enumerate(sequence) if bool(value)]

        selector = sequence

    positions: list[int] = []
    for value in selector:
        if isinstance(value, str):
            try:
                position = labels.index(value)
            except ValueError as exc:
                raise KeyError(f"Unknown row for {argument}: {value!r}") from exc
        elif isinstance(value, (bool, np.bool_)):
            raise TypeError(
                f"Boolean masks for {argument} must have one value per row"
            )
        elif isinstance(value, (int, np.integer)):
            position = int(value)
            if position < 0:
                position += len(labels)
            if not 0 <= position < len(labels):
                raise IndexError(
                    f"Row position {value!r} is out of range for {argument}"
                )
        else:
            raise TypeError(
                f"Unsupported selector {value!r} for {argument}; "
                "use row names or 0-based integer positions"
            )

        if position not in positions:
            positions.append(position)

    return positions


def set_index(frame: pl.DataFrame, labels: Sequence[Any]) -> pl.DataFrame:
    """Attach row labels to a Polars frame without changing its columns."""
    frame.index = [str(label) for label in labels]  # type: ignore[attr-defined]
    return frame


def make_frame(
    values: Any,
    columns: Sequence[str],
    labels: Sequence[Any],
) -> pl.DataFrame:
    """Build a labelled Polars frame from a numeric matrix or vector."""
    # ``pl.from_numpy`` requires C-contiguous data; singular-vector slices are
    # often Fortran-contiguous views (for example ``vh.T``).  Without this
    # copy Polars silently interprets the strides in the wrong order.
    array = np.ascontiguousarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.size == 0:
        frame = pl.DataFrame(
            {column: pl.Series([], dtype=pl.Float64) for column in columns}
        )
    else:
        frame = pl.from_numpy(array, schema=list(columns))
    return set_index(frame, labels)


def make_series(values: Any, name: str, labels: Sequence[Any]) -> pl.Series:
    """Build a labelled Polars series."""
    series = pl.Series(name, np.ascontiguousarray(values, dtype=float))
    series.index = [str(label) for label in labels]  # type: ignore[attr-defined]
    return series


def slice_rows(frame: pl.DataFrame, positions: Sequence[int]) -> pl.DataFrame:
    """Select rows by position, preserving the requested order."""
    if not positions:
        return frame.clear()
    return frame[list(positions)]
