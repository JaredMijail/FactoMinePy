"""Categorical-variable helpers shared by the analyses."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .frames import is_null, level_label


@dataclass
class PreparedLevels:
    """Category labels for supplementary qualitative variables."""

    pairs: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    def output_levels(self, column: str) -> list[str]:
        return [output for _, output in self.pairs[column]]

    def lookup(self, column: str) -> dict[str, int]:
        return {raw: i for i, (raw, _) in enumerate(self.pairs[column])}


def prepare_levels(
    full: pl.DataFrame,
    original: pl.DataFrame,
    active_sup: pl.DataFrame,
    n_total: int,
    columns: Sequence[str],
) -> PreparedLevels:
    """Build category labels, reproducing FactoMineR's prefix rules."""
    non_numeric = [
        column
        for column in original.columns
        if not original.schema[column].is_numeric()
    ]
    observed: dict[str, list[str]] = {}
    all_levels: list[str] = []
    for column in non_numeric:
        values = [
            level_label(value)
            for value in full[column].to_list()
            if not is_null(value)
        ]
        column_levels = sorted(set(values))
        observed[column] = column_levels
        all_levels.extend(column_levels)

    numeric_rows = {str(i) for i in range(1, n_total + 1)}
    prepared = PreparedLevels()

    for column in columns:
        if column in observed:
            column_levels = observed[column]
            level_set = set(column_levels)
            duplicated = sum(
                1 for level in all_levels if level in level_set
            ) != len(column_levels)
            row_like = any(level in numeric_rows for level in column_levels)
            prefix = duplicated or row_like
            prepared.pairs[column] = [
                (
                    level,
                    f"{column}_{level}" if prefix else level,
                )
                for level in column_levels
            ]
        else:
            # A numeric variable used as a supplementary category.  R keeps it
            # numeric until ``as.factor`` is called on the active rows.
            numeric_values = sorted(
                {
                    float(value)
                    for value in active_sup[column].to_list()
                    if not is_null(value)
                }
            )
            prepared.pairs[column] = [
                (level_label(value), level_label(value))
                for value in numeric_values
            ]

    return prepared


def category_barycentres(
    quali_sup_raw: pl.DataFrame,
    active_values: np.ndarray,
    row_weights: np.ndarray,
    row_weights_init: np.ndarray,
    levels: PreparedLevels,
    n_total: int,
) -> tuple[np.ndarray, list[str], list[float], list[int]]:
    """Return category barycentres, labels, counts and number of levels."""
    barycentres: list[np.ndarray] = []
    labels: list[str] = []
    nombres: list[float] = []
    modalites: list[int] = []
    numeric_rows = {str(i) for i in range(1, n_total + 1)}

    for column in quali_sup_raw.columns:
        raw_values = quali_sup_raw[column].to_list()
        values = [
            None if is_null(value) else level_label(value)
            for value in raw_values
        ]
        column_levels = levels.output_levels(column)
        lookup = levels.lookup(column)

        ok = [
            i
            for i, value in enumerate(values)
            if value is not None and value in lookup
        ]
        if not ok:
            modalites.append(len(column_levels))
            continue

        indicator = np.zeros((len(ok), len(column_levels)), dtype=float)
        indexes = np.array([lookup[values[i]] for i in ok], dtype=int)
        indicator[np.arange(len(ok)), indexes] = 1.0
        weights = row_weights[np.asarray(ok, dtype=int)]
        weighted_indicator = indicator * weights[:, None]
        group_weights = weighted_indicator.sum(axis=0)

        with np.errstate(divide="ignore", invalid="ignore"):
            bary = (
                weighted_indicator.T @ active_values[np.asarray(ok, dtype=int)]
            ) / group_weights[:, None]

        barycentres.append(bary)
        modalites.append(len(column_levels))
        nombre = indicator.T @ row_weights_init[np.asarray(ok, dtype=int)]
        nombres.extend(float(value) for value in nombre)

        first = column_levels[0] if column_levels else ""
        use_dot_prefix = first in numeric_rows or first in {"y", "Y", "n", "N"}
        if use_dot_prefix:
            labels.extend(f"{column}.{level}" for level in column_levels)
        else:
            labels.extend(column_levels)

    if barycentres:
        barycentre = np.vstack(barycentres)
    else:
        barycentre = np.empty((0, active_values.shape[1]), dtype=float)

    return barycentre, labels, nombres, modalites


def eta2(
    group_frame: pl.DataFrame,
    coordinates: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Squared correlation ratio between categories and dimensions."""
    result = np.empty(
        (len(group_frame.columns), coordinates.shape[1]), dtype=float
    )

    for j, column in enumerate(group_frame.columns):
        raw_values = group_frame[column].to_list()
        values = [
            None if is_null(value) else level_label(value)
            for value in raw_values
        ]
        ok = np.array(
            [i for i, value in enumerate(values) if value is not None],
            dtype=int,
        )
        if ok.size == 0:
            result[j, :] = np.nan
            continue

        y = coordinates[ok]
        w = weights[ok]
        if w.sum() <= 0:
            result[j, :] = np.nan
            continue

        categories = sorted({values[i] for i in ok})
        lookup = {category: i for i, category in enumerate(categories)}
        group_index = np.array([lookup[values[i]] for i in ok], dtype=int)
        indicator = np.zeros((ok.size, len(categories)), dtype=float)
        indicator[np.arange(ok.size), group_index] = 1.0

        w_normalised = w / w.sum()
        global_mean = w_normalised @ y
        centred = y - global_mean[None, :]
        total_ss = np.sum(w[:, None] * centred**2, axis=0)

        group_weights = indicator.T @ w
        with np.errstate(divide="ignore", invalid="ignore"):
            group_means = ((indicator * w[:, None]).T @ y) / group_weights[:, None]
        deviations = group_means[group_index] - global_mean[None, :]
        between_ss = np.sum(w[:, None] * deviations**2, axis=0)

        with np.errstate(divide="ignore", invalid="ignore"):
            result[j, :] = between_ss / total_ss

    return result
