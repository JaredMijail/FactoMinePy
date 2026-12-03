"""Principal Component Analysis (PCA).

This module is a Python port of ``FactoMineR::PCA`` built on top of Polars.
The numerical conventions deliberately follow the R implementation:

* weighted centring and (optionally) unit-variance scaling;
* the same weighted SVD used by ``FactoMineR:::svd.triplet``;
* supplementary individuals, supplementary quantitative variables and
  supplementary categorical variables;
* the same result layout (``eig``, ``var``, ``ind``, ``ind.sup``,
  ``quanti.sup``, ``quali.sup``, ``svd`` and ``call``).

Polars is used for all tabular preprocessing and for the returned tables.
NumPy is only used for the SVD and for the small matrix operations that
FactoMineR performs on singular vectors.  With ``gpu=True`` the SVD is
delegated to PyTorch (CUDA/MPS) or CuPy when one of them is installed.

Typical use::

    import polars as pl
    from factominepy.PCA import PCA

    df = pl.read_csv("decathlon.csv")
    res = PCA(df, quanti_sup=["Rugby", "High jump"], quali_sup=["Competition"])

    res.eig
    res.ind["coord"]
    res.var["contrib"]

The returned sheets are ``polars.DataFrame`` objects.  Row labels are kept
both in the ``index`` attribute of each frame and in the ``index`` attribute
of the corresponding group (for example ``res.ind.index``).
"""

# ruff: noqa: N999

from __future__ import annotations

import importlib
import importlib.util
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import polars as pl

__all__ = ["PCA"]


# ---------------------------------------------------------------------------
# Small generic helpers
# ---------------------------------------------------------------------------


def _is_null(value: Any) -> bool:
    """Return True for None, NaN and Polars-style missing values."""
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(math.isnan(float(value)))
    return False


def _level_label(value: Any) -> str:
    """Format a category the way R's ``as.character`` usually does."""
    if isinstance(value, (np.floating, float)) and math.isfinite(float(value)):
        value = float(value)
        if value.is_integer():
            return str(int(value))
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    return str(value)


def _as_polars(data: Any) -> pl.DataFrame:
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


def _resolve_columns(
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


def _resolve_rows(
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


def _to_float_array(values: Any, argument: str) -> np.ndarray:
    if isinstance(values, pl.Series):
        return values.cast(pl.Float64, strict=False).to_numpy().astype(float)
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{argument} must be a numeric sequence") from exc


def _coerce_weights(
    values: Any,
    n_target: int,
    n_total: int,
    removed: Sequence[int],
    argument: str,
) -> np.ndarray:
    if values is None:
        return np.ones(n_target, dtype=float)

    array = _to_float_array(values, argument)
    if array.ndim != 1:
        raise ValueError(f"{argument} must be one-dimensional")
    if array.size == n_target:
        return array
    if removed and array.size == n_total:
        return np.delete(array, list(removed))
    raise ValueError(
        f"{argument} must contain {n_target} values for the active rows"
        + (f" (or {n_total} values before removing supplementary rows)" if removed else "")
    )


def _set_index(frame: pl.DataFrame, labels: Sequence[Any]) -> pl.DataFrame:
    """Attach row labels to a Polars frame without changing its columns."""
    frame.index = [str(label) for label in labels]  # type: ignore[attr-defined]
    return frame


def _make_frame(
    values: Any,
    columns: Sequence[str],
    labels: Sequence[Any],
) -> pl.DataFrame:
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
    return _set_index(frame, labels)


def _make_series(values: Any, name: str, labels: Sequence[Any]) -> pl.Series:
    series = pl.Series(name, np.ascontiguousarray(values, dtype=float))
    series.index = [str(label) for label in labels]  # type: ignore[attr-defined]
    return series


def _slice_rows(frame: pl.DataFrame, positions: Sequence[int]) -> pl.DataFrame:
    if not positions:
        return frame.clear()
    return frame[list(positions)]


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


class _FactorMap:
    """A small FactoMineR-like group of result tables."""

    _ALIASES: ClassVar[dict[str, str]] = {
        "v.test": "v_test",
        "vtest": "v_test",
    }

    def __init__(
        self,
        *,
        coord: pl.DataFrame,
        index: Sequence[str],
        cor: pl.DataFrame | None = None,
        cos2: pl.DataFrame | None = None,
        contrib: pl.DataFrame | None = None,
        dist: pl.Series | None = None,
        v_test: pl.DataFrame | None = None,
        eta2: pl.DataFrame | None = None,
    ) -> None:
        self.coord = coord
        self.index = [str(label) for label in index]
        self.cor = cor
        self.cos2 = cos2
        self.contrib = contrib
        self.dist = dist
        self.v_test = v_test
        self.eta2 = eta2

    def __getitem__(self, key: str) -> Any:
        key = self._ALIASES.get(key, key)
        if key not in self.keys():
            raise KeyError(key)
        return getattr(self, key)

    def keys(self) -> list[str]:
        names = ["coord", "cor", "cos2", "contrib", "dist"]
        if self.v_test is not None:
            names.append("v_test")
        if self.eta2 is not None:
            names.append("eta2")
        return [name for name in names if getattr(self, name) is not None]

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name in self.keys():
            result["v.test" if name == "v_test" else name] = getattr(self, name)
        return result

    def __repr__(self) -> str:
        return f"<FactorMap: {', '.join(self.keys())}>"


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------


@dataclass
class _PreparedLevels:
    pairs: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    def output_levels(self, column: str) -> list[str]:
        return [output for _, output in self.pairs[column]]

    def lookup(self, column: str) -> dict[str, int]:
        return {raw: i for i, (raw, _) in enumerate(self.pairs[column])}


class PCA:
    """Principal Component Analysis, following ``FactoMineR::PCA``.

    Parameters
    ----------
    X:
        Data to analyse.  A ``polars.DataFrame`` is the native input; mappings,
        NumPy arrays and pandas DataFrames are also accepted.
    scale_unit:
        If True (default), active variables are scaled to unit variance with
        the weighted standard deviation used by FactoMineR.
    ncp:
        Number of dimensions kept.  It is silently reduced to
        ``min(ncp, n_active_rows - 1, n_active_columns)`` as in FactoMineR.
    ind_sup:
        Supplementary individuals.  Row names or 0-based row positions.
    quanti_sup:
        Supplementary quantitative variables.  Column names or 0-based
        positions.
    quali_sup:
        Supplementary categorical variables.  Column names or 0-based
        positions.
    row_w:
        Optional row weights, given for the active individuals.  For
        convenience a full-length vector is also accepted when ``ind_sup`` is
        used; the supplementary rows are then removed.
    col_w:
        Optional column weights, given for the active variables.
    graph:
        Kept for API compatibility with FactoMineR.  Plotting is intentionally
        left to a separate plotting layer.
    axes:
        Kept for API compatibility with FactoMineR.
    gpu:
        If True, run the SVD on the GPU.  PyTorch is tried first (CUDA/MPS),
        then CuPy.  When no GPU backend is available a clear error is raised.
    device:
        Optional device string for the GPU backend, for example ``"cuda:0"``
        or ``"mps"``.
    row_names:
        Optional row labels.  It can be a sequence, or the name of a column
        that should be used as the row index and removed from the analysis.
    verbose:
        If True, emit the same kind of missing-value warning as FactoMineR.

    Attributes
    ----------
    eig:
        Polars DataFrame with eigenvalues, percentages and cumulative
        percentages.
    var, ind, ind_sup, quanti_sup, quali_sup:
        ``_FactorMap`` groups whose elements are Polars DataFrames.
    svd:
        Dictionary with ``vs``, ``U``, ``V`` and ``sumvp``.
    call:
        Dictionary describing the analysis, mirroring ``res$call`` in R.
    """

    def __init__(
        self,
        X: Any,
        scale_unit: bool = True,
        ncp: int = 5,
        ind_sup: Any = None,
        quanti_sup: Any = None,
        quali_sup: Any = None,
        row_w: Any = None,
        col_w: Any = None,
        graph: bool = False,
        axes: tuple[int, int] = (1, 2),
        *,
        gpu: bool = False,
        device: str | None = None,
        row_names: Sequence[str] | str | None = None,
        verbose: bool = True,
    ) -> None:
        # ------------------------------------------------------------------
        # Input and row labels
        # ------------------------------------------------------------------
        frame = _as_polars(X)
        if frame.height == 0 or frame.width == 0:
            raise ValueError("X must contain at least one row and one column")
        if len(set(frame.columns)) != frame.width:
            raise ValueError("X must have unique column names")

        if row_names is None:
            row_labels = [str(i) for i in range(1, frame.height + 1)]
        elif isinstance(row_names, str):
            if row_names not in frame.columns:
                raise KeyError(f"Unknown row_names column: {row_names!r}")
            row_labels = [_level_label(value) for value in frame[row_names].to_list()]
            frame = frame.drop(row_names)
        else:
            if len(row_names) != frame.height:
                raise ValueError("row_names must have one value per row in X")
            row_labels = [_level_label(value) for value in row_names]

        n_total = frame.height
        all_columns = list(frame.columns)
        if not all_columns:
            raise ValueError("X must contain at least one data column")

        # ------------------------------------------------------------------
        # Variable roles
        # ------------------------------------------------------------------
        quali_sup_idx = _resolve_columns(quali_sup, all_columns, "quali_sup")
        quanti_sup_idx = _resolve_columns(quanti_sup, all_columns, "quanti_sup")

        overlap = set(quali_sup_idx) & set(quanti_sup_idx)
        if overlap:
            names = ", ".join(all_columns[i] for i in sorted(overlap))
            raise ValueError(
                f"Variables cannot be both quantitative and qualitative "
                f"supplementary: {names}"
            )

        supplementary_columns = set(quali_sup_idx) | set(quanti_sup_idx)
        active_idx = [
            i for i in range(len(all_columns)) if i not in supplementary_columns
        ]
        if not active_idx:
            raise ValueError("PCA needs at least one active variable")

        active_columns = [all_columns[i] for i in active_idx]
        quali_sup_columns = [all_columns[i] for i in quali_sup_idx]
        quanti_sup_columns = [all_columns[i] for i in quanti_sup_idx]

        non_quantitative_active = [
            column
            for column in active_columns
            if not frame.schema[column].is_numeric()
        ]
        if non_quantitative_active:
            raise ValueError(
                "The following active variables are not quantitative: "
                + ", ".join(non_quantitative_active)
                + ". Put them in quali_sup if they are supplementary."
            )

        non_numeric_quanti_sup = [
            column
            for column in quanti_sup_columns
            if not frame.schema[column].is_numeric()
        ]
        if non_numeric_quanti_sup:
            raise ValueError(
                "The following supplementary quantitative variables are not "
                "numeric: " + ", ".join(non_numeric_quanti_sup)
            )

        # ------------------------------------------------------------------
        # Mean imputation of numeric columns (as in FactoMineR)
        # ------------------------------------------------------------------
        numeric_columns = [
            column
            for column in all_columns
            if frame.schema[column].is_numeric()
        ]
        full = frame.with_columns(
            [pl.col(column).cast(pl.Float64) for column in numeric_columns]
        )

        imputed_columns: list[str] = []
        for column in numeric_columns:
            missing = full[column].is_null() | full[column].is_nan()
            if missing.any():
                valid = full[column].drop_nulls().drop_nans()
                if valid.len() == 0:
                    raise ValueError(
                        f"Variable {column!r} contains only missing values"
                    )
                mean = float(valid.mean())
                full = full.with_columns(
                    pl.col(column).fill_null(mean).fill_nan(mean)
                )
                imputed_columns.append(column)

        if imputed_columns and verbose:
            import warnings

            warnings.warn(
                "Missing values are imputed by the mean of the variable: "
                "you should use an imputation method (for instance missMDA's "
                "imputePCA) when missingness is substantial.",
                UserWarning,
                stacklevel=2,
            )

        # ------------------------------------------------------------------
        # Supplementary row/column selections
        # ------------------------------------------------------------------
        ind_sup_positions = _resolve_rows(ind_sup, row_labels, "ind_sup")
        ind_sup_set = set(ind_sup_positions)
        active_positions = [
            i for i in range(n_total) if i not in ind_sup_set
        ]
        if len(active_positions) < 2:
            raise ValueError("PCA needs at least two active individuals")

        active_labels = [row_labels[i] for i in active_positions]
        sup_ind_labels = [row_labels[i] for i in ind_sup_positions]

        n_active = len(active_positions)
        p_active = len(active_columns)

        # ------------------------------------------------------------------
        # Weights
        # ------------------------------------------------------------------
        row_weights_init = _coerce_weights(
            row_w, n_active, n_total, ind_sup_positions, "row_w"
        )
        if not np.all(np.isfinite(row_weights_init)):
            raise ValueError("row_w must contain only finite values")
        if np.any(row_weights_init < 0):
            raise ValueError("row_w must be non-negative")
        if row_weights_init.sum() <= 0:
            raise ValueError("row_w must have a positive sum")
        row_weights = row_weights_init / row_weights_init.sum()

        removed_columns = list(quali_sup_idx) + list(quanti_sup_idx)
        col_weights = _coerce_weights(
            col_w, p_active, len(all_columns), removed_columns, "col_w"
        )
        if not np.all(np.isfinite(col_weights)):
            raise ValueError("col_w must contain only finite values")
        if np.any(col_weights <= 0):
            raise ValueError("col_w must contain strictly positive values")

        # ------------------------------------------------------------------
        # ncp
        # ------------------------------------------------------------------
        ncp = min(int(ncp), n_active - 1, p_active)
        if ncp < 1:
            raise ValueError(
                "ncp must be at least 1 after removing supplementary "
                "individuals and variables"
            )

        # ------------------------------------------------------------------
        # Tables split around supplementary rows/columns
        # ------------------------------------------------------------------
        active_raw = full[active_positions].select(active_columns)
        sup_ind_raw = (
            full[ind_sup_positions].select(active_columns)
            if ind_sup_positions
            else None
        )
        quali_sup_raw = (
            full[active_positions].select(quali_sup_columns)
            if quali_sup_columns
            else None
        )
        quanti_sup_raw = (
            full[active_positions].select(quanti_sup_columns)
            if quanti_sup_columns
            else None
        )

        # ------------------------------------------------------------------
        # Weighted centring and scaling
        # ------------------------------------------------------------------
        weight_series = pl.Series("__row_weight__", row_weights)
        weight_sum = weight_series.sum()

        centre_values = active_raw.select(
            [
                (pl.col(column) * weight_series).sum() / weight_sum
                for column in active_columns
            ]
        ).row(0)
        centre = np.asarray(centre_values, dtype=float)

        centred = active_raw.with_columns(
            [
                (pl.col(column) - centre[i]).alias(column)
                for i, column in enumerate(active_columns)
            ]
        )

        if scale_unit:
            std_values = centred.select(
                [
                    (
                        ((pl.col(column) ** 2) * weight_series).sum()
                        / weight_sum
                    ).sqrt()
                    for column in active_columns
                ]
            ).row(0)
            ecart_type = np.asarray(std_values, dtype=float)
            ecart_type[ecart_type <= 1e-16] = 1.0
            scaled = centred.with_columns(
                [
                    (pl.col(column) / ecart_type[i]).alias(column)
                    for i, column in enumerate(active_columns)
                ]
            )
        else:
            ecart_type = np.ones(p_active, dtype=float)
            scaled = centred

        # ------------------------------------------------------------------
        # Weighted SVD (svd.triplet)
        # ------------------------------------------------------------------
        sqrt_row = pl.Series("__sqrt_row_weight__", np.sqrt(row_weights))
        sqrt_col = np.sqrt(col_weights)
        weighted = scaled.select(
            [
                (
                    pl.col(column)
                    * float(sqrt_col[i])
                    * sqrt_row
                ).alias(column)
                for i, column in enumerate(active_columns)
            ]
        )
        weighted_array = weighted.to_numpy()
        sumvp = float(np.sum(weighted_array * weighted_array))

        u_raw, singular_values, v_raw = self._svd(
            weighted_array, gpu=gpu, device=device
        )
        k = min(ncp, u_raw.shape[1], v_raw.shape[1])
        u_raw = u_raw[:, :k]
        v_raw = v_raw[:, :k]
        singular_values = singular_values[:k]

        # Deterministic signs, matching FactoMineR (only when ncp > 1).
        if k > 1:
            mult = np.sign(v_raw.sum(axis=0))
            mult[mult == 0] = 1.0
            u_raw = u_raw * mult
            v_raw = v_raw * mult

        u = u_raw / np.sqrt(row_weights)[:, None]
        v = v_raw / sqrt_col[:, None]

        # FactoMineR neutralises numerically zero singular values.
        tiny = np.flatnonzero(singular_values < 1e-15)
        if tiny.size:
            u[:, tiny] *= singular_values[tiny]
            v[:, tiny] *= singular_values[tiny]

        eigenvalues = singular_values**2
        if sumvp <= 0:
            raise ValueError(
                "Total inertia is zero; PCA is not defined for a constant table"
            )

        # ------------------------------------------------------------------
        # Eigenvalues
        # ------------------------------------------------------------------
        percentages = eigenvalues / sumvp * 100.0
        cumulative = np.cumsum(percentages)
        dim_names = [f"Dim.{i}" for i in range(1, ncp + 1)]

        self.eig = _make_frame(
            np.column_stack([eigenvalues, percentages, cumulative]),
            [
                "eigenvalue",
                "percentage of variance",
                "cumulative percentage of variance",
            ],
            [f"comp {i}" for i in range(1, ncp + 1)],
        )

        # ------------------------------------------------------------------
        # Active variables
        # ------------------------------------------------------------------
        coord_var = v * np.sqrt(eigenvalues)[None, :]
        dist2_var = np.sum(row_weights[:, None] * scaled.to_numpy() ** 2, axis=0)
        contrib_var = (coord_var**2 * col_weights[:, None]) / eigenvalues[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            cor_var = coord_var / np.sqrt(dist2_var)[:, None]
        cos2_var = cor_var**2

        self.var = _FactorMap(
            coord=_make_frame(coord_var, dim_names, active_columns),
            cor=_make_frame(cor_var, dim_names, active_columns),
            cos2=_make_frame(cos2_var, dim_names, active_columns),
            contrib=_make_frame(contrib_var * 100.0, dim_names, active_columns),
            index=active_columns,
        )

        # ------------------------------------------------------------------
        # Active individuals
        # ------------------------------------------------------------------
        coord_ind = u * np.sqrt(eigenvalues)[None, :]
        dist2_ind = scaled.to_numpy() ** 2 @ col_weights
        with np.errstate(divide="ignore", invalid="ignore"):
            cos2_ind = coord_ind**2 / dist2_ind[:, None]
            contrib_ind = (
                coord_ind**2 * row_weights[:, None] / eigenvalues[None, :]
            )

        self.ind = _FactorMap(
            coord=_make_frame(coord_ind, dim_names, active_labels),
            cos2=_make_frame(cos2_ind, dim_names, active_labels),
            contrib=_make_frame(contrib_ind * 100.0, dim_names, active_labels),
            dist=_make_series(np.sqrt(dist2_ind), "dist", active_labels),
            index=active_labels,
        )

        # ------------------------------------------------------------------
        # Supplementary individuals
        # ------------------------------------------------------------------
        self.ind_sup: _FactorMap | None = None
        if sup_ind_raw is not None:
            sup_scaled = (
                sup_ind_raw.to_numpy() - centre[None, :]
            ) / ecart_type[None, :]
            coord_sup = (sup_scaled * col_weights[None, :]) @ v
            dist2_sup = np.sum(sup_scaled**2 * col_weights[None, :], axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                cos2_sup = coord_sup**2 / dist2_sup[:, None]

            self.ind_sup = _FactorMap(
                coord=_make_frame(coord_sup, dim_names, sup_ind_labels),
                cos2=_make_frame(cos2_sup, dim_names, sup_ind_labels),
                dist=_make_series(np.sqrt(dist2_sup), "dist", sup_ind_labels),
                index=sup_ind_labels,
            )

        # ------------------------------------------------------------------
        # Supplementary quantitative variables
        # ------------------------------------------------------------------
        self.quanti_sup: _FactorMap | None = None
        if quanti_sup_raw is not None:
            quanti_values = quanti_sup_raw.to_numpy()
            centre_sup = (
                quanti_values * row_weights[:, None]
            ).sum(axis=0) / row_weights.sum()
            sup_quanti = quanti_values - centre_sup[None, :]

            if scale_unit:
                std_sup = np.sqrt(
                    np.sum(
                        row_weights[:, None] * sup_quanti**2,
                        axis=0,
                    )
                    / row_weights.sum()
                )
                std_sup[std_sup <= 1e-16] = 1.0
                sup_quanti = sup_quanti / std_sup[None, :]

            coord_quanti = (
                sup_quanti * row_weights[:, None]
            ).T @ u
            dist2_quanti = np.sum(
                sup_quanti**2 * row_weights[:, None], axis=0
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                cor_quanti = coord_quanti / np.sqrt(dist2_quanti)[:, None]

            self.quanti_sup = _FactorMap(
                coord=_make_frame(
                    coord_quanti, dim_names, quanti_sup_columns
                ),
                cor=_make_frame(cor_quanti, dim_names, quanti_sup_columns),
                cos2=_make_frame(cor_quanti**2, dim_names, quanti_sup_columns),
                index=quanti_sup_columns,
            )
            self.call_quanti_sup = quanti_sup_raw

        # ------------------------------------------------------------------
        # Supplementary categorical variables
        # ------------------------------------------------------------------
        self.quali_sup: _FactorMap | None = None
        if quali_sup_raw is not None:
            levels = self._prepare_levels(
                full, frame, quali_sup_raw, n_total, quali_sup_columns
            )
            (
                barycentre,
                barycentre_labels,
                nombres,
                modalites,
            ) = self._category_barycentres(
                quali_sup_raw,
                active_raw.to_numpy(),
                row_weights,
                row_weights_init,
                levels,
                n_total,
            )

            bary = (barycentre - centre[None, :]) / ecart_type[None, :]
            dist2_bary = np.sum(bary**2 * col_weights[None, :], axis=1)
            coord_bary = (bary * col_weights[None, :]) @ v
            with np.errstate(divide="ignore", invalid="ignore"):
                cos2_bary = coord_bary**2 / dist2_bary[:, None]
                v_test = coord_bary / np.sqrt(eigenvalues)[None, :]

            total_weight = float(row_weights_init.sum())
            nombres_array = np.asarray(nombres, dtype=float)
            if total_weight > 1:
                with np.errstate(divide="ignore", invalid="ignore"):
                    factor = np.sqrt(
                        nombres_array
                        / (
                            (total_weight - nombres_array)
                            / (total_weight - 1.0)
                        )
                    )
            else:
                factor = np.sqrt(nombres_array)
            v_test = v_test * factor[:, None]

            eta2 = self._eta2(quali_sup_raw, coord_ind, row_weights)

            self.quali_sup = _FactorMap(
                coord=_make_frame(
                    coord_bary, dim_names, barycentre_labels
                ),
                cos2=_make_frame(cos2_bary, dim_names, barycentre_labels),
                v_test=_make_frame(v_test, dim_names, barycentre_labels),
                dist=_make_series(
                    np.sqrt(dist2_bary), "dist", barycentre_labels
                ),
                eta2=_make_frame(
                    eta2, dim_names, quali_sup_columns
                ),
                index=barycentre_labels,
            )

            self.call_quali_sup = {
                "quali.sup": quali_sup_raw,
                "modalite": modalites,
                "nombre": nombres,
                "barycentre": _make_frame(
                    barycentre, active_columns, barycentre_labels
                ),
                "numero": list(quali_sup_idx),
            }

        # ------------------------------------------------------------------
        # SVD and call
        # ------------------------------------------------------------------
        self.svd = {
            "vs": _make_series(
                singular_values,
                "vs",
                [f"comp {i}" for i in range(1, k + 1)],
            ),
            "U": _make_frame(u, dim_names, active_labels),
            "V": _make_frame(v, dim_names, active_columns),
            "sumvp": sumvp,
        }

        self.call: dict[str, Any] = {
            "row.w": row_weights.copy(),
            "row.w.init": row_weights_init.copy(),
            "col.w": col_weights.copy(),
            "scale.unit": bool(scale_unit),
            "ncp": ncp,
            "centre": centre.copy(),
            "ecart.type": ecart_type.copy(),
            "X": full,
            "row.names": list(row_labels),
            "ind.sup": list(ind_sup_positions),
            "numero.ind.sup": list(ind_sup_positions),
            "quanti.sup": self.call_quanti_sup if quanti_sup_columns else None,
            "quali.sup": (
                self.call_quali_sup if quali_sup_columns else None
            ),
            "graph": bool(graph),
            "axes": tuple(axes),
        }

        self.gpu = bool(gpu)
        self.device = device
        self.ncp = ncp
        self.n = n_active
        self.p = p_active
        self.row_weights = row_weights
        self.col_weights = col_weights

    # ------------------------------------------------------------------
    # SVD backends
    # ------------------------------------------------------------------
    @staticmethod
    def _svd(
        matrix: np.ndarray,
        *,
        gpu: bool,
        device: str | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``U, s, V`` from the weighted data matrix."""
        if not gpu:
            u, s, vh = np.linalg.svd(matrix, full_matrices=False)
            return u, s, vh.T

        # Prefer PyTorch because it supports CUDA and Apple MPS.
        if importlib.util.find_spec("torch") is not None:
            torch = importlib.import_module("torch")
            if device is None:
                if torch.cuda.is_available():
                    device = "cuda"
                elif (
                    hasattr(torch.backends, "mps")
                    and torch.backends.mps.is_available()
                ):
                    device = "mps"
                else:
                    raise RuntimeError(
                        "gpu=True was requested but PyTorch cannot find a "
                        "CUDA or MPS device. Set gpu=False or pass a valid "
                        "device=..."
                    )
            if str(device).startswith("cpu"):
                raise RuntimeError(
                    "gpu=True was requested but device='cpu' would run on "
                    "the CPU; use gpu=False for the CPU backend"
                )

            tensor = torch.as_tensor(
                np.ascontiguousarray(matrix),
                dtype=torch.float64,
                device=device,
            )
            u, s, vh = torch.linalg.svd(tensor, full_matrices=False)
            return (
                u.detach().cpu().numpy(),
                s.detach().cpu().numpy(),
                vh.detach().cpu().numpy().T,
            )

        if importlib.util.find_spec("cupy") is not None:
            cupy = importlib.import_module("cupy")
            if device is not None and str(device).startswith("cpu"):
                raise RuntimeError(
                    "gpu=True was requested but device='cpu' would run on "
                    "the CPU; use gpu=False for the CPU backend"
                )
            array = cupy.asarray(matrix, dtype=cupy.float64)
            u, s, vh = cupy.linalg.svd(array, full_matrices=False)
            return cupy.asnumpy(u), cupy.asnumpy(s), cupy.asnumpy(vh).T

        raise ImportError(
            "gpu=True requires either PyTorch or CuPy. Install one of them, "
            "for example `pip install torch`, or call PCA(..., gpu=False)."
        )

    # ------------------------------------------------------------------
    # Categorical supplementary variables
    # ------------------------------------------------------------------
    @staticmethod
    def _prepare_levels(
        full: pl.DataFrame,
        original: pl.DataFrame,
        active_sup: pl.DataFrame,
        n_total: int,
        columns: Sequence[str],
    ) -> _PreparedLevels:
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
                _level_label(value)
                for value in full[column].to_list()
                if not _is_null(value)
            ]
            column_levels = sorted(set(values))
            observed[column] = column_levels
            all_levels.extend(column_levels)

        numeric_rows = {str(i) for i in range(1, n_total + 1)}
        prepared = _PreparedLevels()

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
                # A numeric variable used as a supplementary category.  R keeps
                # it numeric until ``as.factor`` is called on the active rows.
                numeric_values = sorted(
                    {
                        float(value)
                        for value in active_sup[column].to_list()
                        if not _is_null(value)
                    }
                )
                prepared.pairs[column] = [
                    (_level_label(value), _level_label(value))
                    for value in numeric_values
                ]

        return prepared

    @staticmethod
    def _category_barycentres(
        quali_sup_raw: pl.DataFrame,
        active_values: np.ndarray,
        row_weights: np.ndarray,
        row_weights_init: np.ndarray,
        levels: _PreparedLevels,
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
                None if _is_null(value) else _level_label(value)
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

    @staticmethod
    def _eta2(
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
                None if _is_null(value) else _level_label(value)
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
            group_index = np.array(
                [lookup[values[i]] for i in ok], dtype=int
            )
            indicator = np.zeros((ok.size, len(categories)), dtype=float)
            indicator[np.arange(ok.size), group_index] = 1.0

            w_normalised = w / w.sum()
            global_mean = w_normalised @ y
            centred = y - global_mean[None, :]
            total_ss = np.sum(w[:, None] * centred**2, axis=0)

            group_weights = indicator.T @ w
            with np.errstate(divide="ignore", invalid="ignore"):
                group_means = (
                    (indicator * w[:, None]).T @ y
                ) / group_weights[:, None]
            deviations = group_means[group_index] - global_mean[None, :]
            between_ss = np.sum(w[:, None] * deviations**2, axis=0)

            with np.errstate(divide="ignore", invalid="ignore"):
                result[j, :] = between_ss / total_ss

        return result

    # ------------------------------------------------------------------
    # FactoMineR-like access helpers
    # ------------------------------------------------------------------
    _ALIASES: ClassVar[dict[str, str]] = {
        "ind.sup": "ind_sup",
        "quanti.sup": "quanti_sup",
        "quali.sup": "quali_sup",
    }

    def keys(self) -> list[str]:
        keys = ["eig", "var", "ind"]
        if self.ind_sup is not None:
            keys.append("ind.sup")
        if self.quanti_sup is not None:
            keys.append("quanti.sup")
        if self.quali_sup is not None:
            keys.append("quali.sup")
        keys.extend(["svd", "call"])
        return keys

    def __getitem__(self, key: str) -> Any:
        attribute = self._ALIASES.get(key, key)
        value = getattr(self, attribute)
        if isinstance(value, _FactorMap):
            return value.as_dict()
        return value

    def __contains__(self, key: str) -> bool:
        return key in self.keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def items(self) -> Iterator[tuple[str, Any]]:
        for key in self.keys():
            yield key, self[key]

    def to_dict(self) -> dict[str, Any]:
        """Return the whole analysis as a nested dictionary."""
        return dict(self.items())

    def __repr__(self) -> str:
        dimensions = self.eig.height
        return (
            f"<PCA: {self.n} active individuals, {self.p} active variables, "
            f"{dimensions} dimensions>"
        )
