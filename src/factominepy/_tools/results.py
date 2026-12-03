"""Result containers shared by the different analyses."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import polars as pl


class FactorMap:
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
