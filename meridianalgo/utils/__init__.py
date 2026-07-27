"""Utility helpers.

Return series conversion and annualization in :mod:`~meridianalgo.utils.returns`,
optional dependency handling in :mod:`~meridianalgo.utils.deps`, plus the
logging, validation, performance, and visualization submodules, which are
imported directly when you need them.
"""

from .deps import MissingDependencyError, has, require
from .returns import (
    align,
    annualize_return,
    annualize_volatility,
    drawdown_table,
    excess_returns,
    infer_periods_per_year,
    resample_returns,
    to_prices,
    to_returns,
)

__all__ = [
    "MissingDependencyError",
    "align",
    "annualize_return",
    "annualize_volatility",
    "drawdown_table",
    "excess_returns",
    "has",
    "infer_periods_per_year",
    "require",
    "resample_returns",
    "to_prices",
    "to_returns",
]
