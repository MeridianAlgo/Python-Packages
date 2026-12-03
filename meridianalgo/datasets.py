"""Synthetic sample data.

Deterministic price, return, and OHLCV data for examples, tests, and quick
experiments. Nothing here touches the network, so every snippet in the docs
can run on a fresh install without an API key or an internet connection.

The data is simulated, not historical. Asset names are generic placeholders
(``ASSET_1``, ``ASSET_2``, ...) on purpose, so nobody mistakes the output for
real market data.

Example:
    >>> import meridianalgo as ma
    >>> prices = ma.sample_prices(n_assets=4, n_days=504, seed=7)
    >>> returns = ma.to_returns(prices)
    >>> bars = ma.sample_ohlcv(n_days=252)
"""

from typing import Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["sample_prices", "sample_returns", "sample_ohlcv"]


def _business_days(n_days: int, start: str) -> pd.DatetimeIndex:
    if n_days < 2:
        raise ValueError("n_days must be at least 2")
    return pd.bdate_range(start=start, periods=n_days)


def _correlated_normals(
    rng: np.random.Generator, n_days: int, n_assets: int, correlation: float
) -> np.ndarray:
    if not -1.0 / max(n_assets - 1, 1) < correlation < 1.0 and n_assets > 1:
        raise ValueError(
            "correlation must keep the matrix positive definite, "
            f"between {-1.0 / (n_assets - 1):.3f} and 1 for {n_assets} assets"
        )
    corr = np.full((n_assets, n_assets), correlation)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)
    return rng.standard_normal((n_days, n_assets)) @ chol.T


def sample_returns(
    n_assets: int = 5,
    n_days: int = 756,
    seed: Optional[int] = 42,
    start: str = "2020-01-01",
    annual_return: float = 0.08,
    annual_volatility: float = 0.20,
    correlation: float = 0.3,
    names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Simulate daily returns for a set of correlated assets.

    Each asset gets its own drift and volatility, drawn around the requested
    averages, so the columns are not identical copies of each other.

    Args:
        n_assets: Number of columns.
        n_days: Number of business days.
        seed: Random seed. The same seed always gives the same data. Pass
            ``None`` for fresh randomness.
        start: First date of the index.
        annual_return: Average annualized drift across assets.
        annual_volatility: Average annualized volatility across assets.
        correlation: Pairwise correlation between every pair of assets.
        names: Column names. Defaults to ``ASSET_1`` ... ``ASSET_n``.

    Returns:
        DataFrame of simple daily returns on a business day index.
    """
    if n_assets < 1:
        raise ValueError("n_assets must be at least 1")
    if annual_volatility <= 0:
        raise ValueError("annual_volatility must be positive")
    if names is not None and len(names) != n_assets:
        raise ValueError("names must have one entry per asset")

    rng = np.random.default_rng(seed)
    index = _business_days(n_days, start)
    mu = annual_return + rng.normal(0.0, 0.03, n_assets)
    sigma = annual_volatility * rng.uniform(0.7, 1.3, n_assets)

    shocks = _correlated_normals(rng, n_days, n_assets, correlation)
    dt = 1.0 / 252.0
    log_r = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    columns = list(names) if names is not None else _default_names(n_assets)
    return pd.DataFrame(np.expm1(log_r), index=index, columns=columns)


def sample_prices(
    n_assets: int = 5,
    n_days: int = 756,
    seed: Optional[int] = 42,
    start: str = "2020-01-01",
    initial_price: float = 100.0,
    annual_return: float = 0.08,
    annual_volatility: float = 0.20,
    correlation: float = 0.3,
    names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Simulate daily closing prices for a set of correlated assets.

    Prices follow a geometric Brownian motion. See :func:`sample_returns` for
    the meaning of the shared arguments.

    Args:
        n_assets: Number of columns.
        n_days: Number of business days, including the first price.
        seed: Random seed.
        start: First date of the index.
        initial_price: Price of every asset on the first day.
        annual_return: Average annualized drift.
        annual_volatility: Average annualized volatility.
        correlation: Pairwise correlation between assets.
        names: Column names.

    Returns:
        DataFrame of prices on a business day index.
    """
    if initial_price <= 0:
        raise ValueError("initial_price must be positive")
    returns = sample_returns(
        n_assets=n_assets,
        n_days=n_days,
        seed=seed,
        start=start,
        annual_return=annual_return,
        annual_volatility=annual_volatility,
        correlation=correlation,
        names=names,
    )
    # The first row is the starting price, so the first return is not applied.
    returns.iloc[0] = 0.0
    return initial_price * (1.0 + returns).cumprod()


def sample_ohlcv(
    n_days: int = 252,
    seed: Optional[int] = 42,
    start: str = "2020-01-01",
    initial_price: float = 100.0,
    annual_return: float = 0.08,
    annual_volatility: float = 0.25,
    average_volume: float = 1_000_000.0,
) -> pd.DataFrame:
    """Simulate daily OHLCV bars for one asset.

    The bars are internally consistent: ``low <= open, close <= high`` on every
    row, and volume rises on days with large moves.

    Args:
        n_days: Number of bars.
        seed: Random seed.
        start: First date of the index.
        initial_price: Opening price on the first day.
        annual_return: Annualized drift of the close.
        annual_volatility: Annualized volatility of the close.
        average_volume: Mean daily volume.

    Returns:
        DataFrame with ``open``, ``high``, ``low``, ``close``, ``volume`` columns.
    """
    rng = np.random.default_rng(seed)
    index = _business_days(n_days, start)
    dt = 1.0 / 252.0
    daily_sigma = annual_volatility * np.sqrt(dt)

    log_r = (annual_return - 0.5 * annual_volatility**2) * dt + daily_sigma * (
        rng.standard_normal(n_days)
    )
    close = initial_price * np.exp(np.cumsum(log_r))
    # Overnight gap: the open sits a fraction of a daily move away from the
    # previous close.
    prev_close = np.concatenate([[initial_price], close[:-1]])
    open_ = prev_close * np.exp(rng.normal(0.0, daily_sigma * 0.3, n_days))

    body_high = np.maximum(open_, close)
    body_low = np.minimum(open_, close)
    wick = np.abs(rng.normal(0.0, daily_sigma * 0.5, (2, n_days)))
    high = body_high * np.exp(wick[0])
    low = body_low * np.exp(-wick[1])

    move = np.abs(log_r) / daily_sigma
    volume = average_volume * rng.lognormal(0.0, 0.25, n_days) * (0.6 + 0.4 * move)

    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.round(volume).astype("int64"),
        },
        index=index,
    )


def _default_names(n: int) -> list:
    return [f"ASSET_{i + 1}" for i in range(n)]
