"""Position sizing and portfolio weighting helpers.

Small, dependency free building blocks that sit between a signal and a
backtest: equal weights, inverse volatility weights, volatility targeting,
weight normalization, and a shrinkage covariance estimator that stays well
conditioned when there are few observations per asset.

Everything is numpy and pandas only.

Example:
    >>> import meridianalgo as ma
    >>> returns = ma.sample_returns(n_assets=4)
    >>> w = ma.inverse_volatility_weights(returns, window=63)
    >>> scale = ma.volatility_target(returns.mean(axis=1), target=0.10)
"""

from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

__all__ = [
    "equal_weights",
    "inverse_volatility_weights",
    "normalize_weights",
    "volatility_target",
    "shrinkage_covariance",
]

Frame = Union[pd.Series, pd.DataFrame]


def equal_weights(assets: Union[Iterable[str], pd.DataFrame]) -> pd.Series:
    """Give every asset the same weight.

    Args:
        assets: Asset names, or a DataFrame whose columns are the assets.

    Returns:
        Series of weights that sum to 1.
    """
    names = list(assets.columns) if isinstance(assets, pd.DataFrame) else list(assets)
    if not names:
        raise ValueError("need at least one asset")
    return pd.Series(1.0 / len(names), index=names, name="weight")


def normalize_weights(
    weights: Frame,
    gross: float = 1.0,
    long_only: bool = False,
    max_weight: Optional[float] = None,
) -> Frame:
    """Rescale weights to a target gross exposure.

    Works on a single weight vector (Series) or on a time series of weight
    vectors (DataFrame, one row per date). Rows that are all zero stay zero.

    Args:
        weights: Raw weights or scores.
        gross: Target sum of absolute weights per row.
        long_only: Set negative weights to zero before scaling.
        max_weight: Optional cap on the absolute weight of any single asset,
            applied after scaling. Weight removed by the cap is redistributed
            to the uncapped assets in proportion to their size. A cap below
            ``gross / n_assets`` cannot be met and is applied as is.

    Returns:
        Weights of the same shape with the requested gross exposure.
    """
    if gross <= 0:
        raise ValueError("gross must be positive")
    if max_weight is not None and max_weight <= 0:
        raise ValueError("max_weight must be positive")

    if isinstance(weights, pd.Series):
        frame = weights.to_frame().T
        out = normalize_weights(frame, gross, long_only, max_weight)
        return out.iloc[0].rename(weights.name)

    w = weights.astype(float).fillna(0.0)
    if long_only:
        w = w.clip(lower=0.0)
    w = _scale_rows(w, gross)

    if max_weight is not None:
        # Each pass pins at least one more asset at the cap, so the loop ends
        # after at most n_assets passes.
        pinned = pd.DataFrame(False, index=w.index, columns=w.columns)
        for _ in range(w.shape[1]):
            over = w.abs() > max_weight + 1e-12
            if not over.any().any():
                break
            pinned |= over
            w = w.where(~pinned, np.sign(w) * max_weight)
            free = ~pinned & (w != 0)
            excess = gross - w.abs().sum(axis=1)
            free_gross = w.where(free, 0.0).abs().sum(axis=1)
            factor = (1.0 + excess / free_gross.replace(0.0, np.nan)).fillna(1.0)
            w = w.where(~free, w.mul(factor, axis=0))
    return w


def _scale_rows(w: pd.DataFrame, gross: float) -> pd.DataFrame:
    total = w.abs().sum(axis=1).replace(0.0, np.nan)
    return w.div(total, axis=0).mul(gross).fillna(0.0)


def inverse_volatility_weights(
    returns: pd.DataFrame,
    window: Optional[int] = None,
    min_periods: Optional[int] = None,
) -> Frame:
    """Weight each asset by the inverse of its volatility.

    Lower volatility assets get more capital, so each asset contributes a
    similar amount of risk when correlations are ignored.

    Args:
        returns: Periodic returns, one column per asset.
        window: Rolling window in periods. When omitted the full sample is
            used and a single weight vector is returned.
        min_periods: Minimum observations for a rolling estimate. Defaults
            to ``window``.

    Returns:
        A Series of weights for the full sample, or a DataFrame of weights
        per date when ``window`` is given. Each row sums to 1. Rows in the
        rolling warmup are NaN.

    Note:
        Rolling weights at date ``t`` use returns up to and including ``t``.
        Trade them from ``t + 1`` onward, which is what
        :func:`~meridianalgo.backtest_weights` does by default.
    """
    if window is None:
        vol = returns.std()
        inv = 1.0 / vol.replace(0.0, np.nan)
        return (inv / inv.sum()).fillna(0.0).rename("weight")

    vol = returns.rolling(window, min_periods=min_periods or window).std()
    inv = 1.0 / vol.replace(0.0, np.nan)
    return inv.div(inv.sum(axis=1), axis=0)


def volatility_target(
    returns: pd.Series,
    target: float = 0.10,
    window: int = 21,
    periods_per_year: int = 252,
    max_leverage: float = 2.0,
) -> pd.Series:
    """Leverage that scales a strategy to a target annualized volatility.

    Multiply the strategy's position by the returned series (shifted by one
    period so the scale only uses past data) to run it at roughly ``target``
    volatility.

    Args:
        returns: Periodic strategy returns.
        target: Target annualized volatility, for example 0.10 for 10 percent.
        window: Lookback for the realized volatility estimate.
        periods_per_year: Periods per year used to annualize.
        max_leverage: Upper bound on the scale.

    Returns:
        Series of leverage multipliers in ``[0, max_leverage]``, NaN during
        the warmup window.
    """
    if target <= 0:
        raise ValueError("target must be positive")
    if max_leverage <= 0:
        raise ValueError("max_leverage must be positive")
    realized = returns.rolling(window).std() * np.sqrt(periods_per_year)
    scale = target / realized.replace(0.0, np.nan)
    # A flat window has no measurable risk, run it at the cap rather than NaN.
    scale = scale.where(realized != 0.0, max_leverage)
    return scale.clip(upper=max_leverage).rename("leverage")


def shrinkage_covariance(
    returns: pd.DataFrame,
    shrinkage: Optional[float] = None,
    periods_per_year: Optional[int] = None,
) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage estimate of the covariance matrix.

    Pulls the sample covariance towards a scaled identity matrix. The result
    is always positive definite and is usually a better input to an optimizer
    than the raw sample covariance, which gets noisy when the number of assets
    is large relative to the number of observations.

    Args:
        returns: Periodic returns, one column per asset. Rows with missing
            values are dropped.
        shrinkage: Shrinkage intensity in ``[0, 1]``. When omitted, the
            optimal intensity from Ledoit and Wolf (2004) is estimated from
            the data.
        periods_per_year: If given, the result is annualized by this factor.

    Returns:
        Covariance matrix as a DataFrame with the asset names on both axes.
        The chosen intensity is stored in ``result.attrs["shrinkage"]``.
    """
    x = returns.dropna().to_numpy(dtype=float)
    n, p = x.shape
    if n < 2:
        raise ValueError("need at least two observations")
    x = x - x.mean(axis=0)
    sample = x.T @ x / n
    mu = np.trace(sample) / p
    target = mu * np.eye(p)

    if shrinkage is None:
        delta = np.sum((sample - target) ** 2) / p
        # Sum over rows of ||x_i x_i' - S||^2, which simplifies to
        # sum ||x_i||^4 - n ||S||^2 and avoids building n outer products.
        beta_sum = np.sum(np.sum(x**2, axis=1) ** 2) - n * np.sum(sample**2)
        beta = min(beta_sum / (n**2 * p), delta)
        shrinkage = 0.0 if delta == 0 else beta / delta
    elif not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be between 0 and 1")

    cov = shrinkage * target + (1.0 - shrinkage) * sample
    # Rescale from the 1/n estimator to the usual unbiased 1/(n - 1) one.
    cov *= n / (n - 1)
    if periods_per_year:
        cov *= periods_per_year
    out = pd.DataFrame(cov, index=returns.columns, columns=returns.columns)
    out.attrs["shrinkage"] = float(shrinkage)
    return out
