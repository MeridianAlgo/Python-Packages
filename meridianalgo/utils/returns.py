"""Return series utilities.

The glue every quant workflow needs before the models run. Converting prices to
returns and back, annualizing, inferring the periodicity of an index, resampling
to a lower frequency, aligning series, and tabulating the worst drawdowns.

Pure numpy and pandas, no optional extras.

Example:
    >>> import meridianalgo as ma
    >>> returns = ma.to_returns(prices)
    >>> ma.annualize_return(returns)
    >>> ma.drawdown_table(returns, top=5)
"""

from typing import Optional, Union

import numpy as np
import pandas as pd

__all__ = [
    "to_returns",
    "to_prices",
    "infer_periods_per_year",
    "annualize_return",
    "annualize_volatility",
    "resample_returns",
    "excess_returns",
    "align",
    "drawdown_table",
]

Frame = Union[pd.Series, pd.DataFrame]

# Median spacing in days -> periods per year. Anything else falls back to 252.
_SPACING_TO_PERIODS = [
    (1.5, 252),  # daily, business daily
    (9.0, 52),  # weekly
    (20.0, 26),  # fortnightly
    (45.0, 12),  # monthly
    (135.0, 4),  # quarterly
    (400.0, 1),  # annual
]


def to_returns(prices: Frame, method: str = "simple", periods: int = 1) -> Frame:
    """Convert a price series to a return series.

    Args:
        prices: Price levels, a Series or a DataFrame of columns per asset.
        method: ``"simple"`` for arithmetic returns, ``"log"`` for log returns.
        periods: Lookback in rows, 1 for period over period returns.

    Returns:
        Returns with the leading ``periods`` rows dropped.

    Raises:
        ValueError: If ``method`` is not ``"simple"`` or ``"log"``.
    """
    if method == "simple":
        out = prices.pct_change(periods)
    elif method == "log":
        out = np.log(prices / prices.shift(periods))
    else:
        raise ValueError(f"method must be 'simple' or 'log', got {method!r}")
    return out.iloc[periods:]


def to_prices(returns: Frame, initial: float = 100.0, method: str = "simple") -> Frame:
    """Compound a return series into a price or wealth path.

    Args:
        returns: Periodic returns (decimal).
        initial: Starting level of the path.
        method: ``"simple"`` compounds ``(1 + r)``, ``"log"`` exponentiates the
            cumulative sum.

    Returns:
        Price path starting from ``initial``, the same length as ``returns``.

    Raises:
        ValueError: If ``method`` is not ``"simple"`` or ``"log"``.
    """
    if method == "simple":
        return initial * (1.0 + returns).cumprod()
    if method == "log":
        return initial * np.exp(returns.cumsum())
    raise ValueError(f"method must be 'simple' or 'log', got {method!r}")


def infer_periods_per_year(data: Union[Frame, pd.Index]) -> int:
    """Infer how many observations of this series fall in a year.

    Uses the median spacing of a DatetimeIndex, so daily data returns 252,
    weekly 52, monthly 12, quarterly 4, and annual 1.

    Args:
        data: A Series, DataFrame, or Index. Anything without a usable
            DatetimeIndex falls back to 252.

    Returns:
        Periods per year, suitable for the ``periods_per_year`` arguments
        elsewhere in the library.
    """
    index = data if isinstance(data, pd.Index) else getattr(data, "index", None)
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
        return 252
    # Cast to seconds explicitly, the raw integer resolution of a DatetimeIndex
    # is nanoseconds on pandas 2 and microseconds on pandas 3.
    gaps = np.diff(index.to_numpy()).astype("timedelta64[s]").astype("float64")
    spacing = np.median(gaps) / 86_400.0  # seconds -> days
    for threshold, periods in _SPACING_TO_PERIODS:
        if spacing < threshold:
            return periods
    return 252


def annualize_return(
    returns: Frame,
    periods_per_year: Optional[int] = None,
    geometric: bool = True,
) -> Union[float, pd.Series]:
    """Annualize a periodic return series.

    Args:
        returns: Periodic returns (decimal).
        periods_per_year: Periods per year. Inferred from the index when omitted.
        geometric: Compound the returns (CAGR) rather than scaling the mean.

    Returns:
        Annualized return, a float for a Series or a Series for a DataFrame.
    """
    ppy = periods_per_year or infer_periods_per_year(returns)
    n = len(returns)
    if n == 0:
        return np.nan
    if not geometric:
        return returns.mean() * ppy
    growth = (1.0 + returns).prod()
    # A wiped out path (growth <= 0) has no real annualized rate, report -100%.
    if np.ndim(growth) == 0:
        return growth ** (ppy / n) - 1.0 if growth > 0 else -1.0
    return growth.where(growth > 0).pow(ppy / n) - 1.0


def annualize_volatility(
    returns: Frame,
    periods_per_year: Optional[int] = None,
) -> Union[float, pd.Series]:
    """Annualize the standard deviation of a periodic return series.

    Args:
        returns: Periodic returns (decimal).
        periods_per_year: Periods per year. Inferred from the index when omitted.

    Returns:
        Annualized volatility, a float for a Series or a Series for a DataFrame.
    """
    ppy = periods_per_year or infer_periods_per_year(returns)
    return returns.std() * np.sqrt(ppy)


def resample_returns(returns: Frame, freq: str = "ME") -> Frame:
    """Compound returns up to a lower frequency.

    Args:
        returns: Periodic returns (decimal) indexed by date.
        freq: Any pandas offset alias, for example ``"W"``, ``"ME"``, ``"QE"``,
            or ``"YE"``.

    Returns:
        Compounded returns at the requested frequency.

    Raises:
        TypeError: If the series is not indexed by dates.
    """
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("resample_returns needs a DatetimeIndex")
    return returns.resample(freq).apply(lambda r: (1.0 + r).prod() - 1.0)


def excess_returns(
    returns: Frame,
    risk_free_rate: Union[float, pd.Series] = 0.0,
    periods_per_year: Optional[int] = None,
) -> Frame:
    """Subtract the risk free rate from a return series.

    Args:
        returns: Periodic returns (decimal).
        risk_free_rate: Annual risk free rate as a float, or a series already
            expressed per period.
        periods_per_year: Periods per year used to deannualize a float rate.
            Inferred from the index when omitted.

    Returns:
        Excess returns, the same shape as ``returns``.
    """
    if isinstance(risk_free_rate, (pd.Series, pd.DataFrame)):
        return returns.sub(risk_free_rate, axis=0).dropna()
    ppy = periods_per_year or infer_periods_per_year(returns)
    return returns - risk_free_rate / ppy


def align(*series: Frame, how: str = "inner") -> pd.DataFrame:
    """Join several series or frames on their index.

    Args:
        *series: Two or more Series or DataFrames.
        how: Join method passed to :func:`pandas.concat`, ``"inner"`` keeps only
            the overlapping dates.

    Returns:
        A single DataFrame with one column per input column.

    Raises:
        ValueError: If fewer than two objects are given.
    """
    if len(series) < 2:
        raise ValueError("align needs at least two series")
    return pd.concat(series, axis=1, join=how)


def drawdown_table(returns: pd.Series, top: int = 5) -> pd.DataFrame:
    """Tabulate the deepest drawdowns of a return series.

    Args:
        returns: Periodic returns (decimal).
        top: How many drawdowns to report, deepest first.

    Returns:
        DataFrame with one row per drawdown, deepest first, and the columns
        ``peak`` (the last index value at the old high), ``valley`` (the index
        value of the low), ``recovery`` (the index value where the old high is
        regained), ``depth`` (negative), ``length`` (periods spent below the
        peak), and ``recovery_length`` (periods from the valley back to the
        peak). A drawdown still underwater at the end of the series has ``NaT``
        for ``recovery`` and NaN for ``recovery_length``.
    """
    wealth = (1.0 + returns).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1.0

    underwater = dd < -1e-12
    if not underwater.any():
        return pd.DataFrame(
            columns=["peak", "valley", "recovery", "depth", "length", "recovery_length"]
        )

    # Each contiguous run of underwater periods is one drawdown episode.
    episode = (underwater != underwater.shift()).cumsum()[underwater]
    rows = []
    positions = {label: i for i, label in enumerate(returns.index)}
    for _, block in dd[underwater].groupby(episode):
        start = positions[block.index[0]]
        end = positions[block.index[-1]]
        valley = block.idxmin()
        recovered = end + 1 < len(returns)
        rows.append(
            {
                "peak": returns.index[max(start - 1, 0)],
                "valley": valley,
                "recovery": returns.index[end + 1] if recovered else pd.NaT,
                "depth": block.min(),
                "length": end - start + 1,
                "recovery_length": (
                    end + 1 - positions[valley] if recovered else np.nan
                ),
            }
        )
    table = pd.DataFrame(rows).sort_values("depth").head(top)
    return table.reset_index(drop=True)
