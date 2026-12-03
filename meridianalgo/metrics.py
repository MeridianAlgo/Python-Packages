"""
Top-level performance metrics helpers.

One-call utilities that summarize a returns series without having to construct
an analyzer first. Built on :class:`PerformanceAnalyzer`, pure numpy/pandas.

Example:
    >>> import meridianalgo as m
    >>> stats = m.summary_stats(returns)
    >>> print(m.tearsheet(returns))
"""

from typing import Optional, Union

import numpy as np
import pandas as pd

from .analytics.performance import PerformanceAnalyzer

__all__ = [
    "summary_stats",
    "tearsheet",
    "format_stats",
    "compare",
    "rolling_sharpe",
    "rolling_volatility",
    "rolling_sortino",
    "rolling_drawdown",
    "rolling_beta",
]


def summary_stats(
    returns: Union[pd.Series, pd.DataFrame],
    benchmark: Optional[pd.Series] = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    as_series: bool = False,
) -> Union[dict, pd.Series]:
    """Compute a full set of performance and risk statistics in one call.

    Args:
        returns: Periodic returns (decimal, e.g. 0.01 for 1%).
        benchmark: Optional benchmark returns for relative metrics.
        risk_free_rate: Annual risk-free rate.
        periods_per_year: Periods per year (252 for daily data).
        as_series: Return a pandas Series instead of a dict.

    Returns:
        Mapping of metric name to value (dict, or Series if ``as_series``).
    """
    analyzer = PerformanceAnalyzer(
        returns,
        benchmark=benchmark,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )
    stats = analyzer.summary()
    return pd.Series(stats, name="value") if as_series else stats


def tearsheet(
    returns: Union[pd.Series, pd.DataFrame],
    benchmark: Optional[pd.Series] = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> str:
    """Return a formatted plain-text performance summary.

    Args:
        returns: Periodic returns (decimal).
        benchmark: Optional benchmark returns for relative metrics.
        risk_free_rate: Annual risk-free rate.
        periods_per_year: Periods per year (252 for daily data).

    Returns:
        Aligned, human-readable summary table as a string.
    """
    stats = summary_stats(
        returns,
        benchmark=benchmark,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )
    return format_stats(stats)


def format_stats(stats: dict, title: str = "Performance Summary") -> str:
    """Render a mapping of statistics as an aligned plain-text table.

    Args:
        stats: Mapping of metric name to value, for example the output of
            :func:`summary_stats`.
        title: Heading printed above the table.

    Returns:
        The table as a single string.
    """
    width = max((len(k) for k in stats), default=len(title))
    lines = [title, "=" * (width + 16)]
    for key, value in stats.items():
        label = key.replace("_", " ").title()
        if value is None or (isinstance(value, float) and np.isnan(value)):
            shown = "n/a"
        elif isinstance(value, (float, np.floating)):
            shown = f"{value:,.4f}"
        else:
            shown = str(value)
        lines.append(f"{label:<{width}}  {shown:>12}")
    return "\n".join(lines)


def compare(
    strategies: Union[pd.DataFrame, dict],
    benchmark: Optional[pd.Series] = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Tabulate summary statistics for several return series side by side.

    Args:
        strategies: Either a DataFrame whose columns are return series, or a
            mapping of name to a returns Series.
        benchmark: Optional benchmark returns applied to every strategy.
        risk_free_rate: Annual risk-free rate.
        periods_per_year: Periods per year (252 for daily data).

    Returns:
        DataFrame indexed by metric name, one column per strategy.
    """
    if isinstance(strategies, pd.DataFrame):
        items = {col: strategies[col] for col in strategies.columns}
    else:
        items = dict(strategies)
    columns = {
        name: summary_stats(
            series,
            benchmark=benchmark,
            risk_free_rate=risk_free_rate,
            periods_per_year=periods_per_year,
        )
        for name, series in items.items()
    }
    return pd.DataFrame(columns)


def rolling_sharpe(
    returns: pd.Series,
    window: int = 63,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> pd.Series:
    """Annualized Sharpe ratio computed over a rolling window.

    Args:
        returns: Periodic returns (decimal).
        window: Number of periods in each rolling window.
        risk_free_rate: Annual risk-free rate.
        periods_per_year: Periods per year (252 for daily data).

    Returns:
        Series of annualized rolling Sharpe ratios, NaN for the warmup window.
    """
    rf_per_period = risk_free_rate / periods_per_year
    excess = returns - rf_per_period
    mean = excess.rolling(window).mean()
    std = excess.rolling(window).std()
    # Guard a flat window so a zero standard deviation yields NaN, not infinity.
    sharpe = mean / std.replace(0.0, np.nan)
    return sharpe * np.sqrt(periods_per_year)


def rolling_volatility(
    returns: pd.Series,
    window: int = 63,
    periods_per_year: int = 252,
) -> pd.Series:
    """Annualized volatility computed over a rolling window.

    Args:
        returns: Periodic returns (decimal).
        window: Number of periods in each rolling window.
        periods_per_year: Periods per year (252 for daily data).

    Returns:
        Series of annualized rolling volatilities, NaN for the warmup window.
    """
    return returns.rolling(window).std() * np.sqrt(periods_per_year)


def rolling_sortino(
    returns: pd.Series,
    window: int = 63,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> pd.Series:
    """Annualized Sortino ratio (downside-deviation based) over a rolling window.

    Args:
        returns: Periodic returns (decimal).
        window: Number of periods in each rolling window.
        risk_free_rate: Annual risk-free rate.
        periods_per_year: Periods per year (252 for daily data).

    Returns:
        Series of annualized rolling Sortino ratios, NaN for the warmup window.
    """
    rf_per_period = risk_free_rate / periods_per_year
    excess = returns - rf_per_period
    mean = excess.rolling(window).mean()
    # Downside deviation: RMS of the negative excess returns in each window.
    downside = excess.clip(upper=0.0)
    dd = np.sqrt((downside**2).rolling(window).mean())
    sortino = mean / dd.replace(0.0, np.nan)
    return sortino * np.sqrt(periods_per_year)


def rolling_drawdown(returns: pd.Series) -> pd.Series:
    """Drawdown of the cumulative return path at each point in time.

    Args:
        returns: Periodic returns (decimal).

    Returns:
        Series of drawdowns (<= 0), the fractional drop from the running peak
        of cumulative wealth. Not windowed, it uses the full history to date.
    """
    wealth = (1.0 + returns).cumprod()
    peak = wealth.cummax()
    return wealth / peak - 1.0


def rolling_beta(
    returns: pd.Series,
    benchmark: pd.Series,
    window: int = 63,
) -> pd.Series:
    """Beta of ``returns`` against ``benchmark`` over a rolling window.

    Args:
        returns: Periodic returns (decimal).
        benchmark: Benchmark periodic returns, aligned to ``returns``.
        window: Number of periods in each rolling window.

    Returns:
        Series of rolling betas (cov / benchmark variance), NaN in the warmup
        window and wherever the benchmark is flat.
    """
    aligned = pd.concat([returns, benchmark], axis=1, join="inner")
    r, b = aligned.iloc[:, 0], aligned.iloc[:, 1]
    cov = r.rolling(window).cov(b)
    var = b.rolling(window).var()
    return cov / var.replace(0.0, np.nan)


def _demo() -> None:
    """Self-check: rolling helpers agree with direct computation on a window."""
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 300))
    bench = pd.Series(rng.normal(0.0008, 0.009, 300))

    # rolling_volatility final window equals the annualized std of that slice.
    rv = rolling_volatility(r, window=63)
    expected = r.iloc[-63:].std() * np.sqrt(252)
    assert np.isclose(rv.iloc[-1], expected), (rv.iloc[-1], expected)

    # rolling_drawdown is always <= 0 and its first point is 0 for a gain.
    dd = rolling_drawdown(r)
    assert (dd <= 1e-12).all()

    # rolling_beta of a series against itself is 1.
    rb = rolling_beta(r, r, window=63)
    assert np.isclose(rb.dropna().iloc[-1], 1.0)

    # rolling_sortino only penalizes downside; a window of all gains -> NaN dd.
    rs = rolling_sortino(r, window=63)
    assert rs.notna().iloc[-1]

    _ = rolling_beta(r, bench)  # smoke: misaligned-safe path
    print("metrics._demo OK")


if __name__ == "__main__":
    _demo()
