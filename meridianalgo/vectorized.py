"""Vectorized portfolio backtest.

A fast, transparent backtest for strategies that can be written as a table of
target weights: one row per date, one column per asset. It handles the parts
that are easy to get wrong by hand:

* No look-ahead by default. Weights decided at the close of day ``t`` earn the
  return from ``t`` to ``t + 1``.
* Positions drift with prices between rebalances, so turnover and costs are
  measured against what you actually hold, not against yesterday's target.
* Transaction costs are charged on turnover, in basis points.

For order level simulation with fills, slippage models, and an event queue,
use :class:`~meridianalgo.BacktestEngine` instead.

Example:
    >>> import meridianalgo as ma
    >>> prices = ma.sample_prices(n_assets=3)
    >>> momentum = prices.pct_change(63)
    >>> weights = ma.normalize_weights(momentum.where(momentum > 0, 0.0))
    >>> result = ma.backtest_weights(prices, weights, cost_bps=5, rebalance="ME")
    >>> print(result.tearsheet())
"""

from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np
import pandas as pd

__all__ = ["BacktestResult", "backtest_weights"]


@dataclass
class BacktestResult:
    """Output of :func:`backtest_weights`.

    Attributes:
        returns: Net periodic portfolio returns, after costs.
        gross_returns: Periodic portfolio returns before costs.
        equity: Portfolio value over time, starting from ``initial_capital``.
        weights: Weights held during each period, after drift and trading.
        turnover: One way turnover traded at the start of each period, as a
            fraction of portfolio value.
        costs: Transaction cost charged each period, as a return.
        initial_capital: Starting portfolio value.
        periods_per_year: Periods per year used for annualized statistics.
    """

    returns: pd.Series
    gross_returns: pd.Series
    equity: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    costs: pd.Series
    initial_capital: float = 1.0
    periods_per_year: int = 252
    _stats: Optional[dict] = field(default=None, repr=False, compare=False)

    @property
    def total_return(self) -> float:
        """Compounded net return over the whole backtest."""
        return float(self.equity.iloc[-1] / self.initial_capital - 1.0)

    @property
    def annual_turnover(self) -> float:
        """Average turnover per year."""
        return float(self.turnover.mean() * self.periods_per_year)

    def stats(
        self, benchmark: Optional[pd.Series] = None, risk_free_rate: float = 0.0
    ) -> dict:
        """Performance statistics of the net returns.

        Same keys as :func:`meridianalgo.summary_stats`, plus
        ``annual_turnover`` and ``total_costs``.
        """
        from .metrics import summary_stats

        if benchmark is None and risk_free_rate == 0.0 and self._stats is not None:
            return dict(self._stats)
        out = summary_stats(
            self.returns,
            benchmark=benchmark,
            risk_free_rate=risk_free_rate,
            periods_per_year=self.periods_per_year,
        )
        out["annual_turnover"] = self.annual_turnover
        out["total_costs"] = float(self.costs.sum())
        if benchmark is None and risk_free_rate == 0.0:
            self._stats = dict(out)
        return out

    def tearsheet(
        self, benchmark: Optional[pd.Series] = None, risk_free_rate: float = 0.0
    ) -> str:
        """Plain text summary of :meth:`stats`."""
        from .metrics import format_stats

        return format_stats(
            self.stats(benchmark=benchmark, risk_free_rate=risk_free_rate),
            title="Backtest Summary",
        )

    def drawdowns(self, top: int = 5) -> pd.DataFrame:
        """The deepest drawdowns, see :func:`meridianalgo.drawdown_table`."""
        from .utils.returns import drawdown_table

        return drawdown_table(self.returns, top=top)

    def __repr__(self) -> str:
        start, end = self.returns.index[0], self.returns.index[-1]
        return (
            f"BacktestResult({len(self.returns)} periods, {start} to {end}, "
            f"total return {self.total_return:.2%}, "
            f"annual turnover {self.annual_turnover:.2f})"
        )


def _as_frame(prices: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(prices, pd.Series):
        return prices.to_frame(prices.name if prices.name is not None else "asset")
    return prices


def _align_weights(
    weights: Union[pd.Series, pd.DataFrame, float],
    prices: pd.DataFrame,
    single_asset: bool,
) -> pd.DataFrame:
    if np.isscalar(weights):
        return pd.DataFrame(float(weights), index=prices.index, columns=prices.columns)
    if isinstance(weights, pd.Series):
        if single_asset and not weights.index.isin(prices.columns).all():
            # A time series of positions in the one asset.
            weights = weights.to_frame(prices.columns[0])
        else:
            # A static weight vector indexed by asset name, the same target
            # on every date.
            row = weights.reindex(prices.columns).fillna(0.0).to_numpy()
            weights = pd.DataFrame(
                np.tile(row, (len(prices.index), 1)),
                index=prices.index,
                columns=prices.columns,
            )
    unknown = set(weights.columns) - set(prices.columns)
    if unknown:
        raise ValueError(
            f"weights reference assets missing from prices: {sorted(unknown)}"
        )
    weights = weights.reindex(columns=prices.columns)
    # Rows that are entirely missing mean "no new target, keep holding".
    has_target = weights.notna().any(axis=1)
    weights.loc[has_target] = weights.loc[has_target].fillna(0.0)
    return weights.reindex(prices.index)


def backtest_weights(
    prices: Union[pd.Series, pd.DataFrame],
    weights: Union[pd.Series, pd.DataFrame, float],
    cost_bps: float = 0.0,
    lag: int = 1,
    rebalance: Optional[str] = None,
    initial_capital: float = 1.0,
    cash_rate: float = 0.0,
    periods_per_year: int = 252,
) -> BacktestResult:
    """Backtest a table of target portfolio weights.

    Args:
        prices: Asset prices, one column per asset. A Series is treated as a
            single asset.
        weights: Target weights. Accepts a DataFrame with one row per
            rebalance date (rows that are all NaN, or dates that are missing,
            mean "hold the current positions"), a Series of static weights
            indexed by asset, a Series of positions over time for a single
            asset, or a scalar applied to every asset. Static weights are
            rebalanced back to target every period unless ``rebalance`` is
            set. For buy and hold, pass a DataFrame with a single row. Weights do not have to
            sum to one: the remainder sits in cash, and negative weights are
            short positions.
        cost_bps: Cost per unit of turnover in basis points. 10 means a full
            portfolio turnover costs 0.10 percent.
        lag: Periods between deciding a weight and holding it. The default of
            1 trades at the next bar. 0 holds the weight over the same period
            it was computed in, which leaks future data unless the weights
            were built from information available beforehand.
        rebalance: Optional pandas offset alias such as ``"W"``, ``"ME"``, or
            ``"QE"``. Only the last target in each period is traded and
            positions drift in between.
        initial_capital: Starting portfolio value.
        cash_rate: Annual rate earned on uninvested cash. Negative cash, from
            weights that sum above one, pays the same rate.
        periods_per_year: Periods per year, used to convert ``cash_rate`` and
            to annualize statistics.

    Returns:
        A :class:`BacktestResult`.
    """
    if lag < 0:
        raise ValueError("lag must be zero or positive")
    if cost_bps < 0:
        raise ValueError("cost_bps must be zero or positive")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")

    single_asset = isinstance(prices, pd.Series)
    px = _as_frame(prices).astype(float)
    if len(px) < 2:
        raise ValueError("need at least two price rows")
    targets = _align_weights(weights, px, single_asset)

    if rebalance is not None:
        if not isinstance(px.index, pd.DatetimeIndex):
            raise TypeError("rebalance needs prices indexed by dates")
        decided = targets.dropna(how="all")
        last_in_period = decided.groupby(
            decided.index.to_period(_period_alias(rebalance))
        ).tail(1)
        targets = last_in_period.reindex(px.index)

    targets = targets.shift(lag)
    asset_returns = px.pct_change().fillna(0.0).to_numpy()
    target_values = targets.to_numpy(copy=True)
    has_target = ~np.isnan(target_values).all(axis=1)
    # The first row has no return of its own. A target placed there (possible
    # with lag=0) is the opening position for the first period.
    if has_target[0] and not has_target[1]:
        target_values[1] = target_values[0]
        has_target[1] = True
    cash_per_period = cash_rate / periods_per_year
    cost_rate = cost_bps / 10_000.0

    n_periods, n_assets = asset_returns.shape
    held = np.zeros((n_periods, n_assets))
    gross = np.zeros(n_periods)
    turnover = np.zeros(n_periods)
    current = np.zeros(n_assets)

    # Period t runs from the close of t - 1 to the close of t. Trades happen at
    # the start of the period, at the close of t - 1.
    for t in range(1, n_periods):
        if has_target[t]:
            target = np.nan_to_num(target_values[t])
            turnover[t] = np.abs(target - current).sum()
            current = target
        held[t] = current
        r = asset_returns[t]
        cash = 1.0 - current.sum()
        gross[t] = current @ r + cash * cash_per_period
        growth = 1.0 + gross[t]
        if growth > 0:
            current = current * (1.0 + r) / growth
        else:
            current = np.zeros(n_assets)

    index = px.index[1:]
    costs = pd.Series(turnover[1:] * cost_rate, index=index, name="costs")
    gross_returns = pd.Series(gross[1:], index=index, name="gross_returns")
    net = (gross_returns - costs).rename("returns")
    equity = (initial_capital * (1.0 + net).cumprod()).rename("equity")

    return BacktestResult(
        returns=net,
        gross_returns=gross_returns,
        equity=equity,
        weights=pd.DataFrame(held[1:], index=index, columns=px.columns),
        turnover=pd.Series(turnover[1:], index=index, name="turnover"),
        costs=costs,
        initial_capital=initial_capital,
        periods_per_year=periods_per_year,
    )


# Period aliases for to_period differ from resample aliases for month, quarter,
# and year ends ("ME" resamples, "M" is the period).
_PERIOD_ALIAS = {"ME": "M", "QE": "Q", "YE": "Y", "BME": "M", "BQE": "Q", "BYE": "Y"}


def _period_alias(freq: str) -> str:
    return _PERIOD_ALIAS.get(freq.upper(), freq)
