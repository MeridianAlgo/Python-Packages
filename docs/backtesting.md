# Backtesting, sizing, and sample data

This page covers the pieces you need to go from an idea to a backtest without
leaving pandas: simulated data to try things on, helpers that turn signals into
weights, and a vectorized backtester that keeps the bookkeeping honest.

All of it lives in the core install.

## Sample data

`sample_prices`, `sample_returns`, and `sample_ohlcv` generate deterministic
simulated data. The same seed always returns the same numbers, so they work
well in tests and bug reports. The columns are named `ASSET_1`, `ASSET_2`, and
so on. None of it is real market data.

```python
import meridianalgo as ma

prices = ma.sample_prices(n_assets=3, n_days=504, seed=42)
returns = ma.sample_returns(n_assets=3, annual_volatility=0.15, correlation=0.5)
bars = ma.sample_ohlcv(n_days=252)   # open, high, low, close, volume

print(prices.head())
print(bars.tail())
```

| Function | Returns | Useful arguments |
|---|---|---|
| `sample_prices` | DataFrame of prices starting at `initial_price` | `n_assets`, `n_days`, `seed`, `annual_return`, `annual_volatility`, `correlation`, `names` |
| `sample_returns` | DataFrame of simple daily returns | same as above |
| `sample_ohlcv` | DataFrame with `open`, `high`, `low`, `close`, `volume` | `n_days`, `seed`, `annual_volatility`, `average_volume` |

## From signals to weights

| Function | What it does |
|---|---|
| `equal_weights(assets)` | `1 / n` for every asset |
| `inverse_volatility_weights(returns, window=None)` | weight proportional to `1 / volatility`, full sample or rolling |
| `normalize_weights(weights, gross=1.0, long_only=False, max_weight=None)` | rescale scores to a target gross exposure, with an optional per asset cap |
| `volatility_target(returns, target=0.10, window=21)` | leverage that brings a strategy to a target volatility |
| `shrinkage_covariance(returns, shrinkage=None)` | Ledoit-Wolf covariance, always positive definite |

`normalize_weights` works on a single vector or a DataFrame of weights per
date. When a cap is hit the excess goes to the other assets in proportion to
their size, so the gross exposure stays where you asked for it.

```python
import pandas as pd
import meridianalgo as ma

scores = pd.Series({"A": 3.0, "B": 1.0, "C": -1.0, "D": 0.5})
print(ma.normalize_weights(scores))                   # long/short, gross 1
print(ma.normalize_weights(scores, long_only=True))   # drop the short
print(ma.normalize_weights(scores, long_only=True, max_weight=0.5))
```

## Vectorized backtest

```python
import meridianalgo as ma

prices = ma.sample_prices(n_assets=4, n_days=1000, seed=0)
trend = prices / prices.rolling(200).mean() - 1        # distance from 200 day average
weights = ma.normalize_weights(trend.clip(lower=0))    # long the uptrends only

result = ma.backtest_weights(prices, weights, cost_bps=10, rebalance="W")
print(result.stats()["sharpe_ratio"], result.annual_turnover)
```

### How the bookkeeping works

* **Timing.** Period `t` covers the move from the close of `t - 1` to the close
  of `t`. With the default `lag=1`, a weight computed from data up to the close
  of `t` is first held during period `t + 1`. Set `lag=0` only if your weights
  were already built from earlier data.
* **Missing rows mean hold.** A date that is missing from `weights`, or a row
  that is entirely NaN, keeps the current positions. Within a row that has at
  least one value, missing assets are treated as zero.
* **Drift.** Between trades, positions move with prices. Turnover on a
  rebalance is measured against the drifted positions, so costs reflect what
  you would really trade.
* **Rebalance frequency.** `rebalance="W"`, `"ME"`, `"QE"` or any pandas period
  alias keeps only the last target in each period.
* **Cash.** Weights that sum to less than one leave the rest in cash, earning
  `cash_rate`. Weights above one borrow at the same rate. Negative weights are
  shorts.
* **Costs.** Each period's cost is `turnover * cost_bps / 10000`, taken out of
  that period's return.

### Static weights and buy and hold

A Series of weights indexed by asset is rebalanced back to target every period
(or every `rebalance` period). For buy and hold, pass a single row:

```python
import pandas as pd
import meridianalgo as ma

prices = ma.sample_prices(n_assets=3, seed=1)

constant_mix = ma.backtest_weights(prices, ma.equal_weights(prices), rebalance="QE")

start = pd.DataFrame([[1 / 3] * 3], index=prices.index[:1], columns=prices.columns)
buy_and_hold = ma.backtest_weights(prices, start, lag=0)

print(ma.compare({"constant mix": constant_mix.returns, "buy and hold": buy_and_hold.returns}))
```

### What you get back

`backtest_weights` returns a `BacktestResult`:

| Attribute or method | Meaning |
|---|---|
| `returns` | net returns per period, after costs |
| `gross_returns` | returns before costs |
| `equity` | portfolio value, starting at `initial_capital` |
| `weights` | weights held during each period |
| `turnover` | one way turnover traded at the start of each period |
| `costs` | cost charged each period, as a return |
| `total_return`, `annual_turnover` | headline numbers |
| `stats(benchmark=None, risk_free_rate=0.0)` | everything in `summary_stats`, plus turnover and total costs |
| `tearsheet()` | `stats()` as a text table |
| `drawdowns(top=5)` | the deepest drawdowns |

### Volatility targeting

Scale a strategy so it runs at a steady level of risk. Shift the leverage by
one period so each day's scale only uses past returns.

```python
import meridianalgo as ma

prices = ma.sample_prices(n_assets=1, n_days=1000, annual_volatility=0.35, seed=4)
raw = ma.backtest_weights(prices, 1.0)

leverage = ma.volatility_target(raw.returns, target=0.15, window=42, max_leverage=3)
scaled = raw.returns * leverage.shift(1)
print(ma.annualize_volatility(raw.returns), ma.annualize_volatility(scaled.dropna()))
```

## When to use the event driven engine

`backtest_weights` assumes you trade at the close at the prices in your table,
in any size, with costs proportional to turnover. If you need limit orders,
partial fills, intraday bars, or a slippage model that depends on volume, use
`BacktestEngine` from `meridianalgo.backtesting`.
