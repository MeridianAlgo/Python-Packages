# MeridianAlgo

[![PyPI version](https://img.shields.io/pypi/v/meridianalgo.svg?style=flat-square&color=blue)](https://pypi.org/project/meridianalgo/)
[![Python versions](https://img.shields.io/pypi/pyversions/meridianalgo.svg?style=flat-square)](https://pypi.org/project/meridianalgo/)
[![License](https://img.shields.io/pypi/l/meridianalgo.svg?style=flat-square)](https://github.com/MeridianAlgo/Python-Packages/blob/main/LICENSE)

MeridianAlgo is a Python library for quantitative finance. It has portfolio
optimizers, risk models, option and bond pricing, a vectorized and an event
driven backtester, volatility and credit models, Monte Carlo simulation,
execution schedulers, and about forty technical indicators.

## Install

```bash
pip install meridianalgo
```

```bash
pip install "meridianalgo[ml]"            # scikit-learn, torch, statsmodels, hmmlearn
pip install "meridianalgo[optimization]"  # cvxpy, cvxopt
pip install "meridianalgo[volatility]"    # arch, for maximum likelihood GARCH
pip install "meridianalgo[all]"           # everything
```

Python 3.10 to 3.13. The core install needs only numpy, pandas, and scipy. If
you use a feature whose extra is missing, the error message tells you which
extra to install.

## Example

```python
import meridianalgo as ma

prices = ma.sample_prices(n_assets=5, n_days=1260, seed=3)  # simulated data

# Long the assets with positive 12 month momentum, sized by inverse volatility
momentum = prices.pct_change(252)
risk = ma.inverse_volatility_weights(prices.pct_change(), window=63)
weights = ma.normalize_weights(risk.where(momentum > 0, 0.0), max_weight=0.4)

result = ma.backtest_weights(prices, weights, cost_bps=5, rebalance="ME")
print(result.tearsheet())

# Optimizers take annualized expected returns and covariance
returns = ma.to_returns(prices)
opt = ma.MeanVariance().optimize(
    returns.mean() * 252, ma.shrinkage_covariance(returns, periods_per_year=252),
    objective="max_sharpe",
)
print(opt.weights.round(3))
```

## What is inside

| Area | Highlights |
|---|---|
| Portfolio | Mean variance, HRP, Black-Litterman, risk parity, Kelly, CPPI |
| Sizing | Inverse volatility, volatility targeting, weight caps, Ledoit-Wolf covariance |
| Backtesting | Vectorized weights backtest with costs and drift, event driven engine |
| Risk | VaR, CVaR, stress testing, scenario analysis, risk budgeting |
| Derivatives | Black-Scholes, greeks, implied volatility, exotics |
| Volatility | GARCH family, realized volatility estimators, regimes |
| Monte Carlo | GBM, Heston, jump diffusion, CIR |
| Credit | Merton model, CDS pricing, z-spread, expected loss |
| Fixed income | Bond pricing, duration, convexity, yield curves |
| Machine learning | LSTM models, walk forward validation, feature engineering |
| Execution | VWAP, TWAP, POV, implementation shortfall |
| Signals | About forty technical indicators |
| Utilities | Return conversion, annualization, drawdown tables, sample data |

## Links

- Documentation: https://meridianalgo.readthedocs.io
- Source and issues: https://github.com/MeridianAlgo/Python-Packages
- Changelog: https://github.com/MeridianAlgo/Python-Packages/blob/main/CHANGELOG.md

MIT licensed. This is research software, not investment advice.
