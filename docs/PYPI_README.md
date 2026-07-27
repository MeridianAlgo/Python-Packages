# MeridianAlgo

[![PyPI version](https://img.shields.io/pypi/v/meridianalgo.svg?style=flat-square&color=blue)](https://pypi.org/project/meridianalgo/)
[![Python versions](https://img.shields.io/pypi/pyversions/meridianalgo.svg?style=flat-square)](https://pypi.org/project/meridianalgo/)
[![License](https://img.shields.io/pypi/l/meridianalgo.svg?style=flat-square)](https://github.com/MeridianAlgo/Python-Packages/blob/main/LICENSE)

MeridianAlgo is a Python library for quantitative finance and algorithmic trading. It covers portfolio optimization, risk management, derivatives pricing, backtesting, machine learning, execution algorithms, and more, all in one library.

## Installation

```bash
pip install meridianalgo
```

Optional extras add heavier capabilities on demand.

```bash
pip install "meridianalgo[ml]"            # scikit-learn, torch, statsmodels, hmmlearn
pip install "meridianalgo[optimization]"  # cvxpy, cvxopt
pip install "meridianalgo[volatility]"    # arch (GARCH family)
pip install "meridianalgo[all]"           # everything
```

Requires Python 3.10 or newer. The core install runs on numpy, pandas, and scipy alone. A feature that needs an optional dependency raises `MissingDependencyError` naming the extra to install. The package ships a `py.typed` marker, so type checkers read its annotations directly.

## Quick start

```python
import meridianalgo as ma

# Prices to returns and back, periodicity inferred from the index
returns = ma.to_returns(prices)
cagr = ma.annualize_return(returns)
worst = ma.drawdown_table(returns, top=5)

# Top level convenience metrics on a return series
sharpe = ma.calculate_sharpe_ratio(returns)
max_dd = ma.calculate_max_drawdown(returns)
cvar_95 = ma.calculate_expected_shortfall(returns)

# One call summary of around 28 metrics plus a formatted text report
stats = ma.summary_stats(returns)
print(ma.tearsheet(returns))

# Rolling risk, all return a pandas Series aligned to the input
roll_sharpe = ma.rolling_sharpe(returns, window=63)
roll_vol = ma.rolling_volatility(returns, window=63)
drawdown = ma.rolling_drawdown(returns)

# Technical indicators, base install, no extras
rsi = ma.RSI(prices, period=14)
upper, mid, lower = ma.BollingerBands(prices, period=20)
```

Importing the package is fast and pulls in no heavy dependencies. Names load lazily, so `import meridianalgo` never imports torch, scikit learn, or statsmodels until you use a feature that needs them.

Portfolio optimization takes annualized expected returns as a pandas Series and a covariance matrix as a pandas DataFrame.

```python
from meridianalgo import MeanVariance

expected_returns = returns.mean() * 252
covariance = returns.cov() * 252
result = MeanVariance().optimize(expected_returns, covariance, objective="max_sharpe")
print(result.weights, result.sharpe_ratio)
```

## What is inside

| Domain | Highlights |
|---|---|
| Portfolio | Mean variance, HRP, Black Litterman, risk parity, Kelly, CPPI |
| Risk | VaR, CVaR, stress testing, scenario analysis, risk budgeting |
| Derivatives | Black Scholes, greeks, implied vol, exotics |
| Volatility | GARCH and the GARCH family, realized vol estimators, regimes |
| Monte Carlo | GBM, Heston, jump diffusion, CIR, variance reduction |
| Credit | Merton model, CDS pricing, Z spread, expected loss |
| Fixed income | Bond pricing, duration, convexity, yield curves |
| Backtesting | Event driven engine, order management, slippage |
| Machine learning | LSTM models, walk forward CV, feature engineering |
| Execution | VWAP, TWAP, POV, implementation shortfall |
| Signals | More than forty technical indicators, functional and OOP APIs |
| Utilities | Return conversion, annualization, resampling, drawdown tables |

## Links

- Documentation at https://meridianalgo.readthedocs.io
- Source and issues at https://github.com/MeridianAlgo/Python-Packages
- Changelog at https://github.com/MeridianAlgo/Python-Packages/blob/main/CHANGELOG.md

## License

MIT License. For research and educational use. Trading involves substantial risk of loss, and past performance does not guarantee future results.
