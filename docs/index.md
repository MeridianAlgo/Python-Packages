# MeridianAlgo Documentation

MeridianAlgo is a Python library for quantitative finance and algorithmic trading. It covers the full stack a quant desk works with. That means portfolio optimization, risk management, derivatives pricing, backtesting, credit risk, volatility modeling, Monte Carlo simulation, portfolio insurance, machine learning for signals, execution algorithms, fixed income analytics, and market microstructure.

Every example in these docs was run against a live install before it was published. If a snippet is here, it works.

## Table of contents

- [Installation guide](installation.md)
- [Quick start guide](quickstart.md)
- [Module guide](MODULES.md)
- [API reference](API_REFERENCE.md)
  - [Technical indicators](api/technical_indicators.md)
  - [Portfolio management](api/portfolio_management.md)
- [Performance benchmarks](benchmarks.md)
- [Test results](TEST_RESULTS.md)
- [Changelog](https://github.com/MeridianAlgo/Python-Packages/blob/main/CHANGELOG.md)
- [Contributing](https://github.com/MeridianAlgo/Python-Packages/blob/main/CONTRIBUTING.md)

## What is MeridianAlgo

MeridianAlgo is a comprehensive Python library for quantitative finance, algorithmic trading, and statistical analysis. It gives you a single toolkit for the work below.

- Technical analysis with more than forty indicators including RSI, MACD, Bollinger Bands, ATR, and ADX
- Portfolio management with mean variance, Black Litterman, risk parity, HRP, Kelly criterion, and CPPI
- Risk analysis with VaR, CVaR, stress testing, scenario analysis, and risk budgeting
- Derivatives pricing with Black Scholes, greeks, implied volatility, and exotics
- Volatility and Monte Carlo with GARCH, realized volatility, GBM, Heston, and jump diffusion
- Credit risk with the Merton model, CDS pricing, Z spread, and expected loss
- Machine learning with LSTM models, walk forward validation, and feature engineering
- Execution and microstructure with VWAP, TWAP, POV, implementation shortfall, and order book analytics
- Return series utilities for conversion, annualization, resampling, alignment, and drawdown tables

## Installation

```bash
# Core install
pip install meridianalgo

# With machine learning extras (scikit-learn, torch, statsmodels, hmmlearn)
pip install "meridianalgo[ml]"

# Everything
pip install "meridianalgo[all]"
```

Requires Python 3.10 or newer. The core library runs on numpy, pandas, and scipy alone. Heavier capabilities such as the machine learning models, convex solvers, and maximum likelihood GARCH live behind optional extras. See [installation.md](installation.md) for the full list.

## Quick start

```python
import meridianalgo as ma

# Prices to returns, with the periodicity inferred from the index
returns = ma.to_returns(prices)
cagr = ma.annualize_return(returns)

# Top level convenience metrics on a return series
sharpe = ma.calculate_sharpe_ratio(returns)
sortino = ma.calculate_sortino_ratio(returns)
max_dd = ma.calculate_max_drawdown(returns)
cvar_95 = ma.calculate_expected_shortfall(returns)

# One call summary of around 28 metrics plus a formatted text report
stats = ma.summary_stats(returns)
print(ma.tearsheet(returns))
```

For a fuller walk through of portfolio optimization, risk, and the rest of the modules see the [quick start guide](quickstart.md).

## Module overview

| Module | Key classes and functions |
|---|---|
| `portfolio` | `MeanVariance`, `HierarchicalRiskParity`, `RiskParity`, `BlackLitterman`, `KellyCriterion` |
| `portfolio.insurance` | `CPPI`, `TimeInvariantCPPI` |
| `risk` | `RiskAnalyzer`, `VaRCalculator`, `CVaRCalculator`, `StressTesting`, `RiskBudgeting` |
| `credit` | `MertonModel`, `CreditDefaultSwap`, `CreditRiskAnalyzer`, `ZSpreadCalculator` |
| `volatility` | `GARCHModel`, `RealizedVolatility`, `VolatilityForecaster`, `VolatilityRegimeDetector` |
| `monte_carlo` | `GeometricBrownianMotion`, `HestonModel`, `JumpDiffusionModel`, `CIRModel` |
| `derivatives` | `BlackScholes`, `GreeksCalculator`, `ImpliedVolatility`, `OptionChain` |
| `fixed_income` | `BondPricer`, `YieldCurve`, `CreditSpreadAnalyzer` |
| `backtesting` | `BacktestEngine`, `Strategy`, `Backtest` |
| `ml` | `LSTMPredictor`, `WalkForwardValidator`, `FeatureEngineer`, `ModelSelector` |
| `execution` | `VWAP`, `TWAP`, `POV`, `ImplementationShortfall` |
| `analytics` | `PerformanceAnalyzer`, `BenchmarkAnalytics`, `ActiveShare`, `BrinsonAttribution` |
| `quant` | `StatisticalArbitrage`, `RegimeDetector`, `MarketMicrostructure` |
| `signals` | `RSI`, `MACD`, `BollingerBands`, and more than forty indicators |
| `utils` | `to_returns`, `annualize_return`, `drawdown_table`, `resample_returns`, `require` |

## License

MIT License. See [LICENSE](../LICENSE).

## Acknowledgments

Built on numpy, pandas, and scipy at the core, with scikit learn and PyTorch behind the optional extras.
