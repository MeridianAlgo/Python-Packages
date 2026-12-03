# MeridianAlgo

MeridianAlgo is a Python library for quantitative finance: portfolio
optimization, risk, option and bond pricing, backtesting, volatility and
credit models, Monte Carlo simulation, execution schedules, and technical
indicators.

The core install needs only numpy, pandas, and scipy. Machine learning, convex
solvers, and GARCH estimation are optional extras.

```bash
pip install meridianalgo
```

## Try it

```python
import meridianalgo as ma

prices = ma.sample_prices(n_assets=4, seed=1)       # simulated data, no download
weights = ma.inverse_volatility_weights(prices.pct_change(), window=63)
result = ma.backtest_weights(prices, weights, cost_bps=5, rebalance="ME")

print(result.tearsheet())
```

## Where to go next

- [Installation](installation.md): extras, virtual environments, and troubleshooting.
- [Quick start](quickstart.md): returns, metrics, optimization, and risk in a few minutes.
- [Backtesting and sizing](backtesting.md): sample data, weighting helpers, and the vectorized backtester.
- [Module guide](MODULES.md): what each module is for, with an example for every one.
- [API reference](API_REFERENCE.md): classes and functions by module.

## Modules

| Module | Main classes and functions |
|---|---|
| top level | `backtest_weights`, `sample_prices`, `summary_stats`, `tearsheet`, `compare`, `to_returns`, `drawdown_table` |
| `portfolio` | `MeanVariance`, `HierarchicalRiskParity`, `RiskParity`, `BlackLitterman`, `KellyCriterion`, `CPPI` |
| `risk` | `RiskAnalyzer`, `VaRCalculator`, `CVaRCalculator`, `StressTesting`, `ScenarioAnalyzer` |
| `credit` | `MertonModel`, `CreditDefaultSwap`, `CreditRiskAnalyzer`, `ZSpreadCalculator` |
| `volatility` | `GARCHModel`, `RealizedVolatility`, `VolatilityTermStructure`, `VolatilityRegimeDetector` |
| `monte_carlo` | `GeometricBrownianMotion`, `HestonModel`, `JumpDiffusionModel`, `CIRModel`, `MonteCarloEngine` |
| `derivatives` | `BlackScholes`, `GreeksCalculator`, `ImpliedVolatility`, `OptionChain` |
| `fixed_income` | `BondPricer`, `YieldCurve`, `CreditSpreadAnalyzer` |
| `backtesting` | `BacktestEngine`, `Strategy`, `Backtest` |
| `ml` | `LSTMPredictor`, `WalkForwardValidator`, `FeatureEngineer`, `ModelSelector` |
| `execution` | `VWAP`, `TWAP`, `POV`, `ImplementationShortfall` |
| `analytics` | `PerformanceAnalyzer`, `BenchmarkAnalytics`, `ActiveShare`, `BrinsonAttribution` |
| `quant` | `StatisticalArbitrage`, `RegimeDetector`, `MarketMicrostructure` |
| `signals` | `RSI`, `MACD`, `BollingerBands`, `ATR`, and about forty more indicators |

## Getting help

Search or open an issue on
[GitHub](https://github.com/MeridianAlgo/Python-Packages/issues). Include the
output of `meridianalgo versions` with any bug report.

MeridianAlgo is MIT licensed. See the
[license](https://github.com/MeridianAlgo/Python-Packages/blob/main/LICENSE)
and the
[changelog](https://github.com/MeridianAlgo/Python-Packages/blob/main/CHANGELOG.md).
