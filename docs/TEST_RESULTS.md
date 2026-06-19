# Test Results

This document records a full hands on test of the MeridianAlgo package. We built a clean virtual environment, installed the package, and exercised every public feature with realistic data. The goal was to find out what actually works, what does not, why, and how to make it better.

## How we tested

We created an isolated environment with the Python `venv` module, then installed the package in editable mode straight from this repository. We drove every headline feature from the public API using synthetic price and return data so the run needs no network access and stays reproducible. We also ran the maintained test suite under `pytest`.

Test stack.

- Python 3.14.5
- numpy 2.4.6
- pandas 3.0.3
- scipy 1.17.1
- A clean `venv` named `.venv-test`

This stack matters. It is newer than the versions the package was written against, so the run doubles as a forward compatibility check. The headline takeaway is that the package holds up well on this newer stack once a small number of fixes land.

## Headline results

The maintained test suite reports 377 passed, 5 failed, 14 skipped, and 4 errors on a base install. The base install excludes the optional machine learning and statistics extras, so two test modules that import scikit learn and statsmodels at the top level were left out of that count. Everything in the core quantitative stack runs.

After we applied the fixes described below, every headline feature we drove by hand passed. That includes portfolio optimization, risk and value at risk, credit risk, volatility models, Monte Carlo, derivatives, fixed income, execution, scenario analysis, performance analytics, technical indicators, and statistical arbitrage z scores.

## What went well

The numerical core is solid and fast. A short sample of timings from the hand run, all on a 6 asset, 1000 day synthetic set.

| Feature | Detail | Time |
|---|---|---|
| Mean variance max sharpe | 6 assets | 3.8 ms |
| Hierarchical risk parity | 6 assets | 12.3 ms |
| Risk parity | 6 assets | 3.9 ms |
| Black Litterman | 6 assets | 0.8 ms |
| Black Scholes price and greeks | single option | 0.5 ms |
| Implied volatility solve | single option | 2.1 ms |
| Merton model calibration | single firm | 1.7 ms |
| CDS fair spread | single name | 0.3 ms |
| GBM simulation | 10k paths, 252 steps | 53.6 ms |
| Heston simulation | 5k paths, 252 steps | 40.7 ms |
| Jump diffusion simulation | 5k paths, 252 steps | 52.2 ms |
| GARCH fit | 1000 observations | 77.2 ms |
| Realized volatility, five estimators | 1000 days | 4.1 ms |
| CPPI run | 1000 days | 4.4 ms |
| Full performance metrics | 1000 days | 3.6 ms |

The good parts in plain terms.

- Optimization, risk, credit, volatility, Monte Carlo, derivatives, and analytics all returned sensible numbers with clean structured results.
- The package degrades gracefully when an optional dependency is missing. It logs a warning and keeps the rest of the library usable rather than failing to import.
- Results come back as typed result objects and pandas structures, which makes them easy to read and chain.

## What went wrong and how we fixed it

We found five real problems. Four were cheap and we fixed them. We verified each fix in the same environment.

### 1. Technical indicators required scikit learn

Importing the indicators pulled in the signal generator, which pulled in the quant package, which imported scikit learn at module load. The effect was that the forty plus pure numpy indicators, including RSI, MACD, and Bollinger Bands, were unavailable in a base install even though they have no need for scikit learn.

Fix. We guarded the optional signal generator and evaluator imports in `meridianalgo/signals/__init__.py` so the indicators always load. The heavier tools light up only when the extras are present.

### 2. Hierarchical risk parity broke on pandas 3

The quasi diagonalization step used `pd.Series.append`, which pandas removed in version 2.0. On pandas 3 this raised an attribute error and HRP failed outright.

Fix. We replaced it with `pd.concat` in `meridianalgo/portfolio/optimization.py`. HRP now returns weights in 12 ms.

### 3. Realized volatility was case sensitive on column names

The estimator demanded columns named exactly Open, High, Low, Close. A frame using lower case names, which is common, raised a missing columns error.

Fix. We normalize the column names to title case on input in `meridianalgo/volatility/models.py`. Lower case and mixed case OHLCV frames now work.

### 4. The name VWAP collided at the top level

VWAP exists twice in the library, once as an execution algorithm and once as a volume indicator. The wildcard indicator import overwrote the execution class, so the documented `from meridianalgo import VWAP` returned the indicator rather than the execution scheduler.

Fix. We re bind the execution VWAP after the indicator import in `meridianalgo/__init__.py`. The indicator stays reachable as `meridianalgo.signals.indicators.VWAP`.

### 5. A few edge cases need hardening

These remain open and are minor. They show up as test failures rather than crashes in normal use.

- The legacy core optimizer can hit a singular matrix on perfectly constant returns. It should fall back to equal weights.
- One empty data path returns instead of raising the expected error.
- The top level test that imports machine learning aliases assumes the extras are installed. It should skip when they are absent.

## Documentation versus reality

The most important finding is that earlier documentation described an API that the code does not provide. We rewrote the docs to match what the code actually does and verified every example against a live install. Examples of the gap we closed.

- Portfolio optimization. The real entry points are `MeanVariance`, `HierarchicalRiskParity`, `RiskParity`, and `BlackLitterman`, each with an `optimize` method that takes expected returns and a covariance matrix.
- Bond pricing. The real call is `BondPricer().price_bond` with explicit face value, coupon rate, yield, and years to maturity. It returns price, duration, and modified duration together.
- Execution. The schedulers are constructed with the order size and a time window, then driven slice by slice.
- Backtesting. The exported engine is event driven and works through order and fill handling rather than a single run call.

## How to make it faster and better

Concrete next steps, ordered by value.

1. Move every heavy third party import behind a lazy boundary. The quant, factors, and machine learning modules import scikit learn, statsmodels, and torch at module load, which slows the first import and breaks base installs. Import them inside the functions that use them.
2. Run continuous integration against pandas 3 and numpy 2. The HRP break would have been caught the day pandas 2 shipped. A test matrix that pins the newest releases will catch the next one.
3. Remove duplicate modules. Several files exist twice, for example the alternative assets module and two backtesting engines. Pick one of each, delete the rest, and the package gets smaller and clearer.
4. Vectorize the slowest Monte Carlo paths. The single option call price walks a large path array. Pricing several strikes in one pass would cut repeated work.
5. Resolve the VWAP name clash at the source. Two public classes sharing a name is confusing. Rename one, for example VolumeWeightedAveragePrice for the indicator.

## Reproducing this run

```bash
py -3.14 -m venv .venv-test
.venv-test/Scripts/python -m pip install -e .
.venv-test/Scripts/python -m pip install pytest
.venv-test/Scripts/python -m pytest tests/ -q --continue-on-collection-errors \
  --ignore=tests/test_advanced_signals.py --ignore=tests/test_quant.py
```

For the full feature set including machine learning and GARCH by maximum likelihood, install the extras.

```bash
pip install meridianalgo[all]
```
