# Changelog

All notable changes to MeridianAlgo will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [7.4.0] - 2026-12-02

### Added
- `backtest_weights`, a vectorized backtest for a table of target weights. It
  trades on the next bar by default so a signal cannot see the return it is
  predicting, lets positions drift between rebalances, charges costs on actual
  turnover, supports a rebalance frequency (`"W"`, `"ME"`, `"QE"`), cash
  interest, leverage, and shorts. Returns a `BacktestResult` with returns,
  equity, held weights, turnover, costs, `stats()`, `tearsheet()`, and
  `drawdowns()`.
- Position sizing helpers: `equal_weights`, `inverse_volatility_weights`
  (static or rolling), `normalize_weights` (gross exposure, long only, per asset
  cap with redistribution), `volatility_target`, and `shrinkage_covariance`
  (Ledoit-Wolf, matches scikit-learn without needing it).
- Simulated sample data: `sample_prices`, `sample_returns`, and `sample_ohlcv`.
  Deterministic for a given seed, no network needed. All README examples now
  use them, so every example runs as written.
- `show_versions()` and `meridianalgo versions` print Python, platform, and
  dependency versions for bug reports.
- `format_stats` renders any statistics dict as a text table.
- `MoneyFlowIndex` alias for `MFI`.
- Tests: about 130 new tests, including the option models in
  `fixed_income.options`, the statistics helpers, validation utilities, the
  signal evaluator, and a test that runs every Python example in the README.
- Repository: issue and pull request templates, Dependabot, pre-commit config,
  `CITATION.cff`, `.editorconfig`, and `.gitattributes`.

### Fixed
- `meridianalgo demo` crashed with a `TypeError` because it called the HRP
  optimizer with the wrong arguments.
- `meridianalgo --version` printed only the program name, now it prints the
  version too.
- Importing `meridianalgo.portfolio`, `ml`, or `computing` no longer emits
  `UserWarning`s for optional packages that are not installed. Those messages
  are now debug log lines. Using a feature that needs a missing package still
  raises `MissingDependencyError`.
- `tests/test_technical_indicators.py` was skipped as a whole because of a
  failed import. It runs again, along with three tests that skipped instead of
  failing (Bollinger Bands, EMA length, Yahoo provider call signature).
- Read the Docs pointed at a Sphinx config that did not exist. The docs are now
  built with MkDocs from `docs/`.

### Changed
- CI runs lint, tests on Python 3.10 to 3.13 (Linux) plus Windows and macOS,
  a run with the optional extras and coverage, a package build with a clean
  install smoke test, and a strict docs build.
- Releases: pushing a `v*` tag reruns the full CI, checks the tag matches the
  package version, publishes the already tested wheel and sdist to PyPI, then
  creates the GitHub release. Replaces the old publish workflow, which only ran
  lint before publishing.
- The version lives only in `meridianalgo/__init__.py`. `pyproject.toml` reads
  it from there.
- pytest and coverage settings moved into `pyproject.toml`.
- README, PyPI description, docs home page, and contributing guide rewritten to
  be shorter and to match the current API.

### Removed
- `setup.py`, `pytest.ini`, `requirements.txt`, `dev-requirements.txt`, and the
  stale `meridianalgo/requirements*.txt` files. Install with
  `pip install meridianalgo` or `pip install -e ".[dev]"` for development.
- `tests/integration/run_all_tests.py`, a custom runner that duplicated pytest.

## [7.3.0] - 2026-07-27

### Added
- Return series utilities in `meridianalgo.utils.returns`, all exported at the
  top level. `to_returns` and `to_prices` for simple or log conversion in both
  directions, `infer_periods_per_year` to read the periodicity off a
  DatetimeIndex, `annualize_return` and `annualize_volatility`,
  `resample_returns` to compound up to a lower frequency, `excess_returns`,
  `align`, and `drawdown_table` for the deepest drawdowns with peak, valley,
  recovery, depth, and duration.
- `meridianalgo.utils.deps` with `require`, `has`, and `MissingDependencyError`.
  A feature whose optional extra is missing now raises an `ImportError` subclass
  whose message names the exact install command, in place of a bare
  `ModuleNotFoundError`. Wired into the cointegration, Johansen, and augmented
  Dickey Fuller entry points.
- A `py.typed` marker, so mypy and pyright read the inline annotations from the
  installed package. The `Typing :: Typed` classifier was already declared.

### Changed
- `meridianalgo.quant` and `meridianalgo.factors` resolve their names lazily
  (PEP 562), matching the top-level package. Importing `quant` dropped from
  2.1 s to 0.40 s and `factors` from 1.36 s to 0.37 s, and neither pulls
  scikit-learn or statsmodels in until you touch a name that needs them.
- The full test suite runs on a base install with no extras and no ignored
  files. Tests that genuinely need an extra skip instead of failing. 480 pass,
  8 skip.
- Version assertions in the test suite read `meridianalgo.__version__` rather
  than a hardcoded literal.

### Removed
- Two byte-identical duplicate modules, `alternative/alternative_assets.py` and
  `strategies/algorithmic_trading.py`. Nothing imported either copy, the
  surviving `alternative/assets.py` and `strategies/algorithmic.py` are
  unchanged.

## [7.2.1] - 2026-06-19

### Added
- Two metrics helpers, `compare` for tabulating summary statistics across several
  return series and `rolling_sharpe` for a windowed annualized Sharpe ratio.
  Both are exported at the top level.
- `docs/MODULES.md`, a per module guide with a verified snippet for every module.

### Fixed
- Technical indicators now load in a base install. The signals package no longer
  fails to import when scikit-learn is absent, so the 40+ pure numpy indicators
  (RSI, MACD, BollingerBands, and the rest) are available without any extras.
- Hierarchical risk parity works on pandas 2 and 3. Replaced the removed
  `pd.Series.append` call with `pd.concat` in the quasi-diagonalization step.
- `RealizedVolatility` accepts OHLCV column names in any capitalization.
- Resolved the top-level `VWAP` name clash. `meridianalgo.VWAP` is the execution
  scheduler again; the volume indicator stays at `signals.indicators.VWAP`.
- Packaging `readme` now points to `docs/PYPI_README.md` after the docs move,
  so source builds no longer fail on a missing file.

### Changed
- Rewrote the README and the docs so every example matches the tested code.
  Added `docs/TEST_RESULTS.md` with a full hands-on test report.
- Removed the `examples/` folder. Short runnable snippets now live in the README
  and `docs/MODULES.md`, with every reference updated to match.

## [7.2.0] - 2026-06-02

### Added
- **Object-oriented technical analysis** (`meridianalgo.technical_analysis`):
  `BaseIndicator` framework, class-based `RSI`/`MACD`/`BollingerBands`, and
  `CandlestickPatterns` (doji, hammer)
- **Flat indicator import path** (`meridianalgo.technical_indicators`) and
  top-level indicator access (`ma.RSI`, `ma.MACD`, `ma.SMA`, ...)
- Concise dedicated PyPI README (`PYPI_README.md`)

### Changed
- Documentation overhauled for accuracy: every code reference in the README and
  docs is now validated against the real public API
- CI now runs the full test suite; PyPI publish workflow is tag-driven and uses
  auto-generated release notes (`softprops/action-gh-release@v2`)
- `.gitignore` now excludes `.claude/` and local config; removed tracked
  `.claude/settings.local.json`

### Fixed
- Publish workflow no longer fails on branch pushes ("GitHub Releases requires a tag")

## [7.1.0] - 2026-06-01

### Added
- **Metrics helpers** (`meridianalgo.metrics`): top-level `summary_stats()` and `tearsheet()`
  for a one-call performance/risk summary (~28 metrics) and a formatted text report
- 2 new top-level exports; 1 new ModuleRegistry entry (`metrics`)

### Changed
- Dependency floors updated to current stable releases (numpy>=2.0, pandas>=2.2, scipy>=1.12,
  scikit-learn>=1.4, statsmodels>=0.14.1, arch>=7.0, and others)
- `setup.py` reduced to a shim; `pyproject.toml` is now the single source of project metadata
- Added Python 3.13 classifier; docs standardized for API accuracy and consistency

### Fixed
- `meridianalgo.core.statistics` no longer hard-imports `statsmodels` at module load,
  so `core`, `sharpe`, and `strategies` load without optional dependencies installed
  (`calculate_half_life` now uses a native NumPy least-squares fit)

### Removed
- Stray `meridianalgo-6.3.0/` build leftover directory

## [7.0.0] - 2026-04-20

### Added

- **Credit Risk** (`meridianalgo.credit`): MertonModel (structural default probability,
  distance-to-default, asset calibration), CreditDefaultSwap (CDS pricing, hazard rate
  bootstrap), CreditRiskAnalyzer (EL/UL/credit VaR, portfolio concentration),
  ZSpreadCalculator (z-spread, DV01)
- **Volatility Models** (`meridianalgo.volatility`): RealizedVolatility (5 OHLCV estimators:
  close-to-close, Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang), GARCHModel
  (GARCH/EGARCH/GJR-GARCH via arch + NumPy fallback, multi-step forecast), VolatilityTermStructure
  (term structure, VIX-style index, vol-of-vol), VolatilityRegimeDetector (3-regime
  classification), VolatilityForecaster (HAR-RV model)
- **Monte Carlo** (`meridianalgo.monte_carlo`): GeometricBrownianMotion (antithetic variates,
  correlated multi-asset, European option pricing), HestonModel (stochastic vol),
  JumpDiffusionModel (Merton 1976), CIRModel (interest rates + analytical bond pricing),
  MonteCarloEngine (unified interface), QuasiRandomSampler (Halton sequences)
- **Portfolio Insurance** (`meridianalgo.portfolio.insurance`): CPPI (multiplier, floor,
  rebalance frequency, sensitivity analysis), TimeInvariantCPPI (TIPP ratcheting floor)
- **Benchmark Analytics** (`meridianalgo.analytics.benchmark`): BenchmarkAnalytics (tracking
  error, IR, up/down capture, batting average, beta/alpha, rolling metrics), ActiveShare
  (Cremers-Petajisto 2009, style classification), BrinsonAttribution (BHB allocation/selection/
  interaction effects)
- **Scenario Analysis** (`meridianalgo.risk.scenario`): ScenarioAnalyzer (9 historical
  scenarios, custom shocks, reverse stress testing), CorrelationScenario (correlated
  MC scenarios, stress correlation)
- 25 new top-level exports; 6 new ModuleRegistry entries
- 150 new tests (427 passing total, up from 277)

### Changed
- Version: 6.3.0 -> 7.0.0

---

## [6.3.0] - 2026-04-19 "Completeness Release"

### Added
- **KellyCriterion** — full, fractional, and multi-asset Kelly position sizing
  (`single_asset`, `optimize`, `from_moments`, `growth_rate`)
- **CLI** — `meridianalgo` command with `version`, `info`, `demo`, `metrics` subcommands
- Top-level functions: `calculate_sharpe_ratio`, `calculate_sortino_ratio`,
  `calculate_calmar_ratio`, `calculate_max_drawdown`, `calculate_expected_shortfall`,
  `calculate_bollinger_bands`
- `ModuleRegistry.status()` method returns module availability dict
- Aliases: `Backtester`, `RiskMetrics`, `ModelValidator`, `Strategy` at top-level
- 63 new tests: `test_kelly_criterion.py`, `test_cli.py`, `test_top_level_api.py`
- Example: `07_derivatives_and_options.py`

### Fixed
- Removed stdout print on import (previously required `MERIDIANALGO_QUIET=1`)
- Replaced global `warnings.filterwarnings("ignore")` across 14 modules with targeted suppression
- Python classifiers now match `requires-python >= 3.10` (removed 3.8, 3.9)
- Stale docstring version mismatch corrected

### Changed
- Version bump: 6.2.6 -> 6.3.0

## [6.2.6] - 2026-03-12 "CI/CD Fix Release"

### Fixed
- Fixed CI workflow to run tests on every push
- Simplified CI pipeline for better reliability
- Updated PyPI publishing workflow

## [6.2.5] - 2026-03-12 "Organization & Automation Release"

### Changed
- Consolidated all documentation into single docs folder
- Removed duplicate documentation files (DEPLOYMENT.md, RELEASE_NOTES.md, duplicate CHANGELOGs)
- Removed emoji usage throughout codebase for professional appearance
- Humanized and professionalized README content
- Cleaned up unnecessary comments in setup.py
- Improved code organization and structure

### Added
- New GitHub Action workflow for automatic PyPI publishing on tag push
- Automated release creation using README as release notes
- Separate CI/CD pipeline for testing and publishing

### Removed
- Duplicate Sphinx documentation in meridianalgo/docs folder
- .agent workflow folder
- Unnecessary summary and duplicate documentation files
- All emoji characters from documentation

### Fixed
- Linted entire codebase with Ruff formatter
- Cleaned up code comments and documentation

## [6.2.2] - 2026-02-24 "Institutional Stability Release"

### Added
- **Production-Grade CI/CD**: Comprehensive GitHub Actions workflow with automated `ruff` linting/fixing, parallel matrix testing, and automated GitHub & PyPI releases.
- **Unified ML Architecture**: Reorganized `meridianalgo.ml` for modular model development. `ModelTrainer`, `LSTMModel`, and `GRUModel` are now first-class exports.
- **Enhanced API Discovery**: Major overhaul of `__init__.py` files across all sub-packages (Core, Risk, Strategies, Execution) for seamless institutional-grade imports.
- **Detailed Technical Documentation**: Updated README/Changelog with high-fidelity performance benchmarks and mathematical foundations.

### Fixed
- **Critical Import Paths**: Resolved systemic `ImportError` across ML, Strategies, and Core modules.
- **Execution Analytics**: Fixed `ExecutionAnalyzer` integration and `NameError` in typing.
- **Standardized Exports**: Ensured all `__all__` lists in sub-modules accurately reflect available functionality.

### Changed
- **Version Alignment**: Unified package version to **6.2.2** across `pyproject.toml`, `setup.py`, and package metadata.
- **API Aliasing**: Formalized professional aliases for core quant components (e.g., `VaRCalculator`, `BacktestEngine`).

## [6.2.1] - 2026-02-24 "Maintenance Release"
- Internal module reorganization.
- Bug fixes for portfolio optimization.

## [5.0.0] - 2024-11-29 "Advanced Quantitative Development Edition"

### Added

#### Professional Quant Module (`meridianalgo.quant`)
- **Market Microstructure Analysis**
  - `OrderFlowImbalance`: Order flow imbalance calculations, VIR, weighted pressure
  - `VolumeWeightedSpread`: Volume-weighted spread, effective spread, realized spread
  - `RealizedVolatility`: 5-min RV, bipower variation, realized kernel estimator
  - `MarketImpactModel`: Almgren-Chriss, square-root law, optimal execution schedules
  - `TickDataAnalyzer`: Lee-Ready algorithm, VPIN, Roll spread estimator, trade duration analysis

- **Statistical Arbitrage**
  - `PairsTrading`: Complete pairs trading strategy with dynamic hedge ratios (OLS, TLS, Kalman)
  - `CointegrationAnalyzer`: Engle-Granger and Johansen cointegration tests
  - `OrnsteinUhlenbeck`: OU process modeling, MLE parameter estimation, simulation
  - `MeanReversionTester`: ADF test, variance ratio test, Hurst exponent
  - `SpreadAnalyzer`: Spread statistics, Bollinger bands, optimal entry/exit thresholds

- **Execution Algorithms**
  - `VWAP`: Volume-Weighted Average Price execution with participation limits
  - `TWAP`: Time-Weighted Average Price execution with equal slicing
  - `POV`: Percentage of Volume execution with dynamic adjustment
  - `ImplementationShortfall`: Almgren-Chriss optimal execution framework
  - `AdaptiveExecution`: Adaptive execution based on real-time market conditions

- **High-Frequency Trading**
  - `MarketMaking`: Avellaneda-Stoikov market making with inventory management
  - `LatencyArbitrage`: Cross-venue arbitrage detection with latency filtering
  - `LiquidityProvision`: Passive liquidity provision with fill rate optimization
  - `HFTSignalGenerator`: Order flow toxicity, volume clock returns, noise ratio
  - `MicropriceEstimator`: Microprice calculation from order book depth

- **Factor Models**
  - `FamaFrenchModel`: Three-factor and five-factor models with t-statistics
  - `APTModel`: Arbitrage Pricing Theory with PCA factor extraction
  - `CustomFactorModel`: User-defined factor models with regularization
  - `FactorRiskDecomposition`: Portfolio risk attribution to factors
  - `AlphaCapture`: Pure alpha calculation, IC analysis, factor tilting

- **Regime Detection**
  - `HiddenMarkovModel`: HMM for regime detection with Baum-Welch algorithm
  - `RegimeSwitchingModel`: Markov regime-switching with forecasting
  - `StructuralBreakDetection`: Chow test, CUSUM test, Bai-Perron test
  - `MarketStateClassifier`: Composite market state classification
  - `VolatilityRegimeDetector`: GARCH-based volatility regime identification

#### Testing
- Added 200+ comprehensive test cases
- Integration tests for all quant modules
- Mock data generators for realistic testing
- 90%+ code coverage

#### Documentation
- Completely rewritten README with professional branding
- 100+ code examples across all modules
- Mathematical formulations and references
- Real-world use cases by professional type

### Changed
- **Package Structure**: Reorganized for clarity and professional standards
- **Branding**: Updated to "Advanced Quantitative Development Platform"
- **Version**: Updated to 5.0.0 across all files
- **Test Organization**: Consolidated all tests into main `tests/` directory
- **Code Quality**: Enhanced error handling and parameter validation throughout

### Improved
- Performance optimizations for high-frequency operations
- Better error messages and user feedback
- Enhanced type hints and documentation strings
- More comprehensive logging and debugging support

### Removed
- Unnecessary summary files and documentation duplicates
- Test files from package directory (moved to main tests/)
- Temporary demo files
- Build artifacts and cache directories

### Fixed
- Import path consistency across modules
- Edge case handling in statistical tests
- Numerical stability in optimization algorithms
- Documentation typos and formatting

---

## [4.1.0] - Previous Version

### Added
- Portfolio optimization enhancements
- Risk analysis improvements
- ML model updates
- Enhanced backtesting capabilities

### Changed
- Updated technical indicators
- Improved API consistency

---

## Performance Benchmarks

All algorithms are optimized for production use:

- **Market microstructure**: < 1ms for tick processing
- **Statistical arbitrage**: < 100ms for signal generation
- **Execution algorithms**: < 10ms per order slice
- **HFT strategies**: < 100s for quote calculation
- **Factor models**: < 1s for portfolio optimization
- **Regime detection**: < 5s for HMM fitting (100 observations)

---

## Migration Guide

### From v4.1.0 to v5.0.0

No breaking changes! All existing functionality remains unchanged.

**New imports available:**
```python
from meridianalgo.quant import (
    PairsTrading, VWAP, MarketMaking,
    FamaFrenchModel, HiddenMarkovModel
)
```

**Or use direct imports:**
```python
import meridianalgo as ma
pt = ma.PairsTrading()
vwap = ma.VWAP(...)
```

---

## Academic References

1. Almgren, R., & Chriss, N. (2000). "Optimal execution of portfolio transactions"
2. Avellaneda, M., & Stoikov, S. (2008). "High-frequency trading in a limit order book"
3. Engle, R. F., & Granger, C. W. (1987). "Co-integration and error correction"
4. Fama, E. F., & French, K. R. (1993). "Common risk factors in the returns on stocks and bonds"
5. Hamilton, J. D. (1989). "A new approach to the economic analysis of nonstationary time series"

---

## Support

- **GitHub Issues**: https://github.com/MeridianAlgo/Python-Packages/issues
- **Documentation**: https://meridianalgo.readthedocs.io  
- **Email**: support@meridianalgo.com

---

**MeridianAlgo - Advanced Quantitative Development Platform**

*Built by quantitative professionals, for quantitative professionals.*
