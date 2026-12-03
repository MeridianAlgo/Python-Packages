"""
MeridianAlgo, a Python library for quantitative finance.

Portfolio optimization, risk, derivatives pricing, backtesting, machine
learning, statistical arbitrage, execution algorithms, fixed income, credit
risk, volatility models, Monte Carlo simulation, and portfolio insurance.

Top-level names are imported lazily (PEP 562): `import meridianalgo` stays fast
and never drags heavy optional deps (torch, sklearn, statsmodels) onto the base
install. A submodule is only imported the first time you touch a name it owns.
"""

import importlib
from typing import Any, Dict, Tuple

__version__ = "7.4.0"

from .utils.logging import setup_logger

logger = setup_logger("meridianalgo")

# ============================================================================
# LAZY EXPORT MAP  —  group name -> (submodule, [export names])
# ============================================================================

_GROUPS: Dict[str, Tuple[str, list]] = {
    "core": (
        ".core",
        [
            "PortfolioOptimizer",
            "StatisticalArbitrage",
            "TimeSeriesAnalyzer",
            "calculate_macd",
            "calculate_metrics",
            "calculate_returns",
            "calculate_rsi",
            "get_market_data",
        ],
    ),
    "core_functions": (
        ".core.base",
        [
            "calculate_calmar_ratio",
            "calculate_expected_shortfall",
            "calculate_max_drawdown",
            "calculate_sortino_ratio",
        ],
    ),
    "sharpe": (".strategies.algorithmic", ["calculate_sharpe_ratio"]),
    "portfolio": (
        ".portfolio",
        ["BlackLitterman", "HierarchicalRiskParity", "MeanVariance", "RiskParity"],
    ),
    "kelly": (".portfolio.kelly", ["KellyCriterion"]),
    "risk": (
        ".risk",
        [
            "CVaRCalculator",
            "RiskAnalyzer",
            "RiskBudgeting",
            "StressTesting",
            "VaRCalculator",
        ],
    ),
    "ml": (
        ".ml",
        [
            "LSTMPredictor",
            "ModelSelector",
            "ModelTrainer",
            "TimeSeriesCV",
            "WalkForwardOptimizer",
            "WalkForwardValidator",
            "prepare_data_for_lstm",
        ],
    ),
    "analytics": (".analytics", ["PerformanceAnalyzer"]),
    "fixed_income": (
        ".fixed_income",
        ["BondPricer", "CreditSpreadAnalyzer", "YieldCurve"],
    ),
    "derivatives": (
        ".derivatives",
        [
            "BlackScholes",
            "GreeksCalculator",
            "ImpliedVolatility",
            "MonteCarloPricer",
            "OptionChain",
        ],
    ),
    "execution": (".execution", ["POV", "TWAP", "VWAP", "ImplementationShortfall"]),
    "strategies": (
        ".strategies",
        [
            "BollingerBandsStrategy",
            "MACDCrossover",
            "MomentumStrategy",
            "PairsTrading",
            "RSIMeanReversion",
        ],
    ),
    "backtesting": (".backtesting", ["Backtest", "BacktestEngine", "Strategy"]),
    "credit": (
        ".credit",
        ["CreditDefaultSwap", "CreditRiskAnalyzer", "MertonModel", "ZSpreadCalculator"],
    ),
    "volatility": (
        ".volatility",
        [
            "GARCHModel",
            "RealizedVolatility",
            "VolatilityForecaster",
            "VolatilityRegimeDetector",
            "VolatilityTermStructure",
        ],
    ),
    "monte_carlo": (
        ".monte_carlo",
        [
            "CIRModel",
            "GeometricBrownianMotion",
            "HestonModel",
            "JumpDiffusionModel",
            "MonteCarloEngine",
            "QuasiRandomSampler",
        ],
    ),
    "portfolio_insurance": (".portfolio.insurance", ["CPPI", "TimeInvariantCPPI"]),
    "benchmark_analytics": (
        ".analytics.benchmark",
        ["ActiveShare", "BenchmarkAnalytics", "BrinsonAttribution"],
    ),
    "scenario_analysis": (
        ".risk.scenario",
        ["CorrelationScenario", "ScenarioAnalyzer"],
    ),
    "metrics": (
        ".metrics",
        [
            "compare",
            "rolling_sharpe",
            "rolling_volatility",
            "rolling_sortino",
            "rolling_drawdown",
            "rolling_beta",
            "summary_stats",
            "tearsheet",
            "format_stats",
        ],
    ),
    "datasets": (".datasets", ["sample_ohlcv", "sample_prices", "sample_returns"]),
    "sizing": (
        ".sizing",
        [
            "equal_weights",
            "inverse_volatility_weights",
            "normalize_weights",
            "shrinkage_covariance",
            "volatility_target",
        ],
    ),
    "vectorized": (".vectorized", ["BacktestResult", "backtest_weights"]),
    "versions": ("._versions", ["get_versions", "show_versions"]),
    "returns": (
        ".utils.returns",
        [
            "align",
            "annualize_return",
            "annualize_volatility",
            "drawdown_table",
            "excess_returns",
            "infer_periods_per_year",
            "resample_returns",
            "to_prices",
            "to_returns",
        ],
    ),
    "deps": (".utils.deps", ["MissingDependencyError"]),
}

# name -> (submodule, source attribute). Aliases point at a differently named source.
_LAZY: Dict[str, Tuple[str, str]] = {}
for _submod, _names in _GROUPS.values():
    for _name in _names:
        _LAZY[_name] = (_submod, _name)

# README-documented aliases and the renamed indicator shortcut.
_LAZY.update(
    {
        "calculate_bollinger_bands": (".signals.indicators", "BollingerBands"),
        "RiskMetrics": (".risk", "RiskAnalyzer"),
        "Backtester": (".backtesting", "BacktestEngine"),
        "ModelValidator": (".ml", "WalkForwardValidator"),
    }
)

# Technical indicators (RSI, MACD, SMA, ...) exposed as functional top-level names.
# The leaf module is pure numpy/pandas, so grabbing its name list is cheap and adds
# no heavy deps to the base import. VWAP is owned by execution at the top level; the
# indicator stays reachable as meridianalgo.signals.indicators.VWAP.
from .signals import indicators as _indicators  # noqa: E402

_INDICATOR_NAMES = [n for n in getattr(_indicators, "__all__", []) if n != "VWAP"]
for _name in _INDICATOR_NAMES:
    _LAZY.setdefault(_name, (".signals.indicators", _name))


# ============================================================================
# MODULE REGISTRY  —  availability probed lazily
# ============================================================================


class ModuleRegistry:
    """Reports which module groups can be imported. Probes on demand."""

    _modules: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def register(cls, name: str, available: bool, error: str = "") -> None:
        cls._modules[name] = {"available": available, "error": error}

    @classmethod
    def is_available(cls, name: str) -> bool:
        if name not in cls._modules:
            group = _GROUPS.get(name)
            if group is None:
                return False
            try:
                importlib.import_module(group[0], __name__)
                cls.register(name, True)
            except Exception as e:  # noqa: BLE001 - report any import failure
                cls.register(name, False, str(e))
        return cls._modules[name]["available"]

    @classmethod
    def status(cls) -> Dict[str, bool]:
        for name in _GROUPS:
            cls.is_available(name)
        return {k: v["available"] for k, v in cls._modules.items()}


def __getattr__(name: str) -> Any:
    try:
        submod, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    module = importlib.import_module(submod, __name__)
    value = getattr(module, attr)
    globals()[name] = value  # cache so subsequent access skips __getattr__
    return value


def __dir__() -> list:
    return sorted(set(__all__) | set(globals()))


__all__ = [
    # Core primitives
    "PortfolioOptimizer",
    "TimeSeriesAnalyzer",
    "StatisticalArbitrage",
    "calculate_metrics",
    "get_market_data",
    "calculate_macd",
    "calculate_returns",
    "calculate_rsi",
    # Financial functions
    "calculate_sharpe_ratio",
    "calculate_sortino_ratio",
    "calculate_calmar_ratio",
    "calculate_max_drawdown",
    "calculate_expected_shortfall",
    "calculate_bollinger_bands",
    # Portfolio
    "BlackLitterman",
    "RiskParity",
    "MeanVariance",
    "HierarchicalRiskParity",
    "KellyCriterion",
    # Risk
    "RiskAnalyzer",
    "RiskMetrics",
    "VaRCalculator",
    "CVaRCalculator",
    "StressTesting",
    "RiskBudgeting",
    # Machine learning
    "LSTMPredictor",
    "ModelTrainer",
    "ModelSelector",
    "TimeSeriesCV",
    "WalkForwardOptimizer",
    "WalkForwardValidator",
    "ModelValidator",
    "prepare_data_for_lstm",
    # Analytics
    "PerformanceAnalyzer",
    # Fixed income
    "BondPricer",
    "YieldCurve",
    "CreditSpreadAnalyzer",
    # Derivatives
    "BlackScholes",
    "GreeksCalculator",
    "ImpliedVolatility",
    "OptionChain",
    "MonteCarloPricer",
    # Execution
    "VWAP",
    "TWAP",
    "POV",
    "ImplementationShortfall",
    # Strategies
    "MomentumStrategy",
    "RSIMeanReversion",
    "MACDCrossover",
    "PairsTrading",
    "BollingerBandsStrategy",
    # Backtesting
    "BacktestEngine",
    "Backtest",
    "Backtester",
    "Strategy",
    # Credit risk
    "MertonModel",
    "CreditDefaultSwap",
    "CreditRiskAnalyzer",
    "ZSpreadCalculator",
    # Volatility models
    "GARCHModel",
    "RealizedVolatility",
    "VolatilityForecaster",
    "VolatilityTermStructure",
    "VolatilityRegimeDetector",
    # Monte Carlo
    "GeometricBrownianMotion",
    "HestonModel",
    "JumpDiffusionModel",
    "CIRModel",
    "MonteCarloEngine",
    "QuasiRandomSampler",
    # Portfolio insurance
    "CPPI",
    "TimeInvariantCPPI",
    # Benchmark analytics
    "BenchmarkAnalytics",
    "ActiveShare",
    "BrinsonAttribution",
    # Scenario analysis
    "ScenarioAnalyzer",
    "CorrelationScenario",
    # Metrics helpers
    "summary_stats",
    "tearsheet",
    "compare",
    "rolling_sharpe",
    "rolling_volatility",
    "rolling_sortino",
    "rolling_drawdown",
    "rolling_beta",
    "format_stats",
    # Sample data
    "sample_prices",
    "sample_returns",
    "sample_ohlcv",
    # Position sizing
    "equal_weights",
    "inverse_volatility_weights",
    "normalize_weights",
    "volatility_target",
    "shrinkage_covariance",
    # Vectorized backtest
    "backtest_weights",
    "BacktestResult",
    # Return series utilities
    "to_returns",
    "to_prices",
    "annualize_return",
    "annualize_volatility",
    "infer_periods_per_year",
    "resample_returns",
    "excess_returns",
    "drawdown_table",
    "align",
    # Registry and errors
    "ModuleRegistry",
    "MissingDependencyError",
    "show_versions",
    "get_versions",
]

# Append technical indicator function names (RSI, MACD, SMA, ...) to the public API.
__all__ += [name for name in _INDICATOR_NAMES if name not in __all__]
