"""
MeridianAlgo Quantitative Algorithms Module

Advanced quantitative algorithms for institutional-grade trading and research.
Includes market microstructure, high-frequency trading, statistical arbitrage,
regime detection, and advanced signal processing.

Names resolve lazily (PEP 562), so importing this package does not pull
scikit-learn, statsmodels, or hmmlearn in until you touch a name that needs
them.
"""

import importlib
from typing import Any, Dict

# Export name -> submodule that owns it.
_LAZY: Dict[str, str] = {
    # Market microstructure
    "MarketImpactModel": ".market_microstructure",
    "OrderFlowImbalance": ".market_microstructure",
    "RealizedVolatility": ".market_microstructure",
    "TickDataAnalyzer": ".market_microstructure",
    "VolumeWeightedSpread": ".market_microstructure",
    # Statistical arbitrage
    "CointegrationAnalyzer": ".statistical_arbitrage",
    "MeanReversionTester": ".statistical_arbitrage",
    "OrnsteinUhlenbeck": ".statistical_arbitrage",
    "PairsTrading": ".statistical_arbitrage",
    "SpreadAnalyzer": ".statistical_arbitrage",
    # High frequency
    "HFTSignalGenerator": ".high_frequency",
    "LatencyArbitrage": ".high_frequency",
    "LiquidityProvision": ".high_frequency",
    "MarketMaking": ".high_frequency",
    "MicropriceEstimator": ".high_frequency",
    # Regime detection
    "HiddenMarkovModel": ".regime_detection",
    "MarketStateClassifier": ".regime_detection",
    "RegimeSwitchingModel": ".regime_detection",
    "StructuralBreakDetection": ".regime_detection",
    "VolatilityRegimeDetector": ".regime_detection",
    # Advanced signals
    "calculate_z_score": ".advanced_signals",
    "fractional_difference": ".advanced_signals",
    "get_half_life": ".advanced_signals",
    "hurst_exponent": ".advanced_signals",
    "information_coefficient": ".advanced_signals",
}


def __getattr__(name: str) -> Any:
    try:
        submod = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(importlib.import_module(submod, __name__), name)
    globals()[name] = value  # cache so subsequent access skips __getattr__
    return value


def __dir__() -> list:
    return sorted(set(__all__) | set(globals()))


__all__ = sorted(_LAZY)
