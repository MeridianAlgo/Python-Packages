"""
MeridianAlgo Signals Module

Comprehensive technical indicators and signal generation for trading strategies.
"""

# Indicators are pure numpy/pandas and load eagerly.
from .indicators import (  # Trend Indicators; Momentum Indicators; Volatility Indicators; Volume Indicators; Support/Resistance
    ADX,
    ALMA,
    ATR,
    CCI,
    DEMA,
    EMA,
    HMA,
    KAMA,
    MACD,
    MFI,
    OBV,
    ROC,
    RSI,
    SMA,
    TEMA,
    TSI,
    VWAP,
    WMA,
    AccumulationDistribution,
    Aroon,
    AverageTrueRange,
    BollingerBands,
    ChaikinMoneyFlow,
    ChopinessIndex,
    CoppockCurve,
    DonchianChannels,
    EaseOfMovement,
    FibonacciExtension,
    FibonacciRetracement,
    FisherTransform,
    ForceIndex,
    Ichimoku,
    KeltnerChannels,
    MassIndex,
    Momentum,
    ParabolicSAR,
    PivotPoints,
    StandardDeviation,
    Stochastic,
    Supertrend,
    UltimateOscillator,
    VortexIndicator,
    WilliamsR,
)


# SignalGenerator/TechnicalAnalyzer/SignalEvaluator pull sklearn (via quant), so
# they load lazily on first access, keeping `import meridianalgo` free of sklearn.
# ponytail: PEP 562 lazy attrs; a plain import would drag sklearn onto every base import
def __getattr__(name):  # noqa: D401
    if name in ("SignalGenerator", "TechnicalAnalyzer"):
        from . import generator

        return getattr(generator, name)
    if name == "SignalEvaluator":
        from .evaluation import SignalEvaluator

        return SignalEvaluator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Trend
    "SMA",
    "EMA",
    "WMA",
    "DEMA",
    "TEMA",
    "KAMA",
    "HMA",
    "ALMA",
    "MACD",
    "ADX",
    "Aroon",
    "ParabolicSAR",
    "Supertrend",
    "Ichimoku",
    # Momentum
    "RSI",
    "Stochastic",
    "WilliamsR",
    "CCI",
    "ROC",
    "Momentum",
    "MFI",
    "TSI",
    "UltimateOscillator",
    "FisherTransform",
    "CoppockCurve",
    # Volatility
    "BollingerBands",
    "ATR",
    "KeltnerChannels",
    "DonchianChannels",
    "StandardDeviation",
    "AverageTrueRange",
    "ChopinessIndex",
    # Volume
    "OBV",
    "VWAP",
    "ChaikinMoneyFlow",
    "AccumulationDistribution",
    "ForceIndex",
    "EaseOfMovement",
    "VortexIndicator",
    "MassIndex",
    # S/R
    "PivotPoints",
    "FibonacciRetracement",
    "FibonacciExtension",
    # Generators/Evaluation
    "SignalGenerator",
    "TechnicalAnalyzer",
    "SignalEvaluator",
]
