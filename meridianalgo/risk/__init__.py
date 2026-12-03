"""
Risk Management module for MeridianAlgo.

Provides tools for Value at Risk (VaR), Conditional VaR (CVaR),
stress testing, and risk budgeting.
"""

# Core metrics and analysis
# Advanced risk management
from .advanced import AdvancedVaR, RiskBudgeting, StressTesting
from .core import RiskAnalyzer, calculate_risk_metrics

# Public exports and aliases
VaRCalculator = RiskAnalyzer
CVaRCalculator = RiskAnalyzer
DrawdownAnalyzer = RiskAnalyzer  # Integrated in RiskAnalyzer
# Additional Aliases
ScenarioAnalyzer = StressTesting
StressTest = StressTesting
TailRiskAnalyzer = RiskAnalyzer  # Integrated in RiskAnalyzer

__all__ = [
    "RiskAnalyzer",
    "calculate_risk_metrics",
    "AdvancedVaR",
    "StressTesting",
    "RiskBudgeting",
    "VaRCalculator",
    "CVaRCalculator",
    "DrawdownAnalyzer",
    "ScenarioAnalyzer",
    "StressTest",
    "TailRiskAnalyzer",
]
