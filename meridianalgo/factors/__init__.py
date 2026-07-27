"""
Factor modeling module for MeridianAlgo.

Names resolve lazily (PEP 562), so importing this package does not pull
scikit-learn in until you touch a factor model.
"""

import importlib
from typing import Any, Dict

# Export name -> attribute on .core. Aliases point at a differently named source.
_LAZY: Dict[str, str] = {
    "APTModel": "APTModel",
    "AlphaCapture": "AlphaCapture",
    "AlphaModel": "AlphaCapture",
    "CustomFactorModel": "CustomFactorModel",
    "FactorRiskDecomposition": "FactorRiskDecomposition",
    "FamaFrench": "FamaFrenchModel",
    "FamaFrenchModel": "FamaFrenchModel",
}


def __getattr__(name: str) -> Any:
    try:
        attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(importlib.import_module(".core", __name__), attr)
    globals()[name] = value  # cache so subsequent access skips __getattr__
    return value


def __dir__() -> list:
    return sorted(set(__all__) | set(globals()))


__all__ = sorted(_LAZY)
