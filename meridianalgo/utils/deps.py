"""Optional dependency helper.

Optional features raise a clear, actionable error instead of a bare
``ModuleNotFoundError`` when the extra that provides them is not installed.

Example:
    >>> from meridianalgo.utils.deps import require
    >>> sm = require("statsmodels", "ml")  # raises MissingDependencyError if absent
"""

import importlib
from typing import Optional

__all__ = ["MissingDependencyError", "require", "has"]

# Package name -> the pip extra that installs it.
_EXTRA_FOR = {
    "arch": "volatility",
    "bs4": "data",
    "cvxopt": "optimization",
    "cvxpy": "optimization",
    "dask": "distributed",
    "hmmlearn": "ml",
    "lxml": "data",
    "polygon": "data",
    "ray": "distributed",
    "sklearn": "ml",
    "statsmodels": "ml",
    "torch": "ml",
}

# Import name -> the distribution name you actually pip install.
_DIST_FOR = {
    "bs4": "beautifulsoup4",
    "polygon": "polygon-api-client",
    "sklearn": "scikit-learn",
}


class MissingDependencyError(ImportError):
    """An optional dependency is needed for this feature but is not installed."""


def require(module: str, extra: Optional[str] = None):
    """Import an optional dependency or raise a helpful error.

    Args:
        module: Import name of the module, for example ``"statsmodels"``.
        extra: Name of the pip extra that provides it. Looked up automatically
            for the known optional dependencies when omitted.

    Returns:
        The imported module.

    Raises:
        MissingDependencyError: If the module is not installed.
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        extra = extra or _EXTRA_FOR.get(module.split(".")[0])
        dist = _DIST_FOR.get(module.split(".")[0], module.split(".")[0])
        install = (
            f"pip install meridianalgo[{extra}]" if extra else f"pip install {dist}"
        )
        raise MissingDependencyError(
            f"This feature needs the optional dependency {dist!r}, "
            f"which is not installed. Install it with {install}"
        ) from exc


def has(module: str) -> bool:
    """Return True if an optional dependency can be imported."""
    try:
        importlib.import_module(module)
        return True
    except ImportError:
        return False
