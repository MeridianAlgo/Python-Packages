"""Environment report for bug reports.

``meridianalgo.show_versions()`` prints the Python, platform, and dependency
versions in one block that can be pasted straight into a GitHub issue.
"""

import platform
import sys
from importlib import metadata
from typing import Dict, Optional

__all__ = ["show_versions", "get_versions"]

# Distribution names, in the order they are printed.
_CORE = ["numpy", "pandas", "scipy", "matplotlib", "yfinance", "requests"]
_OPTIONAL = [
    "scikit-learn",
    "torch",
    "statsmodels",
    "hmmlearn",
    "arch",
    "cvxpy",
    "cvxopt",
    "polygon-api-client",
    "ray",
    "dask",
]


def _version(dist: str) -> Optional[str]:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def get_versions() -> Dict[str, Dict[str, Optional[str]]]:
    """Collect version information without printing it.

    Returns:
        A mapping with three sections: ``system``, ``core`` (required
        dependencies) and ``optional`` (extras, ``None`` when not installed).
    """
    from . import __version__

    system = {
        "meridianalgo": __version__,
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    return {
        "system": system,
        "core": {name: _version(name) for name in _CORE},
        "optional": {name: _version(name) for name in _OPTIONAL},
    }


def show_versions(as_dict: bool = False):
    """Print the versions of meridianalgo, Python, and its dependencies.

    Args:
        as_dict: Return the information instead of printing it.

    Returns:
        The mapping from :func:`get_versions` when ``as_dict`` is true,
        otherwise ``None``.
    """
    info = get_versions()
    if as_dict:
        return info
    width = max(len(k) for section in info.values() for k in section)
    for title, section in (
        ("System", info["system"]),
        ("Core dependencies", info["core"]),
        ("Optional dependencies", info["optional"]),
    ):
        print(title)
        print("-" * len(title))
        for name, value in section.items():
            print(f"{name:<{width}}  {value if value is not None else 'not installed'}")
        print()
    return None
