"""Run the Python examples in the documentation.

Every fenced ``python`` block in the files below is executed on its own, in a
fresh namespace. A block can opt out by putting an HTML comment that starts
with ``<!-- skip-doctest`` on the line right before the fence, which is how
examples that need an optional extra or the network are marked.
"""

import os
import re
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
os.environ.setdefault("MERIDIANALGO_QUIET", "1")

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ["README.md", "docs/backtesting.md"]

_BLOCK = re.compile(r"(?P<before>[^\n]*)\n```python\n(?P<code>.*?)\n```", re.DOTALL)


def _blocks():
    for doc in DOCUMENTS:
        text = (ROOT / doc).read_text(encoding="utf-8")
        for match in _BLOCK.finditer(text):
            if match.group("before").strip().startswith("<!-- skip-doctest"):
                continue
            line = text.count("\n", 0, match.start("code")) + 1
            yield pytest.param(match.group("code"), id=f"{doc}:{line}")


@pytest.mark.parametrize("code", list(_blocks()))
def test_snippet_runs(code, capsys):
    exec(compile(code, "<snippet>", "exec"), {"__name__": "__snippet__"})
