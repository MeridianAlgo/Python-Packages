"""Tests for the top-level metrics helpers."""

import numpy as np
import pandas as pd
import pytest

import meridianalgo as m


@pytest.fixture
def returns():
    rng = np.random.default_rng(42)
    return pd.Series(rng.normal(0.0005, 0.01, 500))


def test_summary_stats_returns_dict(returns):
    stats = m.summary_stats(returns)
    assert isinstance(stats, dict)
    for key in (
        "total_return",
        "sharpe_ratio",
        "max_drawdown",
        "annualized_volatility",
    ):
        assert key in stats


def test_summary_stats_as_series(returns):
    stats = m.summary_stats(returns, as_series=True)
    assert isinstance(stats, pd.Series)
    assert "sharpe_ratio" in stats.index


def test_summary_stats_with_benchmark(returns):
    benchmark = returns * 0.8
    stats = m.summary_stats(returns, benchmark=benchmark)
    assert stats["beta"] is not None
    assert stats["alpha"] is not None


def test_tearsheet_is_string(returns):
    report = m.tearsheet(returns)
    assert isinstance(report, str)
    assert "Performance Summary" in report
    assert "Sharpe Ratio" in report


def test_metrics_registered():
    assert m.ModuleRegistry.is_available("metrics")


def test_compare_with_dict(returns):
    table = m.compare({"strat_a": returns, "strat_b": returns * 0.5})
    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == ["strat_a", "strat_b"]
    assert "sharpe_ratio" in table.index


def test_compare_with_dataframe(returns):
    frame = pd.DataFrame({"a": returns, "b": returns * 1.2})
    table = m.compare(frame)
    assert list(table.columns) == ["a", "b"]
    assert "total_return" in table.index


def test_rolling_sharpe_shape_and_warmup(returns):
    rs = m.rolling_sharpe(returns, window=63)
    assert isinstance(rs, pd.Series)
    assert len(rs) == len(returns)
    # The first window minus one points have no full window, so they are NaN.
    assert rs.iloc[:62].isna().all()
    assert rs.iloc[63:].notna().any()


def test_rolling_sharpe_flat_window_no_inf():
    flat = pd.Series([0.0] * 100)
    rs = m.rolling_sharpe(flat, window=20)
    assert not np.isinf(rs.fillna(0.0)).any()
