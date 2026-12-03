"""Tests for the vectorized backtest in meridianalgo.vectorized."""

import numpy as np
import pandas as pd
import pytest

import meridianalgo as ma


@pytest.fixture
def prices():
    return ma.sample_prices(n_assets=3, n_days=300, seed=2)


class TestBasics:
    def test_full_single_asset_matches_price_return(self, prices):
        s = prices["ASSET_1"]
        result = ma.backtest_weights(s, 1.0)
        assert np.isclose(result.total_return, s.iloc[-1] / s.iloc[0] - 1.0)
        assert np.isclose(result.equity.iloc[-1], s.iloc[-1] / s.iloc[0])

    def test_zero_weights_flat(self, prices):
        result = ma.backtest_weights(prices, 0.0)
        assert (result.returns == 0).all()
        assert result.total_return == 0

    def test_cash_rate(self, prices):
        result = ma.backtest_weights(prices, 0.0, cash_rate=0.0252)
        assert np.allclose(result.returns, 0.0252 / 252)

    def test_output_alignment(self, prices):
        result = ma.backtest_weights(prices, ma.equal_weights(prices))
        assert result.returns.index.equals(prices.index[1:])
        assert list(result.weights.columns) == list(prices.columns)

    def test_buy_and_hold_drifts(self, prices):
        start = pd.DataFrame(
            [[1 / 3] * 3], index=prices.index[:1], columns=prices.columns
        )
        result = ma.backtest_weights(prices, start, lag=0)
        expected = (prices.iloc[-1] / prices.iloc[0]).mean() - 1.0
        assert np.isclose(result.total_return, expected)
        # Only the opening trade.
        assert np.isclose(result.turnover.sum(), 1.0)
        # Weights drift, so they are no longer equal at the end.
        assert result.weights.iloc[-1].std() > 0

    def test_static_weights_rebalance_every_period(self, prices):
        result = ma.backtest_weights(prices, ma.equal_weights(prices))
        # After the opening trade, every period trades back to target.
        assert (result.turnover.iloc[2:] > 0).all()
        np.testing.assert_allclose(result.weights.iloc[1:].to_numpy(), 1 / 3)


class TestNoLookAhead:
    def test_lag_one_uses_next_period(self, prices):
        # A perfect-foresight signal: long when today's return is positive.
        s = prices["ASSET_1"]
        signal = (s.pct_change() > 0).astype(float)
        lagged = ma.backtest_weights(s, signal, lag=1)
        cheating = ma.backtest_weights(s, signal, lag=0)
        assert cheating.total_return > 1.0
        assert lagged.total_return < cheating.total_return

    def test_lag_shifts_holdings(self, prices):
        s = prices["ASSET_1"]
        w = pd.Series(0.0, index=s.index)
        w.iloc[10] = 1.0
        result = ma.backtest_weights(s, w, lag=1)
        held = result.weights["ASSET_1"]
        assert held.loc[s.index[11]] == 1.0
        assert held.loc[s.index[10]] == 0.0

    def test_negative_lag_rejected(self, prices):
        with pytest.raises(ValueError):
            ma.backtest_weights(prices, 1.0, lag=-1)


class TestCosts:
    def test_costs_reduce_returns(self, prices):
        signal = (prices.pct_change(5) > 0).astype(float)
        weights = ma.normalize_weights(signal)
        free = ma.backtest_weights(prices, weights)
        costly = ma.backtest_weights(prices, weights, cost_bps=20)
        assert costly.total_return < free.total_return
        np.testing.assert_allclose(costly.costs, costly.turnover * 0.002)
        np.testing.assert_allclose(costly.returns, costly.gross_returns - costly.costs)

    def test_negative_cost_rejected(self, prices):
        with pytest.raises(ValueError):
            ma.backtest_weights(prices, 1.0, cost_bps=-1)


class TestRebalance:
    def test_monthly_rebalance_trades_less(self, prices):
        w = ma.equal_weights(prices)
        daily = ma.backtest_weights(prices, w)
        monthly = ma.backtest_weights(prices, w, rebalance="ME")
        assert monthly.turnover.sum() < daily.turnover.sum()
        trade_days = monthly.turnover[monthly.turnover > 0]
        # Roughly one trade per month across ~14 months.
        assert 10 <= len(trade_days) <= 16

    def test_rebalance_requires_dates(self):
        px = pd.DataFrame({"a": [1.0, 1.1, 1.2]})
        with pytest.raises(TypeError):
            ma.backtest_weights(px, 1.0, rebalance="ME")


class TestInputs:
    def test_unknown_asset(self, prices):
        bad = pd.DataFrame({"NOPE": 1.0}, index=prices.index)
        with pytest.raises(ValueError, match="NOPE"):
            ma.backtest_weights(prices, bad)

    def test_missing_rows_mean_hold(self, prices):
        targets = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        targets.iloc[0] = [1.0, 0.0, 0.0]
        result = ma.backtest_weights(prices, targets)
        assert np.isclose(result.turnover.sum(), 1.0)

    def test_partial_row_fills_missing_assets_with_zero(self, prices):
        targets = pd.DataFrame({"ASSET_2": 1.0}, index=prices.index[:1])
        result = ma.backtest_weights(prices, targets)
        assert result.weights["ASSET_1"].eq(0).all()

    def test_too_short(self):
        with pytest.raises(ValueError):
            ma.backtest_weights(pd.Series([1.0]), 1.0)

    def test_bad_capital(self, prices):
        with pytest.raises(ValueError):
            ma.backtest_weights(prices, 1.0, initial_capital=0)


class TestResult:
    def test_stats_and_tearsheet(self, prices):
        result = ma.backtest_weights(prices, ma.equal_weights(prices), cost_bps=5)
        stats = result.stats()
        assert "sharpe_ratio" in stats
        assert stats["annual_turnover"] == pytest.approx(result.annual_turnover)
        assert stats["total_costs"] == pytest.approx(result.costs.sum())
        text = result.tearsheet()
        assert "Backtest Summary" in text and "Annual Turnover" in text

    def test_stats_with_benchmark(self, prices):
        result = ma.backtest_weights(prices, ma.equal_weights(prices))
        bench = prices["ASSET_1"].pct_change().dropna()
        stats = result.stats(benchmark=bench)
        assert stats["beta"] is not None

    def test_drawdowns(self, prices):
        result = ma.backtest_weights(prices, ma.equal_weights(prices))
        table = result.drawdowns(top=3)
        assert len(table) <= 3
        assert (table["depth"] < 0).all()

    def test_repr(self, prices):
        result = ma.backtest_weights(prices, 0.5)
        assert "BacktestResult" in repr(result)
