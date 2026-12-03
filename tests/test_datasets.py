"""Tests for the synthetic sample data in meridianalgo.datasets."""

import numpy as np
import pandas as pd
import pytest

import meridianalgo as ma


class TestSampleReturns:
    def test_shape_index_and_names(self):
        r = ma.sample_returns(n_assets=4, n_days=100)
        assert r.shape == (100, 4)
        assert isinstance(r.index, pd.DatetimeIndex)
        assert list(r.columns) == ["ASSET_1", "ASSET_2", "ASSET_3", "ASSET_4"]
        assert (r.index.dayofweek < 5).all()

    def test_same_seed_same_data(self):
        a = ma.sample_returns(seed=3)
        b = ma.sample_returns(seed=3)
        pd.testing.assert_frame_equal(a, b)

    def test_different_seed_different_data(self):
        a = ma.sample_returns(seed=1)
        b = ma.sample_returns(seed=2)
        assert not np.allclose(a.to_numpy(), b.to_numpy())

    def test_custom_names(self):
        r = ma.sample_returns(n_assets=2, names=["x", "y"])
        assert list(r.columns) == ["x", "y"]

    def test_names_length_must_match(self):
        with pytest.raises(ValueError):
            ma.sample_returns(n_assets=3, names=["x"])

    def test_volatility_close_to_request(self):
        r = ma.sample_returns(n_assets=20, n_days=5000, annual_volatility=0.2, seed=0)
        vol = (r.std() * np.sqrt(252)).mean()
        assert 0.17 < vol < 0.23

    def test_correlation_close_to_request(self):
        r = ma.sample_returns(n_assets=5, n_days=5000, correlation=0.6, seed=0)
        corr = r.corr().to_numpy()
        off_diag = corr[~np.eye(5, dtype=bool)]
        assert abs(off_diag.mean() - 0.6) < 0.05

    def test_invalid_correlation(self):
        with pytest.raises(ValueError):
            ma.sample_returns(n_assets=3, correlation=-0.9)

    def test_invalid_inputs(self):
        with pytest.raises(ValueError):
            ma.sample_returns(n_assets=0)
        with pytest.raises(ValueError):
            ma.sample_returns(n_days=1)
        with pytest.raises(ValueError):
            ma.sample_returns(annual_volatility=0)


class TestSamplePrices:
    def test_starts_at_initial_price(self):
        p = ma.sample_prices(n_assets=3, initial_price=50.0)
        assert np.allclose(p.iloc[0], 50.0)

    def test_prices_positive(self):
        p = ma.sample_prices(n_assets=5, n_days=2000, annual_volatility=0.6)
        assert (p > 0).all().all()

    def test_round_trip_with_to_returns(self):
        p = ma.sample_prices(n_assets=2, n_days=50)
        rebuilt = ma.to_prices(ma.to_returns(p), initial=1.0) * p.iloc[0]
        np.testing.assert_allclose(rebuilt.to_numpy(), p.iloc[1:].to_numpy())

    def test_invalid_initial_price(self):
        with pytest.raises(ValueError):
            ma.sample_prices(initial_price=0)


class TestSampleOHLCV:
    def test_columns(self):
        bars = ma.sample_ohlcv(n_days=30)
        assert list(bars.columns) == ["open", "high", "low", "close", "volume"]
        assert len(bars) == 30

    def test_bars_are_consistent(self):
        bars = ma.sample_ohlcv(n_days=1000, seed=11)
        assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all()
        assert (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()
        assert (bars["low"] > 0).all()
        assert (bars["volume"] > 0).all()
        assert bars["volume"].dtype == np.int64

    def test_reproducible(self):
        pd.testing.assert_frame_equal(ma.sample_ohlcv(seed=5), ma.sample_ohlcv(seed=5))

    def test_works_with_realized_volatility(self):
        bars = ma.sample_ohlcv(n_days=300)
        est = ma.RealizedVolatility(bars).all_estimators(window=21)
        assert est["yang_zhang_vol"].dropna().gt(0).all()
