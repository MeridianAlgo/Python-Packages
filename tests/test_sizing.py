"""Tests for position sizing helpers in meridianalgo.sizing."""

import numpy as np
import pandas as pd
import pytest

import meridianalgo as ma


@pytest.fixture
def returns():
    return ma.sample_returns(n_assets=4, n_days=400, seed=1)


class TestEqualWeights:
    def test_from_names(self):
        w = ma.equal_weights(["a", "b", "c", "d"])
        assert np.allclose(w, 0.25)
        assert list(w.index) == ["a", "b", "c", "d"]

    def test_from_frame(self, returns):
        w = ma.equal_weights(returns)
        assert list(w.index) == list(returns.columns)
        assert np.isclose(w.sum(), 1.0)

    def test_empty(self):
        with pytest.raises(ValueError):
            ma.equal_weights([])


class TestNormalizeWeights:
    def test_series_gross(self):
        w = ma.normalize_weights(pd.Series({"a": 2.0, "b": -1.0, "c": 1.0}))
        assert np.isclose(w.abs().sum(), 1.0)
        assert w["b"] < 0

    def test_long_only(self):
        w = ma.normalize_weights(pd.Series({"a": 2.0, "b": -1.0}), long_only=True)
        assert w["b"] == 0
        assert np.isclose(w["a"], 1.0)

    def test_frame_rows(self):
        raw = pd.DataFrame({"a": [1.0, 0.0, 3.0], "b": [1.0, 0.0, 1.0]})
        w = ma.normalize_weights(raw, gross=2.0)
        np.testing.assert_allclose(w.abs().sum(axis=1), [2.0, 0.0, 2.0])

    def test_nan_treated_as_zero(self):
        w = ma.normalize_weights(pd.Series({"a": 1.0, "b": np.nan}))
        assert w["b"] == 0 and w["a"] == 1.0

    def test_max_weight_cap_redistributes(self):
        w = ma.normalize_weights(
            pd.Series({"a": 10.0, "b": 1.0, "c": 1.0, "d": 1.0}), max_weight=0.4
        )
        assert np.isclose(w.sum(), 1.0)
        assert w.max() <= 0.4 + 1e-9
        assert np.isclose(w["a"], 0.4)
        assert np.allclose(w[["b", "c", "d"]], 0.2)

    def test_max_weight_cascading(self):
        # Redistribution pushes a second asset over the cap, which must be pinned too.
        w = ma.normalize_weights(
            pd.Series({"a": 10.0, "b": 5.0, "c": 1.0, "d": 1.0, "e": 1.0}),
            max_weight=0.3,
        )
        assert w.max() <= 0.3 + 1e-9
        assert np.isclose(w.sum(), 1.0)

    def test_invalid_args(self):
        with pytest.raises(ValueError):
            ma.normalize_weights(pd.Series({"a": 1.0}), gross=0)
        with pytest.raises(ValueError):
            ma.normalize_weights(pd.Series({"a": 1.0}), max_weight=0)


class TestInverseVolatility:
    def test_static_sums_to_one(self, returns):
        w = ma.inverse_volatility_weights(returns)
        assert isinstance(w, pd.Series)
        assert np.isclose(w.sum(), 1.0)

    def test_lower_vol_gets_more_weight(self):
        rng = np.random.default_rng(0)
        r = pd.DataFrame(
            {"calm": rng.normal(0, 0.005, 500), "wild": rng.normal(0, 0.02, 500)}
        )
        w = ma.inverse_volatility_weights(r)
        assert w["calm"] > w["wild"]
        assert np.isclose(w["calm"] / w["wild"], r["wild"].std() / r["calm"].std())

    def test_rolling(self, returns):
        w = ma.inverse_volatility_weights(returns, window=60)
        assert isinstance(w, pd.DataFrame)
        assert w.iloc[:59].isna().all().all()
        np.testing.assert_allclose(w.dropna().sum(axis=1), 1.0)


class TestVolatilityTarget:
    def test_scales_to_target(self):
        rng = np.random.default_rng(0)
        r = pd.Series(rng.normal(0, 0.02, 3000))
        scale = ma.volatility_target(r, target=0.10, window=63, max_leverage=10)
        scaled = (r * scale.shift(1)).dropna()
        realized = scaled.std() * np.sqrt(252)
        assert abs(realized - 0.10) < 0.015

    def test_leverage_cap(self):
        r = pd.Series(np.random.default_rng(1).normal(0, 0.001, 300))
        scale = ma.volatility_target(r, target=0.5, max_leverage=1.5)
        assert scale.max() <= 1.5

    def test_flat_window_uses_cap(self):
        scale = ma.volatility_target(pd.Series(np.zeros(50)), window=10)
        assert scale.dropna().eq(2.0).all()

    def test_invalid(self):
        with pytest.raises(ValueError):
            ma.volatility_target(pd.Series([0.1, 0.2]), target=0)


class TestShrinkageCovariance:
    def test_matches_sklearn(self, returns):
        sk = pytest.importorskip("sklearn.covariance")
        x = returns.iloc[:60]
        ours = ma.shrinkage_covariance(x)
        lw = sk.LedoitWolf().fit(x.to_numpy())
        assert np.isclose(ours.attrs["shrinkage"], lw.shrinkage_)
        n = len(x)
        np.testing.assert_allclose(ours.to_numpy() * (n - 1) / n, lw.covariance_)

    def test_positive_definite_with_few_observations(self):
        r = ma.sample_returns(n_assets=30, n_days=20, seed=4)
        cov = ma.shrinkage_covariance(r)
        assert np.linalg.eigvalsh(cov.to_numpy()).min() > 0

    def test_zero_shrinkage_is_sample(self, returns):
        cov = ma.shrinkage_covariance(returns, shrinkage=0.0)
        np.testing.assert_allclose(cov.to_numpy(), returns.cov().to_numpy())

    def test_annualize(self, returns):
        a = ma.shrinkage_covariance(returns, shrinkage=0.1)
        b = ma.shrinkage_covariance(returns, shrinkage=0.1, periods_per_year=252)
        np.testing.assert_allclose(b.to_numpy(), a.to_numpy() * 252)

    def test_labels(self, returns):
        cov = ma.shrinkage_covariance(returns)
        assert list(cov.index) == list(returns.columns)
        assert list(cov.columns) == list(returns.columns)

    def test_invalid(self, returns):
        with pytest.raises(ValueError):
            ma.shrinkage_covariance(returns, shrinkage=1.5)
        with pytest.raises(ValueError):
            ma.shrinkage_covariance(returns.iloc[:1])

    def test_usable_by_optimizer(self, returns):
        cov = ma.shrinkage_covariance(returns, periods_per_year=252)
        result = ma.MeanVariance().optimize(
            returns.mean() * 252, cov, objective="min_volatility"
        )
        assert np.isclose(result.weights.sum(), 1.0)
