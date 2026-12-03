"""Tests for small helper modules that previously had no coverage.

Covers statistics helpers (Hurst exponent, half life), concentration measures,
the validation utilities, and the signal evaluator.
"""

import numpy as np
import pandas as pd
import pytest

from meridianalgo.core.statistics import calculate_half_life, calculate_hurst_exponent
from meridianalgo.portfolio.diversification import (
    calculate_concentration_ratio,
    calculate_herfindahl_index,
)
from meridianalgo.signals.evaluation import SignalEvaluator
from meridianalgo.utils.validation import (
    DataValidator,
    ValidationError,
    ensure_finite,
    validate_input,
)


class TestHurstAndHalfLife:
    def test_random_walk_hurst_near_half(self):
        rng = np.random.default_rng(0)
        walk = pd.Series(np.cumsum(rng.normal(size=20_000)))
        assert calculate_hurst_exponent(walk, max_lag=50) == pytest.approx(
            0.5, abs=0.08
        )

    def test_mean_reverting_hurst_below_half(self):
        rng = np.random.default_rng(1)
        x = np.zeros(10_000)
        for t in range(1, len(x)):
            x[t] = 0.5 * x[t - 1] + rng.normal()
        assert calculate_hurst_exponent(pd.Series(x), max_lag=50) < 0.4

    def test_half_life_of_ar1(self):
        rng = np.random.default_rng(2)
        phi = 0.9
        x = np.zeros(20_000)
        for t in range(1, len(x)):
            x[t] = phi * x[t - 1] + rng.normal()
        expected = -np.log(2) / np.log(phi)
        assert calculate_half_life(pd.Series(x)) == pytest.approx(expected, rel=0.1)

    def test_half_life_of_random_walk_is_infinite_or_large(self):
        rng = np.random.default_rng(3)
        walk = pd.Series(np.cumsum(rng.normal(size=5000)) + 1000)
        assert calculate_half_life(walk) > 100


class TestConcentration:
    def test_herfindahl_equal_weights(self):
        assert calculate_herfindahl_index(np.full(4, 0.25)) == pytest.approx(0.25)

    def test_herfindahl_single_asset(self):
        assert calculate_herfindahl_index(pd.Series([1.0, 0.0, 0.0])) == pytest.approx(
            1.0
        )

    def test_concentration_ratio(self):
        w = pd.Series([0.4, 0.1, 0.3, 0.2])
        assert calculate_concentration_ratio(w, n=2) == pytest.approx(0.7)


class TestValidation:
    def test_valid_timeseries(self):
        df = pd.DataFrame(
            {"a": [1.0, 2.0]}, index=pd.bdate_range("2024-01-01", periods=2)
        )
        assert DataValidator.validate_timeseries(df)

    def test_requires_datetime_index(self):
        with pytest.raises(ValidationError):
            DataValidator.validate_timeseries(pd.DataFrame({"a": [1.0, 2.0]}))

    def test_missing_values(self):
        df = pd.DataFrame(
            {"a": [1.0, np.nan]}, index=pd.bdate_range("2024-01-01", periods=2)
        )
        with pytest.raises(ValidationError):
            DataValidator.validate_timeseries(df)
        assert DataValidator.validate_timeseries(df, allow_missing=True)

    def test_psd(self):
        assert DataValidator.check_positive_semi_definite(np.eye(3))
        assert not DataValidator.check_positive_semi_definite(
            np.array([[1.0, 2.0], [2.0, 1.0]])
        )

    def test_ensure_finite(self):
        ensure_finite(np.array([1.0, 2.0]))
        with pytest.raises(ValidationError, match="prices"):
            ensure_finite(np.array([1.0, np.inf]), name="prices")

    def test_validate_input_decorator(self):
        class Calc:
            @validate_input()
            def double(self, x):
                return 2 * x

        assert Calc().double(2.0) == 4.0
        with pytest.raises(ValidationError):
            Calc().double(float("nan"))


class TestSignalEvaluator:
    def test_perfect_signal(self):
        rng = np.random.default_rng(0)
        r = pd.Series(rng.normal(size=500))
        ev = SignalEvaluator(r, r)
        assert ev.calculate_rank_ic() == pytest.approx(1.0)
        assert ev.calculate_hit_rate() == pytest.approx(1.0)

    def test_noise_signal(self):
        rng = np.random.default_rng(1)
        s = pd.Series(rng.normal(size=5000))
        r = pd.Series(rng.normal(size=5000))
        summary = SignalEvaluator(s, r).summary()
        assert abs(summary["rank_ic"]) < 0.05
        assert summary["hit_rate"] == pytest.approx(0.5, abs=0.03)
        assert summary["count"] == 5000

    def test_drops_missing(self):
        s = pd.Series([1.0, np.nan, -1.0, 1.0])
        r = pd.Series([0.1, 0.2, -0.1, np.nan])
        assert SignalEvaluator(s, r).summary()["count"] == 2


class TestFactorRegression:
    """The factor models use a built in least squares fit, not scikit-learn."""

    def test_recovers_known_coefficients(self):
        from meridianalgo.factors.core import _LinearModel

        rng = np.random.default_rng(0)
        X = rng.normal(size=(5000, 3))
        y = X @ np.array([1.0, 2.0, -1.0]) + 0.5 + rng.normal(scale=0.01, size=5000)
        model = _LinearModel().fit(X, y)
        np.testing.assert_allclose(model.coef_, [1.0, 2.0, -1.0], atol=1e-3)
        assert model.intercept_ == pytest.approx(0.5, abs=1e-3)
        np.testing.assert_allclose(model.predict(X), y, atol=0.05)

    def test_matches_sklearn(self):
        linear_model = pytest.importorskip("sklearn.linear_model")
        from meridianalgo.factors.core import _LinearModel

        rng = np.random.default_rng(1)
        X = rng.normal(size=(200, 4))
        y = rng.normal(size=200)
        for ours, theirs in [
            (_LinearModel(), linear_model.LinearRegression()),
            (_LinearModel(alpha=3.0), linear_model.Ridge(alpha=3.0)),
        ]:
            ours.fit(X, y)
            theirs.fit(X, y)
            np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-10)
            assert ours.intercept_ == pytest.approx(theirs.intercept_)

    def test_fama_french_runs_on_core_install(self):
        from meridianalgo.factors.core import FamaFrenchModel

        rng = np.random.default_rng(2)
        idx = pd.bdate_range("2023-01-02", periods=500)
        factors = pd.DataFrame(
            rng.normal(0, 0.01, (500, 3)), index=idx, columns=["MKT", "SMB", "HML"]
        )
        asset = (
            0.0002 + factors @ np.array([1.1, 0.3, -0.2]) + rng.normal(0, 0.002, 500)
        )
        model = FamaFrenchModel()
        model.fit(asset, factors)
        assert model.coefficients["Market"] == pytest.approx(1.1, abs=0.05)
        assert model.r_squared > 0.9
