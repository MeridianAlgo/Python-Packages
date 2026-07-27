"""Tests for the return series utilities and the optional dependency helper."""

import numpy as np
import pandas as pd
import pytest

import meridianalgo as ma
from meridianalgo.utils import deps, returns


@pytest.fixture
def daily():
    idx = pd.date_range("2020-01-01", periods=500, freq="B")
    rng = np.random.default_rng(7)
    return pd.Series(rng.normal(0.0005, 0.01, 500), index=idx)


class TestConversions:
    def test_price_return_round_trip(self, daily):
        prices = returns.to_prices(daily, initial=100.0)
        assert np.allclose(returns.to_returns(prices), daily.iloc[1:])

    def test_log_returns_round_trip(self, daily):
        prices = returns.to_prices(daily, initial=100.0)
        log_r = returns.to_returns(prices, method="log")
        rebuilt = returns.to_prices(log_r, initial=prices.iloc[0], method="log")
        assert np.isclose(rebuilt.iloc[-1], prices.iloc[-1])

    def test_bad_method_raises(self, daily):
        with pytest.raises(ValueError):
            returns.to_returns(daily, method="nope")
        with pytest.raises(ValueError):
            returns.to_prices(daily, method="nope")

    def test_dataframe_input(self, daily):
        frame = pd.DataFrame({"a": daily, "b": daily * 0.5})
        out = returns.to_returns(returns.to_prices(frame))
        assert list(out.columns) == ["a", "b"]


class TestPeriodicity:
    def test_daily_weekly_monthly(self, daily):
        assert returns.infer_periods_per_year(daily) == 252
        assert returns.infer_periods_per_year(daily.resample("W").sum()) == 52
        assert returns.infer_periods_per_year(daily.resample("ME").sum()) == 12
        assert returns.infer_periods_per_year(daily.resample("QE").sum()) == 4

    def test_non_datetime_index_falls_back(self):
        assert returns.infer_periods_per_year(pd.Series([1, 2, 3, 4])) == 252

    def test_accepts_a_bare_index(self, daily):
        assert returns.infer_periods_per_year(daily.index) == 252


class TestAnnualization:
    def test_geometric_matches_compounding(self):
        flat = pd.Series([0.01] * 252, index=pd.date_range("2020-01-01", periods=252))
        assert np.isclose(returns.annualize_return(flat), 1.01**252 - 1.0)

    def test_arithmetic_scales_the_mean(self, daily):
        expected = daily.mean() * 252
        assert np.isclose(returns.annualize_return(daily, geometric=False), expected)

    def test_total_loss_is_minus_one(self):
        assert returns.annualize_return(pd.Series([-1.0, 0.0])) == -1.0

    def test_empty_is_nan(self):
        assert np.isnan(returns.annualize_return(pd.Series(dtype=float)))

    def test_volatility(self, daily):
        assert np.isclose(
            returns.annualize_volatility(daily), daily.std() * np.sqrt(252)
        )


class TestResampleAndExcess:
    def test_resample_preserves_total_growth(self, daily):
        monthly = returns.resample_returns(daily, "ME")
        assert np.isclose((1 + monthly).prod(), (1 + daily).prod())

    def test_resample_needs_dates(self):
        with pytest.raises(TypeError):
            returns.resample_returns(pd.Series([0.01, 0.02]), "ME")

    def test_excess_deannualizes_a_float(self, daily):
        out = returns.excess_returns(daily, 0.0252)
        assert np.isclose(out.iloc[0], daily.iloc[0] - 0.0001)

    def test_excess_accepts_a_series(self, daily):
        rf = pd.Series(0.0001, index=daily.index)
        assert np.allclose(returns.excess_returns(daily, rf), daily - 0.0001)


class TestAlign:
    def test_inner_join_keeps_the_overlap(self, daily):
        joined = returns.align(daily, daily.iloc[100:])
        assert len(joined) == 400
        assert joined.shape[1] == 2

    def test_needs_two_series(self, daily):
        with pytest.raises(ValueError):
            returns.align(daily)


class TestDrawdownTable:
    def test_single_v_shaped_drawdown(self):
        idx = pd.date_range("2021-01-01", periods=4)
        v = pd.Series([0.1, -0.2, -0.1, 0.5], index=idx)
        table = returns.drawdown_table(v)
        assert len(table) == 1
        row = table.loc[0]
        assert row["peak"] == idx[0]
        assert row["valley"] == idx[2]
        assert row["recovery"] == idx[3]
        assert np.isclose(row["depth"], 0.8 * 0.9 - 1.0)
        assert row["length"] == 2  # two periods below the peak
        assert row["recovery_length"] == 1  # one period from valley to recovery

    def test_ongoing_drawdown_has_no_recovery(self):
        idx = pd.date_range("2021-01-01", periods=3)
        s = pd.Series([0.1, -0.2, -0.1], index=idx)
        row = returns.drawdown_table(s).loc[0]
        assert pd.isna(row["recovery"])
        assert np.isnan(row["recovery_length"])

    def test_no_drawdown_gives_an_empty_table(self):
        table = returns.drawdown_table(pd.Series([0.01, 0.02]))
        assert table.empty
        assert "depth" in table.columns

    def test_deepest_first_and_top_limit(self, daily):
        table = returns.drawdown_table(daily, top=3)
        assert len(table) <= 3
        assert table["depth"].is_monotonic_increasing
        assert (table["depth"] < 0).all()


class TestDeps:
    def test_require_returns_installed_module(self):
        assert deps.require("numpy") is np

    def test_require_names_the_extra(self):
        with pytest.raises(deps.MissingDependencyError) as exc:
            deps.require("definitely_not_installed_xyz", "ml")
        assert "meridianalgo[ml]" in str(exc.value)

    def test_missing_dependency_is_an_import_error(self):
        assert issubclass(deps.MissingDependencyError, ImportError)

    def test_has(self):
        assert deps.has("numpy")
        assert not deps.has("definitely_not_installed_xyz")


class TestTopLevelExports:
    @pytest.mark.parametrize(
        "name",
        [
            "to_returns",
            "to_prices",
            "annualize_return",
            "annualize_volatility",
            "infer_periods_per_year",
            "resample_returns",
            "excess_returns",
            "drawdown_table",
            "align",
            "MissingDependencyError",
        ],
    )
    def test_exported_at_top_level(self, name):
        assert name in ma.__all__
        assert getattr(ma, name) is not None
