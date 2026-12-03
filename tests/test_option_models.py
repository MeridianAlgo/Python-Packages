"""Tests for the option models in meridianalgo.fixed_income.options.

These check the models against each other and against known identities
(put-call parity, convergence of the binomial tree, early exercise premium)
rather than against hard coded numbers.
"""

import numpy as np
import pytest

from meridianalgo.fixed_income.options import (
    BinomialTreeModel,
    BlackScholesModel,
    MonteCarloModel,
    Option,
    calculate_option_elasticity,
    calculate_option_parity,
    calculate_probability_of_expiring_itm,
)


def make(option_type="call", style="european", **kw):
    params = dict(
        underlying_price=100.0,
        strike_price=105.0,
        time_to_expiry=0.5,
        risk_free_rate=0.05,
        volatility=0.25,
    )
    params.update(kw)
    return Option(option_type=option_type, style=style, **params)


class TestOptionContract:
    def test_rejects_bad_type(self):
        with pytest.raises(ValueError):
            make(option_type="straddle")

    def test_rejects_bad_style(self):
        with pytest.raises(ValueError):
            make(style="bermudan")


class TestBlackScholes:
    def test_known_value(self):
        # Hull, Options Futures and Other Derivatives, example 15.6.
        opt = Option(42.0, 40.0, 0.5, 0.10, 0.20, "call")
        assert BlackScholesModel.price_option(opt)["price"] == pytest.approx(
            4.76, abs=0.01
        )
        put = Option(42.0, 40.0, 0.5, 0.10, 0.20, "put")
        assert BlackScholesModel.price_option(put)["price"] == pytest.approx(
            0.81, abs=0.01
        )

    def test_put_call_parity(self):
        call = BlackScholesModel.price_option(make("call"))["price"]
        put = BlackScholesModel.price_option(make("put"))["price"]
        parity = calculate_option_parity(call, put, 100.0, 105.0, 0.5, 0.05)
        assert abs(parity["parity_violation"]) < 1e-8
        assert parity["synthetic_call"] == pytest.approx(call)
        assert parity["synthetic_put"] == pytest.approx(put)

    def test_call_increases_with_vol(self):
        low = BlackScholesModel.price_option(make(volatility=0.1))["price"]
        high = BlackScholesModel.price_option(make(volatility=0.4))["price"]
        assert high > low

    def test_greeks_signs(self):
        g = BlackScholesModel.calculate_greeks(make("call"))
        assert 0 < g.delta < 1
        assert g.gamma > 0
        assert g.vega > 0
        gp = BlackScholesModel.calculate_greeks(make("put"))
        assert -1 < gp.delta < 0
        assert g.delta - gp.delta == pytest.approx(1.0, abs=1e-6)
        assert set(g.to_dict()) == {"delta", "gamma", "theta", "vega", "rho"}

    def test_delta_matches_finite_difference(self):
        h = 0.01
        up = BlackScholesModel.price_option(make(underlying_price=100 + h))["price"]
        dn = BlackScholesModel.price_option(make(underlying_price=100 - h))["price"]
        delta = BlackScholesModel.calculate_greeks(make()).delta
        assert delta == pytest.approx((up - dn) / (2 * h), rel=1e-4)

    def test_implied_vol_round_trip(self):
        opt = make()
        price = BlackScholesModel.price_option(opt)["price"]
        assert BlackScholesModel.implied_volatility(opt, price) == pytest.approx(
            0.25, abs=1e-4
        )


class TestBinomialTree:
    def test_converges_to_black_scholes(self):
        bs = BlackScholesModel.price_option(make())["price"]
        tree = BinomialTreeModel(steps=500).price_option(make())["price"]
        assert tree == pytest.approx(bs, abs=0.02)

    def test_american_put_has_early_exercise_premium(self):
        model = BinomialTreeModel(steps=300)
        euro = model.price_option(make("put", strike_price=110.0))["price"]
        amer = model.price_option(make("put", "american", strike_price=110.0))["price"]
        assert amer > euro

    def test_american_call_no_dividend_equals_european(self):
        model = BinomialTreeModel(steps=300)
        euro = model.price_option(make("call"))["price"]
        amer = model.price_option(make("call", "american"))["price"]
        assert amer == pytest.approx(euro, abs=1e-6)


class TestMonteCarlo:
    def test_european_close_to_black_scholes(self):
        np.random.seed(0)
        bs = BlackScholesModel.price_option(make())["price"]
        mc = MonteCarloModel(n_simulations=40_000, n_steps=50).price_european_option(
            make()
        )
        assert mc["price"] == pytest.approx(bs, rel=0.05)


class TestHelpers:
    def test_probability_itm_bounds_and_symmetry(self):
        p_call = calculate_probability_of_expiring_itm(make("call"))
        p_put = calculate_probability_of_expiring_itm(make("put"))
        assert 0 < p_call < 1
        assert p_call + p_put == pytest.approx(1.0)

    def test_probability_itm_at_expiry(self):
        assert (
            calculate_probability_of_expiring_itm(
                make(time_to_expiry=0, underlying_price=110)
            )
            == 1.0
        )
        assert (
            calculate_probability_of_expiring_itm(
                make("put", time_to_expiry=0, underlying_price=110)
            )
            == 0.0
        )

    def test_elasticity_above_one_for_calls(self):
        assert calculate_option_elasticity(make("call")) > 1
