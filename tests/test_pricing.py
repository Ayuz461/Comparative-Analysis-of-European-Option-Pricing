import numpy as np
import pytest

from optpricing.pricing import binomial_price, bs_price, bs_vega, implied_vol

F, K, T, S, R = 25000.0, 25500.0, 30 / 365, 0.14, 0.065


def test_textbook_value():
    # Hull's standard example: S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81
    fwd = 42 * np.exp(0.10 * 0.5)
    assert bs_price(fwd, 40, 0.5, 0.2, 0.10, True) == pytest.approx(4.76, abs=0.005)
    assert bs_price(fwd, 40, 0.5, 0.2, 0.10, False) == pytest.approx(0.81, abs=0.005)


def test_put_call_parity():
    c, p = bs_price(F, K, T, S, R, True), bs_price(F, K, T, S, R, False)
    assert c - p == pytest.approx(np.exp(-R * T) * (F - K))


@pytest.mark.parametrize("is_call", [True, False])
def test_implied_vol_round_trip(is_call):
    strikes = np.linspace(22000, 28000, 25)
    vols = np.linspace(0.10, 0.45, 25)
    price = bs_price(F, strikes, T, vols, R, is_call)
    assert np.allclose(implied_vol(price, F, strikes, T, R, is_call), vols, atol=1e-6)


def test_implied_vol_rejects_impossible_price():
    assert np.isnan(implied_vol(-5.0, F, K, T, R, True))
    assert np.isnan(implied_vol(2 * F, F, K, T, R, True))


@pytest.mark.parametrize("is_call", [True, False])
def test_binomial_converges(is_call):
    exact = bs_price(F, K, T, S, R, is_call)
    coarse = abs(binomial_price(F, K, T, S, R, is_call, 25) - exact)
    fine = abs(binomial_price(F, K, T, S, R, is_call, 1000) - exact)
    assert fine < coarse and fine < 0.25


def test_vega_matches_finite_difference():
    h = 1e-5
    fd = (bs_price(F, K, T, S + h, R, True) - bs_price(F, K, T, S - h, R, True)) / (2 * h)
    assert bs_vega(F, K, T, S, R) == pytest.approx(float(fd), rel=1e-6)
