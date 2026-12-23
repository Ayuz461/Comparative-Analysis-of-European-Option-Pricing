"""Synthetic markets with known answers, plus leakage checks."""
import numpy as np
import pandas as pd
import pytest

from optpricing import backtest as bt, data
from optpricing.data import RATE
from optpricing.pricing import bs_price
from optpricing.stats import block_bootstrap


def fake_raw(n_days=70, seed=0):
    """Options priced from a known smile whose level falls when the index rises."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    expiries = pd.date_range("2025-01-09", periods=30, freq="7D")
    spot, level, rows = 25000.0, 0.14, []
    for d in dates:
        move = rng.normal(0, 0.008)
        spot *= np.exp(move)
        level = float(np.clip(level - 0.8 * move + 0.05 * (0.14 - level), 0.08, 0.3))
        for e in [x for x in expiries if 5 <= (x - d).days <= 60][:4]:
            T = (e - d).days / 365
            fwd = spot * np.exp(0.06 * T)
            for K in np.arange(round(spot / 100) * 100 - 1500, round(spot / 100) * 100 + 1600, 100.0):
                m = np.log(K / fwd) / np.sqrt(T)
                iv = level - 0.10 * m + 0.25 * m**2
                for call in (True, False):
                    rows.append((d, e, K, call, float(bs_price(fwd, K, T, iv, RATE, call)), spot, 1e4, 1e4, fwd, iv))
    cols = ["date", "expiry", "strike", "is_call", "close", "spot", "oi", "volume", "true_F", "true_iv"]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture(scope="module")
def raw():
    return fake_raw()


@pytest.fixture(scope="module")
def panel(raw):
    return data.build_panel(raw)[0]


def test_forward_and_vol_are_recovered(panel):
    assert np.allclose(panel.F, panel.true_F, rtol=1e-6)
    assert np.allclose(panel.iv, panel.true_iv, atol=1e-5)


def test_only_out_of_the_money_options_kept(panel):
    assert (panel.strike[panel.is_call] >= panel.F[panel.is_call]).all()
    assert (panel.strike[~panel.is_call] < panel.F[~panel.is_call]).all()


def test_training_never_sees_the_test_month(panel):
    pred = bt.walk_forward(bt.make_pairs(panel), "2025-03-01")
    assert (pred.train_end <= pred.prev_date).all()
    assert (pred.prev_date < pred.date).all()


@pytest.mark.parametrize("strict", [False, True])
def test_changing_future_vols_cannot_change_a_prediction(panel, strict):
    """The direct leakage test: corrupt every later volatility and predict again."""
    pairs = bt.make_pairs(panel, strict=strict)
    day = pairs[pairs.date >= "2025-03-01"].date.min()
    broken = panel.copy()
    broken.loc[broken.date >= day, "iv"] *= 3
    a = bt.walk_forward(pairs, "2025-03-01")
    b = bt.walk_forward(bt.make_pairs(broken, strict=strict), "2025-03-01")
    for col in ["flat", "persist", "ridge", "carry", "boost"]:
        assert np.allclose(a.loc[a.date == day, col], b.loc[b.date == day, col])


def test_booster_learns_a_planted_leverage_effect(panel):
    err = bt.daily_mae(bt.walk_forward(bt.make_pairs(panel), "2025-03-01")).mean()
    assert err.boost < 0.8 * err.carry
    assert err.ridge < err.flat


def test_bootstrap_finds_nothing_when_there_is_nothing():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"a": rng.gamma(5, 0.2, 300), "b": rng.gamma(5, 0.2, 300)})
    r = block_bootstrap(d, "a", "b", n_boot=2000)
    assert r["ci_low"] < 0 < r["ci_high"]
