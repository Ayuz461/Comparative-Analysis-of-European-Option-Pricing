"""The five models being compared.

flat      Black-Scholes with one volatility for the whole market (today's ATM level)
persist   each contract keeps today's implied volatility
ridge     ridge regression of implied volatility on moneyness and maturity, refit daily
carry     ridge + each contract's own ridge error from today, carried over unchanged
boost     carry + a small gradient-boosted correction for how that error changes overnight
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RIDGE_ALPHA = 1.0
ATM_WIDTH = 0.05

# Chosen on the development period only (scripts/tune.py), then frozen.
BOOST_FEATURES = ["m", "sqrt_T", "err_today", "index_move"]
BOOST_PARAMS = dict(loss="absolute_error", learning_rate=0.05, max_iter=100, max_leaf_nodes=7,
                    min_samples_leaf=200, l2_regularization=1.0, early_stopping=False, random_state=0)


def smile_features(m, T):
    """Quadratic smile whose tilt can change with maturity."""
    m, s = np.asarray(m, float), np.sqrt(np.asarray(T, float))
    return np.column_stack([m, m**2, s, m * s])


def fit_smile(day: pd.DataFrame, alpha: float = RIDGE_ALPHA):
    """Ridge fit to one day's implied volatilities."""
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    return model.fit(smile_features(day.m, day["T"]), day.iv)


def atm_vol(day: pd.DataFrame) -> float:
    return float(day.loc[day.m.abs() < ATM_WIDTH, "iv"].median())


def make_booster(**overrides) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**{**BOOST_PARAMS, **overrides})


def make_linear() -> object:
    """Same job as the booster with a straight-line model; used only as an ablation."""
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
