"""Walk-forward experiment: information up to day t prices the options of day t+1.

Convention: every model is told where the index (and so the forward) is on day
t+1 and asks what each option should be worth *given* that level. That is option
pricing, not index forecasting. No implied volatility from day t+1 is an input.

One subtlety: the day t+1 forward comes from put-call parity, so it does use
t+1 call-minus-put prices. That difference carries no volatility information,
but make_pairs(strict=True) removes the doubt by projecting the forward from the
index close and day t's carry, so no option price from day t+1 is used at all.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import RATE
from .models import BOOST_FEATURES, RIDGE_ALPHA, atm_vol, fit_smile, make_booster, smile_features
from .pricing import bs_price

MODELS = ["flat", "persist", "ridge", "carry", "boost"]


def make_pairs(panel: pd.DataFrame, alpha: float = RIDGE_ALPHA, strict: bool = False) -> pd.DataFrame:
    """One row per contract traded on two consecutive days.

    Calls and puts at one strike share an implied volatility (put-call parity),
    so contracts are matched on expiry and strike.
    """
    days = {d: g for d, g in panel.groupby("date")}
    dates = sorted(days)
    out = []
    for t, nxt in zip(dates[:-1], dates[1:]):
        today, tomorrow = days[t], days[nxt]
        smile = fit_smile(today, alpha)
        known = today[["expiry", "strike", "iv"]].rename(columns={"iv": "persist"})
        known["err_today"] = today.iv - smile.predict(smile_features(today.m, today["T"]))
        row = tomorrow.merge(known, on=["expiry", "strike"], how="inner")
        if row.empty:                             # no contract traded on both days (e.g. expiry roll)
            continue
        row["prev_date"] = t
        if strict:
            by_expiry = today.groupby("expiry")[["F", "spot", "T"]].first()
            carry_rate = np.log(by_expiry.F / by_expiry.spot) / by_expiry["T"]
            row["F"] = row.spot * np.exp(row.expiry.map(carry_rate) * row["T"])
            row["m"] = np.log(row.strike / row.F) / np.sqrt(row["T"])
        row["sqrt_T"] = np.sqrt(row["T"])
        row["index_move"] = 100 * np.log(row.spot / today.spot.iloc[0])
        row["flat"] = atm_vol(today)
        row["ridge"] = smile.predict(smile_features(row.m, row["T"]))
        row["carry"] = row.ridge + row.err_today
        out.append(row)
    return pd.concat(out, ignore_index=True)


def walk_forward(pairs: pd.DataFrame, start: str, end: str | None = None, features=None,
                 make_model=make_booster, name: str = "boost") -> pd.DataFrame:
    """Refit at the start of each month on all earlier days, then predict that month."""
    features = list(features or BOOST_FEATURES)
    test = pairs[pairs.date >= start]
    if end is not None:
        test = test[test.date < end]
    out = []
    for _, month in test.groupby(test.date.dt.to_period("M")):
        cutoff = month["prev_date"].min()         # last close known before the first prediction
        train = pairs[pairs.date <= cutoff]
        model = make_model().fit(train[features], train.iv - train.carry)
        month = month.copy()
        month[name] = month.carry + model.predict(month[features])
        month["train_end"] = train.date.max()
        out.append(month)
    return pd.concat(out, ignore_index=True)


def add_prices(pred: pd.DataFrame) -> pd.DataFrame:
    """Turn each volatility prediction into a rupee price."""
    pred = pred.copy()
    for name in MODELS:
        pred[f"px_{name}"] = bs_price(pred.F, pred.strike, pred["T"], pred[name].clip(0.01), RATE, pred.is_call)
    return pred


def daily_mae(pred: pd.DataFrame, models=MODELS, unit: str = "vol") -> pd.DataFrame:
    """Mean absolute error per day: 'vol' in volatility points, 'price' in rupees."""
    if unit == "vol":
        err = pd.DataFrame({m: (pred[m] - pred.iv).abs() * 100 for m in models})
    else:
        err = pd.DataFrame({m: (pred[f"px_{m}"] - pred.close).abs() for m in models})
    return err.groupby(pred.date).mean()
