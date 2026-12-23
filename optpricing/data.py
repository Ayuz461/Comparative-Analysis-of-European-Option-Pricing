"""Load NSE F&O bhavcopies and turn them into a clean implied-volatility panel."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .pricing import implied_vol

RATE = 0.065          # flat annual rate; only used for discounting, see DESIGN_DECISIONS.md
MIN_DAYS, MAX_DAYS = 5, 90
MIN_CONTRACTS = 100   # traded lots that day
MIN_PRICE = 2.0       # rupees; 40 ticks of 0.05
MAX_ABS_M = 0.6       # |ln(K/F)| / sqrt(T)

_COLS = ["TradDt", "FinInstrmTp", "TckrSymb", "XpryDt", "StrkPric", "OptnTp",
         "ClsPric", "UndrlygPric", "OpnIntrst", "TtlTradgVol"]


def read_bhavcopy(path: str | Path, symbol: str = "NIFTY") -> pd.DataFrame:
    """Index options for one symbol from one daily UDiFF zip."""
    with zipfile.ZipFile(path) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), usecols=_COLS)
    df = df[(df.FinInstrmTp == "IDO") & (df.TckrSymb == symbol)]
    return pd.DataFrame({
        "date": pd.to_datetime(df.TradDt),
        "expiry": pd.to_datetime(df.XpryDt),
        "strike": df.StrkPric.astype(float),
        "is_call": (df.OptnTp == "CE"),
        "close": df.ClsPric.astype(float),
        "spot": df.UndrlygPric.astype(float),
        "oi": df.OpnIntrst.astype(float),
        "volume": df.TtlTradgVol.astype(float),
    }).reset_index(drop=True)


def load_raw(folder: str | Path, symbol: str = "NIFTY") -> pd.DataFrame:
    files = sorted(Path(folder).rglob("BhavCopy_NSE_FO_*.csv.zip"))
    if not files:
        raise FileNotFoundError(f"No bhavcopy zips under {folder}. Run scripts/download_data.py first.")
    return pd.concat([read_bhavcopy(f, symbol) for f in files], ignore_index=True)


def implied_forward(raw: pd.DataFrame, n_strikes: int = 5) -> pd.Series:
    """Forward per (date, expiry) from put-call parity: F = K + exp(rT) * (C - P).

    Uses the median over the strikes nearest the money where both the call and
    the put traded, so one stale quote cannot move it.
    """
    traded = raw[raw.volume >= MIN_CONTRACTS]
    keys = ["date", "expiry", "strike"]
    c = traded[traded.is_call].set_index(keys)[["close", "spot"]]
    p = traded[~traded.is_call].set_index(keys)["close"].rename("put")
    both = c.join(p, how="inner").reset_index()
    T = (both.expiry - both.date).dt.days / 365.0
    both["F"] = both.strike + np.exp(RATE * T) * (both.close - both.put)
    both["dist"] = (both.strike - both.spot).abs()
    both = both.sort_values(["date", "expiry", "dist"])
    near = both.groupby(["date", "expiry"]).head(n_strikes)
    g = near.groupby(["date", "expiry"])["F"]
    return g.median()[g.size() >= 3].rename("F")


def build_panel(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Filter contracts, solve implied volatility. Returns the panel and a filter log."""
    log = {"raw rows": len(raw)}
    df = raw.copy()
    df["days"] = (df.expiry - df.date).dt.days
    df = df[df.days.between(MIN_DAYS, MAX_DAYS)]
    log[f"{MIN_DAYS}-{MAX_DAYS} days to expiry"] = len(df)
    df = df[(df.volume >= MIN_CONTRACTS) & (df.close >= MIN_PRICE)]
    log["liquid and above minimum price"] = len(df)
    df = df.join(implied_forward(raw), on=["date", "expiry"]).dropna(subset=["F"])
    log["forward available"] = len(df)
    df["T"] = df.days / 365.0
    df["m"] = np.log(df.strike / df.F) / np.sqrt(df["T"])
    df = df[np.where(df.is_call, df.strike >= df.F, df.strike < df.F)]
    log["out-of-the-money side only"] = len(df)
    df = df[df.m.abs() <= MAX_ABS_M]
    log["moneyness range"] = len(df)
    df["iv"] = implied_vol(df.close, df.F, df.strike, df["T"], RATE, df.is_call)
    df = df.dropna(subset=["iv"])
    log["implied volatility solved"] = len(df)
    df = df.sort_values(["date", "expiry", "strike"]).reset_index(drop=True)
    return df, log
